// Package gpt2 adapts the Python GPT-2 sidecar (sidecar/gpt2_server.py) to
// model.Model. The worker starts the sidecar as a child process and talks to it over
// localhost TCP: OpenSession / Load / Extend(Batch) / ExportBlock / Close. If the
// sidecar dies, the worker kills itself (fail-stop together). The payload is raw fp32
// [12 layers][K,V][12 heads][16 tok][64], 1,179,648 bytes per block. The Go side owns
// block headers. Task 2.5 (Haresh), after the KV export and reload experiment in
// sidecar/spike_kv_roundtrip.py (task 1.12).
package gpt2

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"p3/internal/config"
	"p3/internal/model"
)

// Request opcodes of the sidecar protocol. The protocol itself is documented at the
// top of sidecar/gpt2_server.py.
const (
	opInfo byte = iota + 1
	opOpen
	opLoad
	opExtend
	opExport
	opClose
)

// Config says how to start the sidecar.
type Config struct {
	Python       string        // Python executable; "" = "python"
	Script       string        // path to sidecar/gpt2_server.py
	Threads      int           // torch threads; every worker and Ref must use the same (0 = 4)
	Fake         bool          // run the sidecar's torch-free stand-in (tests)
	FakePayload  int           // fake only: payload bytes per block (0 = the sidecar's 1024)
	StartTimeout time.Duration // how long the sidecar may take to load the model (0 = 5 min)
}

// Model is GPT-2 served by a sidecar process. It implements model.Model. The sidecar
// handles one request at a time, so concurrent sessions take turns, as the mock's
// compute lock makes them do.
type Model struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser // closing it tells the sidecar to exit
	conn   net.Conn
	done   chan struct{} // closed when the sidecar process has exited
	once   sync.Once     // for Close
	id     string
	eos    int32
	maxCtx int

	mu sync.Mutex // one request on the connection at a time
}

var errClosed = errors.New("gpt2: session is closed")

// New starts the sidecar and waits until its model is loaded.
func New(cfg Config) (*Model, error) {
	if cfg.Python == "" {
		cfg.Python = "python"
	}
	if cfg.Threads == 0 {
		cfg.Threads = 4
	}
	if cfg.StartTimeout == 0 {
		cfg.StartTimeout = 5 * time.Minute
	}
	args := []string{"-u", cfg.Script, "--port", "0", "--threads", strconv.Itoa(cfg.Threads)}
	if cfg.Fake {
		args = append(args, "--fake")
		if cfg.FakePayload > 0 {
			args = append(args, "--fake-payload", strconv.Itoa(cfg.FakePayload))
		}
	}
	cmd := exec.Command(cfg.Python, args...)
	cmd.Stderr = os.Stderr // the sidecar's errors and tracebacks show up in the worker's log
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("gpt2: start sidecar: %w", err)
	}
	port, err := readPort(stdout, cfg.StartTimeout)
	if err != nil {
		cmd.Process.Kill()
		cmd.Wait()
		return nil, err
	}
	conn, err := net.Dial("tcp", "127.0.0.1:"+port)
	if err != nil {
		cmd.Process.Kill()
		cmd.Wait()
		return nil, fmt.Errorf("gpt2: connect to sidecar: %w", err)
	}
	m := &Model{cmd: cmd, stdin: stdin, conn: conn, done: make(chan struct{})}
	go func() {
		cmd.Wait()   // returns when the sidecar exits, for whatever reason
		conn.Close() // fails any request waiting on it
		close(m.done)
	}()
	info, err := m.call(opInfo, nil)
	if err != nil || len(info) < 8 {
		m.Close()
		return nil, fmt.Errorf("gpt2: sidecar INFO: %v", err)
	}
	m.eos = int32(binary.LittleEndian.Uint32(info))
	m.maxCtx = int(binary.LittleEndian.Uint32(info[4:]))
	m.id = string(info[8:])
	return m, nil
}

// readPort waits for the sidecar's "PORT <n>" line, then keeps draining its stdout
// so the sidecar never blocks writing to it.
func readPort(stdout io.Reader, timeout time.Duration) (string, error) {
	got := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stdout)
		for sc.Scan() {
			if port, ok := strings.CutPrefix(sc.Text(), "PORT "); ok {
				got <- port
				io.Copy(io.Discard, stdout)
				return
			}
		}
		close(got) // exited before printing a port
	}()
	select {
	case port, ok := <-got:
		if !ok {
			return "", errors.New("gpt2: the sidecar exited during startup (see its error above)")
		}
		return port, nil
	case <-time.After(timeout):
		return "", fmt.Errorf("gpt2: the sidecar did not start within %v", timeout)
	}
}

// ID is the sidecar's model ID: model, dtype, thread count and library versions,
// everything that changes the numbers.
func (m *Model) ID() string { return m.id }

// EOS is GPT-2's end-of-text token, as the sidecar reports it.
func (m *Model) EOS() int32 { return m.eos }

// MaxContext is GPT-2's context length (1024), as the sidecar reports it.
func (m *Model) MaxContext() int { return m.maxCtx }

// Done is closed when the sidecar exits. The worker binary watches it to fail-stop
// together with its sidecar.
func (m *Model) Done() <-chan struct{} { return m.done }

// Close stops the sidecar. It is idempotent.
func (m *Model) Close() error {
	m.once.Do(func() {
		m.stdin.Close() // the sidecar exits when its stdin closes
		select {
		case <-m.done:
		case <-time.After(2 * time.Second):
			m.cmd.Process.Kill()
			<-m.done
		}
	})
	return nil
}

// call sends one request and returns the response body. An error response from the
// sidecar (a bad payload, say) is returned as an error and leaves the connection
// usable. A dead sidecar or connection fails every call from then on. There is no
// deadline: a forward pass has no natural bound, and a sidecar that hangs without
// exiting is outside the fail-stop model.
func (m *Model) call(op byte, body []byte) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	select {
	case <-m.done:
		return nil, errors.New("gpt2: the sidecar has exited")
	default:
	}
	req := make([]byte, 5+len(body))
	binary.LittleEndian.PutUint32(req, uint32(1+len(body)))
	req[4] = op
	copy(req[5:], body)
	if _, err := m.conn.Write(req); err != nil {
		return nil, fmt.Errorf("gpt2: sidecar connection: %w", err)
	}
	var hdr [4]byte
	if _, err := io.ReadFull(m.conn, hdr[:]); err != nil {
		return nil, fmt.Errorf("gpt2: sidecar connection: %w", err)
	}
	resp := make([]byte, binary.LittleEndian.Uint32(hdr[:]))
	if _, err := io.ReadFull(m.conn, resp); err != nil {
		return nil, fmt.Errorf("gpt2: sidecar connection: %w", err)
	}
	if len(resp) == 0 {
		return nil, errors.New("gpt2: empty response from the sidecar")
	}
	if resp[0] != 0 {
		return nil, fmt.Errorf("gpt2: sidecar: %s", resp[1:])
	}
	return resp[1:], nil
}

// NewSession opens an empty session in the sidecar.
func (m *Model) NewSession() (model.Session, error) {
	resp, err := m.call(opOpen, nil)
	if err != nil {
		return nil, err
	}
	if len(resp) != 4 {
		return nil, errors.New("gpt2: bad OPEN response")
	}
	return &session{m: m, id: binary.LittleEndian.Uint32(resp)}, nil
}

// session is one sidecar session. Like every model.Session it is not safe for
// concurrent use, so n needs no lock.
type session struct {
	m      *Model
	id     uint32
	n      int // tokens whose KV the sidecar holds
	closed bool
}

// Len is the number of tokens whose KV the sidecar holds.
func (s *session) Len() int { return s.n }

// Load sends the tokens and their cached payloads to the sidecar, which rebuilds the
// KV cache from them. The worker has already verified the blocks (cache.Verify).
func (s *session) Load(tokens []int32, payloads [][]byte) error {
	switch {
	case s.closed:
		return errClosed
	case s.n != 0:
		return errors.New("gpt2: Load needs a fresh session")
	case len(tokens) != len(payloads)*config.B:
		return fmt.Errorf("gpt2: Load got %d tokens for %d blocks", len(tokens), len(payloads))
	}
	body := s.header(tokens)
	body = binary.LittleEndian.AppendUint32(body, uint32(len(payloads)))
	for _, p := range payloads {
		body = binary.LittleEndian.AppendUint32(body, uint32(len(p)))
		body = append(body, p...)
	}
	if _, err := s.m.call(opLoad, body); err != nil {
		return err
	}
	s.n = len(tokens)
	return nil
}

// Extend runs one forward pass over tokens. GPT-2 supports only Batch resume (plan §3
// item 7). A one-token Extend is the same forward pass in either mode, so it is
// served for Sequential too: that is how the worker and Ref decode. Sequential with
// several tokens (token-by-token re-prefill) is the unimplemented stretch goal.
func (s *session) Extend(tokens []int32, mode model.ExtendMode) (int32, error) {
	switch {
	case s.closed:
		return 0, errClosed
	case len(tokens) == 0:
		return 0, errors.New("gpt2: Extend needs at least one token")
	case mode == model.Sequential && len(tokens) > 1:
		return 0, model.ErrUnsupported
	case s.n+len(tokens) > s.m.maxCtx:
		return 0, fmt.Errorf("gpt2: context of %d tokens exceeds %d", s.n+len(tokens), s.m.maxCtx)
	}
	resp, err := s.m.call(opExtend, s.header(tokens))
	if err != nil {
		return 0, err
	}
	if len(resp) != 4 {
		return 0, errors.New("gpt2: bad EXTEND response")
	}
	s.n += len(tokens)
	return int32(binary.LittleEndian.Uint32(resp)), nil
}

// ExportBlock fetches the raw KV of block i from the sidecar.
func (s *session) ExportBlock(i int) ([]byte, error) {
	if s.closed {
		return nil, errClosed
	}
	if i < 0 || (i+1)*config.B > s.n {
		return nil, fmt.Errorf("gpt2: block %d is not complete (%d tokens)", i, s.n)
	}
	body := binary.LittleEndian.AppendUint32(nil, s.id)
	body = binary.LittleEndian.AppendUint32(body, uint32(i))
	return s.m.call(opExport, body)
}

// Close frees the session in the sidecar. It is idempotent.
func (s *session) Close() error {
	if s.closed {
		return nil
	}
	s.closed = true
	_, err := s.m.call(opClose, binary.LittleEndian.AppendUint32(nil, s.id))
	return err
}

// header encodes "u32 session | u32 n | n x i32 tokens", the start of LOAD and EXTEND.
func (s *session) header(tokens []int32) []byte {
	b := make([]byte, 0, 8+4*len(tokens))
	b = binary.LittleEndian.AppendUint32(b, s.id)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(tokens)))
	for _, t := range tokens {
		b = binary.LittleEndian.AppendUint32(b, uint32(t))
	}
	return b
}
