// Package client is the library applications use (task 1.4, John). It keeps one
// connection to the router and multiplexes every stream over it. When the connection
// drops, it redials with backoff and resends Generate(ReqID, StreamID, ..., Have)
// for every open stream (§2.5 rule 3). It hands a token to the application only when
// Idx == have+1, buffers early ones, and drops duplicates (rule 4).
package client

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"
	"time"

	"p3/internal/config"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// Config configures a client.
type Config struct {
	Name       string // node name, e.g. "client-c1"
	RouterAddr string
	Config     config.Config
	Transport  transport.Config // Node defaults to Name
	// Dial overrides how the client connects to the router (unit tests). nil =
	// transport.Dial(RouterAddr).
	Dial func(ctx context.Context) (transport.Conn, error)
}

// Request is what the application asks for in Generate.
type Request struct {
	ReqID     string // caller-chosen; reusing it attaches another reader to the same generation
	Prompt    []int32
	MaxTokens int
	// Have resumes a stream the application partly received elsewhere (the gateway
	// passes SSE Last-Event-ID). 0 = from the start.
	Have int
}

// Token is one token handed to the application: its 1-based index, its value, and
// whether it is the last one.
type Token struct {
	Idx   int32
	Tok   int32
	Final bool
}

// RejectError is returned by Stream.Next when the router refuses the request.
type RejectError struct {
	Code   proto.RejectCode
	Detail string
}

// Error says why the router refused the request.
func (e *RejectError) Error() string {
	return fmt.Sprintf("request rejected (code %d): %s", e.Code, e.Detail)
}

// ErrClosed is returned by Next after Stream.Close or Client.Close.
var ErrClosed = errors.New("client: closed")

// idleResends is how many retransmit intervals a stream may go without progress
// before the client resends its Generate (the first one may have been dropped).
const idleResends = 4

// Client keeps one connection to the router and multiplexes every stream over it,
// redialing and resuming each stream after a disconnect.
type Client struct {
	cfg    Config
	tr     *trace.Log
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu      sync.Mutex
	conn    transport.Conn
	streams map[string]*Stream // streams still waiting for tokens
	closed  bool
}

// New starts the client. It connects in the background, so New succeeds even if the
// router is unreachable for now.
func New(cfg Config, tr *trace.Log) (*Client, error) {
	if cfg.Name == "" {
		return nil, errors.New("client: Config.Name is required")
	}
	if cfg.Transport.Node == "" {
		cfg.Transport.Node = cfg.Name
	}
	if cfg.Dial == nil {
		if cfg.RouterAddr == "" {
			return nil, errors.New("client: need RouterAddr or Dial")
		}
		addr, tcfg := cfg.RouterAddr, cfg.Transport
		cfg.Dial = func(ctx context.Context) (transport.Conn, error) { return transport.Dial(ctx, addr, tcfg) }
	}
	ctx, cancel := context.WithCancel(context.Background())
	c := &Client{cfg: cfg, tr: tr, ctx: ctx, cancel: cancel, streams: map[string]*Stream{}}
	c.wg.Add(2)
	go c.connLoop()
	go c.resendLoop()
	return c, nil
}

func (c *Client) emit(e trace.Event) {
	e.Node = c.cfg.Name
	c.tr.Emit(e)
}

// Generate starts a new stream (a fresh StreamID) for req and returns immediately.
func (c *Client) Generate(ctx context.Context, req Request) (*Stream, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s := &Stream{
		c:        c,
		id:       newID(),
		req:      req,
		prompt:   slices.Clone(req.Prompt),
		received: int32(req.Have),
		pending:  map[int32]Token{},
		notify:   make(chan struct{}, 1),
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, ErrClosed
	}
	c.streams[s.id] = s
	c.emit(trace.Event{Kind: trace.KGenerate, ReqID: req.ReqID, Stream: s.id, Tokens: s.prompt, N: req.MaxTokens, Have: int32(req.Have)})
	s.lastProgress = time.Now()
	s.sentOnce = c.conn != nil
	c.sendGenerateLocked(s)
	return s, nil
}

func (c *Client) sendGenerateLocked(s *Stream) {
	s.lastGen = time.Now()
	if c.conn == nil {
		return
	}
	c.conn.Send(&proto.Generate{
		ReqID: s.req.ReqID, StreamID: s.id, Prompt: s.prompt,
		MaxTokens: int32(s.req.MaxTokens), Have: s.received,
	})
}

// Close drops the connection, ends every open stream with ErrClosed, and waits for
// the client's goroutines to exit.
func (c *Client) Close() error {
	c.cancel()
	c.mu.Lock()
	c.closed = true
	if c.conn != nil {
		c.conn.Close()
	}
	for id, s := range c.streams {
		s.failLocked(ErrClosed)
		delete(c.streams, id)
	}
	c.mu.Unlock()
	c.wg.Wait()
	return nil
}

// connLoop keeps one connection to the router. After every (re)connect it resends
// Generate for every open stream with that stream's cursor (§2.5 rule 3).
func (c *Client) connLoop() {
	defer c.wg.Done()
	initial := c.cfg.Config.Timing.ReconnectBackoff
	backoff := initial
	for c.ctx.Err() == nil {
		dctx, cancel := context.WithTimeout(c.ctx, 2*time.Second)
		conn, err := c.cfg.Dial(dctx)
		cancel()
		if err != nil {
			select {
			case <-time.After(backoff):
			case <-c.ctx.Done():
				return
			}
			backoff = min(2*backoff, time.Second)
			continue
		}
		backoff = initial
		c.mu.Lock()
		if c.closed {
			c.mu.Unlock()
			conn.Close()
			return
		}
		c.conn = conn
		for _, s := range c.streams {
			if s.sentOnce {
				c.emit(trace.Event{Kind: trace.KClientResume, ReqID: s.req.ReqID, Stream: s.id, Have: s.received})
			}
			s.sentOnce = true
			c.sendGenerateLocked(s)
		}
		c.mu.Unlock()
		c.readLoop(conn)
		c.mu.Lock()
		if c.conn == conn {
			c.conn = nil
		}
		c.mu.Unlock()
		conn.Close()
	}
}

func (c *Client) readLoop(conn transport.Conn) {
	for {
		m, err := conn.Recv(c.ctx)
		if err != nil {
			return
		}
		switch m := m.(type) {
		case *proto.Deliver:
			c.onDeliver(conn, m)
		case *proto.Reject:
			c.onReject(m)
		}
	}
}

func (c *Client) onDeliver(conn transport.Conn, d *proto.Deliver) {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.streams[d.StreamID]
	if s == nil {
		// Finished or closed stream: tell the router to stop sending to it.
		conn.Send(&proto.Cancel{ReqID: d.ReqID, StreamID: d.StreamID})
		return
	}
	if d.Idx > s.received+1 {
		s.pending[d.Idx] = Token{d.Idx, d.Tok, d.Final} // early: buffer (rule 4)
	} else if d.Idx == s.received+1 {
		s.acceptLocked(Token{d.Idx, d.Tok, d.Final})
		for {
			t, ok := s.pending[s.received+1]
			if !ok || s.finished {
				break
			}
			delete(s.pending, t.Idx)
			s.acceptLocked(t)
		}
		s.lastProgress = time.Now()
		s.signal()
	} else if d.Final {
		// The Final token is at or below the cursor: the request finished and this
		// stream already has all of it. End the stream with no new token.
		s.finished, s.eof = true, true
		s.signal()
	} // else: duplicate, dropped (rule 4)
	conn.Send(&proto.ClientAck{ReqID: s.req.ReqID, StreamID: s.id, Idx: s.received})
	if s.finished {
		delete(c.streams, s.id)
	}
}

func (c *Client) onReject(rj *proto.Reject) {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.streams[rj.StreamID]
	if s == nil {
		return
	}
	delete(c.streams, s.id)
	c.emit(trace.Event{Kind: trace.KReject, ReqID: rj.ReqID, Stream: rj.StreamID, N: int(rj.Code)})
	s.failLocked(&RejectError{Code: rj.Code, Detail: rj.Detail})
}

// resendLoop resends Generate for streams that made no progress for a while: the
// Generate (or every Deliver) may have been dropped on a live connection.
func (c *Client) resendLoop() {
	defer c.wg.Done()
	ri := c.cfg.Config.Timing.RetransmitInterval
	t := time.NewTicker(ri)
	defer t.Stop()
	for {
		select {
		case <-t.C:
		case <-c.ctx.Done():
			return
		}
		now := time.Now()
		c.mu.Lock()
		for _, s := range c.streams {
			if now.Sub(s.lastProgress) >= idleResends*ri && now.Sub(s.lastGen) >= idleResends*ri {
				c.sendGenerateLocked(s)
			}
		}
		c.mu.Unlock()
	}
}

// Stream yields tokens 1..m exactly once, in order.
type Stream struct {
	c      *Client
	id     string
	req    Request
	prompt []int32

	// Guarded by c.mu.
	received     int32 // every token up to here is buffered or handed out (the cursor)
	pending      map[int32]Token
	ready        []Token
	finished     bool // the Final token is in ready
	err          error
	eof          bool
	sentOnce     bool
	lastProgress time.Time
	lastGen      time.Time

	notify chan struct{}
}

func (s *Stream) acceptLocked(t Token) {
	s.received = t.Idx
	s.ready = append(s.ready, t)
	if t.Final {
		s.finished = true
		s.pending = nil
	}
}

func (s *Stream) failLocked(err error) {
	if s.err == nil {
		s.err = err
	}
	s.signal()
}

func (s *Stream) signal() {
	select {
	case s.notify <- struct{}{}:
	default:
	}
}

// ID is the stream's StreamID, which identifies this reader to the router.
func (s *Stream) ID() string { return s.id }

// Next blocks for the next token. After the Final token it returns io.EOF. On
// Reject it returns *RejectError. It survives reconnects transparently. Call it
// from one goroutine per stream.
func (s *Stream) Next(ctx context.Context) (Token, error) {
	for {
		s.c.mu.Lock()
		if len(s.ready) > 0 {
			t := s.ready[0]
			s.ready = s.ready[1:]
			if t.Final {
				s.eof = true
			}
			s.c.mu.Unlock()
			s.c.emit(trace.Event{Kind: trace.KAppDeliver, ReqID: s.req.ReqID, Stream: s.id, Idx: t.Idx, Tok: t.Tok, Final: t.Final})
			return t, nil
		}
		eof, err := s.eof, s.err
		s.c.mu.Unlock()
		if eof {
			return Token{}, io.EOF
		}
		if err != nil {
			return Token{}, err
		}
		select {
		case <-s.notify:
		case <-ctx.Done():
			return Token{}, ctx.Err()
		}
	}
}

// Close abandons the stream. The generation itself keeps running at the router.
func (s *Stream) Close() {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	if _, open := s.c.streams[s.id]; open && s.c.conn != nil {
		s.c.conn.Send(&proto.Cancel{ReqID: s.req.ReqID, StreamID: s.id})
	}
	delete(s.c.streams, s.id)
	s.failLocked(ErrClosed)
}

func newID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b[:])
}
