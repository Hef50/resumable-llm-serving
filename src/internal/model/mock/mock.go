// Package mock is the deterministic model behind every correctness test (plan §2.2).
// Task 1.6 (Haresh).
//
//   - Next token: SHA-256(ID ‖ context) mod Vocab. A second hash draw makes the token
//     EOS with probability EOSProb, so the m < n path is exercised. It is fully
//     deterministic, so P1 is checked exactly.
//   - Cost: Extend sleeps PrefillPerToken per token in Batch mode and DecodePerToken
//     per token in Sequential mode. The sleeps run while holding the model's compute
//     lock, so S concurrent sessions on one worker share one simulated CPU (§3 item 15).
//   - KV: the payload of block i is PayloadBytes bytes derived from the chain hash h_i.
//     Load recomputes the expected bytes and rejects any mismatch.
//
// The next token depends only on ID() and the context, and the SHA-256 state is
// updated incrementally. So prefilling a context in one Batch call, feeding it one
// token at a time, or Loading cached blocks and re-prefilling the rest all give the
// same next token. That is what makes P1 exact for the mock.
package mock

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"math/rand/v2"
	"strconv"
	"sync"
	"time"

	"p3/internal/cache"
	"p3/internal/model"
)

// Config sets the mock's vocabulary, EOS chance, simulated costs and payload size.
// The zero value is a valid default for every field.
type Config struct {
	ID              string        // default "mock-v1"; New appends the parameters below
	Vocab           int32         // default 512 (the word list size); EOS = Vocab-1
	EOSProb         float64       // per-token EOS chance; default 0.01; negative = never
	PrefillPerToken time.Duration // 0 in unit tests; benchmarks pass GPT-2's measured costs
	DecodePerToken  time.Duration
	PayloadBytes    int // per block: 1 KB in tests, 1,179,648 (GPT-2 size) for benchmarks
	MaxContext      int // default 1 << 20
}

// mockModel implements model.Model.
type mockModel struct {
	cfg Config
	id  string
	eos int32
	mu  sync.Mutex // the compute lock: one simulated CPU per worker
}

// New returns one worker's model instance, with its own compute lock. Give every
// worker its own instance, and give the checker its own zero-cost instance with the
// same ID, Vocab, EOSProb and PayloadBytes: these four make up ID(), and the ID seeds
// every token. The costs are not part of ID(), so a zero-cost copy of a config produces
// the same ID and the same tokens.
func New(cfg Config) model.Model {
	if cfg.ID == "" {
		cfg.ID = "mock-v1"
	}
	if cfg.Vocab == 0 {
		cfg.Vocab = 512
	}
	if cfg.Vocab < 2 {
		panic("mock: Vocab must be at least 2 (one word and EOS)")
	}
	if cfg.EOSProb == 0 {
		cfg.EOSProb = 0.01
	}
	if cfg.PayloadBytes == 0 {
		cfg.PayloadBytes = 1024
	}
	if cfg.MaxContext == 0 {
		cfg.MaxContext = 1 << 20
	}
	// Only parameters that change the numbers go into the ID (model.Model.ID).
	id := fmt.Sprintf("%s/V%d/eos%g/kv%d", cfg.ID, cfg.Vocab, cfg.EOSProb, cfg.PayloadBytes)
	return &mockModel{cfg: cfg, id: id, eos: cfg.Vocab - 1}
}

// ID, EOS, MaxContext and NewSession implement model.Model.

func (m *mockModel) ID() string      { return m.id }
func (m *mockModel) EOS() int32      { return m.eos }
func (m *mockModel) MaxContext() int { return m.cfg.MaxContext }

// NewSession starts the running hash with the model ID, so the next token depends on
// the ID and on every token fed in after it.
func (m *mockModel) NewSession() (model.Session, error) {
	h := sha256.New()
	// Length-prefix the ID so no ID ‖ tokens string can be read as another ID ‖ tokens.
	var n [4]byte
	binary.LittleEndian.PutUint32(n[:], uint32(len(m.id)))
	h.Write(n[:])
	h.Write([]byte(m.id))
	return &session{m: m, h: h}, nil
}

// compute simulates d of forward-pass time on this worker's single CPU.
func (m *mockModel) compute(d time.Duration) {
	if d <= 0 {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	time.Sleep(d)
}

// payload is the fake KV for the block whose chain hash is h: a ChaCha8 stream
// seeded by h. A block from any other prefix has a different hash, so its bytes differ.
func (m *mockModel) payload(h cache.Hash) []byte {
	out := make([]byte, m.cfg.PayloadBytes)
	_, _ = rand.NewChaCha8([32]byte(h)).Read(out)
	return out
}

var errClosed = errors.New("mock: session is closed")

// session implements model.Session.
type session struct {
	m      *mockModel
	h      hash.Hash // running SHA-256 of len(ID) ‖ ID ‖ every token so far
	toks   []int32   // every token so far; ExportBlock hashes its prefixes
	closed bool
}

// Len is the number of tokens in the context.
func (s *session) Len() int { return len(s.toks) }

// Extend appends tokens and returns the next one. The mode only picks the simulated
// cost: the result is the same for Batch and Sequential.
func (s *session) Extend(tokens []int32, mode model.ExtendMode) (int32, error) {
	switch {
	case s.closed:
		return 0, errClosed
	case len(tokens) == 0:
		return 0, errors.New("mock: Extend needs at least one token")
	case len(s.toks)+len(tokens) > s.m.cfg.MaxContext:
		return 0, fmt.Errorf("mock: context %d exceeds MaxContext %d", len(s.toks)+len(tokens), s.m.cfg.MaxContext)
	}
	per := s.m.cfg.PrefillPerToken
	if mode == model.Sequential {
		per = s.m.cfg.DecodePerToken
	}
	s.m.compute(time.Duration(len(tokens)) * per)
	s.append(tokens)
	return s.next(), nil
}

// append feeds tokens into the running hash and the token list.
func (s *session) append(tokens []int32) {
	var b [4]byte
	for _, t := range tokens {
		binary.LittleEndian.PutUint32(b[:], uint32(t))
		s.h.Write(b[:])
	}
	s.toks = append(s.toks, tokens...)
}

// next is the greedy next token after the current context. Sum does not reset the
// running hash, so later appends continue from the same state.
func (s *session) next() int32 {
	d := s.h.Sum(nil)
	// Draw 1 (bytes 0-7): a uniform float in [0, 1) from the top 53 bits.
	if u := float64(binary.LittleEndian.Uint64(d[0:8])>>11) / (1 << 53); u < s.m.cfg.EOSProb {
		return s.m.eos
	}
	// Draw 2 (bytes 8-15): a word in [0, Vocab-2], so EOS comes only from draw 1.
	return int32(binary.LittleEndian.Uint64(d[8:16]) % uint64(s.m.cfg.Vocab-1))
}

// Load installs tokens as the context after checking that every payload is exactly
// the one this model would export for those tokens.
func (s *session) Load(tokens []int32, payloads [][]byte) error {
	switch {
	case s.closed:
		return errClosed
	case len(s.toks) != 0:
		return errors.New("mock: Load needs a fresh session")
	case len(tokens) != len(payloads)*cache.B:
		return fmt.Errorf("mock: Load got %d tokens for %d blocks", len(tokens), len(payloads))
	}
	hashes := cache.ChainHashes(s.m.id, tokens)
	for i, p := range payloads {
		if !bytes.Equal(p, s.m.payload(hashes[i])) {
			return fmt.Errorf("mock: payload of block %d does not match its tokens", i)
		}
	}
	// Loading costs no compute: skipping the prefill is the point of the cache.
	s.append(tokens)
	return nil
}

// ExportBlock returns the fake KV of block i, derived from the block's chain hash.
func (s *session) ExportBlock(i int) ([]byte, error) {
	if s.closed {
		return nil, errClosed
	}
	if i < 0 || (i+1)*cache.B > len(s.toks) {
		return nil, fmt.Errorf("mock: block %d is not complete (context has %d tokens)", i, len(s.toks))
	}
	h := cache.ChainHashes(s.m.id, s.toks[:(i+1)*cache.B])[i]
	return s.m.payload(h), nil
}

// Close makes every later call fail with errClosed.
func (s *session) Close() error {
	s.closed, s.toks = true, nil
	return nil
}

// Syllable parts for Word. 8 × 8 × 8 = 512 = the default Vocab. Onsets and codas are
// consonants and vowels are vowels, so every combination spells a different word.
var (
	onsets = [8]string{"b", "d", "f", "g", "k", "l", "m", "n"}
	vowels = [8]string{"a", "e", "i", "o", "u", "ai", "ea", "oo"}
	codas  = [8]string{"", "n", "r", "s", "t", "l", "m", "k"}
)

// Word maps a token to a readable word for the demo, so a repeated or missing token
// is visible as a repeated or missing word.
func Word(tok int32) string {
	if tok < 0 {
		return "<" + strconv.Itoa(int(tok)) + ">"
	}
	i := int(tok)
	w := onsets[i/64%8] + vowels[i/8%8] + codas[i%8]
	if i >= 512 { // a larger vocabulary reuses the syllables with a number
		w += strconv.Itoa(i / 512)
	}
	return w
}
