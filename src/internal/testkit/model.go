// Package testkit is John's test double for the worker side, so the router, client,
// transport and checker can be tested end to end before the real worker, mock model
// and cluster harness (tasks 1.6–1.8) land. It is not the real worker. Once
// internal/cluster works, system tests should use that, and internal/systest
// already does.
package testkit

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"time"

	"p3/internal/model"
)

// HashModel is a deterministic stand-in model. Its next token is a hash of the
// whole context, folded one token at a time, so Batch and Sequential agree exactly
// and P1 is checked exactly. It has no KV payloads (Load and ExportBlock are
// unsupported).
type HashModel struct {
	Vocab   int32         // tokens are 0..Vocab-1, and EOS is Vocab-1
	EOSProb float64       // per-token chance that the next token is EOS
	Delay   time.Duration // sleep per Extend call, so streams take time
}

// ID covers the parameters that change the tokens; Delay does not, so a zero-delay
// copy serves as Ref.
func (m HashModel) ID() string {
	return fmt.Sprintf("testkit-hash/v=%d/eos=%g", m.Vocab, m.EOSProb)
}

// EOS is the last token of the vocabulary.
func (m HashModel) EOS() int32 { return m.Vocab - 1 }

// MaxContext is large enough that the router never rejects a test request.
func (m HashModel) MaxContext() int { return 1 << 20 }

// NewSession starts an empty context.
func (m HashModel) NewSession() (model.Session, error) {
	h := fnv.New64a()
	h.Write([]byte(m.ID()))
	return &hashSession{m: m, state: h.Sum64()}, nil
}

type hashSession struct {
	m     HashModel
	state uint64
	n     int
}

func (s *hashSession) Len() int                        { return s.n }
func (s *hashSession) Load([]int32, [][]byte) error    { return model.ErrUnsupported }
func (s *hashSession) ExportBlock(int) ([]byte, error) { return nil, model.ErrUnsupported }
func (s *hashSession) Close() error                    { return nil }

func (s *hashSession) Extend(toks []int32, _ model.ExtendMode) (int32, error) {
	if len(toks) == 0 {
		return 0, fmt.Errorf("testkit: Extend needs at least one token")
	}
	if s.m.Delay > 0 {
		time.Sleep(s.m.Delay)
	}
	var b [12]byte
	for _, t := range toks {
		binary.LittleEndian.PutUint64(b[:8], s.state)
		binary.LittleEndian.PutUint32(b[8:], uint32(t))
		h := fnv.New64a()
		h.Write(b[:])
		s.state = h.Sum64()
	}
	s.n += len(toks)
	// Two independent draws from the state: one for EOS, one for the token.
	if float64(splitmix(s.state)>>11)/float64(uint64(1)<<53) < s.m.EOSProb {
		return s.m.EOS(), nil
	}
	return int32(splitmix(s.state^0xabcdef) % uint64(s.m.Vocab-1)), nil
}

func splitmix(z uint64) uint64 {
	z += 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
