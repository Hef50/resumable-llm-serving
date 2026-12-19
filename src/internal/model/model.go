// Package model is the boundary between the worker and the language model (plan
// §2.2). The mock model (model/mock) backs every correctness test. GPT-2 (model/gpt2)
// plugs in behind the same interface.
package model

import (
	"errors"
	"fmt"
)

// ExtendMode picks how Extend processes several tokens. Batch runs one forward pass
// over them; Sequential feeds them one at a time, the way Ref decodes. The mock gives
// identical results for both. GPT-2 runs Batch, and Sequential only for a single token
// (where the two are the same); Sequential over more returns ErrUnsupported. The
// worker prefills with Batch and decodes with one-token Sequential calls, and the mock
// charges each mode its own cost per token.
type ExtendMode int

// The two modes of Extend.
const (
	Batch ExtendMode = iota
	Sequential
)

// ErrUnsupported is returned by Extend for a mode the model does not implement.
var ErrUnsupported = errors.New("model: unsupported mode")

// Model is a language model: a factory for sessions plus the facts every component
// needs about it.
type Model interface {
	// ID identifies the model and every setting that changes its numbers (weights
	// revision, dtype, thread count, mock parameters). It seeds the cache chain hash
	// h0 = H(ID), so different settings never share cache blocks.
	ID() string
	// EOS is the token that ends an answer.
	EOS() int32
	// MaxContext is the longest context (prompt + generated) the model supports.
	// Extend fails beyond it, and the worker treats a model error as fatal, so the
	// router is given the same limit (router.Config.MaxContext) and rejects Generate
	// calls that would exceed it.
	MaxContext() int
	// NewSession starts an empty context. Sessions are independent, and a worker runs
	// up to S of them at once. A Model value belongs to one worker, so the mock's
	// compute lock is per worker.
	NewSession() (Session, error)
}

// Session holds one request's KV state. It is not safe for concurrent use.
type Session interface {
	// Len is the number of tokens whose KV is computed.
	Len() int
	// Load installs cached KV for the first len(payloads)*B tokens. It is called only
	// on a fresh session (Len() == 0), and tokens has exactly that length. It returns
	// an error if a payload does not match the tokens. The mock checks the payload
	// bytes exactly.
	Load(tokens []int32, payloads [][]byte) error
	// Extend appends tokens (len >= 1) and returns the greedy next token after them.
	// The KV for the last token can be stored, but its logits cannot, so a resume
	// must always re-prefill at least one token: the worker calls LookupLongest on
	// ctx[:len(ctx)-1].
	Extend(tokens []int32, mode ExtendMode) (next int32, err error)
	// ExportBlock returns the raw KV payload for tokens [i*B, (i+1)*B). It requires
	// (i+1)*B <= Len().
	ExportBlock(i int) ([]byte, error)
	// Close frees the session's KV state. The session cannot be used afterwards.
	Close() error
}

// Ref is the specification's reference output Ref(p, n): a failure-free greedy run
// that stops after n tokens or at EOS, inclusive. The checker compares every
// delivered stream against it.
func Ref(m Model, prompt []int32, n int) ([]int32, error) {
	if len(prompt) == 0 || n < 1 {
		return nil, fmt.Errorf("model.Ref: need a non-empty prompt and n >= 1")
	}
	s, err := m.NewSession()
	if err != nil {
		return nil, err
	}
	defer s.Close()
	next, err := s.Extend(prompt, Batch)
	if err != nil {
		return nil, err
	}
	out := make([]int32, 0, n)
	for {
		out = append(out, next)
		if next == m.EOS() || len(out) == n {
			return out, nil
		}
		if next, err = s.Extend([]int32{next}, Sequential); err != nil {
			return nil, err
		}
	}
}
