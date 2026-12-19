// Tests of the mock model: determinism, the cached-state round trip, EOS, what the ID
// covers, and the compute lock.

package mock

import (
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/model"
)

func prompt(n int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(i * 7 % 500)
	}
	return p
}

// generate prefills p with mode and decodes n tokens one at a time.
func generate(t *testing.T, m model.Model, p []int32, mode model.ExtendMode, n int) []int32 {
	t.Helper()
	s, _ := m.NewSession()
	defer s.Close()
	tok, err := s.Extend(p, mode)
	if err != nil {
		t.Fatal(err)
	}
	out := []int32{tok}
	for len(out) < n {
		if tok, err = s.Extend([]int32{tok}, model.Sequential); err != nil {
			t.Fatal(err)
		}
		out = append(out, tok)
	}
	return out
}

func TestDeterministicAndModeIndependent(t *testing.T) {
	m := New(Config{EOSProb: -1})
	a := generate(t, m, prompt(40), model.Batch, 50)
	b := generate(t, New(Config{EOSProb: -1}), prompt(40), model.Batch, 50)
	c := generate(t, m, prompt(40), model.Sequential, 50)
	if !slices.Equal(a, b) || !slices.Equal(a, c) {
		t.Fatal("same prompt gave different tokens (across instances or across modes)")
	}
	for _, tok := range a {
		if tok < 0 || tok >= m.EOS() {
			t.Fatalf("token %d out of range [0, %d)", tok, m.EOS())
		}
	}
}

// The resume property: Load cached blocks, re-prefill the rest, and the next token
// is the same as after a full prefill.
func TestLoadThenReprefillMatchesFullPrefill(t *testing.T) {
	m := New(Config{EOSProb: -1, PayloadBytes: 64})
	ctx := prompt(3*cache.B + 5)

	full, _ := m.NewSession()
	want, _ := full.Extend(ctx, model.Batch)
	var payloads [][]byte
	for i := 0; i < 2; i++ {
		p, err := full.ExportBlock(i)
		if err != nil {
			t.Fatal(err)
		}
		payloads = append(payloads, p)
	}
	if _, err := full.ExportBlock(3); err == nil {
		t.Fatal("ExportBlock of an incomplete block should fail")
	}

	resumed, _ := m.NewSession()
	L := 2 * cache.B
	if err := resumed.Load(ctx[:L], payloads); err != nil {
		t.Fatal(err)
	}
	got, _ := resumed.Extend(ctx[L:], model.Batch)
	if got != want || resumed.Len() != len(ctx) {
		t.Fatalf("resumed next token %d (len %d), want %d (len %d)", got, resumed.Len(), want, len(ctx))
	}
}

func TestLoadRejectsWrongPayload(t *testing.T) {
	m := New(Config{PayloadBytes: 64})
	s, _ := m.NewSession()
	s.Extend(prompt(cache.B), model.Batch)
	p, _ := s.ExportBlock(0)

	other := prompt(cache.B)
	other[3]++ // a different prefix, so the block's hash and bytes differ
	fresh, _ := m.NewSession()
	if err := fresh.Load(other, [][]byte{p}); err == nil {
		t.Fatal("Load accepted a payload computed for a different prefix")
	}
	if fresh.Len() != 0 {
		t.Fatal("a failed Load must leave the session empty")
	}
}

func TestEOS(t *testing.T) {
	if tok := generate(t, New(Config{EOSProb: 1}), prompt(5), model.Batch, 1)[0]; tok != 511 {
		t.Fatalf("EOSProb 1: got %d, want EOS 511", tok)
	}
	// With the default 1%, EOS shows up in a long run, and only as Vocab-1.
	out := generate(t, New(Config{}), prompt(5), model.Batch, 2000)
	if !slices.Contains(out, 511) {
		t.Fatal("no EOS in 2000 tokens at EOSProb 0.01")
	}
}

func TestIDIgnoresCostsOnly(t *testing.T) {
	slow := New(Config{PrefillPerToken: time.Millisecond, DecodePerToken: time.Second})
	if slow.ID() != New(Config{}).ID() {
		t.Fatal("costs changed the ID; the checker's zero-cost Ref model would not match")
	}
	if New(Config{Vocab: 100}).ID() == New(Config{}).ID() {
		t.Fatal("Vocab changes the tokens, so it must change the ID")
	}
}

// Two sessions on one model share its compute lock, so their sleeps add up.
func TestComputeLockSerializesSessions(t *testing.T) {
	const per, n = 2 * time.Millisecond, 10
	m := New(Config{DecodePerToken: per, EOSProb: -1})
	start := time.Now()
	var wg sync.WaitGroup
	for range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s, _ := m.NewSession()
			s.Extend(prompt(n), model.Sequential)
		}()
	}
	wg.Wait()
	if d := time.Since(start); d < 2*n*per {
		t.Fatalf("2 sessions × %d tokens × %v took %v; the lock should serialize them", n, per, d)
	}
}

func TestWordIsInjective(t *testing.T) {
	seen := map[string]int32{}
	for tok := int32(0); tok < 1024; tok++ {
		w := Word(tok)
		if prev, dup := seen[w]; dup || w == "" {
			t.Fatalf("Word(%d) = %q, same as Word(%d)", tok, w, prev)
		}
		seen[w] = tok
	}
}
