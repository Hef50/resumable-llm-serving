package checker_test

import (
	"strings"
	"testing"

	"p3/internal/cache"
	"p3/internal/checker"
	"p3/internal/trace"
)

// cacheRun is a hand-built trace of one request that fails over once.
//
// The prompt has 32 tokens and epoch 1 (worker w1) commits 40 more, so the context
// at the failover is 72 tokens. Blocks 0..3 (64 tokens) are stored on cacheA and
// cacheB, and the router acknowledges a checkpoint of ack tokens. Then epoch 2 goes
// to w2, which resumes having loaded L tokens.
type cacheRun struct {
	ack, L int
	// edit can drop or change an event; return false to drop it.
	edit func(e *trace.Event) bool
	// beforeAssign2 and beforeResume2 are inserted at those points.
	beforeAssign2, beforeResume2 []trace.Event
}

const ctxLen = 72

func (r cacheRun) events() []trace.Event {
	ctx := runCtx()
	hashes := cache.ChainHashes(m.ID(), ctx)
	ev := []trace.Event{
		{Node: "client-c", Kind: trace.KGenerate, ReqID: "r", Stream: "s", Tokens: ctx[:32], N: 100},
		{Node: "router", Kind: trace.KAssign, ReqID: "r", Epoch: 1, Worker: "w1"},
		{Node: "w1", Kind: trace.KResume, ReqID: "r", Epoch: 1, N: 32, Reprefill: 32},
	}
	for i := 32; i < ctxLen; i++ {
		ev = append(ev, trace.Event{Node: "router", Kind: trace.KCommit, ReqID: "r", Epoch: 1, Idx: int32(i - 31), Tok: ctx[i]})
	}
	for i := range 4 {
		for _, node := range []string{"cacheA", "cacheB"} {
			ev = append(ev, trace.Event{Node: node, Kind: trace.KCachePut, Hash: hashes[i].String(), Tokens: ctx[i*cache.B : (i+1)*cache.B]})
		}
	}
	if r.ack > 0 {
		ev = append(ev, trace.Event{Node: "router", Kind: trace.KCheckpointAck, ReqID: "r", Epoch: 1, N: r.ack})
	}
	ev = append(ev, r.beforeAssign2...)
	ev = append(ev, trace.Event{Node: "router", Kind: trace.KAssign, ReqID: "r", Epoch: 2, Worker: "w2"})
	ev = append(ev, r.beforeResume2...)
	ev = append(ev, trace.Event{Node: "w2", Kind: trace.KResume, ReqID: "r", Epoch: 2, N: ctxLen, L: r.L, Reprefill: ctxLen - r.L})
	if r.edit == nil {
		return ev
	}
	var out []trace.Event
	for _, e := range ev {
		if r.edit(&e) {
			out = append(out, e)
		}
	}
	return out
}

// runCtx is the 72-token context of every cacheRun: 32 prompt tokens, then 40
// committed ones.
func runCtx() []int32 {
	ctx := make([]int32, ctxLen)
	for i := range ctx {
		ctx[i] = int32(i*5%60 + 1)
	}
	return ctx
}

// blockHash is the chain hash of block i of the run's context.
func blockHash(i int) string { return cache.ChainHashes(m.ID(), runCtx())[i].String() }

var cacheProps = []checker.Property{checker.P3, checker.P6}

// verdict runs P3 and P6 and returns the violations and the failover's P6 claim.
func verdict(r cacheRun, strict bool) ([]checker.Violation, checker.P6Claim) {
	ev := r.events()
	opt := checker.Options{Ref: m, K: 16, Props: cacheProps, StrictP6: strict}
	claims := checker.P6Claims(ev, opt)
	return checker.Check(ev, opt), claims[len(claims)-1]
}

func wantViolation(t *testing.T, vs []checker.Violation, prop checker.Property, substr string) {
	t.Helper()
	for _, v := range vs {
		if v.Prop == prop && strings.Contains(v.Detail, substr) {
			return
		}
	}
	t.Fatalf("expected a P%d violation containing %q, got %v", prop, substr, vs)
}

func TestCacheCleanRunPasses(t *testing.T) {
	vs, c := verdict(cacheRun{ack: 64, L: 64}, true)
	if vs != nil {
		t.Fatalf("clean run flagged: %v", vs)
	}
	if !c.Claimed || c.Need != 64 || c.Checkpoint != 64 || c.Reprefill != 8 {
		t.Fatalf("claim: %+v", c)
	}
}

func TestP3CatchesBlockNoPutStored(t *testing.T) {
	h3 := blockHash(3)
	vs, _ := verdict(cacheRun{ack: 64, L: 64, edit: func(e *trace.Event) bool {
		return !(e.Kind == trace.KCachePut && e.Hash == h3)
	}}, false)
	wantViolation(t, vs, checker.P3, "loaded block 3")
}

func TestP3CatchesBlockStoredWithOtherTokens(t *testing.T) {
	h1 := blockHash(1)
	vs, _ := verdict(cacheRun{ack: 64, L: 64, edit: func(e *trace.Event) bool {
		if e.Kind == trace.KCachePut && e.Hash == h1 {
			e.Tokens = append([]int32{99}, e.Tokens[1:]...)
		}
		return true
	}}, false)
	wantViolation(t, vs, checker.P3, "loaded block 1")
}

func TestP3CatchesPartialBlockLoad(t *testing.T) {
	vs, _ := verdict(cacheRun{ack: 64, L: 40}, false)
	wantViolation(t, vs, checker.P3, "not whole blocks")
}

func TestP6CatchesResumeThatIgnoredTheCache(t *testing.T) {
	vs, c := verdict(cacheRun{ack: 64, L: 32}, false)
	if !c.Claimed {
		t.Fatalf("every block was available: %+v", c)
	}
	wantViolation(t, vs, checker.P6, "had to load 64")
}

func TestP6NotClaimedWithoutAcknowledgedCheckpoint(t *testing.T) {
	vs, c := verdict(cacheRun{ack: 0, L: 0}, true)
	if vs != nil || c.Claimed || !strings.Contains(c.Reason, "no acknowledged checkpoint") {
		t.Fatalf("violations %v, claim %+v", vs, c)
	}
}

func TestP6AvailabilityRules(t *testing.T) {
	h2 := blockHash(2)
	evict := func(node string) trace.Event { return trace.Event{Node: node, Kind: trace.KCacheEvict, Hash: h2} }
	crash := func(node string) trace.Event { return trace.Event{Node: node, Kind: trace.KCacheCrash} }
	timeout := func(worker string) trace.Event {
		return trace.Event{Node: worker, Kind: trace.KCacheTimeout, Hash: h2}
	}
	cases := []struct {
		name    string
		run     cacheRun
		claimed bool
	}{
		{"one copy evicted", cacheRun{beforeAssign2: []trace.Event{evict("cacheA")}}, true},
		{"both copies evicted", cacheRun{beforeAssign2: []trace.Event{evict("cacheA"), evict("cacheB")}}, false},
		{"one node crashed", cacheRun{beforeAssign2: []trace.Event{crash("cacheB")}}, true},
		{"both nodes crashed", cacheRun{beforeAssign2: []trace.Event{crash("cacheA"), crash("cacheB")}}, false},
		{"last copy lost during the resume", cacheRun{beforeAssign2: []trace.Event{crash("cacheA")}, beforeResume2: []trace.Event{evict("cacheB")}}, false},
		{"this worker's lookup timed out", cacheRun{beforeResume2: []trace.Event{timeout("w2")}}, false},
		{"another worker's lookup timed out", cacheRun{beforeResume2: []trace.Event{timeout("w3")}}, true},
		{"a timeout before this assignment", cacheRun{beforeAssign2: []trace.Event{timeout("w2")}}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// The resume loaded only blocks 0 and 1. That is a violation exactly when
			// the checkpoint's blocks were all available.
			tc.run.ack, tc.run.L = 64, 32
			vs, c := verdict(tc.run, false)
			if c.Claimed != tc.claimed {
				t.Fatalf("claimed = %v, want %v (%s)", c.Claimed, tc.claimed, c.Reason)
			}
			if tc.claimed {
				wantViolation(t, vs, checker.P6, "had to load 64")
			} else if vs != nil {
				t.Fatalf("P6 is not claimed here, but got %v", vs)
			}
		})
	}
}

// A copy stored only after the request was reassigned may have arrived after the
// worker's lookup, so it does not make the block available.
func TestP6IgnoresCopiesStoredDuringTheResume(t *testing.T) {
	h3 := blockHash(3)
	var moved []trace.Event
	r := cacheRun{ack: 64, L: 48}
	for _, e := range r.events() {
		if e.Kind == trace.KCachePut && e.Hash == h3 {
			moved = append(moved, e)
		}
	}
	r.edit = func(e *trace.Event) bool { return !(e.Kind == trace.KCachePut && e.Hash == h3 && e.Node != "late") }
	for i := range moved {
		moved[i].Node = "late"
	}
	r.beforeResume2 = moved
	vs, c := verdict(r, false)
	if vs != nil || c.Claimed {
		t.Fatalf("violations %v, claim %+v", vs, c)
	}
}

// The worker can checkpoint tokens the router never committed. Then the resume can
// only be asked to load the blocks inside its own, shorter context.
func TestP6CheckpointAheadOfTheCommittedLog(t *testing.T) {
	vs, c := verdict(cacheRun{ack: 96, L: 64}, true)
	if vs != nil || !c.Claimed || c.Need != 64 {
		t.Fatalf("violations %v, claim %+v", vs, c)
	}
}

func TestStrictP6CatchesReprefillBeyondKPlusB(t *testing.T) {
	// Only the first two blocks were ever acknowledged, so loading them satisfies
	// the claim, but 40 re-prefilled tokens exceed K+B = 32.
	r := cacheRun{ack: 32, L: 32}
	if vs, c := verdict(r, false); vs != nil || !c.Claimed {
		t.Fatalf("without StrictP6: violations %v, claim %+v", vs, c)
	}
	vs, _ := verdict(r, true)
	wantViolation(t, vs, checker.P6, "more than K+B = 32")
}
