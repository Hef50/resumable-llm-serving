package systest

// Cache-fault tests (tasks 2.8 and 2.9, John). Every scenario has the same shape:
// one request with a 40-token prompt (two full blocks and a partial one) and a
// checkpoint every 16 tokens; a hook brings the system to a known state, injects
// the fault and crashes the serving worker; the request must still finish with
// exactly the reference output, and the checker judges P1-P6 over the trace.

import (
	"slices"
	"sync"
	"testing"

	"p3/internal/cache"
	"p3/internal/checker"
	"p3/internal/model/mock"
	"p3/internal/trace"
	"p3/internal/worker"
)

const (
	cReq    = "r"
	cPrompt = 40
	cMax    = 100
	cK      = cache.B
)

// cMock never emits EOS, so every request generates exactly cMax tokens.
var cMock = mock.Config{EOSProb: -1}

// scenario describes when to crash the worker serving cReq under epoch 1, and what
// to do just before.
type scenario struct {
	// Crash when token crashAt is generated (before it is sent). The hook first
	// waits until the router has committed every earlier token, so the context at
	// the failover is exactly cPrompt + crashAt - 1 tokens.
	crashAt int32
	// waitAck, if > 0, also waits until the router acknowledged a checkpoint of at
	// least that many tokens.
	waitAck int
	// before runs after the waits and before the crash.
	before func(t *testing.T, s sys)
	// atCheckpoint runs before the first Put of the epoch-1 checkpoint that covers
	// ckptTokens tokens. Returning worker.Crash crashes the worker there.
	ckptTokens   int
	atCheckpoint func(t *testing.T, s sys) worker.Action
	// duringCheckpoint runs after each confirmed block of an epoch-1 checkpoint.
	duringCheckpoint func(t *testing.T, s sys, nTokens, done int) worker.Action
	// afterResume runs once the epoch-2 worker has rebuilt its context.
	afterResume func(s sys)
}

func (sc scenario) hooks(t *testing.T) func(s sys, id string) *worker.Hooks {
	var crashOnce, ckptOnce, resumeOnce sync.Once
	return func(s sys, _ string) *worker.Hooks {
		h := &worker.Hooks{}
		if sc.crashAt > 0 {
			h.AfterToken = func(reqID string, epoch uint64, idx int32) worker.Action {
				act := worker.Continue
				if reqID == cReq && epoch == 1 && idx == sc.crashAt {
					crashOnce.Do(func() {
						if !waitFor(func() bool { return committed(s, cReq) >= int(idx)-1 }) {
							t.Errorf("router committed only %d tokens before the crash at %d", committed(s, cReq), idx)
						}
						if sc.waitAck > 0 && !waitFor(func() bool { return maxAck(s, cReq, 1) >= sc.waitAck }) {
							t.Errorf("no checkpoint of %d tokens was acknowledged (latest: %d)", sc.waitAck, maxAck(s, cReq, 1))
						}
						if sc.before != nil {
							sc.before(t, s)
						}
						act = worker.Crash
					})
				}
				return act
			}
		}
		if sc.atCheckpoint != nil {
			h.BeforeCheckpointPut = func(reqID string, epoch uint64, nTokens int) worker.Action {
				act := worker.Continue
				if reqID == cReq && epoch == 1 && nTokens == sc.ckptTokens {
					ckptOnce.Do(func() { act = sc.atCheckpoint(t, s) })
				}
				return act
			}
		}
		if sc.duringCheckpoint != nil {
			h.DuringCheckpoint = func(reqID string, epoch uint64, nTokens, done int) worker.Action {
				if reqID == cReq && epoch == 1 {
					return sc.duringCheckpoint(t, s, nTokens, done)
				}
				return worker.Continue
			}
		}
		if sc.afterResume != nil {
			h.DuringResume = func(reqID string, epoch uint64, p worker.ResumePhase) worker.Action {
				if reqID == cReq && epoch > 1 && p == worker.AfterReprefill {
					resumeOnce.Do(func() { sc.afterResume(s) })
				}
				return worker.Continue
			}
		}
		return h
	}
}

// run plays the scenario on both backends and hands the finished system to verify.
func (sc scenario) run(t *testing.T, cacheNodes int, capacity int64, verify func(t *testing.T, s sys)) {
	if collidingNames() {
		t.Skip("these scenarios assert exact block counts, which need collision-free names")
	}
	opt := sysOptions{Seed: 1, Workers: 2, CacheNodes: cacheNodes, CacheCapacity: capacity, Mock: cMock,
		NewHooks: func() func(sys, string) *worker.Hooks { return sc.hooks(t) }} // fresh sync.Onces per backend
	forEachBackend(t, opt, func(t *testing.T, s sys) {
		ask(t, s, s.NewClient("c1"), cReq, seqPrompt(cPrompt, 0), cMax)
		verify(t, s)
	})
}

// cHashes are the chain hashes of the request's blocks.
func cHashes() []cache.Hash { return chainOf(cMock, seqPrompt(cPrompt, 0), cMax) }

// A worker crashes after several acknowledged checkpoints. Its replacement loads
// them and re-prefills at most K+B tokens.
func TestResumeFromAcknowledgedCheckpoint(t *testing.T) {
	scenario{crashAt: 70, waitAck: 96}.run(t, 4, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, true)
		c := failoverClaim(t, s, cReq)
		if !c.Claimed || c.N != cPrompt+69 || c.L < 96 || c.Reprefill > cK+cache.B {
			t.Fatalf("the failover should load the acknowledged checkpoint: %+v", c)
		}
	})
}

// One replica of a needed block dies just before the failover. The other replica
// serves it, so P6 still applies and holds.
func TestKillOneReplica(t *testing.T) {
	sc := scenario{crashAt: 70, waitAck: 96, before: func(_ *testing.T, s sys) {
		s.KillCacheNode(s.Candidates(cHashes()[0])[0])
	}}
	sc.run(t, 4, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, true)
		if c := failoverClaim(t, s, cReq); !c.Claimed || c.L < 96 {
			t.Fatalf("one dead replica must not cost the checkpoint: %+v", c)
		}
	})
}

// The worker crashes just before a checkpoint's first Put. That checkpoint is never
// acknowledged, and P6 is judged against the one before it.
func TestCrashBeforeCheckpointPut(t *testing.T) {
	sc := scenario{ckptTokens: 96, atCheckpoint: func(t *testing.T, s sys) worker.Action {
		// The checkpoint of 96 tokens starts after token 65 was sent.
		if !waitFor(func() bool { return committed(s, cReq) >= 65 && maxAck(s, cReq, 1) >= 80 }) {
			t.Errorf("setup: committed %d, acknowledged %d", committed(s, cReq), maxAck(s, cReq, 1))
		}
		return worker.Crash
	}}
	sc.run(t, 4, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, true)
		if got := maxAck(s, cReq, 1); got != 80 {
			t.Fatalf("the interrupted checkpoint must not be acknowledged: latest is %d, want 80", got)
		}
		if c := failoverClaim(t, s, cReq); !c.Claimed || c.Checkpoint != 80 || c.Reprefill > cK+cache.B {
			t.Fatalf("P6 must be judged against the checkpoint of 80 tokens: %+v", c)
		}
	})
}

// The worker crashes inside its very first checkpoint, after one of two blocks was
// stored. Nothing was acknowledged, so P6 is not claimed, but the stored block
// still shortens the resume.
func TestCrashDuringFirstCheckpoint(t *testing.T) {
	sc := scenario{duringCheckpoint: func(t *testing.T, s sys, nTokens, done int) worker.Action {
		if nTokens != 32 || done != 1 {
			return worker.Continue
		}
		if !waitFor(func() bool { return committed(s, cReq) >= 1 }) {
			t.Error("setup: token 1 was not committed")
		}
		return worker.Crash
	}}
	sc.run(t, 4, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, true)
		if got := maxAck(s, cReq, 1); got != 0 {
			t.Fatalf("a half-stored checkpoint was acknowledged (%d tokens)", got)
		}
		c := failoverClaim(t, s, cReq)
		if c.Claimed || c.L != cache.B {
			t.Fatalf("want P6 not claimed and the one stored block loaded: %+v", c)
		}
	})
}

// Each cache node holds only two blocks, so the request's early blocks are evicted
// everywhere. P6 is not claimed, the resume re-prefills more, and P1-P5 hold.
func TestForcedEviction(t *testing.T) {
	blob := int64(cache.HeaderSize + 1024) // the default mock payload is 1 KiB
	scenario{crashAt: 90, waitAck: 112}.run(t, 4, 2*blob, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		if len(eventsOf(s, trace.KCacheEvict, nil)) == 0 {
			t.Fatal("setup: nothing was evicted")
		}
		c := failoverClaim(t, s, cReq)
		if c.Claimed || c.L >= c.Checkpoint || c.Reprefill <= cK+cache.B {
			t.Fatalf("want P6 not claimed and a long re-prefill after eviction: %+v", c)
		}
	})
}

// ---- partially replicated checkpoint (TA feedback) ----

// partialBlock is the block the partial-replication tests target: block 5 (tokens
// 80..95), first stored by the checkpoint of 96 tokens.
const partialBlock, partialCkpt = 5, 96

// partial builds a scenario that injects a fault at the two preferred replicas of
// partialBlock (or only the first one) just before the checkpoint that first
// stores it, then crashes the worker at token 100.
func partial(fault func(s sys, node string) (undo func()), nodes int) scenario {
	var undos []func()
	return scenario{
		ckptTokens: partialCkpt,
		atCheckpoint: func(_ *testing.T, s sys) worker.Action {
			for _, node := range s.Candidates(cHashes()[partialBlock])[:nodes] {
				if undo := fault(s, node); undo != nil {
					undos = append(undos, undo)
				}
			}
			return worker.Continue
		},
		crashAt: 100,
		// The tests judge P6 against the checkpoint of 80 tokens, so it must be
		// acknowledged before the crash. Under load its Checkpointed can otherwise
		// reach the router after the reassignment, which rightly refuses it.
		waitAck: partialCkpt - cache.B,
		before: func(*testing.T, sys) {
			for _, undo := range undos {
				undo()
			}
		},
	}
}

// copiesOf counts the cache nodes that stored the block.
func copiesOf(s sys, h cache.Hash) int {
	return len(eventsOf(s, trace.KCachePut, func(e trace.Event) bool { return e.Hash == h.String() }))
}

// Puts of one block reach only one of its three candidates. Its checkpoint and
// every later one stay unacknowledged, the resume is still correct, and P6 is
// judged against the last fully replicated checkpoint (80 tokens).
func TestPartialReplicationBlackholedPuts(t *testing.T) {
	partial(func(s sys, node string) func() { return s.DropPuts(node) }, 2).run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		if got := maxAck(s, cReq, 1); got != 80 {
			t.Fatalf("a partially replicated checkpoint was acknowledged: latest is %d, want 80", got)
		}
		if n := copiesOf(s, cHashes()[partialBlock]); n != 1 {
			t.Fatalf("setup: block %d should be on exactly one node, found %d", partialBlock, n)
		}
		c := failoverClaim(t, s, cReq)
		if !c.Claimed || c.Checkpoint != 80 || c.L < 80 {
			t.Fatalf("P6 must be judged against the checkpoint of 80 tokens: %+v", c)
		}
		if c.L != 96 {
			t.Errorf("the single copy of block %d should still shorten the resume: loaded %d tokens", partialBlock, c.L)
		}
	})
}

// The same two candidates store the block but their confirmations are lost. The
// block is on three nodes, yet only one confirmed, so there is still no
// acknowledgement.
func TestPartialReplicationLostConfirmations(t *testing.T) {
	partial(func(s sys, node string) func() { return s.DropPutResps(node) }, 2).run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		if got := maxAck(s, cReq, 1); got != 80 {
			t.Fatalf("an unconfirmed checkpoint was acknowledged: latest is %d, want 80", got)
		}
		if n := copiesOf(s, cHashes()[partialBlock]); n != 3 {
			t.Fatalf("setup: block %d should be stored on all three candidates, found %d", partialBlock, n)
		}
		if c := failoverClaim(t, s, cReq); !c.Claimed || c.L < 96 {
			t.Fatalf("the stored copies must serve the resume: %+v", c)
		}
	})
}

// The two candidates crash just before the checkpoint that would store the block.
func TestPartialReplicationNodesKilledAtCheckpoint(t *testing.T) {
	kill := func(s sys, node string) func() { s.KillCacheNode(node); return nil }
	partial(kill, 2).run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		if got := maxAck(s, cReq, 1); got != 80 {
			t.Fatalf("a partially replicated checkpoint was acknowledged: latest is %d, want 80", got)
		}
	})
}

// Only one candidate is unreachable. The sloppy quorum stores the block on the
// fallback node, so the checkpoint is acknowledged.
func TestOneBlackholedCandidateStillAcknowledges(t *testing.T) {
	sc := partial(func(s sys, node string) func() { return s.DropPuts(node) }, 1)
	sc.waitAck = partialCkpt
	sc.run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, true)
		h := cHashes()[partialBlock]
		fallback := s.Candidates(h)[2]
		onFallback := eventsOf(s, trace.KCachePut, func(e trace.Event) bool { return e.Hash == h.String() && e.Node == fallback })
		if len(onFallback) != 1 {
			t.Fatalf("block %d should have gone to the fallback node %s", partialBlock, fallback)
		}
		if c := failoverClaim(t, s, cReq); !c.Claimed || c.Checkpoint < partialCkpt {
			t.Fatalf("the checkpoint should be acknowledged through the fallback: %+v", c)
		}
	})
}

// ---- both copies unavailable (TA feedback) ----

// lostBlock picks a block of the acknowledged checkpoint such that, after all of
// its candidates are gone, a later block still has a preferred replica elsewhere.
// That makes "later blocks exist, but the prefix stops at the gap" a real check.
func lostBlock(t *testing.T, s sys) int {
	hs := cHashes()
	for j := range 4 {
		gone := s.Candidates(hs[j])
		for i := j + 1; i < 6; i++ {
			if slices.ContainsFunc(s.Candidates(hs[i])[:s.Config().R], func(n string) bool { return !slices.Contains(gone, n) }) {
				return j
			}
		}
	}
	t.Error("setup: no block whose loss leaves a later block reachable")
	return 0
}

// Every node that could hold one block of the acknowledged checkpoint dies. The
// lookup stops at that block even though later blocks survive, the worker
// recomputes from there, and P6 is not claimed.
func TestBothCopiesDead(t *testing.T) {
	var mu sync.Mutex
	lost := map[*testing.T]int{}
	sc := scenario{crashAt: 70, waitAck: 96, before: func(t *testing.T, s sys) {
		j := lostBlock(t, s)
		mu.Lock()
		lost[t] = j
		mu.Unlock()
		for _, node := range s.Candidates(cHashes()[j]) {
			s.KillCacheNode(node)
		}
	}}
	sc.run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		mu.Lock()
		j := lost[t]
		mu.Unlock()
		c := failoverClaim(t, s, cReq)
		if c.Claimed || c.L > j*cache.B {
			t.Fatalf("block %d was lost: want P6 not claimed and at most %d tokens loaded: %+v", j, j*cache.B, c)
		}
	})
}

// Every candidate of one block answers too slowly. A timed-out Get is a miss, so
// the lookup stops at that block, P6 is not claimed, and the resume is delayed by
// about one Get timeout, not one per block.
func TestBothCopiesTooSlow(t *testing.T) {
	var undos []func()
	sc := scenario{
		crashAt: 70, waitAck: 96,
		before: func(t *testing.T, s sys) {
			for _, node := range s.Candidates(cHashes()[lostBlock(t, s)]) {
				undos = append(undos, s.SlowCacheNode(node, 3*s.Config().Timing.CacheGetTimeout))
			}
		},
		afterResume: func(sys) {
			for _, undo := range undos {
				undo()
			}
		},
	}
	sc.run(t, 5, 0, func(t *testing.T, s sys) {
		undos = nil
		requireNoViolations(t, s, false)
		c := failoverClaim(t, s, cReq)
		if c.Claimed || c.L >= 96 {
			t.Fatalf("a timed-out block must stop the lookup and void P6: %+v", c)
		}
		if len(eventsOf(s, trace.KCacheTimeout, nil)) == 0 {
			t.Fatal("no cache_timeout event was traced")
		}
		assign := eventsOf(s, trace.KAssign, func(e trace.Event) bool { return e.ReqID == cReq && e.Epoch == c.Epoch })
		resume := eventsOf(s, trace.KResume, func(e trace.Event) bool { return e.ReqID == cReq && e.Epoch == c.Epoch })
		if d, limit := resume[0].Time.Sub(assign[0].Time), 5*s.Config().Timing.CacheGetTimeout; d > limit {
			t.Fatalf("the resume took %v; slow cache nodes may cost about one Get timeout, at most %v", d, limit)
		}
	})
}

// The whole cache tier dies. The worker re-prefills everything, and P1-P5 hold.
func TestAllCacheNodesDead(t *testing.T) {
	sc := scenario{crashAt: 70, waitAck: 96, before: func(_ *testing.T, s sys) {
		for _, node := range s.CacheNodes() {
			s.KillCacheNode(node)
		}
	}}
	sc.run(t, 5, 0, func(t *testing.T, s sys) {
		requireNoViolations(t, s, false)
		if c := failoverClaim(t, s, cReq); c.Claimed || c.L != 0 || c.Reprefill != c.N {
			t.Fatalf("with no cache the resume must re-prefill everything: %+v", c)
		}
	})
}

// The cache tier is down from the start. Checkpoints never succeed and nothing is
// loaded, but requests are served as if there were no cache.
func TestCacheDownFromTheStart(t *testing.T) {
	opt := sysOptions{Seed: 1, Workers: 2, CacheNodes: 3, Mock: cMock,
		NewHooks: func() func(sys, string) *worker.Hooks { return scenario{crashAt: 50}.hooks(t) }}
	forEachBackend(t, opt, func(t *testing.T, s sys) {
		for _, node := range s.CacheNodes() {
			s.KillCacheNode(node)
		}
		ask(t, s, s.NewClient("c1"), cReq, seqPrompt(cPrompt, 0), cMax)
		requireNoViolations(t, s, true)
		if n := len(eventsOf(s, trace.KCheckpointAck, nil)); n != 0 {
			t.Fatalf("%d checkpoints were acknowledged with no cache node alive", n)
		}
	})
}

// Two requests share a 32-token prefix. The second finds the prefix blocks the
// first one stored and loads them instead of recomputing them.
func TestSharedPrefixIsLoadedFromCache(t *testing.T) {
	forEachBackend(t, sysOptions{Seed: 1, Workers: 2, CacheNodes: 4, Mock: cMock}, func(t *testing.T, s sys) {
		cl := s.NewClient("c1")
		shared := seqPrompt(32, 0)
		ask(t, s, cl, "first", append(slices.Clone(shared), 1, 2, 3, 4), 20)
		ask(t, s, cl, "second", append(slices.Clone(shared), 5, 6, 7, 8), 20)
		requireNoViolations(t, s, true)
		second := eventsOf(s, trace.KResume, func(e trace.Event) bool { return e.ReqID == "second" })
		if len(second) != 1 || second[0].L != 32 || second[0].Reprefill != 4 {
			t.Fatalf("the second request should load the shared 32 tokens: %+v", second)
		}
	})
}

// ---- P3: blocks that must not be loaded ----

// A block is damaged on every node that stores it. Verification rejects it, so the
// lookup stops there and the worker recomputes: P3 and P1-P5 hold. This runs on the
// stand-in only, because it reaches into a node's storage. P6 is not checked:
// corruption at rest is outside the failure model, and the trace cannot show it.
func TestDamagedBlocksAreNotLoaded(t *testing.T) {
	const damaged = 2
	damage := map[string]func(blob, other []byte) []byte{
		"payload bit flip":     func(blob, _ []byte) []byte { blob[len(blob)-1] ^= 1; return blob },
		"another block's blob": func(_, other []byte) []byte { return other },
		"wrong parent": func(blob, _ []byte) []byte {
			hdr, payload, err := cache.ParseHeader(blob)
			if err != nil {
				panic(err)
			}
			hdr.Parent[0] ^= 1
			return cache.EncodeBlock(hdr, payload)
		},
	}
	for name, f := range damage {
		t.Run(name, func(t *testing.T) {
			sc := scenario{crashAt: 70, waitAck: 96, before: func(t *testing.T, s sys) {
				tier, hs := s.(standin).c.Cache, cHashes()
				var other []byte
				for _, id := range tier.Holders(hs[damaged+1]) {
					tier.Tamper(id, hs[damaged+1], func(b []byte) []byte { other = slices.Clone(b); return b })
				}
				holders := tier.Holders(hs[damaged])
				if len(holders) == 0 || other == nil {
					t.Error("setup: the blocks to damage are not stored")
				}
				for _, id := range holders {
					tier.Tamper(id, hs[damaged], func(b []byte) []byte { return f(b, other) })
				}
			}}
			opt := sysOptions{Seed: 1, Workers: 2, CacheNodes: 4, Mock: cMock, Hooks: sc.hooks(t)}
			s := newStandin(t, opt)
			ask(t, s, s.NewClient("c1"), cReq, seqPrompt(cPrompt, 0), cMax)
			requireNoViolations(t, s, false, checker.P1, checker.P2, checker.P3, checker.P4, checker.P5)
			resumes := eventsOf(s, trace.KResume, func(e trace.Event) bool { return e.Epoch > 1 })
			if len(resumes) != 1 || resumes[0].L != damaged*cache.B {
				t.Fatalf("the resume must load exactly the %d blocks before the damaged one: %+v", damaged, resumes)
			}
		})
	}
}
