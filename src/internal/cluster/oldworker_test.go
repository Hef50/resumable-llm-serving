package cluster_test

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// Task 2.9b, TA case: an old worker keeps sending after failover (plan §5, P4 row).
// Every variant checks restated P4 with the checker (no token is committed under an
// epoch below the request's current epoch) and that the old worker stops soon after
// it is fenced.
//
//   (a) false suspicion: TestFalseSuspicionOldWorkerKeepsSending (router_client_test.go)
//   (b) TestStaleTokensDelayedInTheNetwork
//   (c) TestOldEpochControlMessagesAreFenced
//   (d) TestOldWorkerKeepsPuttingBlocks

// fenceBound is how soon an old worker must stop once it can hear the router again.
const fenceBound = 2 * time.Second

// holder returns the worker the router has assigned reqID to, and under which epoch:
// on a busy machine, an earlier false suspicion may have moved it past epoch 1.
func holder(t *testing.T, c *cluster.Cluster, reqID string) (worker string, epoch uint64) {
	t.Helper()
	st, ok := reqStatus(c, reqID)
	if !ok || st.Worker == "" {
		t.Fatalf("%s is not assigned", reqID)
	}
	return st.Worker, st.Epoch
}

func waitEpoch(t *testing.T, c *cluster.Cluster, reqID string, epoch uint64) {
	t.Helper()
	waitFor(t, fmt.Sprintf("%s to reach epoch %d", reqID, epoch), func() bool {
		st, _ := reqStatus(c, reqID)
		return st.Epoch >= epoch
	})
}

// fencedAt returns when worker logged fenced for (reqID, epoch), waiting for it.
func fencedAt(t *testing.T, c *cluster.Cluster, worker, reqID string, epoch uint64) time.Time {
	t.Helper()
	var at time.Time
	waitFor(t, fmt.Sprintf("%s to stop %s epoch %d", worker, reqID, epoch), func() bool {
		for _, e := range events(c, trace.KFenced, reqID) {
			if e.Node == worker && e.Epoch == epoch {
				at = e.Time
				return true
			}
		}
		return false
	})
	return at
}

// (b) The old worker's link to the router gets a long delay. Its heartbeats arrive
// late, so it is declared dead and the request moves to another worker, and then its
// epoch-1 Tokens arrive after epoch 2 exists, with indices the new worker has not
// committed yet. The router must drop every one of them, even though their values
// are correct.
//
// To make "ahead of the new worker" certain rather than a race, the takeover pauses
// just before its first token (a DuringResume hook) for longer than the delay, so
// the old worker's whole delayed burst arrives while epoch 2 has committed nothing.
// The delay (600 ms) is well above the failure timeout (200 ms), so the reassignment
// always happens before the burst arrives, even on a loaded machine.
func TestStaleTokensDelayedInTheNetwork(t *testing.T) {
	const delay = 600 * time.Millisecond
	for seed := range int64(*seeds) {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			models, ref := slowMock(2 * time.Millisecond)
			hooks := func(string) *worker.Hooks {
				return &worker.Hooks{DuringResume: func(_ string, epoch uint64, phase worker.ResumePhase) worker.Action {
					if epoch >= 2 && phase == worker.AfterReprefill {
						time.Sleep(delay + 300*time.Millisecond) // let the stale burst land first
					}
					return worker.Continue
				}}
			}
			c := cluster.New(t, cluster.Options{Seed: seed, Workers: 2, Model: models, Ref: ref, Hooks: hooks})
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt(seed, 12), MaxTokens: 200})
			if err != nil {
				t.Fatal(err)
			}
			for range 5 {
				if _, err := s.Next(ctx); err != nil {
					t.Fatal(err)
				}
			}
			old, epoch := holder(t, c, "r1")
			slow := transport.Link{From: old, To: "router"}
			c.Injector().Set(slow, transport.Faults{Delay: delay})
			waitEpoch(t, c, "r1", epoch+1)
			if _, err := cluster.Drain(ctx, s); err != nil {
				t.Fatal(err)
			}
			c.Injector().Set(slow, transport.Faults{})
			requireOK(t, c, seed) // P4: nothing from the old epoch was committed after the new one

			// Some dropped old-epoch token must be ahead of the commit log at that moment:
			// a correct token the new worker had not produced yet, dropped anyway.
			commits, ahead, drops := 0, false, 0
			for _, e := range c.Trace().Events() {
				switch {
				case e.ReqID != "r1":
				case e.Kind == trace.KCommit:
					commits++
				case e.Kind == trace.KFenceDrop && e.Epoch == epoch:
					drops++
					ahead = ahead || int(e.Idx) > commits
				}
			}
			if drops == 0 || !ahead {
				t.Fatalf("%d stale tokens dropped, any ahead of the commit log: %v; the test did not exercise the case", drops, ahead)
			}
			fencedAt(t, c, old, "r1", epoch)
		})
	}
}

// (c) The old worker is cut off from the router (not from the cache) until its
// request is reassigned, then reconnected while it still holds epoch 1. Its
// Heartbeats list (r1, 1) and its Checkpointed{r1, 1, ...} is resent with each one.
// The router must ignore both, answer with Fence, never acknowledge an epoch-1
// checkpoint once epoch 2 exists, and the old worker must stop soon after.
func TestOldEpochControlMessagesAreFenced(t *testing.T) {
	for seed := range int64(*seeds) {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			models, ref := slowMock(3 * time.Millisecond)
			c := cluster.New(t, cluster.Options{Seed: seed, Workers: 2, CacheNodes: 3, Model: models, Ref: ref})
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt(seed, 40), MaxTokens: 300})
			if err != nil {
				t.Fatal(err)
			}
			waitFor(t, "checkpoint 0 to be acknowledged", func() bool { return maxAck(c, "r1") >= 32 })
			old, epoch := holder(t, c, "r1")
			heal := c.Injector().Partition([]string{old}, []string{"router"})
			waitEpoch(t, c, "r1", epoch+1)
			healed := time.Now()
			heal()
			if at := fencedAt(t, c, old, "r1", epoch); at.Sub(healed) > fenceBound {
				t.Fatalf("the old worker stopped %v after it could hear the router, want <= %v", at.Sub(healed), fenceBound)
			}
			if _, err := cluster.Drain(ctx, s); err != nil {
				t.Fatal(err)
			}
			requireOK(t, c, seed)
			evs := c.Trace().Events()
			reassigned := slices.IndexFunc(evs, func(e trace.Event) bool {
				return e.Kind == trace.KAssign && e.ReqID == "r1" && e.Epoch > epoch
			})
			if slices.ContainsFunc(evs[reassigned:], func(e trace.Event) bool {
				return e.Kind == trace.KCheckpointAck && e.ReqID == "r1" && e.Epoch <= epoch
			}) {
				t.Fatal("an old-epoch checkpoint was acknowledged after the new epoch was assigned")
			}
		})
	}
}

// (d) The old worker is cut off from the router only, so it keeps generating and
// keeps Putting checkpoint blocks to the cache while the new worker resumes from that
// same cache. Blocks are immutable and content-addressed, so this is harmless: the
// output still equals Ref, and every block any node stored belongs to the request's
// real context.
func TestOldWorkerKeepsPuttingBlocks(t *testing.T) {
	for seed := range int64(*seeds) {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			models, ref := slowMock(3 * time.Millisecond)
			cfg := cacheTestConfig()
			cfg.Window = 512 // room to keep generating, and checkpointing, while cut off
			var mu sync.Mutex
			type put struct {
				worker string
				epoch  uint64
				at     time.Time
			}
			var puts []put
			hooks := func(id string) *worker.Hooks {
				return &worker.Hooks{DuringCheckpoint: func(_ string, epoch uint64, _, _ int) worker.Action {
					mu.Lock()
					puts = append(puts, put{id, epoch, time.Now()})
					mu.Unlock()
					return worker.Continue
				}}
			}
			c := cluster.New(t, cluster.Options{Seed: seed, Workers: 2, CacheNodes: 3, Config: cfg, Model: models, Ref: ref, Hooks: hooks})
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			p := prompt(seed, 40)
			s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: p, MaxTokens: 400})
			if err != nil {
				t.Fatal(err)
			}
			waitFor(t, "checkpoint 0 to be acknowledged", func() bool { return maxAck(c, "r1") >= 32 })
			old, epoch := holder(t, c, "r1")
			heal := c.Injector().Partition([]string{old}, []string{"router"})
			waitEpoch(t, c, "r1", epoch+1)
			reassignedAt := time.Now()
			waitFor(t, "the old worker to store a block after the failover", func() bool {
				mu.Lock()
				defer mu.Unlock()
				return slices.ContainsFunc(puts, func(x put) bool { return x.worker == old && x.epoch == epoch && x.at.After(reassignedAt) })
			})
			heal()
			out, err := cluster.Drain(ctx, s)
			if err != nil {
				t.Fatal(err)
			}
			requireOK(t, c, seed) // P1: the output equals Ref despite the old worker's Puts

			full := slices.Clone(p)
			for _, tok := range out {
				full = append(full, tok.Tok)
			}
			inCtx := map[string]bool{}
			for _, h := range cache.ChainHashes(ref.ID(), full) {
				inCtx[h.String()] = true
			}
			for _, e := range c.Trace().Events() {
				if e.Kind == trace.KCachePut && !inCtx[e.Hash] {
					t.Fatalf("%s stored block %.8s, which is not part of r1's context", e.Node, e.Hash)
				}
			}
			if rs := failoverResumes(c, "r1"); len(rs) == 0 || rs[len(rs)-1].L == 0 {
				t.Fatalf("the takeover did not resume from the cache: %+v", rs)
			}
		})
	}
}
