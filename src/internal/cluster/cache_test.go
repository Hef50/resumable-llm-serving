package cluster_test

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/trace"
)

// These tests run the whole system with a cache tier: workers checkpoint to three
// cache nodes and a worker that takes a request over resumes from cached blocks.

func cachedCluster(t *testing.T, seed int64, workers int) *cluster.Cluster {
	t.Helper()
	models, ref := slowMock(2 * time.Millisecond)
	return cluster.New(t, cluster.Options{Seed: seed, Workers: workers, CacheNodes: 3, Config: cacheTestConfig(), Model: models, Ref: ref})
}

// cacheTestConfig is ForTests with longer cache timeouts. A Get that times out is a
// miss (by design), and when the whole module's tests run in parallel the machine is
// loaded enough that the 100 ms test default sometimes expires, turning an expected
// cache hit into a correct but unexpected full recompute.
func cacheTestConfig() config.Config {
	cfg := config.ForTests()
	cfg.Timing.CacheGetTimeout = time.Second
	cfg.Timing.CachePutTimeout = time.Second
	return cfg
}

func start1(t *testing.T, c *cluster.Cluster, ctx context.Context, p []int32, maxTokens int) *client.Stream {
	t.Helper()
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: p, MaxTokens: maxTokens})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// maxAck is the largest checkpoint the router has acknowledged for reqID.
func maxAck(c *cluster.Cluster, reqID string) int {
	n := 0
	for _, e := range events(c, trace.KCheckpointAck, reqID) {
		n = max(n, e.N)
	}
	return n
}

// failoverResumes returns the resume events of every reassignment (epoch > 1).
func failoverResumes(c *cluster.Cluster, reqID string) []trace.Event {
	var out []trace.Event
	for _, e := range events(c, trace.KResume, reqID) {
		if e.Epoch > 1 {
			out = append(out, e)
		}
	}
	return out
}

// Task 2.4: kill the worker after an acknowledged checkpoint. The new worker must
// load the cached prefix and re-prefill at most k + B tokens (P6), and the output
// must still pass P1, P2, P4 and P5.
func TestResumeFromCacheAfterAWorkerCrash(t *testing.T) {
	for seed := range int64(*seeds) {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			c := cachedCluster(t, seed, 2)
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			s := start1(t, c, ctx, prompt(seed, 40), 150)
			waitFor(t, "a checkpoint of 64 tokens to be acknowledged", func() bool { return maxAck(c, "r1") >= 64 })
			st, _ := reqStatus(c, "r1")
			c.KillWorker(st.Worker)
			if _, err := cluster.Drain(ctx, s); err != nil {
				t.Fatal(err)
			}
			requireOK(t, c, seed)
			// Judge only the takeovers after this kill: a loaded machine can also
			// falsely suspect a worker earlier, before anything was checkpointed.
			var rs []trace.Event
			for _, r := range failoverResumes(c, "r1") {
				if r.Epoch > st.Epoch {
					rs = append(rs, r)
				}
			}
			if len(rs) == 0 {
				t.Fatal("no failover happened")
			}
			k := c.Config().CheckpointK + cache.B
			for _, r := range rs {
				if r.L == 0 || r.Reprefill > k {
					t.Fatalf("resume %+v: want L > 0 and Reprefill <= k + B = %d", r, k)
				}
			}
		})
	}
}

// The sloppy quorum keeps checkpoints acknowledged while one cache node is down.
func TestCheckpointsSurviveOneDeadCacheNode(t *testing.T) {
	c := cachedCluster(t, 1, 1)
	c.KillCacheNode("cache0")
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if _, err := cluster.Drain(ctx, start1(t, c, ctx, prompt(1, 40), 80)); err != nil {
		t.Fatal(err)
	}
	if n := maxAck(c, "r1"); n < 64 {
		t.Fatalf("largest acknowledged checkpoint is %d tokens, want >= 64 with one cache node dead", n)
	}
	requireOK(t, c, 1)
}

// TA case: every copy is unavailable. With all cache nodes dead nothing is ever
// acknowledged, a failover recomputes everything (L = 0), and the output is still
// correct.
func TestAllCacheNodesDeadStillFinishes(t *testing.T) {
	c := cachedCluster(t, 2, 2)
	for _, id := range []string{"cache0", "cache1", "cache2"} {
		c.KillCacheNode(id)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	s := start1(t, c, ctx, prompt(2, 40), 100)
	for range 20 {
		if _, err := s.Next(ctx); err != nil {
			t.Fatal(err)
		}
	}
	st, _ := reqStatus(c, "r1")
	c.KillWorker(st.Worker)
	if _, err := cluster.Drain(ctx, s); err != nil {
		t.Fatal(err)
	}
	requireOK(t, c, 2)
	if n := maxAck(c, "r1"); n != 0 {
		t.Fatalf("a checkpoint of %d tokens was acknowledged with no cache node alive", n)
	}
	for _, r := range failoverResumes(c, "r1") {
		if r.L != 0 {
			t.Fatalf("resume %+v loaded blocks from a dead cache tier", r)
		}
	}
}

// A restarted cache node is empty, listens on its old address, and takes new blocks.
func TestRestartedCacheNodeComesBackEmptyAndServes(t *testing.T) {
	c := cachedCluster(t, 3, 1)
	c.KillCacheNode("cache0")
	c.RestartCacheNode("cache0")
	if c.CacheNode("cache0") == nil {
		t.Fatal("cache0 is not running after RestartCacheNode")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if _, err := cluster.Drain(ctx, start1(t, c, ctx, prompt(3, 40), 150)); err != nil {
		t.Fatal(err)
	}
	evs := c.Trace().Events()
	crash := slices.IndexFunc(evs, func(e trace.Event) bool { return e.Kind == trace.KCacheCrash && e.Node == "cache0" })
	if crash < 0 || !slices.ContainsFunc(evs[crash:], func(e trace.Event) bool { return e.Kind == trace.KCachePut && e.Node == "cache0" }) {
		t.Fatal("the restarted cache0 stored nothing")
	}
	requireOK(t, c, 3)
}
