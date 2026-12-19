// Helpers shared by this package's tests: prompts, a mock model with a cost, waiting
// for a condition, and the checker call that ends a test.

package cluster_test

import (
	"context"
	"flag"
	"fmt"
	"math/rand/v2"
	"testing"
	"time"

	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/router"
	"p3/internal/trace"
)

var seeds = flag.Int("seeds", 10, "seeds per randomized test")

// prompt returns n deterministic tokens for seed, all below the mock's EOS (511).
func prompt(seed int64, n int) []int32 {
	r := rand.New(rand.NewPCG(uint64(seed), 1))
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(r.IntN(511))
	}
	return p
}

// slowMock returns a factory for worker models that spend decode time per token, so
// a request is still running when the test injects a fault, plus the zero-cost Ref
// model the checker needs (same ID: costs are not part of a mock's ID).
func slowMock(decode time.Duration) (func(string) model.Model, model.Model) {
	cfg := mock.Config{PayloadBytes: 1024, EOSProb: -1}
	ref := mock.New(cfg)
	cfg.DecodePerToken = decode
	return func(string) model.Model { return mock.New(cfg) }, ref
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// requireOK fails the test if the checker finds any violation of P1, P2, P4 or P5.
func requireOK(t *testing.T, c *cluster.Cluster, seed int64) {
	t.Helper()
	if v := c.Check(); len(v) > 0 {
		for _, x := range v[:min(5, len(v))] {
			t.Errorf("seed %d: %v", seed, x)
		}
		t.FailNow()
	}
}

// runAll starts n concurrent requests on one client and reads them all to Final.
func runAll(t *testing.T, c *cluster.Cluster, seed int64, n, maxTokens int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cl := c.NewClient("c1")
	errs := make(chan error, n)
	for i := range n {
		req := client.Request{ReqID: fmt.Sprintf("r%d", i), Prompt: prompt(seed*100+int64(i), 8+i), MaxTokens: maxTokens}
		s, err := cl.Generate(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		go func() {
			_, err := cluster.Drain(ctx, s)
			errs <- err
		}()
	}
	for range n {
		if err := <-errs; err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
	}
}

// events returns the trace events of one kind for one request.
func events(c *cluster.Cluster, kind trace.Kind, reqID string) []trace.Event {
	var out []trace.Event
	for _, e := range c.Trace().Events() {
		if e.Kind == kind && e.ReqID == reqID {
			out = append(out, e)
		}
	}
	return out
}

func reqStatus(c *cluster.Cluster, reqID string) (router.RequestStatus, bool) {
	for _, r := range c.Router().Status().Requests {
		if r.ReqID == reqID {
			return r, true
		}
	}
	return router.RequestStatus{}, false
}
