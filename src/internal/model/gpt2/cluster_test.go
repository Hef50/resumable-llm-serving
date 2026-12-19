package gpt2_test

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/model"
	"p3/internal/model/gpt2"
	"p3/internal/trace"
	"p3/internal/worker"
)

// TestCrashAndResumeThroughTheSidecar is task 2.5's success criterion on the fake
// sidecar: a request streams end to end through GPT-2 workers, its worker crashes
// mid-answer, and another worker resumes it from cached blocks.
// TestRealGPT2CrashAndResume runs the same path on real GPT-2.
func TestCrashAndResumeThroughTheSidecar(t *testing.T) {
	python := gpt2.FindPython(t)
	var mu sync.Mutex
	var started []*gpt2.Model
	start := func() *gpt2.Model {
		m, err := gpt2.New(gpt2.Config{Python: python, Script: gpt2.SidecarScript, Fake: true, FakePayload: 256})
		if err != nil {
			t.Fatal(err)
		}
		mu.Lock()
		started = append(started, m)
		mu.Unlock()
		return m
	}
	t.Cleanup(func() {
		mu.Lock()
		defer mu.Unlock()
		for _, m := range started {
			m.Close()
		}
	})

	ref := start() // the checker's Ref: same ID, so P1 compares against the same model
	// The crash is a hook, not a kill after the client has read 50 tokens: the fake
	// sidecar is so fast that the answer could be finished by then.
	var crashed atomic.Bool
	c := cluster.New(t, cluster.Options{
		Seed: 1, Workers: 2, CacheNodes: 3, Ref: ref, MaxContext: ref.MaxContext(),
		Model: func(string) model.Model { return start() },
		Hooks: func(string) *worker.Hooks {
			return &worker.Hooks{AfterToken: func(_ string, _ uint64, idx int32) worker.Action {
				// Token 33's checkpoint (64 tokens) is stored before token 34 is generated.
				if idx == 50 && crashed.CompareAndSwap(false, true) {
					return worker.Crash
				}
				return worker.Continue
			}}
		},
	})
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	p := make([]int32, 40)
	for i := range p {
		p[i] = int32(i * 977 % 50000)
	}
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: p, MaxTokens: 120})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cluster.Drain(ctx, s); err != nil {
		t.Fatal(err)
	}
	if !crashed.Load() {
		t.Fatal("the worker never reached token 50")
	}
	if v := c.Check(); len(v) > 0 {
		t.Fatalf("checker: %v", v)
	}
	var resumed bool
	for _, e := range c.Trace().Events() {
		if e.Kind == trace.KResume && e.Epoch > 1 && e.L > 0 {
			resumed = true
		}
	}
	if !resumed {
		t.Fatal("the takeover did not load any cached block")
	}
}
