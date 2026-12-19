package gpt2_test

import (
	"context"
	"os"
	"sync"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/gpt2"
	"p3/internal/trace"
)

// TestRealGPT2CrashAndResume is task 2.5's success criterion on real GPT-2: a request
// streams through GPT-2 workers, its worker is killed mid-answer, and another worker
// resumes it from cached blocks. It runs only when P3_GPT2_PYTHON names a Python with
// torch and transformers; the first run downloads the GPT-2 weights (about 550 MB).
//
// It checks P2, P4 and P5, and reports P1 as a number instead of failing on it: a
// resume re-prefills the uncached suffix in one batch, which can differ numerically
// from decoding token by token, so the plan reports how often the output agrees with
// Ref (plan §3 item 7).
func TestRealGPT2CrashAndResume(t *testing.T) {
	python := os.Getenv("P3_GPT2_PYTHON")
	if python == "" {
		t.Skip("set P3_GPT2_PYTHON to a Python with torch and transformers to run real GPT-2")
	}
	var mu sync.Mutex
	var started []*gpt2.Model
	start := func() *gpt2.Model {
		m, err := gpt2.New(gpt2.Config{Python: python, Script: gpt2.SidecarScript, Threads: 4})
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

	ref := start()
	cfg := config.ForTests()
	cfg.WorkerSlots = 1                          // one forward pass at a time per sidecar anyway
	cfg.Timing.FailureTimeout = time.Second      // the CPU is busy running GPT-2
	cfg.Timing.CacheGetTimeout = 2 * time.Second // GPT-2 blocks are 1.2 MB each
	cfg.Timing.CachePutTimeout = 2 * time.Second
	c := cluster.New(t, cluster.Options{
		Seed: 1, Workers: 2, CacheNodes: 3, Config: cfg, Ref: ref, MaxContext: ref.MaxContext(),
		Model: func(string) model.Model { return start() },
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	const n, killAt = 100, 50
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: realPrompt, MaxTokens: n})
	if err != nil {
		t.Fatal(err)
	}
	var got []int32
	for range killAt {
		tok, err := s.Next(ctx)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, tok.Tok)
	}
	for _, r := range c.Router().Status().Requests {
		if r.ReqID == "r1" {
			c.KillWorker(r.Worker)
		}
	}
	rest, err := cluster.Drain(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	for _, tok := range rest {
		got = append(got, tok.Tok)
	}
	if v := c.Check(checker.P2, checker.P4, checker.P5); len(v) > 0 {
		t.Fatalf("checker: %v", v)
	}

	var resume *trace.Event
	for _, e := range c.Trace().Events() {
		if e.Kind == trace.KResume && e.Epoch > 1 {
			resume = &e
		}
	}
	if resume == nil || resume.L == 0 {
		t.Fatalf("the takeover did not load cached blocks: %+v", resume)
	}
	want, err := model.Ref(ref, realPrompt, n)
	if err != nil {
		t.Fatal(err)
	}
	agree := 0
	for agree < min(len(got), len(want)) && got[agree] == want[agree] {
		agree++
	}
	t.Logf("model %s", ref.ID())
	t.Logf("takeover loaded %d tokens from the cache and re-prefilled %d of %d", resume.L, resume.Reprefill, resume.N)
	t.Logf("agreement with Ref: the first %d of %d tokens match (output length %d, Ref length %d)", agree, len(want), len(got), len(want))
}

// realPrompt is GPT-2's tokenization (78 tokens) of a short English passage, so the
// model continues real text: "Distributed systems must keep working when individual
// machines fail. In this project, a cluster of workers generates text with a language
// model, and a separate tier of cache nodes stores the model's intermediate state. When
// a worker crashes in the middle of an answer, another worker loads the saved state and
// continues from the last committed token, so the reader sees a short pause instead of
// a broken response."
var realPrompt = []int32{
	20344, 6169, 3341, 1276, 1394, 1762, 618, 1981, 8217, 2038, 13, 554, 428, 1628, 11, 257,
	13946, 286, 3259, 18616, 2420, 351, 257, 3303, 2746, 11, 290, 257, 4553, 14249, 286, 12940,
	13760, 7000, 262, 2746, 338, 19898, 1181, 13, 1649, 257, 8383, 17616, 287, 262, 3504, 286,
	281, 3280, 11, 1194, 8383, 15989, 262, 7448, 1181, 290, 4477, 422, 262, 938, 5364, 11241,
	11, 523, 262, 9173, 7224, 257, 1790, 14985, 2427, 286, 257, 5445, 2882, 13,
}
