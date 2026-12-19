package worker

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/model/mock"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// These tests run the worker against the fake router plus a real cache tier: three
// cache nodes on localhost TCP.

// longPrompt is n deterministic tokens below the mock's EOS.
func longPrompt(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32((i*37 + 11) % 500)
	}
	return out
}

func cacheTier(t *testing.T) (map[string]*cache.Node, map[string]string) {
	t.Helper()
	nodes, addrs := map[string]*cache.Node{}, map[string]string{}
	for i := range 3 {
		id := fmt.Sprintf("cache%d", i)
		ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: id})
		if err != nil {
			t.Fatal(err)
		}
		n, err := cache.NewNode(cache.NodeConfig{ID: id}, ln, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(n.Kill)
		nodes[id], addrs[id] = n, ln.Addr()
	}
	return nodes, addrs
}

func cacheClient(t *testing.T, addrs map[string]string, worker string) cache.Client {
	t.Helper()
	cfg := config.ForTests()
	cfg.Timing.CacheGetTimeout = time.Second // a busy machine must not turn a hit into a miss
	cc, err := cache.NewClient(cache.ClientConfig{
		Nodes: addrs, Config: cfg, Transport: transport.Config{Node: worker},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return cc
}

// streamCkpts is stream that also records each new Checkpointed for (reqID, epoch).
func (f *fakeRouter) streamCkpts(reqID string, epoch uint64, from int32) (toks, ckpts []int32) {
	f.t.Helper()
	next := from
	for {
		m := f.expect("a token or a checkpoint", func(m msg) bool {
			switch x := m.m.(type) {
			case *proto.Token:
				return x.ReqID == reqID && x.Epoch == epoch
			case *proto.Checkpointed:
				return x.ReqID == reqID && x.Epoch == epoch
			}
			return false
		}).m
		if c, ok := m.(*proto.Checkpointed); ok {
			if len(ckpts) == 0 || c.NTokens > ckpts[len(ckpts)-1] { // skip heartbeat resends
				ckpts = append(ckpts, c.NTokens)
			}
			continue
		}
		tok := m.(*proto.Token)
		if tok.Idx == next {
			toks = append(toks, tok.Tok)
			next++
		}
		f.send(&proto.Ack{ReqID: reqID, Epoch: epoch, Idx: next - 1})
		if tok.Idx == next-1 && tok.Final {
			return toks, ckpts
		}
	}
}

func lookup(t *testing.T, cc cache.Client, ctxToks []int32) int {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	L, _, err := cc.LookupLongest(ctx, mock.New(mockCfg).ID(), ctxToks)
	if err != nil {
		t.Fatal(err)
	}
	return L
}

func TestCheckpointsAfterTheFirstTokenThenEveryK(t *testing.T) {
	_, addrs := cacheTier(t)
	cfg := config.ForTests() // CheckpointK = 32
	_, f, _ := startWith(t, "w1", cfg, cacheClient(t, addrs, "w1"), trace.NewMemory(), nil)
	p := longPrompt(40) // two full blocks and 8 more tokens
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: p, MaxTokens: 70})
	toks, ckpts := f.streamCkpts("r1", 1, 1)
	if want := ref(t, p, 70); !slices.Equal(toks, want) {
		t.Fatalf("tokens differ from Ref")
	}
	// After token 1 the model holds 40 tokens (2 blocks); after token 33, 72 (4
	// blocks); after token 65, 104 (6 blocks).
	if want := []int32{32, 64, 96}; !slices.Equal(ckpts, want) {
		t.Fatalf("checkpoints %v, want %v", ckpts, want)
	}
	if L := lookup(t, cacheClient(t, addrs, "reader"), append(p, toks...)); L != 96 {
		t.Fatalf("the cache holds %d tokens of the context, want 96", L)
	}
}

func TestResumeLoadsWhatAnotherWorkerCheckpointed(t *testing.T) {
	_, addrs := cacheTier(t)
	cfg := config.ForTests()
	p := longPrompt(40)
	_, f1, _ := startWith(t, "w1", cfg, cacheClient(t, addrs, "w1"), trace.NewMemory(), nil)
	f1.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: p, MaxTokens: 60})
	toks, ckpts := f1.streamCkpts("r1", 1, 1) // checkpoints cover 32, then 64 tokens
	if !slices.Equal(ckpts, []int32{32, 64}) {
		t.Fatalf("checkpoints %v", ckpts)
	}

	// Another worker takes the request over with 45 committed tokens: its context is
	// 85 tokens, of which the first 64 are cached.
	tr2 := trace.NewMemory()
	_, f2, _ := startWith(t, "w2", cfg, cacheClient(t, addrs, "w2"), tr2, nil)
	f2.send(&proto.Assign{ReqID: "r1", Epoch: 2, Prompt: p, Committed: toks[:45], MaxTokens: 60})
	if got := f2.stream("r1", 2, 46); !slices.Equal(got, toks[45:]) {
		t.Fatalf("resumed tokens differ from the uninterrupted run")
	}
	var resume *trace.Event
	for _, e := range tr2.Events() {
		if e.Kind == trace.KResume {
			resume = &e
		}
	}
	if resume == nil || resume.L != 64 || resume.Reprefill != 85-64 || resume.N != 85 {
		t.Fatalf("resume event %+v, want L=64, Reprefill=21, N=85", resume)
	}
	if k := cfg.CheckpointK + cache.B; resume.Reprefill > k {
		t.Fatalf("re-prefilled %d tokens, more than k + B = %d (P6)", resume.Reprefill, k)
	}
}

func TestPartialCheckpointIsNeverReported(t *testing.T) {
	nodes, addrs := cacheTier(t)
	nodes["cache0"].Kill() // with two of three nodes dead, no block reaches R = 2 copies
	nodes["cache1"].Kill()
	_, f, _ := startWith(t, "w1", config.ForTests(), cacheClient(t, addrs, "w1"), trace.NewMemory(), nil)
	p := longPrompt(40)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: p, MaxTokens: 40})
	toks, ckpts := f.streamCkpts("r1", 1, 1)
	if len(ckpts) != 0 {
		t.Fatalf("sent Checkpointed %v for blocks with one copy", ckpts)
	}
	if !slices.Equal(toks, ref(t, p, 40)) {
		t.Fatal("a failed checkpoint changed the output")
	}
}

func TestCheckpointHooks(t *testing.T) {
	_, addrs := cacheTier(t)
	var mu sync.Mutex
	var calls []string
	hooks := &Hooks{
		BeforeCheckpointPut: func(reqID string, epoch uint64, nTokens int) Action {
			mu.Lock()
			defer mu.Unlock()
			calls = append(calls, fmt.Sprintf("before %d", nTokens))
			return Continue
		},
		DuringCheckpoint: func(reqID string, epoch uint64, nTokens, done int) Action {
			mu.Lock()
			defer mu.Unlock()
			calls = append(calls, fmt.Sprintf("during %d/%d", done, nTokens))
			if done == 1 {
				return Crash // fail-stop with block 0 stored and block 1 not
			}
			return Continue
		},
	}
	_, f, tr := startWith(t, "w1", config.ForTests(), cacheClient(t, addrs, "w1"), trace.NewMemory(), hooks)
	p := longPrompt(40)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: p, MaxTokens: 10})
	f.expect("token 1", isToken("r1", 1))
	// Wait for the crash rather than a fixed time: on a loaded machine the block Put
	// and Kill can take longer than any fixed pause.
	for deadline := time.Now().Add(5 * time.Second); count(tr, trace.KWorkerCrash) == 0; {
		if time.Now().After(deadline) {
			t.Fatal("the hook's Crash did not kill the worker")
		}
		time.Sleep(5 * time.Millisecond)
	}
	f.quiet("a Checkpointed", 100*time.Millisecond, func(m msg) bool { _, ok := m.m.(*proto.Checkpointed); return ok })
	mu.Lock()
	got := slices.Clone(calls)
	mu.Unlock()
	if !slices.Equal(got, []string{"before 32", "during 1/32"}) {
		t.Fatalf("hook calls %v", got)
	}
	if n := count(tr, trace.KWorkerCrash); n != 1 {
		t.Fatalf("%d worker_crash events, want 1", n)
	}
	if L := lookup(t, cacheClient(t, addrs, "reader"), p); L != cache.B {
		t.Fatalf("the cache holds %d tokens, want exactly block 0", L)
	}
}

func TestCheckpointedIsResentWithHeartbeats(t *testing.T) {
	_, addrs := cacheTier(t)
	_, f, _ := startWith(t, "w1", config.ForTests(), cacheClient(t, addrs, "w1"), trace.NewMemory(), nil)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: longPrompt(32), MaxTokens: 5})
	isCkpt := func(m msg) bool { c, ok := m.m.(*proto.Checkpointed); return ok && c.NTokens == 32 }
	f.expect("Checkpointed", isCkpt)
	f.expect("Checkpointed again: nothing acks it, so heartbeats repeat it", isCkpt)
}
