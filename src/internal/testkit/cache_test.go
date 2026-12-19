package testkit

import (
	"context"
	"errors"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model/mock"
	"p3/internal/trace"
)

const modelID = "m"

// blocks returns the hashes and encoded blocks of the first n blocks of a fixed
// token sequence, each with a payload of size bytes.
func blocks(n, size int) (toks []int32, hashes []cache.Hash, blobs [][]byte) {
	toks = make([]int32, n*cache.B)
	for i := range toks {
		toks[i] = int32(i * 7 % 500)
	}
	hashes = cache.ChainHashes(modelID, toks)
	parent := cache.Root(modelID)
	for i, h := range hashes {
		hdr := cache.Header{Index: uint32(i), Hash: h, Parent: parent}
		copy(hdr.Tokens[:], toks[i*cache.B:])
		payload := make([]byte, size)
		payload[0] = byte(i)
		blobs = append(blobs, cache.EncodeBlock(hdr, payload))
		parent = h
	}
	return
}

func fastCfg() config.Config {
	cfg := config.ForTests()
	cfg.Timing.CachePutTimeout = 20 * time.Millisecond
	cfg.Timing.CacheGetTimeout = 20 * time.Millisecond
	return cfg
}

func count(tr *trace.Log, kind trace.Kind) int {
	n := 0
	for _, e := range tr.Events() {
		if e.Kind == kind {
			n++
		}
	}
	return n
}

func TestPutQuorumAndFallback(t *testing.T) {
	tr := trace.NewMemory()
	tier := NewCacheTier(5, 0, fastCfg(), tr)
	cl := tier.Client("w1")
	ctx := context.Background()
	_, hashes, blobs := blocks(1, 64)
	h, cands := hashes[0], tier.Candidates(hashes[0])
	if len(cands) != 3 {
		t.Fatalf("want R+F = 3 candidates, got %v", cands)
	}

	if err := cl.Put(ctx, h, blobs[0]); err != nil {
		t.Fatal(err)
	}
	if got := tier.Holders(h); !slices.Equal(got, sorted(cands[:2])) {
		t.Fatalf("a healthy Put goes to the first R candidates %v, got %v", cands[:2], got)
	}

	// One preferred replica down: the Put falls back to the third candidate.
	tier.Kill(cands[0])
	if err := cl.Put(ctx, h, blobs[0]); err != nil {
		t.Fatalf("one candidate down must still reach quorum: %v", err)
	}
	if got := tier.Holders(h); !slices.Equal(got, sorted(cands[1:])) {
		t.Fatalf("after fallback want %v, got %v", cands[1:], got)
	}

	// Two of three unreachable: partially replicated.
	undo := tier.DropPuts(cands[1])
	if err := cl.Put(ctx, h, blobs[0]); !errors.Is(err, ErrPartial) {
		t.Fatalf("want ErrPartial with one reachable candidate, got %v", err)
	}
	undo()

	// A lost confirmation still stores the block but does not count.
	tier.Restart(cands[0])
	undo = tier.DropPutResps(cands[0])
	tier.Kill(cands[2])
	if err := cl.Put(ctx, h, blobs[0]); !errors.Is(err, ErrPartial) {
		t.Fatalf("want ErrPartial when a confirmation is lost, got %v", err)
	}
	undo()
	if got := tier.Holders(h); !slices.Contains(got, cands[0]) {
		t.Fatalf("the node whose confirmation was lost should hold the block, got %v", got)
	}
}

func sorted(s []string) []string {
	out := slices.Clone(s)
	slices.Sort(out)
	return out
}

func TestLookupLongestStopsAtGapAndBadBlocks(t *testing.T) {
	tr := trace.NewMemory()
	tier := NewCacheTier(4, 0, fastCfg(), tr)
	cl := tier.Client("w1")
	ctx := context.Background()
	toks, hashes, blobs := blocks(6, 64)
	for i := range blobs {
		if err := cl.Put(ctx, hashes[i], blobs[i]); err != nil {
			t.Fatal(err)
		}
	}
	lookup := func() int {
		L, payloads, err := cl.LookupLongest(ctx, modelID, toks)
		if err != nil || len(payloads)*cache.B != L {
			t.Fatalf("LookupLongest: L=%d, %d payloads, err=%v", L, len(payloads), err)
		}
		return L
	}
	if L := lookup(); L != 6*cache.B {
		t.Fatalf("all cached: L=%d", L)
	}

	// Corrupt block 4 on every holder: the payload CRC no longer matches.
	for _, id := range tier.Holders(hashes[4]) {
		tier.Tamper(id, hashes[4], func(b []byte) []byte { b[len(b)-1] ^= 1; return b })
	}
	if L := lookup(); L != 4*cache.B {
		t.Fatalf("corrupted block 4: want L=%d, got %d", 4*cache.B, L)
	}

	// Replace block 2 with block 3's blob: right format, wrong block.
	for _, id := range tier.Holders(hashes[2]) {
		tier.Tamper(id, hashes[2], func([]byte) []byte { return blobs[3] })
	}
	if L := lookup(); L != 2*cache.B {
		t.Fatalf("misplaced block 2: want L=%d, got %d", 2*cache.B, L)
	}

	// Lose block 1 entirely: later blocks exist, but the prefix stops at the gap.
	for _, id := range tier.Holders(hashes[1]) {
		tier.Kill(id)
	}
	if L := lookup(); L > cache.B {
		t.Fatalf("block 1 lost: want L <= %d, got %d", cache.B, L)
	}
}

func TestSlowNodesTimeOutAndAreTraced(t *testing.T) {
	tr := trace.NewMemory()
	cfg := fastCfg()
	tier := NewCacheTier(3, 0, cfg, tr)
	cl := tier.Client("w1")
	ctx := context.Background()
	toks, hashes, blobs := blocks(2, 64)
	for i := range blobs {
		if err := cl.Put(ctx, hashes[i], blobs[i]); err != nil {
			t.Fatal(err)
		}
	}
	for _, id := range tier.Nodes() {
		tier.Slow(id, time.Second)
	}
	start := time.Now()
	L, _, err := cl.LookupLongest(ctx, modelID, toks)
	if err != nil || L != 0 {
		t.Fatalf("all nodes slow: L=%d err=%v", L, err)
	}
	if d := time.Since(start); d > 10*cfg.Timing.CacheGetTimeout {
		t.Fatalf("lookup took %v; it must cost about one Get timeout (%v)", d, cfg.Timing.CacheGetTimeout)
	}
	if n := count(tr, trace.KCacheTimeout); n != 2 {
		t.Fatalf("want one cache_timeout per block, got %d", n)
	}
}

func TestLRUEvictionByBytes(t *testing.T) {
	tr := trace.NewMemory()
	_, hashes, blobs := blocks(4, 100)
	cfg := fastCfg()
	cfg.R, cfg.F = 1, 0 // one copy per block, on one node
	tier := NewCacheTier(1, int64(2*len(blobs[0])), cfg, tr)
	cl := tier.Client("w1")
	ctx := context.Background()
	for i := range 3 {
		if err := cl.Put(ctx, hashes[i], blobs[i]); err != nil {
			t.Fatal(err)
		}
	}
	if len(tier.Holders(hashes[0])) != 0 || len(tier.Holders(hashes[2])) != 1 {
		t.Fatal("the least recently used block should have been evicted")
	}
	// Touch block 1, then add block 3: block 2 is now the least recently used.
	if b, _ := cl.Get(ctx, hashes[1]); b == nil {
		t.Fatal("block 1 should still be cached")
	}
	if err := cl.Put(ctx, hashes[3], blobs[3]); err != nil {
		t.Fatal(err)
	}
	if len(tier.Holders(hashes[2])) != 0 || len(tier.Holders(hashes[1])) != 1 {
		t.Fatal("a Get must refresh a block's recency")
	}
	if count(tr, trace.KCacheEvict) != 2 || count(tr, trace.KCachePut) != 4 {
		t.Fatalf("want 4 cache_put and 2 cache_evict events, got %d and %d", count(tr, trace.KCachePut), count(tr, trace.KCacheEvict))
	}
}

// TestCrashResumesFromCache is the end-to-end path: a worker checkpoints, crashes,
// and its replacement loads the cached blocks and re-prefills only the tail.
func TestCrashResumesFromCache(t *testing.T) {
	var crashed atomic.Bool
	cfg := fastCfg()
	cfg.CheckpointK = cache.B
	c := Start(t, Options{
		Seed: 1, Workers: 2, Config: cfg, CacheNodes: 4,
		Mock: &mock.Config{EOSProb: -1, DecodePerToken: time.Millisecond},
		AfterToken: func(_ *Cluster, _, _ string, _ uint64, idx int32) bool {
			return idx == 70 && !crashed.Swap(true)
		},
	})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	prompt := make([]int32, 40)
	for i := range prompt {
		prompt[i] = int32(i)
	}
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r", Prompt: prompt, MaxTokens: 100})
	if err != nil {
		t.Fatal(err)
	}
	got, err := Collect(ctx, s)
	if err != nil || !slices.Equal(got, c.RefOf(prompt, 100)) {
		t.Fatalf("stream: err=%v, %d tokens", err, len(got))
	}
	c.Check()

	var resumes []trace.Event
	for _, e := range c.Trace.Events() {
		if e.Kind == trace.KResume {
			resumes = append(resumes, e)
		}
	}
	if len(resumes) != 2 {
		t.Fatalf("want 2 resume events (first assignment and failover), got %d", len(resumes))
	}
	first, second := resumes[0], resumes[1]
	if first.L != 0 || first.Reprefill != len(prompt) {
		t.Fatalf("first assignment has nothing cached: %+v", first)
	}
	// The crash was at token 70, so the context is 40 + 69 = 109 tokens. Checkpoints
	// ran every 16 tokens, so all but the tail must come from the cache.
	if second.N != 109 || second.L < 96 || second.Reprefill > cfg.CheckpointK+cache.B {
		t.Fatalf("failover should load the cached prefix: %+v", second)
	}
	if count(c.Trace, trace.KCheckpointAck) == 0 {
		t.Fatal("the router never recorded an acknowledged checkpoint")
	}
}
