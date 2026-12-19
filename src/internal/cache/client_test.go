// Tests of the cache client against real cache nodes on localhost TCP, with injected
// faults: Put's sloppy quorum, verified Gets, and LookupLongest's order and timeouts.

package cache

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/config"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// tier is a set of cache nodes on localhost TCP, sharing one fault injector.
type tier struct {
	nodes map[string]*Node
	addrs map[string]string
	inj   *transport.Injector
}

func newTier(t *testing.T, n int) *tier {
	t.Helper()
	tt := &tier{nodes: map[string]*Node{}, addrs: map[string]string{}, inj: transport.NewInjector(1)}
	for i := range n {
		id := fmt.Sprintf("cache%d", i)
		ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: id, Injector: tt.inj})
		if err != nil {
			t.Fatal(err)
		}
		node, err := NewNode(NodeConfig{ID: id}, ln, trace.NewMemory())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(node.Kill)
		tt.nodes[id], tt.addrs[id] = node, ln.Addr()
	}
	return tt
}

// testConfig is config.ForTests with cache timeouts long enough that a busy machine
// never turns a hit into a miss. A test that waits a timeout out sets a shorter one.
func testConfig() config.Config {
	cfg := config.ForTests()
	cfg.Timing.CacheGetTimeout = time.Second
	cfg.Timing.CachePutTimeout = time.Second
	return cfg
}

// client is a client of tt on node "w1" with testConfig's timeouts and no trace.
func (tt *tier) client(t *testing.T) *client {
	t.Helper()
	return tt.clientWith(t, "w1", testConfig(), nil)
}

// clientWith is a client of tt with a node name, config and trace of the caller's choosing.
func (tt *tier) clientWith(t *testing.T, node string, cfg config.Config, tr *trace.Log) *client {
	t.Helper()
	cc, err := NewClient(ClientConfig{Nodes: tt.addrs, Config: cfg, Transport: transport.Config{Node: node, Injector: tt.inj}}, tr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cc.(*client).Close() })
	return cc.(*client)
}

// candidates lists the nodes a block may live on, in ring order.
func (c *client) candidates(h Hash) []string {
	return c.ring.Candidates(Name(h), c.cfg.Config.R+c.cfg.Config.F)
}

// holders lists the nodes that store name.
func (tt *tier) holders(name string) []string {
	var out []string
	for id, n := range tt.nodes {
		if _, ok := n.get(name); ok {
			out = append(out, id)
		}
	}
	slices.Sort(out)
	return out
}

// chain builds the blocks of toks the way a worker does: hashes, headers, payloads.
func chain(modelID string, toks []int32) (hashes []Hash, blobs [][]byte) {
	hashes = ChainHashes(modelID, toks)
	parent := Root(modelID)
	for j, h := range hashes {
		hdr := Header{Index: uint32(j), Hash: h, Parent: parent, Tokens: [B]int32(toks[j*B:])}
		blobs = append(blobs, EncodeBlock(hdr, bytes.Repeat([]byte{byte(j + 1)}, 64)))
		parent = h
	}
	return hashes, blobs
}

func seqToks(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(i * 7 % 500)
	}
	return out
}

func ctx5s(t *testing.T) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	t.Cleanup(cancel)
	return ctx
}

// With fewer than R nodes no Put could ever be confirmed, so the tier is refused.
func TestNewClientNeedsRNodes(t *testing.T) {
	one := map[string]string{"cache0": "127.0.0.1:7100"}
	if _, err := NewClient(ClientConfig{Nodes: one, Config: config.ForTests()}, nil); err == nil {
		t.Fatalf("NewClient accepted 1 node with R=%d", config.ForTests().R)
	}
}

func TestPutConfirmsOnTheFirstRCandidates(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.client(t)
	hs, blobs := chain("m", seqToks(B))
	if err := c.Put(ctx5s(t), hs[0], blobs[0]); err != nil {
		t.Fatal(err)
	}
	cands := c.candidates(hs[0])
	want := slices.Sorted(slices.Values(cands[:2]))
	if got := tt.holders(Name(hs[0])); !slices.Equal(got, want) {
		t.Fatalf("stored on %v, want the first two candidates %v", got, want)
	}
	if got, err := c.Get(ctx5s(t), hs[0]); err != nil || !bytes.Equal(got, blobs[0]) {
		t.Fatalf("Get = %d bytes, %v", len(got), err)
	}
}

func TestPutFallsBackPastADeadNode(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.client(t)
	hs, blobs := chain("m", seqToks(B))
	cands := c.candidates(hs[0])
	tt.nodes[cands[0]].Kill()
	if err := c.Put(ctx5s(t), hs[0], blobs[0]); err != nil {
		t.Fatalf("one dead replica must not fail the Put: %v", err)
	}
	want := slices.Sorted(slices.Values(cands[1:]))
	if got := tt.holders(Name(hs[0])); !slices.Equal(got, want) {
		t.Fatalf("stored on %v, want the live candidates %v", got, want)
	}
}

// A node that used up its retries is tried once per Put until it answers again. A
// checkpoint has tens of blocks, and each would wait for the dead node otherwise.
func TestASilentNodeGetsOneAttemptPerPutUntilItAnswers(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.clientWith(t, "w1", config.ForTests(), nil) // short Put timeouts: the test waits them out
	var hs []Hash
	var blobs [][]byte
	allHs, allBlobs := chain("m", seqToks(40*B))
	for j, h := range allHs {
		if slices.Contains(c.candidates(h)[:2], "cache0") {
			hs, blobs = append(hs, h), append(blobs, allBlobs[j])
		}
	}
	if len(hs) < 6 {
		t.Fatalf("only %d of 40 blocks prefer cache0", len(hs))
	}
	var attempts atomic.Int32
	silence := func() (remove func()) {
		return tt.inj.DropIf(transport.Link{From: "w1", To: "cache0"}, func(m proto.Message) bool {
			if _, ok := m.(*proto.Put); ok {
				attempts.Add(1)
				return true
			}
			return false
		})
	}
	put := func(j, want int) {
		t.Helper()
		attempts.Store(0)
		if err := c.Put(ctx5s(t), hs[j], blobs[j]); err != nil {
			t.Fatalf("block %d: one silent node must not fail the Put: %v", j, err)
		}
		if got := int(attempts.Load()); got != want {
			t.Fatalf("block %d: %d attempts on the silent node, want %d", j, got, want)
		}
	}
	retries := config.ForTests().Timing.CachePutRetries
	remove := silence()
	put(0, retries)
	put(1, 1)
	put(2, 1)
	remove()
	put(3, 0) // answered: stored on cache0 again
	if got := tt.holders(Name(hs[3])); !slices.Contains(got, "cache0") {
		t.Fatalf("stored on %v, want cache0 used again at once", got)
	}
	silence()
	put(4, retries)
	put(5, 1)
}

func TestPutFailsWhenOnlyOneNodeConfirms(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.clientWith(t, "w1", config.ForTests(), nil) // short Put timeouts: the test waits them out
	hs, blobs := chain("m", seqToks(B))
	cands := c.candidates(hs[0])
	isPut := func(m proto.Message) bool { _, ok := m.(*proto.Put); return ok }
	for _, node := range cands[:2] { // blackhole Puts to both preferred replicas
		tt.inj.DropIf(transport.Link{From: "w1", To: node}, isPut)
	}
	start := time.Now()
	err := c.Put(ctx5s(t), hs[0], blobs[0])
	if !errors.Is(err, ErrPartial) {
		t.Fatalf("got %v, want ErrPartial", err)
	}
	if got := tt.holders(Name(hs[0])); !slices.Equal(got, []string{cands[2]}) {
		t.Fatalf("stored on %v, want only the fallback %s", got, cands[2])
	}
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("took %v; retries must be bounded by their timeouts", d)
	}
}

func TestGetSkipsAWrongBlockUnderTheSameName(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.client(t)
	hs, blobs := chain("m", seqToks(B))
	_, other := chain("m", seqToks(2 * B)[B:]) // a different block
	cands := c.candidates(hs[0])
	tt.nodes[cands[0]].put(Name(hs[0]), other[0]) // what a name collision looks like
	if got, _ := c.Get(ctx5s(t), hs[0]); got != nil {
		t.Fatal("Get returned a block whose header hash is not the one asked for")
	}
	tt.nodes[cands[1]].put(Name(hs[0]), blobs[0])
	if got, _ := c.Get(ctx5s(t), hs[0]); !bytes.Equal(got, blobs[0]) {
		t.Fatal("Get must skip the wrong copy and return the right one")
	}
}

func TestLookupLongestReturnsTheContiguousPrefix(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.client(t)
	toks := seqToks(4*B + 5) // four full blocks and a partial one
	hs, blobs := chain("m", toks)
	for _, j := range []int{0, 1, 3} { // block 2 is missing
		if err := c.Put(ctx5s(t), hs[j], blobs[j]); err != nil {
			t.Fatal(err)
		}
	}
	L, payloads, err := c.LookupLongest(ctx5s(t), "m", toks)
	if err != nil || L != 2*B || len(payloads) != 2 {
		t.Fatalf("got L=%d with %d payloads (%v), want 2 blocks: block 3 is useless without block 2", L, len(payloads), err)
	}
	for j, p := range payloads {
		if _, want, _ := ParseHeader(blobs[j]); !bytes.Equal(p, want) {
			t.Fatalf("payload %d differs from what was stored", j)
		}
	}
	c.Put(ctx5s(t), hs[2], blobs[2])
	if L, _, _ := c.LookupLongest(ctx5s(t), "m", toks); L != 4*B {
		t.Fatalf("got L=%d, want %d (the partial block is never cached)", L, 4*B)
	}
	if L, _, _ := c.LookupLongest(ctx5s(t), "other-model", toks); L != 0 {
		t.Fatalf("another model's lookup found %d tokens", L)
	}
}

func TestLookupLongestTreatsASlowTierAsAMiss(t *testing.T) {
	tt := newTier(t, 3)
	cfg := testConfig()
	cfg.Timing.CacheGetTimeout = 100 * time.Millisecond
	c := tt.clientWith(t, "w1", cfg, nil)
	toks := seqToks(B)
	hs, blobs := chain("m", toks)
	if err := c.Put(ctx5s(t), hs[0], blobs[0]); err != nil {
		t.Fatal(err)
	}
	const delay = 2 * time.Second // far longer than the Get timeout
	tt.inj.Set(transport.Link{From: "w1", To: "cache*"}, transport.Faults{Delay: delay})
	start := time.Now()
	L, _, err := c.LookupLongest(ctx5s(t), "m", toks)
	if err != nil || L != 0 {
		t.Fatalf("got L=%d (%v), want a miss", L, err)
	}
	if d := time.Since(start); d > delay/2 {
		t.Fatalf("took %v; a slow tier must cost one Get timeout (%v), not the tier's delay", d, cfg.Timing.CacheGetTimeout)
	}
}

func TestTimedOutLookupIsTraced(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(2 * B)
	hs, blobs := chain("m", toks)
	if err := tt.client(t).Put(ctx5s(t), hs[0], blobs[0]); err != nil {
		t.Fatal(err)
	}
	tr := trace.NewMemory()
	cc := tt.clientWith(t, "w2", config.ForTests(), tr) // a 100 ms Get timeout
	tt.inj.Set(transport.Link{From: "cache*", To: "w2"}, transport.Faults{Delay: 500 * time.Millisecond})
	if L, _, _ := cc.LookupLongest(ctx5s(t), "m", toks); L != 0 {
		t.Fatalf("got L=%d through a tier slower than the Get timeout", L)
	}
	var got []trace.Event
	for _, e := range tr.Events() {
		if e.Kind == trace.KCacheTimeout {
			got = append(got, e)
		}
	}
	// The lookup stops at block 0, so exactly one block timed out.
	if len(got) != 1 || got[0].Node != "w2" || got[0].Hash != hs[0].String() {
		t.Fatalf("want one cache_timeout for block 0 logged by w2, got %+v", got)
	}
}

// traced is a client of tt on node "w2" with a trace, and its cache_timeout hashes. A
// timeout is traced before the lookup returns, so the list is complete by then.
func (tt *tier) traced(t *testing.T) (c *client, timeouts func() []string) {
	t.Helper()
	tr := trace.NewMemory()
	return tt.clientWith(t, "w2", testConfig(), tr), func() (out []string) {
		for _, e := range tr.Events() {
			if e.Kind == trace.KCacheTimeout {
				out = append(out, e.Hash)
			}
		}
		return out
	}
}

// putAll stores every block of toks except those in skip.
func (tt *tier) putAll(t *testing.T, toks []int32, skip ...int) (hs []Hash, blobs [][]byte) {
	t.Helper()
	c := tt.client(t)
	hs, blobs = chain("m", toks)
	for j := range hs {
		if slices.Contains(skip, j) {
			continue
		}
		if err := c.Put(ctx5s(t), hs[j], blobs[j]); err != nil {
			t.Fatal(err)
		}
	}
	return hs, blobs
}

// Responses arrive in random order, and the payloads still come back in block order.
func TestLookupKeepsBlockOrderWhenResponsesAreReordered(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(12 * B)
	_, blobs := tt.putAll(t, toks)
	c, timeouts := tt.traced(t)
	tt.inj.Set(transport.Link{From: "cache*", To: "w2"}, transport.Faults{Jitter: 30 * time.Millisecond})
	L, payloads, err := c.LookupLongest(ctx5s(t), "m", toks)
	if err != nil || L != 12*B || len(payloads) != 12 {
		t.Fatalf("got L=%d with %d payloads (%v), want all 12 blocks", L, len(payloads), err)
	}
	for j, p := range payloads {
		if _, want, _ := ParseHeader(blobs[j]); !bytes.Equal(p, want) {
			t.Fatalf("payload %d is not block %d's", j, j)
		}
	}
	if got := timeouts(); len(got) != 0 {
		t.Fatalf("cache_timeout for %v, want none", got)
	}
}

// Block 1 is missing and the blocks after it are cached. A corrupt or unanswered
// block after the gap must not matter: one by one, it would never have been asked for.
func TestNothingPastTheGapCounts(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(8 * B)
	hs, _ := tt.putAll(t, toks, 1)
	c, timeouts := tt.traced(t)
	tt.inj.DropIf(transport.Link{From: "w2", To: "cache*"}, func(m proto.Message) bool {
		g, ok := m.(*proto.Get)
		return ok && (g.Name == Name(hs[2]) || g.Name == Name(hs[3])) // these would time out
	})
	start := time.Now()
	L, payloads, err := c.LookupLongest(ctx5s(t), "m", toks)
	d := time.Since(start)
	if err != nil || L != B || len(payloads) != 1 {
		t.Fatalf("got L=%d with %d payloads (%v), want only block 0", L, len(payloads), err)
	}
	if limit := testConfig().Timing.CacheGetTimeout / 2; d > limit {
		t.Fatalf("took %v: the lookup must not wait for blocks past the gap", d)
	}
	if got := timeouts(); len(got) != 0 {
		t.Fatalf("cache_timeout for %v, want none: the gap is a plain miss", got)
	}
}

// A block inside the window times out: the lookup stops there and traces only it.
func TestTimedOutBlockInsideTheWindowStopsTheLookup(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(10 * B)
	hs, _ := tt.putAll(t, toks)
	c, timeouts := tt.traced(t)
	tt.inj.DropIf(transport.Link{From: "w2", To: "cache*"}, func(m proto.Message) bool {
		g, ok := m.(*proto.Get)
		return ok && (g.Name == Name(hs[5]) || g.Name == Name(hs[6]))
	})
	L, _, err := c.LookupLongest(ctx5s(t), "m", toks)
	if err != nil || L != 5*B {
		t.Fatalf("got L=%d (%v), want the 5 blocks before the one that timed out", L, err)
	}
	if got := timeouts(); !slices.Equal(got, []string{hs[5].String()}) {
		t.Fatalf("cache_timeout for %v, want only block 5", got)
	}
}

// A block's Get timeout counts from when it is the next one needed, as if blocks were
// asked for one by one: waiting for the blocks before it never uses it up.
func TestFetchingAheadUsesUpNoTimeout(t *testing.T) {
	const step = 300 * time.Millisecond
	toks := seqToks(4 * B)
	hs, blobs := chain("m", toks)
	ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: "cache0"})
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	serve := func(conn transport.Conn) { // answers a Get for block j after (j+1)*step
		for {
			m, err := conn.Recv(context.Background())
			if err != nil {
				return
			}
			g := m.(*proto.Get)
			j := slices.IndexFunc(hs, func(h Hash) bool { return Name(h) == g.Name })
			time.AfterFunc(time.Duration(j+1)*step, func() {
				conn.Send(&proto.GetResp{RPCID: g.RPCID, Found: true, Blob: blobs[j]})
			})
		}
	}
	go func() {
		for {
			conn, err := ln.Accept(context.Background())
			if err != nil {
				return
			}
			go serve(conn)
		}
	}()
	cfg := config.ForTests()
	cfg.Timing.CacheGetTimeout = 3 * step // block 3 arrives after 4 steps: too late if its timeout started at once
	nodes := map[string]string{"cache0": ln.Addr(), "cache1": ln.Addr(), "cache2": ln.Addr()}
	cc, err := NewClient(ClientConfig{Nodes: nodes, Config: cfg, Transport: transport.Config{Node: "w1"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cc.(*client).Close()
	if L, _, err := cc.LookupLongest(ctx5s(t), "m", toks); err != nil || L != 4*B {
		t.Fatalf("got L=%d (%v), want all 4 blocks: each arrives %v after the one before it", L, err, step)
	}
}

// A silent tier is asked for at most lookahead blocks, and costs one Get timeout.
func TestLookaheadIsBounded(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(20 * B)
	hs, _ := tt.putAll(t, toks)
	c, timeouts := tt.traced(t)
	var mu sync.Mutex
	asked := map[string]bool{}
	tt.inj.DropIf(transport.Link{From: "w2", To: "cache*"}, func(m proto.Message) bool {
		if g, ok := m.(*proto.Get); ok {
			mu.Lock()
			defer mu.Unlock()
			asked[g.Name] = true
			return true
		}
		return false
	})
	start := time.Now()
	if L, _, err := c.LookupLongest(ctx5s(t), "m", toks); err != nil || L != 0 {
		t.Fatalf("got L=%d (%v), want a miss", L, err)
	}
	if d, limit := time.Since(start), 3*testConfig().Timing.CacheGetTimeout; d > limit {
		t.Fatalf("took %v, want about one Get timeout (at most %v)", d, limit)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(asked) == 0 || len(asked) > lookahead {
		t.Fatalf("asked for %d blocks at once, want 1 to %d", len(asked), lookahead)
	}
	if got := timeouts(); !slices.Equal(got, []string{hs[0].String()}) {
		t.Fatalf("cache_timeout for %v, want only block 0", got)
	}
}

// A cancelled lookup (a fenced session) returns at once, times nothing out, and
// leaves no goroutine behind.
func TestCancelledLookupStops(t *testing.T) {
	tt := newTier(t, 3)
	toks := seqToks(20 * B)
	tt.putAll(t, toks)
	c, timeouts := tt.traced(t)
	if L, _, _ := c.LookupLongest(ctx5s(t), "m", toks); L != 20*B { // dials every node
		t.Fatalf("got L=%d before any fault", L)
	}
	before := runtime.NumGoroutine()
	tt.inj.Set(transport.Link{From: "cache*", To: "w2"}, transport.Faults{Drop: 1})
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(20*time.Millisecond, cancel)
	start := time.Now()
	_, _, err := c.LookupLongest(ctx, "m", toks)
	if d := time.Since(start); !errors.Is(err, context.Canceled) || d > testConfig().Timing.CacheGetTimeout/2 {
		t.Fatalf("got %v after %v, want Canceled well before the Get timeout", err, d)
	}
	for i := 0; runtime.NumGoroutine() > before; i++ {
		if i == 300 {
			t.Fatalf("%d goroutines, %d before the cancelled lookup", runtime.NumGoroutine(), before)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if got := timeouts(); len(got) != 0 {
		t.Fatalf("cache_timeout for %v, want none", got)
	}
}

func TestNetworkDeadlinesCountAsTimeouts(t *testing.T) {
	dialTimeout := &net.OpError{Op: "dial", Net: "tcp", Err: os.ErrDeadlineExceeded}
	for _, err := range []error{context.DeadlineExceeded, os.ErrDeadlineExceeded, dialTimeout} {
		if !isTimeout(err) {
			t.Errorf("%v must count as a timeout", err)
		}
	}
	for _, err := range []error{errConnLost, errors.New("connection refused"), context.Canceled} {
		if isTimeout(err) {
			t.Errorf("%v must not count as a timeout", err)
		}
	}
}

func TestRedialsAfterTheConnectionDies(t *testing.T) {
	tt := newTier(t, 3)
	c := tt.client(t)
	hs, blobs := chain("m", seqToks(B))
	if err := c.Put(ctx5s(t), hs[0], blobs[0]); err != nil {
		t.Fatal(err)
	}
	tt.inj.KillConns("w1")
	if got, _ := c.Get(ctx5s(t), hs[0]); got == nil {
		// The first Get may race the dying connections; the next one must redial.
		if got, _ = c.Get(ctx5s(t), hs[0]); got == nil {
			t.Fatal("the client did not redial")
		}
	}
}
