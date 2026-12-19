// Tests of the cache node: first writer wins, LRU eviction by bytes, serving over TCP,
// and Kill.

package cache

import (
	"bytes"
	"context"
	"testing"
	"time"

	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// testBlob builds a valid block whose header starts with first, with a payload of
// size bytes.
func testBlob(first int32, size int) []byte {
	var h Header
	for i := range h.Tokens {
		h.Tokens[i] = first + int32(i)
	}
	h.Hash = next(Root("m"), h.Tokens[:])
	return EncodeBlock(h, bytes.Repeat([]byte{byte(first)}, size))
}

func newTestNode(t *testing.T, capacity int64) (*Node, *trace.Log) {
	t.Helper()
	tr := trace.NewMemory()
	ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: "cache0"})
	if err != nil {
		t.Fatal(err)
	}
	n, err := NewNode(NodeConfig{ID: "cache0", CapacityBytes: capacity}, ln, tr)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(n.Kill)
	return n, tr
}

func kinds(tr *trace.Log, k trace.Kind) []trace.Event {
	var out []trace.Event
	for _, e := range tr.Events() {
		if e.Kind == k {
			out = append(out, e)
		}
	}
	return out
}

func TestPutIsFirstWriterWins(t *testing.T) {
	n, tr := newTestNode(t, 0)
	a, b := testBlob(1, 10), testBlob(2, 10)
	if !n.put("x", a) || !n.put("x", b) {
		t.Fatal("both Puts must be confirmed")
	}
	if got, ok := n.get("x"); !ok || !bytes.Equal(got, a) {
		t.Fatal("the second Put replaced the first")
	}
	puts := kinds(tr, trace.KCachePut)
	if len(puts) != 1 || puts[0].Node != "cache0" || puts[0].Tokens[0] != 1 || puts[0].Hash == "x" {
		t.Fatalf("want one cache_put with the header's hash and tokens, got %+v", puts)
	}
	if _, ok := n.get("missing"); ok {
		t.Fatal("found a name that was never stored")
	}
}

func TestEvictsLeastRecentlyUsedByBytes(t *testing.T) {
	size := len(testBlob(0, 100))
	n, tr := newTestNode(t, int64(3*size)) // room for exactly three blobs
	for i, name := range []string{"a", "b", "c"} {
		n.put(name, testBlob(int32(i), 100))
	}
	n.get("a") // now b is the least recently used
	n.put("d", testBlob(3, 100))
	for name, want := range map[string]bool{"a": true, "b": false, "c": true, "d": true} {
		if _, ok := n.get(name); ok != want {
			t.Errorf("%s stored = %v, want %v", name, ok, want)
		}
	}
	if ev := kinds(tr, trace.KCacheEvict); len(ev) != 1 {
		t.Fatalf("want one cache_evict, got %d", len(ev))
	}
	if n.put("huge", testBlob(9, 4*size)) {
		t.Fatal("a blob larger than the whole capacity must be refused")
	}
}

func TestServesPutAndGetOverTCPAndKillEmptiesIt(t *testing.T) {
	n, tr := newTestNode(t, 0)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, err := transport.Dial(ctx, n.ln.Addr(), transport.Config{Node: "w1"})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	blob := testBlob(5, 50)
	c.Send(&proto.Put{RPCID: 7, Name: "x", Blob: blob})
	c.Send(&proto.Get{RPCID: 8, Name: "x"})
	c.Send(&proto.Get{RPCID: 9, Name: "y"})
	for _, want := range []proto.Message{
		&proto.PutResp{RPCID: 7, OK: true},
		&proto.GetResp{RPCID: 8, Found: true, Blob: blob},
		&proto.GetResp{RPCID: 9},
	} {
		m, err := c.Recv(ctx)
		if err != nil {
			t.Fatal(err)
		}
		switch got := m.(type) {
		case *proto.PutResp:
			if *got != *want.(*proto.PutResp) {
				t.Fatalf("got %+v, want %+v", got, want)
			}
		case *proto.GetResp:
			w := want.(*proto.GetResp)
			if got.RPCID != w.RPCID || got.Found != w.Found || !bytes.Equal(got.Blob, w.Blob) {
				t.Fatalf("got %+v, want %+v", got, want)
			}
		}
	}
	n.Kill()
	n.Kill() // idempotent
	if _, err := c.Recv(ctx); err == nil {
		t.Fatal("the connection survived Kill")
	}
	if _, ok := n.get("x"); ok {
		t.Fatal("a killed node still holds blocks")
	}
	if len(kinds(tr, trace.KCacheCrash)) != 1 {
		t.Fatal("want exactly one cache_crash")
	}
}
