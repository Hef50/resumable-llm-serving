// node.go is the cache node server: an in-memory block store that serves Put and Get,
// evicts by LRU, and loses everything when it is killed.

package cache

import (
	"container/list"
	"context"
	"slices"
	"sync"

	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// NodeConfig configures one cache node.
type NodeConfig struct {
	ID            string // node name, e.g. "cache0"
	CapacityBytes int64  // LRU bound on stored blob bytes; 0 = unbounded
}

// Node serves Put and Get from memory. Puts are immutable and first-writer-wins. It
// evicts LRU by bytes and emits cache_put, cache_evict and cache_crash. Task 2.1
// (Haresh).
//
// The node never interprets a blob beyond reading its header for the trace: the
// client verifies every block it gets back, so a node only has to store bytes and
// hand them back unchanged.
type Node struct {
	cfg    NodeConfig
	ln     transport.Listener
	tr     *trace.Log
	ctx    context.Context // cancelled by Kill
	cancel context.CancelFunc

	mu    sync.Mutex
	conns map[transport.Conn]bool
	items map[string]*list.Element // by name; each value is an *entry
	lru   *list.List               // front = most recently used
	bytes int64                    // sum of stored blob sizes
}

type entry struct {
	name string
	hash string // the header's full hash, for the trace (the name may be truncated)
	blob []byte
}

// NewNode starts serving on l and returns immediately.
func NewNode(cfg NodeConfig, l transport.Listener, tr *trace.Log) (*Node, error) {
	ctx, cancel := context.WithCancel(context.Background())
	n := &Node{
		cfg: cfg, ln: l, tr: tr, ctx: ctx, cancel: cancel,
		conns: map[transport.Conn]bool{}, items: map[string]*list.Element{}, lru: list.New(),
	}
	go n.acceptLoop()
	return n, nil
}

// Kill is a fail-stop crash: it closes the listener and all connections and drops
// every block. A restart is a fresh NewNode, which comes back empty.
func (n *Node) Kill() {
	n.mu.Lock()
	if n.ctx.Err() != nil {
		n.mu.Unlock()
		return
	}
	n.cancel()
	conns := n.conns
	n.conns = map[transport.Conn]bool{}
	clear(n.items)
	n.lru.Init()
	n.bytes = 0
	// Logged under the lock, like cache_put: no Get can miss a block before the trace
	// says the node crashed (the checker's P6 relies on that order).
	n.emit(trace.Event{Kind: trace.KCacheCrash})
	n.mu.Unlock()
	n.ln.Close()
	for c := range conns {
		c.Close()
	}
}

func (n *Node) emit(e trace.Event) {
	e.Node = n.cfg.ID
	n.tr.Emit(e)
}

func (n *Node) acceptLoop() {
	for {
		c, err := n.ln.Accept(n.ctx)
		if err != nil {
			return // killed, or the listener closed
		}
		n.mu.Lock()
		if n.ctx.Err() != nil {
			n.mu.Unlock()
			c.Close()
			return
		}
		n.conns[c] = true
		n.mu.Unlock()
		go n.serve(c)
	}
}

// serve answers one client connection until it fails. Every request carries an RPCID
// that the response echoes, so the client can match responses to requests even when
// the injector duplicates or reorders them.
func (n *Node) serve(c transport.Conn) {
	defer func() {
		n.mu.Lock()
		delete(n.conns, c)
		n.mu.Unlock()
		c.Close()
	}()
	for {
		m, err := c.Recv(n.ctx)
		if err != nil {
			return
		}
		switch m := m.(type) {
		case *proto.Put:
			c.Send(&proto.PutResp{RPCID: m.RPCID, OK: n.put(m.Name, m.Blob)})
		case *proto.Get:
			blob, found := n.get(m.Name)
			c.Send(&proto.GetResp{RPCID: m.RPCID, Found: found, Blob: blob})
		}
	}
}

// put stores blob under name unless the name is already stored (first writer wins;
// a repeat Put is confirmed without replacing anything). It returns false only for a
// blob larger than the whole capacity, or after Kill. The stored blob is not compared
// with the new one: a name is the block's full hash, so the same name means the same
// block, and every read is verified anyway (which is what the collide build tests).
func (n *Node) put(name string, blob []byte) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.ctx.Err() != nil {
		return false
	}
	if el := n.items[name]; el != nil {
		n.lru.MoveToFront(el)
		return true
	}
	size := int64(len(blob))
	if n.cfg.CapacityBytes > 0 && size > n.cfg.CapacityBytes {
		return false
	}
	e := &entry{name: name, hash: name, blob: blob}
	ev := trace.Event{Kind: trace.KCachePut}
	if h, _, err := ParseHeader(blob); err == nil {
		e.hash = h.Hash.String()
		ev.Tokens = slices.Clone(h.Tokens[:])
	}
	ev.Hash = e.hash
	n.items[name] = n.lru.PushFront(e)
	n.bytes += size
	n.emit(ev)
	for n.cfg.CapacityBytes > 0 && n.bytes > n.cfg.CapacityBytes {
		old := n.lru.Remove(n.lru.Back()).(*entry) // never the new entry: it alone fits
		delete(n.items, old.name)
		n.bytes -= int64(len(old.blob))
		n.emit(trace.Event{Kind: trace.KCacheEvict, Hash: old.hash})
	}
	return true
}

// get returns the blob stored under name and marks it recently used. The blob is
// shared, never copied: stored blobs are immutable.
func (n *Node) get(name string) ([]byte, bool) {
	n.mu.Lock()
	defer n.mu.Unlock()
	el := n.items[name]
	if el == nil {
		return nil, false
	}
	n.lru.MoveToFront(el)
	return el.Value.(*entry).blob, true
}
