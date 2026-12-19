package testkit

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/trace"
)

// CacheTier is an in-memory stand-in for the cache tier (tasks 2.1–2.2, Haresh), so
// the checker, the router's checkpoint handling and the cache-fault tests can run
// before the real nodes and client exist. It keeps the frozen contract of
// cache.Client (plan §2.3): immutable first-writer-wins blocks stored under
// cache.Name, LRU eviction by bytes, a sloppy-quorum Put over R+F candidates, Gets
// to every candidate, and a contiguous verified LookupLongest. It emits the same
// trace events the real tier must emit.
//
// It is not the real tier: there is no network. A node that is down fails at once,
// and a node that drops a message costs the caller one timeout (the real client
// retries CachePutRetries times first).
type CacheTier struct {
	cfg config.Config
	tr  *trace.Log

	// SkipVerify makes clients hand back whatever a node returns without checking
	// it. It is a deliberate bug, for tests that show the checker catches P3.
	SkipVerify atomic.Bool

	mu    sync.Mutex
	ids   []string
	nodes map[string]*cacheNode
}

type cacheNode struct {
	id       string
	up       bool
	capacity int64 // 0 = unlimited
	used     int64
	byName   map[string]*list.Element
	lru      *list.List // of *cacheEntry; front = most recently used

	dropPuts     int // > 0: Puts never arrive
	dropPutResps int // > 0: Puts are stored, but the confirmation is lost
	delay        time.Duration
}

type cacheEntry struct {
	name string
	hash string // full hash from the block header
	blob []byte
}

// ErrPartial is returned by Put when fewer than R candidates confirmed.
var ErrPartial = errors.New("testkit: block is partially replicated")

// NewCacheTier starts n nodes named "cache0".."cache<n-1>".
func NewCacheTier(n int, capacityBytes int64, cfg config.Config, tr *trace.Log) *CacheTier {
	t := &CacheTier{cfg: cfg, tr: tr, nodes: map[string]*cacheNode{}}
	for i := range n {
		id := "cache" + strconv.Itoa(i)
		t.ids = append(t.ids, id)
		t.nodes[id] = &cacheNode{id: id, up: true, capacity: capacityBytes, byName: map[string]*list.Element{}, lru: list.New()}
	}
	return t
}

// Nodes lists every node ID of the tier, dead or alive.
func (t *CacheTier) Nodes() []string { return append([]string(nil), t.ids...) }

// Candidates returns the block's R+F candidate nodes in order: the first R are the
// preferred replicas, and the rest are fallbacks. Placement is by cache.Name, as on
// the real ring.
func (t *CacheTier) Candidates(h cache.Hash) []string {
	sum := sha256.Sum256([]byte(cache.Name(h)))
	start := int(binary.BigEndian.Uint64(sum[:8]) % uint64(len(t.ids)))
	n := min(t.cfg.R+t.cfg.F, len(t.ids))
	out := make([]string, n)
	for k := range out {
		out[k] = t.ids[(start+k)%len(t.ids)]
	}
	return out
}

// Kill crashes a node: it loses every block and refuses requests until Restart.
func (t *CacheTier) Kill(id string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := t.nodes[id]
	if n.up { // traced under the lock: see nodePut
		t.tr.Emit(trace.Event{Node: id, Kind: trace.KCacheCrash})
	}
	n.up, n.used = false, 0
	n.byName, n.lru = map[string]*list.Element{}, list.New()
}

// Restart brings a killed node back, empty.
func (t *CacheTier) Restart(id string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.nodes[id].up = true
}

// DropPuts makes Puts to the node disappear until undo is called.
func (t *CacheTier) DropPuts(id string) (undo func()) {
	return t.adjust(id, func(n *cacheNode, d int) { n.dropPuts += d })
}

// DropPutResps makes the node store Puts but lose every confirmation.
func (t *CacheTier) DropPutResps(id string) (undo func()) {
	return t.adjust(id, func(n *cacheNode, d int) { n.dropPutResps += d })
}

func (t *CacheTier) adjust(id string, f func(*cacheNode, int)) func() {
	t.mu.Lock()
	f(t.nodes[id], 1)
	t.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			t.mu.Lock()
			f(t.nodes[id], -1)
			t.mu.Unlock()
		})
	}
}

// Slow delays every request to the node by d. A delay of at least the Get or Put
// timeout makes that request time out.
func (t *CacheTier) Slow(id string, d time.Duration) (undo func()) {
	t.mu.Lock()
	t.nodes[id].delay = d
	t.mu.Unlock()
	return func() {
		t.mu.Lock()
		t.nodes[id].delay = 0
		t.mu.Unlock()
	}
}

// Holders lists the live nodes that currently store a block under h's name.
func (t *CacheTier) Holders(h cache.Hash) []string {
	t.mu.Lock()
	defer t.mu.Unlock()
	var out []string
	for _, id := range t.ids {
		if n := t.nodes[id]; n.up && n.byName[cache.Name(h)] != nil {
			out = append(out, id)
		}
	}
	return out
}

// Tamper replaces the blob a node stores under h's name with f(blob), to simulate
// corruption at rest. It reports whether the node had the block.
func (t *CacheTier) Tamper(id string, h cache.Hash, f func(blob []byte) []byte) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	el := t.nodes[id].byName[cache.Name(h)]
	if el == nil {
		return false
	}
	e := el.Value.(*cacheEntry)
	e.blob = f(append([]byte(nil), e.blob...))
	return true
}

// sleep waits d or until ctx ends. It reports whether the full wait happened.
func sleep(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	tm := time.NewTimer(d)
	defer tm.Stop()
	select {
	case <-tm.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// nodePut reports whether the node confirmed the Put.
func (t *CacheTier) nodePut(ctx context.Context, id, name string, blob []byte) bool {
	timeout := t.cfg.Timing.CachePutTimeout
	t.mu.Lock()
	n := t.nodes[id]
	up, delay, drop := n.up, n.delay, n.dropPuts > 0
	t.mu.Unlock()
	switch {
	case !up:
		return false // connection refused
	case drop || delay >= timeout:
		sleep(ctx, timeout)
		return false
	}
	if !sleep(ctx, delay) {
		return false
	}
	hdr, _, err := cache.ParseHeader(blob)
	if err != nil {
		return false
	}

	// Events are traced while holding the lock, so the trace order matches the
	// order in which lookups could see each change. The checker relies on that.
	t.mu.Lock()
	if !n.up { // killed meanwhile
		t.mu.Unlock()
		return false
	}
	if el := n.byName[name]; el != nil {
		n.lru.MoveToFront(el) // first writer wins: a block is immutable
	} else {
		n.byName[name] = n.lru.PushFront(&cacheEntry{name: name, hash: hdr.Hash.String(), blob: append([]byte(nil), blob...)})
		n.used += int64(len(blob))
		t.tr.Emit(trace.Event{Node: id, Kind: trace.KCachePut, Hash: hdr.Hash.String(), Tokens: hdr.Tokens[:]})
		for n.capacity > 0 && n.used > n.capacity && n.lru.Len() > 1 {
			e := n.lru.Remove(n.lru.Back()).(*cacheEntry)
			delete(n.byName, e.name)
			n.used -= int64(len(e.blob))
			t.tr.Emit(trace.Event{Node: id, Kind: trace.KCacheEvict, Hash: e.hash})
		}
	}
	lost := n.dropPutResps > 0
	t.mu.Unlock()

	if lost {
		sleep(ctx, timeout)
		return false
	}
	return true
}

// nodeGet returns the blob stored under name, if any. timedOut means the node did
// not answer within CacheGetTimeout, so the caller cannot tell whether it has it.
func (t *CacheTier) nodeGet(ctx context.Context, id, name string) (blob []byte, timedOut bool) {
	timeout := t.cfg.Timing.CacheGetTimeout
	t.mu.Lock()
	n := t.nodes[id]
	up, delay := n.up, n.delay
	t.mu.Unlock()
	if !up {
		return nil, false
	}
	if delay >= timeout {
		sleep(ctx, timeout)
		return nil, true
	}
	if !sleep(ctx, delay) {
		return nil, true
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	el := n.byName[name]
	if !n.up || el == nil {
		return nil, false
	}
	n.lru.MoveToFront(el)
	return append([]byte(nil), el.Value.(*cacheEntry).blob...), false
}

// Client returns a cache.Client for one worker. owner is the worker's node name,
// which the client's trace events carry.
func (t *CacheTier) Client(owner string) cache.Client { return &cacheClient{t: t, owner: owner} }

type cacheClient struct {
	t     *CacheTier
	owner string
}

// Put is the sloppy quorum of plan §2.3: send to the first R candidates, replace
// each one that fails with the next candidate, and succeed once R confirm.
func (c *cacheClient) Put(ctx context.Context, h cache.Hash, blob []byte) error {
	cands := c.t.Candidates(h)
	name := cache.Name(h)
	results := make(chan bool, len(cands))
	next, inflight, confirmed := 0, 0, 0
	launch := func() {
		id := cands[next]
		next++
		inflight++
		go func() { results <- c.t.nodePut(ctx, id, name, blob) }()
	}
	for next < min(c.t.cfg.R, len(cands)) {
		launch()
	}
	for inflight > 0 {
		ok := <-results
		inflight--
		if ok {
			if confirmed++; confirmed == c.t.cfg.R {
				return nil
			}
		} else if next < len(cands) {
			launch()
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return ErrPartial
}

// Get asks every candidate at once and returns the first blob whose header carries
// the wanted hash (the name alone can collide). A miss returns (nil, nil).
func (c *cacheClient) Get(ctx context.Context, h cache.Hash) ([]byte, error) {
	cands := c.t.Candidates(h)
	name := cache.Name(h)
	type res struct {
		blob     []byte
		timedOut bool
	}
	results := make(chan res, len(cands))
	for _, id := range cands {
		go func() {
			b, to := c.t.nodeGet(ctx, id, name)
			results <- res{b, to}
		}()
	}
	timedOut := false
	for range cands {
		r := <-results
		timedOut = timedOut || r.timedOut
		if r.blob == nil {
			continue
		}
		if c.t.SkipVerify.Load() {
			return r.blob, nil
		}
		if hdr, _, err := cache.ParseHeader(r.blob); err == nil && hdr.Hash == h {
			return r.blob, nil
		}
	}
	if timedOut {
		c.t.tr.Emit(trace.Event{Node: c.owner, Kind: trace.KCacheTimeout, Hash: h.String()})
	}
	return nil, ctx.Err()
}

// LookupLongest fetches every block of toks at once, then keeps the longest prefix
// in which each block passes cache.Verify against its chain hash, parent and tokens.
func (c *cacheClient) LookupLongest(ctx context.Context, modelID string, toks []int32) (int, [][]byte, error) {
	hashes := cache.ChainHashes(modelID, toks)
	blobs := make([][]byte, len(hashes))
	var wg sync.WaitGroup
	for i, h := range hashes {
		wg.Add(1)
		go func() {
			defer wg.Done()
			blobs[i], _ = c.Get(ctx, h)
		}()
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return 0, nil, err
	}
	var payloads [][]byte
	parent := cache.Root(modelID)
	for i, blob := range blobs {
		if blob == nil {
			break
		}
		payload, err := cache.Verify(blob, hashes[i], parent, toks[i*cache.B:(i+1)*cache.B])
		if err != nil {
			if !c.t.SkipVerify.Load() {
				break
			}
			if _, payload, err = cache.ParseHeader(blob); err != nil {
				break
			}
		}
		payloads = append(payloads, payload)
		parent = hashes[i]
	}
	return len(payloads) * cache.B, payloads, nil
}
