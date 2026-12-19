// Package cluster runs a whole system in one process over real localhost TCP for
// tests: router + workers + cache nodes + clients, with one shared Injector and one
// shared in-memory trace (task 1.8, Haresh; cache parts in 2.6, John).
//
// With Options.CacheNodes > 0 it also starts cache nodes and gives every worker a
// cache client. Tests can kill and restart cache nodes, and DropPuts, DropPutResps
// and SlowCacheNode inject the cache faults of plan §5 through the shared Injector.
//
// Typical test:
//
//	c := cluster.New(t, cluster.Options{Seed: seed, Workers: 3})
//	c.Injector().Set(transport.Link{From: "*", To: "*"}, transport.Faults{Drop: 0.2})
//	s, _ := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: p, MaxTokens: 64})
//	toks, err := cluster.Drain(ctx, s) // c.KillWorker("w1") at some point meanwhile
//	if v := c.Check(); v != nil { t.Fatalf("seed %d: %v", seed, v) }
package cluster

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/proto"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// Options describes the system a test starts.
type Options struct {
	Seed       int64
	Workers    int // started as "w1".."wN"
	CacheNodes int // started as "cache0".."cacheM-1"; 0 = no cache tier
	// CacheCapacity is each cache node's LRU bound in bytes (0 = 1 GiB).
	CacheCapacity int64
	Config        config.Config // zero value = config.ForTests()
	// Model builds each worker's model. nil = a zero-cost mock with 1 KB payloads.
	Model func(workerID string) model.Model
	// Hooks gives each worker its crash hooks. It is called again on every restart.
	Hooks func(workerID string) *worker.Hooks
	// Ref is the checker's reference model: a zero-cost copy of Model with the same
	// ID. nil with a nil Model = the default mock. nil with a custom Model = skip P1.
	Ref model.Model
	// MaxContext is the router's context limit for Reject (0 = no limit).
	MaxContext int
}

// Cluster is one running system. Tests kill and restart its nodes and read its trace.
type Cluster struct {
	t   testing.TB
	opt Options
	cfg config.Config
	inj *transport.Injector
	tr  *trace.Log
	ln  transport.Listener
	rt  *router.Router

	mu        sync.Mutex
	workers   map[string]*worker.Worker // live workers only
	known     map[string]bool           // every worker ID ever started, for RestartWorker
	nextW     int                       // the last number used in a worker ID
	cacheIDs  []string                  // every cache node, in order; fixed after New
	cacheAddr map[string]string         // fixed after New: a restart reuses the address
	cache     map[string]*cache.Node    // live cache nodes only
	clients   []*client.Client
	closed    bool
}

func defaultModel(string) model.Model { return mock.New(mock.Config{PayloadBytes: 1024}) }

// New starts everything and fails t if startup fails. Close is registered with
// t.Cleanup.
func New(t testing.TB, opt Options) *Cluster {
	t.Helper()
	cfg := opt.Config
	if cfg == (config.Config{}) {
		cfg = config.ForTests()
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("cluster: %v", err)
	}
	if opt.Model == nil {
		opt.Model = defaultModel
		if opt.Ref == nil {
			opt.Ref = defaultModel("")
		}
	}
	c := &Cluster{
		t: t, opt: opt, cfg: cfg,
		inj: transport.NewInjector(opt.Seed), tr: trace.NewMemory(),
		workers: map[string]*worker.Worker{}, known: map[string]bool{},
		cacheAddr: map[string]string{}, cache: map[string]*cache.Node{},
	}
	t.Cleanup(c.Close) // registered first, so a failed startup is still torn down

	var err error
	if c.ln, err = transport.Listen("127.0.0.1:0", transport.Config{Node: "router", Injector: c.inj}); err != nil {
		t.Fatalf("cluster: listen: %v", err)
	}
	if c.rt, err = router.New(router.Config{Config: cfg, MaxContext: opt.MaxContext}, c.ln, c.tr); err != nil {
		t.Fatalf("cluster: router: %v", err)
	}
	for i := range opt.CacheNodes {
		id := fmt.Sprintf("cache%d", i)
		c.cacheIDs = append(c.cacheIDs, id)
		if err := c.startCacheNode(id, "127.0.0.1:0"); err != nil {
			t.Fatalf("cluster: cache node %s: %v", id, err)
		}
	}
	for range opt.Workers {
		c.AddWorker()
	}
	return c
}

// startCacheNode starts a node on addr and records the address it got, so a
// restart can listen on the same one (the workers' clients keep a static node list).
func (c *Cluster) startCacheNode(id, addr string) (err error) {
	// Rebinding the port a killed node just released can fail briefly on some systems
	// (Windows), so a restart retries for up to a second.
	var ln transport.Listener
	for try := 0; try < 50; try++ {
		if ln, err = transport.Listen(addr, transport.Config{Node: id, Injector: c.inj}); err == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if err != nil {
		return err
	}
	capacity := c.opt.CacheCapacity
	if capacity == 0 {
		capacity = 1 << 30
	}
	n, err := cache.NewNode(cache.NodeConfig{ID: id, CapacityBytes: capacity}, ln, c.tr)
	if err != nil {
		ln.Close()
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		n.Kill()
		return nil
	}
	c.cacheAddr[id] = ln.Addr()
	c.cache[id] = n
	return nil
}

// Injector is the fault injector every node's links go through.
func (c *Cluster) Injector() *transport.Injector { return c.inj }

// Trace is the shared event log the checker reads.
func (c *Cluster) Trace() *trace.Log { return c.tr }

// Router is the cluster's router, for its Status snapshots.
func (c *Cluster) Router() *router.Router { return c.rt }

// Config is the configuration every node runs with.
func (c *Cluster) Config() config.Config { return c.cfg }

// NewClient starts a client named "client-<name>". Call it from the test goroutine.
func (c *Cluster) NewClient(name string) *client.Client {
	node := "client-" + name
	cl, err := client.New(client.Config{
		Name: node, RouterAddr: c.ln.Addr(), Config: c.cfg,
		Transport: transport.Config{Node: node, Injector: c.inj},
	}, c.tr)
	if err != nil {
		c.t.Fatalf("cluster: client %s: %v", name, err)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clients = append(c.clients, cl)
	return cl
}

// Worker returns the running worker with this ID, or nil if it is dead.
func (c *Cluster) Worker(id string) *worker.Worker {
	c.mu.Lock()
	defer c.mu.Unlock()
	w := c.workers[id]
	if w != nil && w.Dead() { // crashed itself through a hook
		delete(c.workers, id)
		return nil
	}
	return w
}

// KillWorker crashes a worker (fail-stop). It is safe to call from a hook: it does
// not hold the cluster lock while killing, and Kill does not wait.
func (c *Cluster) KillWorker(id string) {
	c.mu.Lock()
	w := c.workers[id]
	delete(c.workers, id)
	c.mu.Unlock()
	if w != nil {
		w.Kill()
	}
}

// RestartWorker starts a killed worker again with a new incarnation.
func (c *Cluster) RestartWorker(id string) {
	c.mu.Lock()
	alive, known := c.workers[id] != nil, c.known[id]
	c.mu.Unlock()
	if alive || !known {
		c.t.Errorf("cluster: RestartWorker(%s): alive=%v, known=%v; want a known, dead worker", id, alive, known)
		return
	}
	c.startWorker(id)
}

// AddWorker starts a new worker with a fresh ID.
func (c *Cluster) AddWorker() string {
	c.mu.Lock()
	c.nextW++
	id := fmt.Sprintf("w%d", c.nextW)
	c.mu.Unlock()
	c.startWorker(id)
	return id
}

// startWorker builds a fresh model and hooks, so a restart loses all state, as a
// crashed process does. It may run on a hook's goroutine, so it reports errors with
// Errorf, never Fatalf.
func (c *Cluster) startWorker(id string) {
	var hooks *worker.Hooks
	if c.opt.Hooks != nil {
		hooks = c.opt.Hooks(id)
	}
	var cc cache.Client // nil without a cache tier: full prefill, no checkpoints
	if len(c.cacheIDs) > 0 {
		var err error
		c.mu.Lock()
		nodes := maps.Clone(c.cacheAddr)
		c.mu.Unlock()
		cc, err = cache.NewClient(cache.ClientConfig{
			Nodes: nodes, Config: c.cfg,
			Transport: transport.Config{Node: id, Injector: c.inj},
		}, c.tr)
		if err != nil {
			c.t.Errorf("cluster: cache client for %s: %v", id, err)
			return
		}
	}
	w, err := worker.New(worker.Config{
		ID: id, RouterAddr: c.ln.Addr(), Config: c.cfg,
		Transport: transport.Config{Node: id, Injector: c.inj},
	}, c.opt.Model(id), cc, c.tr, hooks)
	if err != nil {
		if cl, ok := cc.(io.Closer); ok { // the worker never took ownership of it
			cl.Close()
		}
		c.t.Errorf("cluster: start %s: %v", id, err)
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed { // lost a race with Close
		w.Kill()
		return
	}
	c.workers[id] = w
	c.known[id] = true
}

// CacheNodes lists every cache node ID, dead or alive.
func (c *Cluster) CacheNodes() []string { return append([]string(nil), c.cacheIDs...) }

// CacheNode returns the running cache node with this ID, or nil if it is dead.
func (c *Cluster) CacheNode(id string) *cache.Node {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cache[id]
}

// Candidates returns the R+F cache nodes a block is placed on, preferred replicas
// first, as every worker's client computes them.
func (c *Cluster) Candidates(h cache.Hash) []string {
	return cache.NewRing(c.cacheIDs, c.cfg.VNodes).Candidates(cache.Name(h), c.cfg.R+c.cfg.F)
}

// KillCacheNode crashes a cache node (fail-stop). It loses every block.
func (c *Cluster) KillCacheNode(id string) {
	c.mu.Lock()
	n := c.cache[id]
	delete(c.cache, id)
	c.mu.Unlock()
	if n != nil {
		n.Kill()
	}
}

// RestartCacheNode starts a killed cache node again, empty, on its old address.
func (c *Cluster) RestartCacheNode(id string) {
	c.mu.Lock()
	addr, alive := c.cacheAddr[id], c.cache[id] != nil
	c.mu.Unlock()
	if alive || addr == "" {
		c.t.Errorf("cluster: RestartCacheNode(%s): alive=%v, known=%v; want a known, dead node", id, alive, addr != "")
		return
	}
	if err := c.startCacheNode(id, addr); err != nil {
		c.t.Errorf("cluster: restart %s: %v", id, err)
	}
}

// DropPuts makes every Put to the cache node disappear until undo is called.
func (c *Cluster) DropPuts(node string) (undo func()) {
	return c.inj.DropIf(transport.Link{From: "*", To: node}, func(m proto.Message) bool {
		_, ok := m.(*proto.Put)
		return ok
	})
}

// DropPutResps lets the cache node store Puts but drops every confirmation.
func (c *Cluster) DropPutResps(node string) (undo func()) {
	return c.inj.DropIf(transport.Link{From: node, To: "*"}, func(m proto.Message) bool {
		_, ok := m.(*proto.PutResp)
		return ok
	})
}

// SlowCacheNode delays every reply from the cache node by d. A delay longer than
// the Get or Put timeout makes those requests time out.
func (c *Cluster) SlowCacheNode(node string, d time.Duration) (undo func()) {
	l := transport.Link{From: node, To: "*"}
	c.inj.Set(l, transport.Faults{Delay: d})
	return func() { c.inj.Clear(l) }
}

// Close stops every client, worker and the router. It is idempotent.
func (c *Cluster) Close() {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return
	}
	c.closed = true
	clients, workers, nodes := c.clients, c.workers, c.cache
	c.clients, c.workers, c.cache = nil, map[string]*worker.Worker{}, map[string]*cache.Node{}
	c.mu.Unlock()
	for _, cl := range clients {
		cl.Close()
	}
	for _, w := range workers {
		w.Kill()
	}
	for _, n := range nodes {
		n.Kill()
	}
	if c.rt != nil {
		c.rt.Close()
	}
	if c.ln != nil {
		c.ln.Close()
	}
}

// Check runs the checker over the trace so far, with the cluster's reference model
// and checkpoint interval. No props = the checker's default (P1, P2, P4, P5).
func (c *Cluster) Check(props ...checker.Property) []checker.Violation {
	return checker.Check(c.tr.Events(), checker.Options{Ref: c.opt.Ref, K: c.cfg.CheckpointK, Props: props})
}

// Drain reads s through its Final token and returns every token.
func Drain(ctx context.Context, s *client.Stream) ([]client.Token, error) {
	var out []client.Token
	for {
		tok, err := s.Next(ctx)
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		out = append(out, tok)
	}
}
