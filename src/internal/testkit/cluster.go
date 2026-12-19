package testkit

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// Options describes the mini cluster Start runs.
type Options struct {
	Seed    int64
	Workers int           // "w1".."wN"
	Config  config.Config // zero value = config.ForTests()
	Model   HashModel     // zero value = Vocab 512, EOSProb 0.01, Delay 1ms
	// Mock replaces Model with the real mock model (internal/model/mock), which has
	// KV payloads. It is required when CacheNodes > 0.
	Mock *mock.Config
	// CacheNodes > 0 starts a stand-in cache tier (CacheTier) and gives every worker
	// a client for it, so workers checkpoint and resume from cached blocks.
	CacheNodes    int
	CacheCapacity int64 // bytes per cache node; 0 = unlimited
	// AfterToken is installed on every worker (also on restarts). Return true to
	// crash that worker at that point.
	AfterToken func(c *Cluster, workerID, reqID string, epoch uint64, idx int32) bool
	// Hooks gives each worker its crash hooks, as cluster.Options.Hooks does for the
	// real worker. It is called again on every restart. It replaces AfterToken.
	Hooks func(c *Cluster, workerID string) *worker.Hooks
}

// Cluster is a router, fake workers and clients in one process over real TCP, with
// one Injector and one in-memory trace.
type Cluster struct {
	T       testing.TB
	Inj     *transport.Injector
	Trace   *trace.Log
	Cfg     config.Config
	Model   HashModel
	Cache   *CacheTier // nil without CacheNodes
	Router  *router.Router
	addr    string
	opt     Options
	mu      sync.Mutex
	workers map[string]*Worker
	clients []*client.Client
}

// Start runs a router and opt.Workers fake workers, and registers Close with
// t.Cleanup. Zero options get test defaults.
func Start(t testing.TB, opt Options) *Cluster {
	t.Helper()
	if opt.Config.Window == 0 {
		opt.Config = config.ForTests()
	}
	if opt.Model.Vocab == 0 {
		opt.Model = HashModel{Vocab: 512, EOSProb: 0.01, Delay: time.Millisecond}
	}
	c := &Cluster{
		T: t, Inj: transport.NewInjector(opt.Seed), Trace: trace.NewMemory(),
		Cfg: opt.Config, Model: opt.Model, opt: opt, workers: map[string]*Worker{},
	}
	l, err := transport.Listen("127.0.0.1:0", transport.Config{Node: router.NodeName, Injector: c.Inj})
	if err != nil {
		t.Fatal(err)
	}
	c.addr = l.Addr()
	if opt.CacheNodes > 0 {
		if opt.Mock == nil {
			t.Fatal("testkit: CacheNodes needs Options.Mock (the hash model has no KV payloads)")
		}
		c.Cache = NewCacheTier(opt.CacheNodes, opt.CacheCapacity, c.Cfg, c.Trace)
	}
	if c.Router, err = router.New(router.Config{Config: c.Cfg}, l, c.Trace); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= opt.Workers; i++ {
		c.StartWorker(fmt.Sprintf("w%d", i))
	}
	t.Cleanup(c.Close)
	return c
}

func (c *Cluster) dialer(node string) func(ctx context.Context) (transport.Conn, error) {
	cfg := transport.Config{Node: node, Injector: c.Inj}
	return func(ctx context.Context) (transport.Conn, error) { return transport.Dial(ctx, c.addr, cfg) }
}

// Addr is the router's address.
func (c *Cluster) Addr() string { return c.addr }

// StartWorker starts (or restarts, with a new incarnation) a worker.
func (c *Cluster) StartWorker(id string) *Worker {
	o := WorkerOptions{ID: id, Model: c.newModel(), Config: c.Cfg, Trace: c.Trace, Dial: c.dialer(id)}
	switch {
	case c.opt.Hooks != nil:
		o.Hooks = c.opt.Hooks(c, id)
	case c.opt.AfterToken != nil:
		o.Hooks = &worker.Hooks{AfterToken: func(req string, ep uint64, idx int32) worker.Action {
			if c.opt.AfterToken(c, id, req, ep, idx) {
				return worker.Crash
			}
			return worker.Continue
		}}
	}
	if c.Cache != nil {
		o.Cache = c.Cache.Client(id)
	}
	w := StartWorker(o)
	c.mu.Lock()
	c.workers[id] = w
	c.mu.Unlock()
	return w
}

// newModel builds one worker's model: its own instance, so the mock's compute lock
// is per worker.
func (c *Cluster) newModel() model.Model {
	if c.opt.Mock != nil {
		return mock.New(*c.opt.Mock)
	}
	return c.Model
}

// Ref is a zero-cost copy of the workers' model, for the checker and for RefOf.
func (c *Cluster) Ref() model.Model {
	if c.opt.Mock != nil {
		m := *c.opt.Mock
		m.PrefillPerToken, m.DecodePerToken = 0, 0
		return mock.New(m)
	}
	return HashModel{Vocab: c.Model.Vocab, EOSProb: c.Model.EOSProb}
}

// Worker returns the worker with this ID, or nil if it is dead or unknown.
func (c *Cluster) Worker(id string) *Worker {
	c.mu.Lock()
	defer c.mu.Unlock()
	if w := c.workers[id]; w != nil && !w.Dead() {
		return w
	}
	return nil
}

// KillWorker crashes a worker. It is safe to call from an AfterToken hook.
func (c *Cluster) KillWorker(id string) {
	if w := c.Worker(id); w != nil {
		w.Kill()
	}
}

// NewClient starts a client named "client-<name>" whose links go through the
// cluster's injector.
func (c *Cluster) NewClient(name string) *client.Client {
	node := "client-" + name
	cl, err := client.New(client.Config{Name: node, Config: c.Cfg, Dial: c.dialer(node)}, c.Trace)
	if err != nil {
		c.T.Fatal(err)
	}
	c.mu.Lock()
	c.clients = append(c.clients, cl)
	c.mu.Unlock()
	return cl
}

// Collect reads a stream to the end.
func Collect(ctx context.Context, s *client.Stream) ([]int32, error) {
	var out []int32
	for {
		t, err := s.Next(ctx)
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		out = append(out, t.Tok)
	}
}

// Check runs the checker and fails the test with the seed on any violation. No
// props = the checker's default (P1, P2, P4, P5).
func (c *Cluster) Check(props ...checker.Property) {
	c.T.Helper()
	vs := checker.Check(c.Trace.Events(), checker.Options{Ref: c.Ref(), K: c.Cfg.CheckpointK, Props: props})
	for i, v := range vs {
		if i == 10 {
			c.T.Errorf("... and %d more", len(vs)-10)
			break
		}
		c.T.Errorf("seed %d: %v", c.opt.Seed, v)
	}
}

// RefOf is Ref(p, n) for this cluster's model.
func (c *Cluster) RefOf(p []int32, n int) []int32 {
	r, err := model.Ref(c.Ref(), p, n)
	if err != nil {
		c.T.Fatal(err)
	}
	return r
}

// Close stops every client and worker, then the router.
func (c *Cluster) Close() {
	c.mu.Lock()
	clients, workers := c.clients, c.workers
	c.clients, c.workers = nil, map[string]*Worker{}
	c.mu.Unlock()
	for _, cl := range clients {
		cl.Close()
	}
	for _, w := range workers {
		w.Kill()
	}
	if c.Router != nil {
		c.Router.Close()
	}
}
