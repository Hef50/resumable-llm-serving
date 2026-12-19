package systest

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/router"
	"p3/internal/testkit"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// sys is what a cache test needs from a running system. It has two
// implementations, so each scenario is written once:
//
//   - "standin": testkit's fake worker and in-memory cache tier, with no network.
//   - "real": the real worker and cache tier in internal/cluster, over localhost TCP.
type sys interface {
	Trace() *trace.Log
	Config() config.Config
	Router() *router.Router
	Ref() model.Model // a zero-cost copy of the workers' model
	NewClient(name string) *client.Client
	WorkerAlive(id string) bool
	RestartWorker(id string)
	CacheNodes() []string
	Candidates(h cache.Hash) []string
	KillCacheNode(id string)
	RestartCacheNode(id string)
	DropPuts(node string) (undo func())
	DropPutResps(node string) (undo func())
	SlowCacheNode(node string, d time.Duration) (undo func())
	Injector() *transport.Injector // message faults on every link the backend has
}

type sysOptions struct {
	Seed          int64
	Workers       int
	CacheNodes    int
	CacheCapacity int64         // bytes per cache node; 0 = no eviction
	Config        config.Config // zero value = cacheCfg()
	Mock          mock.Config
	// Hooks builds each worker's crash hooks. It may use s inside the hook functions.
	Hooks func(s sys, workerID string) *worker.Hooks
	// NewHooks, if set, replaces Hooks with a fresh value for each backend. Use it
	// when the hooks keep state (a sync.Once, a crash plan that forgets a crash once
	// it fires): shared state used up by the stand-in would silence the real run.
	NewHooks func() func(s sys, workerID string) *worker.Hooks
}

// cacheCfg is the default configuration of the cache tests: a checkpoint every
// block. The cache timeouts are longer than ForTests' 100 and 200 ms: on the real
// backend, with the other packages' tests running in parallel, a Get could exceed
// 100 ms, and a timed-out Get is a miss by design, so a scenario that expects a
// cache hit would fail for timing alone. Every timing the tests check is relative
// to these values.
func cacheCfg() config.Config {
	cfg := config.ForTests()
	cfg.CheckpointK = cache.B
	cfg.Timing.CacheGetTimeout = 500 * time.Millisecond
	cfg.Timing.CachePutTimeout = 500 * time.Millisecond
	return cfg
}

func (o sysOptions) config() config.Config {
	if o.Config == (config.Config{}) {
		return cacheCfg()
	}
	return o.Config
}

// forEachBackend runs fn on the stand-in and on the real system.
func forEachBackend(t *testing.T, opt sysOptions, fn func(t *testing.T, s sys)) {
	fresh := func() sysOptions {
		o := opt
		if opt.NewHooks != nil {
			o.Hooks = opt.NewHooks()
		}
		return o
	}
	t.Run("standin", func(t *testing.T) { fn(t, newStandin(t, fresh())) })
	t.Run("real", func(t *testing.T) { fn(t, newReal(t, fresh())) })
}

// ---- stand-in ----

type standin struct{ c *testkit.Cluster }

func newStandin(t *testing.T, opt sysOptions) sys {
	m := opt.Mock
	o := testkit.Options{
		Seed: opt.Seed, Workers: opt.Workers, Config: opt.config(), Mock: &m,
		CacheNodes: opt.CacheNodes, CacheCapacity: opt.CacheCapacity,
	}
	if opt.Hooks != nil {
		o.Hooks = func(c *testkit.Cluster, id string) *worker.Hooks { return opt.Hooks(standin{c}, id) }
	}
	return standin{testkit.Start(t, o)}
}

func (s standin) Trace() *trace.Log                    { return s.c.Trace }
func (s standin) Config() config.Config                { return s.c.Cfg }
func (s standin) Router() *router.Router               { return s.c.Router }
func (s standin) Ref() model.Model                     { return s.c.Ref() }
func (s standin) NewClient(name string) *client.Client { return s.c.NewClient(name) }
func (s standin) WorkerAlive(id string) bool           { return s.c.Worker(id) != nil }
func (s standin) RestartWorker(id string)              { s.c.StartWorker(id) }
func (s standin) CacheNodes() []string                 { return s.c.Cache.Nodes() }
func (s standin) Candidates(h cache.Hash) []string     { return s.c.Cache.Candidates(h) }
func (s standin) KillCacheNode(id string)              { s.c.Cache.Kill(id) }
func (s standin) RestartCacheNode(id string)           { s.c.Cache.Restart(id) }
func (s standin) DropPuts(node string) func()          { return s.c.Cache.DropPuts(node) }
func (s standin) DropPutResps(node string) func()      { return s.c.Cache.DropPutResps(node) }
func (s standin) SlowCacheNode(node string, d time.Duration) func() {
	return s.c.Cache.Slow(node, d)
}
func (s standin) Injector() *transport.Injector { return s.c.Inj }

// ---- real ----

// realSys wraps cluster.Cluster. The cluster is set after cluster.New returns, but
// hooks are built during New, so access goes through a lock.
type realSys struct {
	mu  sync.Mutex
	c   *cluster.Cluster
	ref model.Model
}

func newReal(t *testing.T, opt sysOptions) sys {
	t.Helper()
	zero := opt.Mock
	zero.PrefillPerToken, zero.DecodePerToken = 0, 0
	s := &realSys{ref: mock.New(zero)}
	o := cluster.Options{
		Seed: opt.Seed, Workers: opt.Workers, Config: opt.config(), Ref: s.ref,
		CacheNodes: opt.CacheNodes, CacheCapacity: opt.CacheCapacity,
		Model: func(string) model.Model { return mock.New(opt.Mock) },
	}
	if opt.Hooks != nil {
		o.Hooks = func(id string) *worker.Hooks { return opt.Hooks(s, id) }
	}
	c := cluster.New(t, o)
	s.mu.Lock()
	s.c = c
	s.mu.Unlock()
	return s
}

func (s *realSys) cl() *cluster.Cluster {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.c
}

func (s *realSys) Trace() *trace.Log                    { return s.cl().Trace() }
func (s *realSys) Config() config.Config                { return s.cl().Config() }
func (s *realSys) Router() *router.Router               { return s.cl().Router() }
func (s *realSys) Ref() model.Model                     { return s.ref }
func (s *realSys) NewClient(name string) *client.Client { return s.cl().NewClient(name) }
func (s *realSys) WorkerAlive(id string) bool           { return s.cl().Worker(id) != nil }
func (s *realSys) RestartWorker(id string)              { s.cl().RestartWorker(id) }
func (s *realSys) CacheNodes() []string                 { return s.cl().CacheNodes() }
func (s *realSys) Candidates(h cache.Hash) []string     { return s.cl().Candidates(h) }
func (s *realSys) KillCacheNode(id string)              { s.cl().KillCacheNode(id) }
func (s *realSys) RestartCacheNode(id string)           { s.cl().RestartCacheNode(id) }
func (s *realSys) DropPuts(node string) func()          { return s.cl().DropPuts(node) }
func (s *realSys) DropPutResps(node string) func()      { return s.cl().DropPutResps(node) }
func (s *realSys) SlowCacheNode(node string, d time.Duration) func() {
	return s.cl().SlowCacheNode(node, d)
}
func (s *realSys) Injector() *transport.Injector { return s.cl().Injector() }

// ---- helpers shared by the cache tests ----

var allProps = []checker.Property{checker.P1, checker.P2, checker.P3, checker.P4, checker.P5, checker.P6}

// violations runs the checker for the given properties (default: all six).
func violations(s sys, strictP6 bool, props ...checker.Property) []checker.Violation {
	if props == nil {
		props = allProps
	}
	return checker.Check(s.Trace().Events(), checker.Options{
		Ref: s.Ref(), K: s.Config().CheckpointK, Props: props, StrictP6: strictP6,
	})
}

func requireNoViolations(t *testing.T, s sys, strictP6 bool, props ...checker.Property) {
	t.Helper()
	for i, v := range violations(s, strictP6, props...) {
		if i == 10 {
			t.Errorf("... and more")
			break
		}
		t.Error(v)
	}
}

// failoverClaim is the P6 verdict for the request's first resume after epoch 1.
func failoverClaim(t *testing.T, s sys, reqID string) checker.P6Claim {
	t.Helper()
	claims := checker.P6Claims(s.Trace().Events(), checker.Options{Ref: s.Ref(), K: s.Config().CheckpointK})
	for _, c := range claims {
		if c.ReqID == reqID && c.Epoch > 1 {
			return c
		}
	}
	t.Fatalf("request %s never resumed after a failover", reqID)
	return checker.P6Claim{}
}

func eventsOf(s sys, kind trace.Kind, keep func(trace.Event) bool) []trace.Event {
	var out []trace.Event
	for _, e := range s.Trace().Events() {
		if e.Kind == kind && (keep == nil || keep(e)) {
			out = append(out, e)
		}
	}
	return out
}

// maxAck is the largest checkpoint the router acknowledged for the request under
// the given epoch (0 = none).
func maxAck(s sys, reqID string, epoch uint64) int {
	n := 0
	for _, e := range eventsOf(s, trace.KCheckpointAck, nil) {
		if e.ReqID == reqID && e.Epoch == epoch {
			n = max(n, e.N)
		}
	}
	return n
}

func committed(s sys, reqID string) int {
	for _, r := range s.Router().Status().Requests {
		if r.ReqID == reqID {
			return r.Committed
		}
	}
	return 0
}

// waitFor polls cond for up to 5 seconds. Hooks use it to reach a known state
// before they crash a worker, so each scenario is deterministic.
func waitFor(cond func() bool) bool {
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(time.Millisecond)
	}
	return true
}

// seqPrompt is n tokens below the mock's EOS, different for each salt.
func seqPrompt(n, salt int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32((i*7 + salt*13) % 400)
	}
	return p
}

// ask runs one request to completion and checks its output against Ref.
func ask(t *testing.T, s sys, cl *client.Client, reqID string, prompt []int32, maxTokens int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	st, err := cl.Generate(ctx, client.Request{ReqID: reqID, Prompt: prompt, MaxTokens: maxTokens})
	if err != nil {
		t.Fatal(err)
	}
	got, err := testkit.Collect(ctx, st)
	if err != nil {
		t.Fatalf("%s: %v after %d tokens", reqID, err, len(got))
	}
	want, err := model.Ref(s.Ref(), prompt, maxTokens)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("%s: output differs from Ref (%d tokens, want %d)", reqID, len(got), len(want))
	}
}

// collidingNames reports whether this is the collide build, where cache.Name is
// truncated so that different blocks share a name.
func collidingNames() bool { return len(cache.Name(cache.Hash{})) < 2*len(cache.Hash{}) }

// chainOf returns the chain hashes of a request's full token sequence (its prompt
// followed by its reference output) under the given mock model.
func chainOf(m mock.Config, prompt []int32, maxTokens int) []cache.Hash {
	m.PrefillPerToken, m.DecodePerToken = 0, 0
	ref := mock.New(m)
	out, err := model.Ref(ref, prompt, maxTokens)
	if err != nil {
		panic(err)
	}
	return cache.ChainHashes(ref.ID(), append(slices.Clone(prompt), out...))
}
