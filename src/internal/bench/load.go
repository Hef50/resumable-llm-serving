// load.go generates load (Load, Run) and starts a whole cluster in one process for a
// benchmark (Local, StartLocal).

package bench

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"sync"

	"p3/internal/cache"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// Load describes one benchmark run.
type Load struct {
	IDPrefix     string  // reqIDs are IDPrefix-i; make it unique per run, or a router replays old output
	Concurrency  int     // requests in flight at once
	Requests     int     // total requests
	PromptLen    int     // tokens per prompt
	SharedPrefix float64 // fraction of every prompt that is identical across requests (a system prompt)
	MaxTokens    int
	Seed         uint64
	Vocab        int32 // prompt tokens are drawn from [0, Vocab); 0 = 511, below the default mock's EOS
}

// Prompt returns request i's prompt: a shared prefix that is the same for every
// request, then tokens of its own.
func (l Load) Prompt(i int) []int32 {
	vocab := l.Vocab
	if vocab == 0 {
		vocab = 511
	}
	shared := int(math.Round(l.SharedPrefix * float64(l.PromptLen)))
	common := rand.New(rand.NewPCG(l.Seed, 0))        // the same stream for every request
	own := rand.New(rand.NewPCG(l.Seed, uint64(i)+1)) // a different stream per request
	p := make([]int32, l.PromptLen)
	for j := range p {
		r := own
		if j < shared {
			r = common
		}
		p[j] = r.Int32N(vocab)
	}
	return p
}

// Run issues l.Requests requests with at most l.Concurrency in flight and reads each
// one to its Final token. It stops at the first error and returns it.
func Run(ctx context.Context, cl *client.Client, l Load) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	errs := make(chan error, l.Concurrency) // one slot per sender, so a send never blocks
	var wg sync.WaitGroup
	for range l.Concurrency {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if err := runOne(ctx, cl, l, i); err != nil {
					errs <- err
					cancel()
					return
				}
			}
		}()
	}
feed:
	for i := range l.Requests {
		select {
		case jobs <- i:
		case <-ctx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	select {
	case err := <-errs:
		return err
	default:
		return ctx.Err() // nil unless the caller's context ended
	}
}

func runOne(ctx context.Context, cl *client.Client, l Load, i int) error {
	req := client.Request{ReqID: fmt.Sprintf("%s-%d", l.IDPrefix, i), Prompt: l.Prompt(i), MaxTokens: l.MaxTokens}
	s, err := cl.Generate(ctx, req)
	if err != nil {
		return err
	}
	defer s.Close()
	for {
		_, err := s.Next(ctx)
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("%s: %w", req.ReqID, err)
		}
	}
}

// Local is a router, workers, cache nodes and one client in one process over
// localhost TCP. It exists because cluster.New needs a testing.TB, which a command
// does not have.
type Local struct {
	Client  *client.Client
	Trace   *trace.Log
	ln      transport.Listener
	rt      *router.Router
	workers []*worker.Worker
	caches  []*cache.Node
}

// LocalConfig says what StartLocal runs.
type LocalConfig struct {
	Workers    int
	CacheNodes int                               // started as "cache0".."cacheM-1"; 0 = no cache tier
	Config     config.Config                     // its CheckpointK sets the checkpoint interval (0 = off)
	Model      func(workerID string) model.Model // called once per worker
}

// StartLocal starts the cache nodes, the router, the workers and the client, in that
// order, so every worker's cache client knows every node. It runs without a fault
// injector: benchmarks measure the failure-free path plus the kills they make
// themselves. On error it stops what it started.
func StartLocal(lc LocalConfig) (*Local, error) {
	l := &Local{Trace: trace.NewMemory()}
	addrs := map[string]string{}
	for i := range lc.CacheNodes {
		id := fmt.Sprintf("cache%d", i)
		ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: id})
		if err != nil {
			l.Close()
			return nil, err
		}
		n, err := cache.NewNode(cache.NodeConfig{ID: id}, ln, l.Trace)
		if err != nil {
			ln.Close()
			l.Close()
			return nil, err
		}
		l.caches = append(l.caches, n)
		addrs[id] = ln.Addr()
	}
	var err error
	if l.ln, err = transport.Listen("127.0.0.1:0", transport.Config{Node: "router"}); err != nil {
		l.Close()
		return nil, err
	}
	if l.rt, err = router.New(router.Config{Config: lc.Config}, l.ln, l.Trace); err != nil {
		l.Close()
		return nil, err
	}
	for i := range lc.Workers {
		id := fmt.Sprintf("w%d", i+1)
		var cc cache.Client // nil = no cache tier
		if len(addrs) > 0 {
			if cc, err = cache.NewClient(cache.ClientConfig{Nodes: addrs, Config: lc.Config, Transport: transport.Config{Node: id}}, l.Trace); err != nil {
				l.Close()
				return nil, err
			}
		}
		w, err := worker.New(worker.Config{ID: id, RouterAddr: l.ln.Addr(), Config: lc.Config}, lc.Model(id), cc, l.Trace, nil)
		if err != nil {
			l.Close()
			return nil, err
		}
		l.workers = append(l.workers, w)
	}
	l.Client, err = client.New(client.Config{
		Name: "client-load", RouterAddr: l.ln.Addr(), Config: lc.Config,
		Transport: transport.Config{Node: "client-load"},
	}, l.Trace)
	if err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

// Close stops everything StartLocal started. It tolerates a half-built Local.
func (l *Local) Close() {
	if l.Client != nil {
		l.Client.Close()
	}
	for _, w := range l.workers {
		w.Kill()
	}
	for _, n := range l.caches {
		n.Kill()
	}
	if l.rt != nil {
		l.rt.Close()
	}
	if l.ln != nil {
		l.ln.Close()
	}
}
