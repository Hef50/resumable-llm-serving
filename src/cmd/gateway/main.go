// Command gateway HTTP/SSE front end for the demo. It is a thin wrapper: all logic lives in internal/.
// Task 2.11 (John).
//
// By default it also runs the router in this process, so /status can show the
// router's view. With -workers N it starts the workers too and lets the demo kill
// and restart them: as child processes of -worker-bin (killed with SIGKILL), or in
// this process when -worker-bin is empty. With -cache N it starts N cache nodes in
// this process and gives every worker a cache client for them, so a takeover loads
// the shared document from the cache. The demo can kill those cache nodes and
// restart them empty. The gateway also follows the workers' traces, so /status can
// say how many tokens each worker loaded from the cache. With -model gpt2 the workers run GPT-2; that
// needs -worker-bin, because each GPT-2 worker owns a Python sidecar process.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"maps"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"p3/internal/cache"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/gateway"
	"p3/internal/model/mock"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// payloadBytes is the mock KV size per block for the demo's workers. It is part of
// the mock's ID, so every worker must use the same value.
const payloadBytes = 1024

// gpt2Context is GPT-2's context length, so the router rejects a prompt that leaves
// no room for the answer instead of letting a worker fail on it.
const gpt2Context = 1024

// options are the gateway's flags.
type options struct {
	listen, routerAddr, routerListen string
	workers                          int
	workerBin                        string
	model                            string // "mock" or "gpt2"
	prefill, decode                  time.Duration
	python, sidecar                  string // GPT-2 only
	threads                          int    // GPT-2 only
	cacheNodes                       string // shown in /status only
	cacheCount                       int    // cache nodes to start here
}

func main() {
	var o options
	flag.StringVar(&o.listen, "listen", "127.0.0.1:8080", "HTTP listen address")
	flag.StringVar(&o.routerAddr, "router", "", "address of a running router (empty = run the router in this process)")
	flag.StringVar(&o.routerListen, "router-listen", "127.0.0.1:7000", "listen address of the in-process router")
	flag.IntVar(&o.workers, "workers", 0, "start this many workers (w1..wN) that /workers/{id}/kill and restart control")
	flag.StringVar(&o.workerBin, "worker-bin", "", "worker binary to run as child processes (empty = workers run in this process)")
	flag.StringVar(&o.model, "model", "mock", "the workers' model: mock or gpt2 (gpt2 needs -worker-bin)")
	flag.DurationVar(&o.prefill, "prefill", 2*time.Millisecond, "workers' mock compute time per prefilled token")
	flag.DurationVar(&o.decode, "decode", 30*time.Millisecond, "workers' mock compute time per decoded token")
	flag.StringVar(&o.python, "python", "python", "gpt2: the Python with torch and transformers")
	flag.StringVar(&o.sidecar, "sidecar", "sidecar/gpt2_server.py", "gpt2: path to the sidecar script")
	flag.IntVar(&o.threads, "threads", 4, "gpt2: torch threads per worker")
	flag.IntVar(&o.cacheCount, "cache", 0, "start this many cache nodes (cache0..) in this process and give every worker a client for them")
	flag.StringVar(&o.cacheNodes, "cache-nodes", "", "other cache nodes to show in /status, as id=addr,id=addr")
	flag.Parse()

	if err := run(o); err != nil {
		fmt.Fprintln(os.Stderr, "gateway:", err)
		os.Exit(1)
	}
}

// run serves until SIGINT or SIGTERM. Its deferred calls stop everything it
// started, including the worker processes, on every return path.
func run(o options) error {
	switch {
	case o.model != "mock" && o.model != "gpt2":
		return fmt.Errorf("-model %q: want mock or gpt2", o.model)
	case o.model == "gpt2" && o.workers > 0 && o.workerBin == "":
		return errors.New("-model gpt2 needs -worker-bin: each GPT-2 worker runs its own sidecar process")
	}
	hl, err := net.Listen("tcp", o.listen) // first, so a busy port fails before anything starts
	if err != nil {
		return err
	}
	defer hl.Close()

	cfg := config.Default()
	gcfg := gateway.Config{CacheNodes: map[string]string{}}
	for _, kv := range strings.FieldsFunc(o.cacheNodes, func(r rune) bool { return r == ',' }) {
		id, addr, ok := strings.Cut(kv, "=")
		if !ok || id == "" || addr == "" {
			return fmt.Errorf("-cache-nodes: %q is not id=addr", kv)
		}
		gcfg.CacheNodes[id] = addr
	}

	// Cache nodes start before the workers, so every worker's client knows them all.
	// A restarted node listens on its old address, because the workers' clients keep
	// a fixed node list.
	ours := map[string]string{}
	if o.cacheCount > 0 {
		ids := make([]string, o.cacheCount)
		for i := range ids {
			ids[i] = fmt.Sprintf("cache%d", i)
		}
		caches, err := gateway.NewPool(ids, func(id string) (gateway.Instance, error) {
			addr := ours[id]
			if addr == "" {
				addr = "127.0.0.1:0"
			}
			ln, err := transport.Listen(addr, transport.Config{Node: id})
			if err != nil {
				return nil, err
			}
			n, err := cache.NewNode(cache.NodeConfig{ID: id, CapacityBytes: 1 << 30}, ln, nil)
			if err != nil {
				ln.Close()
				return nil, err
			}
			if ours[id] == "" { // first start only: workers read this map later
				ours[id], gcfg.CacheNodes[id] = ln.Addr(), ln.Addr()
			}
			return &cacheNode{n: n}, nil
		})
		if err != nil {
			return err
		}
		defer caches.Close()
		gcfg.Caches = caches
	}

	routerAddr := o.routerAddr
	if routerAddr == "" {
		ln, err := transport.Listen(o.routerListen, transport.Config{Node: router.NodeName})
		if err != nil {
			return err
		}
		rcfg := router.Config{Config: cfg}
		if o.model == "gpt2" {
			rcfg.MaxContext = gpt2Context
		}
		rt, err := router.New(rcfg, ln, nil)
		if err != nil {
			ln.Close()
			return err
		}
		defer rt.Close()
		routerAddr = ln.Addr()
		gcfg.Status = rt.Status
	}

	if o.workers > 0 {
		// The workers' resume events say how much each one loaded from the cache.
		resumes := gateway.NewResumeLog()
		gcfg.Resumes = resumes.Resumes
		mem := trace.NewMemory() // shared by in-process workers
		resumes.AddLog(mem)
		traceDir, err := os.MkdirTemp("", "p3-gateway-trace-")
		if err != nil {
			return err
		}
		defer os.RemoveAll(traceDir)
		start := func(id string) (gateway.Instance, error) {
			var cc cache.Client // nil = no cache tier
			if len(ours) > 0 {
				var err error
				if cc, err = cache.NewClient(cache.ClientConfig{Nodes: ours, Config: cfg, Transport: transport.Config{Node: id}}, nil); err != nil {
					return nil, err
				}
			}
			w, err := worker.New(worker.Config{ID: id, RouterAddr: routerAddr, Config: cfg},
				mock.New(mock.Config{PrefillPerToken: o.prefill, DecodePerToken: o.decode, PayloadBytes: payloadBytes, EOSProb: -1}), cc, mem, nil)
			if err != nil {
				return nil, err
			}
			return w, nil
		}
		if o.workerBin != "" {
			start = func(id string) (gateway.Instance, error) {
				file := filepath.Join(traceDir, id+".jsonl")
				resumes.AddFile(file)
				return gateway.StartProcess(o.workerBin, append(workerArgs(o, id, routerAddr, ours), "-trace", file)...)
			}
		}
		pool, err := gateway.NewWorkerPool(o.workers, start)
		if err != nil {
			return err
		}
		defer pool.Close()
		gcfg.Workers = pool
	}

	cl, err := client.New(client.Config{Name: "client-gateway", RouterAddr: routerAddr, Config: cfg}, nil)
	if err != nil {
		return err
	}
	defer cl.Close()
	gcfg.Client = cl

	srv := &http.Server{Handler: gateway.New(gcfg).Handler()}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		srv.Close() // also ends the open event streams
	}()
	fmt.Fprintf(os.Stderr, "gateway: http://%s (router %s, %d %s workers, %d cache nodes)\n",
		hl.Addr(), routerAddr, o.workers, o.model, len(ours))
	if err := srv.Serve(hl); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// cacheNode is an in-process cache node as a pool instance.
type cacheNode struct {
	n    *cache.Node
	dead atomic.Bool
}

func (c *cacheNode) Kill() {
	c.dead.Store(true)
	c.n.Kill()
}

func (c *cacheNode) Dead() bool { return c.dead.Load() }

// workerArgs are the command-line arguments of one worker process.
func workerArgs(o options, id, routerAddr string, cacheNodes map[string]string) []string {
	args := []string{"-id", id, "-router", routerAddr}
	if o.model == "gpt2" {
		args = append(args, "-model", "gpt2", "-python", o.python, "-sidecar", o.sidecar, "-threads", fmt.Sprint(o.threads))
	} else {
		args = append(args, "-prefill", o.prefill.String(), "-decode", o.decode.String(), "-payload", fmt.Sprint(payloadBytes), "-eos", "-1")
	}
	if len(cacheNodes) > 0 {
		var kv []string
		for _, n := range slices.Sorted(maps.Keys(cacheNodes)) {
			kv = append(kv, n+"="+cacheNodes[n])
		}
		args = append(args, "-cache", strings.Join(kv, ","))
	}
	return args
}
