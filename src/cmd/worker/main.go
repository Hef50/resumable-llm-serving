// Command worker runs requests with the mock model or -model=gpt2. It is a thin
// wrapper: all logic lives in internal/. Task 1.7 (Haresh).
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/gpt2"
	"p3/internal/model/mock"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// traceFlushEvery is how soon an event is in the -trace file.
const traceFlushEvery = 100 * time.Millisecond

func main() {
	id := flag.String("id", "w1", "worker node name")
	router := flag.String("router", "127.0.0.1:7000", "router address")
	modelName := flag.String("model", "mock", "mock or gpt2")
	slots := flag.Int("slots", 0, "concurrent requests (0 = the config default)")
	prefill := flag.Duration("prefill", 0, "mock: compute time per prefilled token")
	decode := flag.Duration("decode", 0, "mock: compute time per decoded token")
	payload := flag.Int("payload", 1179648, "mock: KV bytes per block (default = GPT-2 small)")
	eos := flag.Float64("eos", 0, "mock: chance per token that the answer ends (0 = the model's default of 1%, negative = never)")
	cacheNodes := flag.String("cache", "", "cache nodes as id=addr,id=addr (empty = no cache tier)")
	python := flag.String("python", "python", "gpt2: the Python executable (with torch and transformers)")
	sidecar := flag.String("sidecar", "sidecar/gpt2_server.py", "gpt2: path to the sidecar script")
	threads := flag.Int("threads", 4, "gpt2: torch threads; every worker and Ref must use the same")
	traceFile := flag.String("trace", "", "write a JSONL trace to this file")
	flag.Parse()

	cfg := config.Default()
	if *slots > 0 {
		cfg.WorkerSlots = *slots
	}
	var m model.Model
	var modelDone <-chan struct{} // closed if the model's process dies; nil (never) for the mock
	switch *modelName {
	case "mock":
		m = mock.New(mock.Config{PrefillPerToken: *prefill, DecodePerToken: *decode, PayloadBytes: *payload, EOSProb: *eos})
	case "gpt2":
		g, err := gpt2.New(gpt2.Config{Python: *python, Script: *sidecar, Threads: *threads})
		if err != nil {
			fail(err)
		}
		defer g.Close()
		m, modelDone = g, g.Done()
		if *slots == 0 {
			cfg.WorkerSlots = 1 // the sidecar runs one forward pass at a time anyway
		}
	default:
		fail(fmt.Errorf("model %q: want mock or gpt2", *modelName))
	}

	var tr *trace.Log // nil discards events
	if *traceFile != "" {
		f, err := os.Create(*traceFile)
		if err != nil {
			fail(err)
		}
		defer f.Close()
		tr = trace.NewJSONL(f)
		defer tr.Flush()
		go func() { // so that a live worker's trace can be read, and a killed one's is not lost
			for range time.Tick(traceFlushEvery) {
				tr.Flush()
			}
		}()
	}

	var cc cache.Client // nil = no cache tier: no checkpoints, full re-prefill on resume
	if *cacheNodes != "" {
		nodes := map[string]string{}
		for _, kv := range strings.Split(*cacheNodes, ",") {
			nodeID, addr, ok := strings.Cut(kv, "=")
			if !ok {
				fail(fmt.Errorf("-cache: %q is not id=addr", kv))
			}
			nodes[nodeID] = addr
		}
		var err error
		if cc, err = cache.NewClient(cache.ClientConfig{Nodes: nodes, Config: cfg, Transport: transport.Config{Node: *id}}, tr); err != nil {
			fail(err)
		}
	}

	w, err := worker.New(worker.Config{ID: *id, RouterAddr: *router, Config: cfg}, m, cc, tr, nil)
	if err != nil {
		fail(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	select {
	case <-ctx.Done(): // Ctrl-C or kill
	case <-modelDone: // fail-stop together with the sidecar
		fmt.Fprintln(os.Stderr, "worker: the GPT-2 sidecar exited; stopping")
	case <-w.Done(): // the worker stopped itself after a model error (already logged)
	}
	w.Kill()
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "worker:", err)
	os.Exit(1)
}
