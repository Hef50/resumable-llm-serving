// Command loadgen drives benchmark load and writes CSV. It is a thin wrapper: all
// logic lives in internal/. Task 1.11 (Haresh).
//
// With no -router it starts a router and -workers mock workers in this process.
// With -router it only runs a client against a router that is already running.
//
//	go run ./cmd/loadgen -workers 4 -concurrency 8 -requests 64 -prompt 256 -shared 0.5 -csv out.csv
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	"p3/internal/bench"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/trace"
	"p3/internal/transport"
)

func main() {
	routerAddr := flag.String("router", "", "address of a running router; empty = run router and workers in this process")
	workers := flag.Int("workers", 4, "in-process workers")
	slots := flag.Int("slots", 4, "concurrent requests per in-process worker")
	// Defaults are GPT-2's costs measured by sidecar/spike_kv_roundtrip.py (CPU, 4 threads).
	prefill := flag.Duration("prefill", 1690*time.Microsecond, "mock: compute per prefilled token (GPT-2 measured)")
	decode := flag.Duration("decode", 28920*time.Microsecond, "mock: compute per decoded token (GPT-2 measured)")
	conc := flag.Int("concurrency", 8, "requests in flight")
	reqs := flag.Int("requests", 64, "total requests")
	promptLen := flag.Int("prompt", 256, "prompt length in tokens")
	shared := flag.Float64("shared", 0, "fraction of every prompt shared by all requests")
	maxTokens := flag.Int("max-tokens", 64, "tokens generated per request")
	seed := flag.Uint64("seed", 1, "prompt seed")
	csvPath := flag.String("csv", "", "write per-stream results here")
	flag.Parse()

	cfg := config.Default()
	cfg.WorkerSlots = *slots
	var cl *client.Client
	var tr *trace.Log
	if *routerAddr == "" {
		local, err := bench.StartLocal(bench.LocalConfig{Workers: *workers, Config: cfg, Model: func(string) model.Model {
			// No EOS, so every request generates exactly -max-tokens tokens.
			return mock.New(mock.Config{PrefillPerToken: *prefill, DecodePerToken: *decode, EOSProb: -1})
		}})
		if err != nil {
			fail(err)
		}
		defer local.Close()
		// Requests sent before every worker has registered would pile up on the first ones.
		if err := local.WaitWorkers(*workers, 10*time.Second); err != nil {
			fail(err)
		}
		cl, tr = local.Client, local.Trace
	} else {
		tr = trace.NewMemory()
		var err error
		cl, err = client.New(client.Config{
			Name: "client-load", RouterAddr: *routerAddr, Config: cfg,
			Transport: transport.Config{Node: "client-load"},
		}, tr)
		if err != nil {
			fail(err)
		}
		defer cl.Close()
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	load := bench.Load{
		IDPrefix:    fmt.Sprintf("load-%d", time.Now().UnixNano()), // unique per run
		Concurrency: *conc, Requests: *reqs, PromptLen: *promptLen,
		SharedPrefix: *shared, MaxTokens: *maxTokens, Seed: *seed,
	}
	runErr := bench.Run(ctx, cl, load)

	stats := bench.Streams(tr.Events())
	s := bench.Summarize(stats)
	fmt.Printf("streams %d (done %d), tokens %d, wall %v\n", s.Streams, s.Done, s.Tokens, s.Wall.Round(time.Millisecond))
	fmt.Printf("throughput %.1f tok/s, TTFT p50 %v p99 %v, max gap p99 %v\n",
		s.Throughput, s.TTFTp50.Round(time.Millisecond), s.TTFTp99.Round(time.Millisecond), s.MaxGapP99.Round(time.Millisecond))
	if *csvPath != "" {
		f, err := os.Create(*csvPath)
		if err != nil {
			fail(err)
		}
		if err := bench.WriteCSV(f, stats); err != nil {
			fail(err)
		}
		if err := f.Close(); err != nil {
			fail(err)
		}
	}
	if runErr != nil {
		fail(runErr) // after printing, so a partial run still reports what it measured
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "loadgen:", err)
	os.Exit(1)
}
