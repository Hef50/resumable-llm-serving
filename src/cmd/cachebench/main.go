// Command cachebench runs the cache benchmarks of task 2.13b in one process: time to
// first token with a cold vs a cached shared prefix, and the checkpoint interval k
// (failure-free overhead vs recovery after a worker crash). It runs on the mock model
// or, with -model=gpt2, on GPT-2. It is a thin wrapper: the experiments live in
// internal/bench.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"time"

	"p3/internal/bench"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/gpt2"
	"p3/internal/model/mock"
)

func main() {
	exp := flag.String("exp", "all", "ttft, k, or all")
	workers := flag.Int("workers", 2, "in-process workers")
	cacheNodes := flag.Int("cache-nodes", 3, "in-process cache nodes")
	modelName := flag.String("model", "mock", "mock or gpt2")
	python := flag.String("python", "python", "gpt2: the Python executable (with torch and transformers)")
	sidecar := flag.String("sidecar", "sidecar/gpt2_server.py", "gpt2: path to the sidecar script")
	threads := flag.Int("threads", 4, "gpt2: torch threads per worker")
	// Defaults are GPT-2's costs measured by sidecar/spike_kv_roundtrip.py (CPU, 4 threads).
	prefill := flag.Duration("prefill", 1690*time.Microsecond, "mock prefill cost per token (GPT-2 measured)")
	decode := flag.Duration("decode", 28920*time.Microsecond, "mock decode cost per token (GPT-2 measured)")
	payload := flag.Int("payload", 1179648, "mock KV bytes per block (default = GPT-2 small)")
	prefixes := flag.String("prefixes", "256,1024", "ttft: shared prefix lengths")
	suffix := flag.Int("suffix", 16, "ttft: tokens after the shared prefix")
	trials := flag.Int("trials", 3, "runs per point, each with fresh prompts")
	ks := flag.String("ks", "16,32,64,128,0", "k: checkpoint intervals (0 = off)")
	promptLen := flag.Int("prompt", 256, "k: prompt length")
	maxTokens := flag.Int("max-tokens", 256, "k: tokens per request")
	killAt := flag.Int("kill-at", 100, "k: kill the worker after this many tokens reach the client")
	seed := flag.Uint64("seed", 1, "prompt seed")
	csvTTFT := flag.String("csv-ttft", "", "write the ttft rows to this CSV file")
	csvK := flag.String("csv-k", "", "write the k rows to this CSV file")
	flag.Parse()

	lc := bench.LocalConfig{Workers: *workers, CacheNodes: *cacheNodes, Config: config.Default()}
	switch *modelName {
	case "mock":
		lc.Model = func(string) model.Model {
			return mock.New(mock.Config{EOSProb: -1, PayloadBytes: *payload, PrefillPerToken: *prefill, DecodePerToken: *decode})
		}
		fmt.Printf("mock model with GPT-2's measured costs: prefill %v, decode %v per token, %d-byte blocks\n", *prefill, *decode, *payload)
	case "gpt2":
		lc.Config.WorkerSlots = 1 // the sidecar runs one forward pass at a time anyway
		models := map[string]*gpt2.Model{}
		// The k experiment starts a new cluster per k; its workers reuse the sidecars.
		lc.Model = func(workerID string) model.Model {
			if models[workerID] == nil {
				m, err := gpt2.New(gpt2.Config{Python: *python, Script: *sidecar, Threads: *threads})
				check(err)
				models[workerID] = m
			}
			return models[workerID]
		}
		defer func() {
			for _, m := range models {
				m.Close()
			}
		}()
		fmt.Printf("GPT-2, %d torch threads per worker\n", *threads)
	default:
		check(fmt.Errorf("model %q: want mock or gpt2", *modelName))
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if *exp == "ttft" || *exp == "all" {
		rows, err := bench.PrefixTTFT(ctx, lc, ints(*prefixes), *suffix, *trials, *seed)
		for _, r := range rows {
			fmt.Printf("ttft  prefix %5d  cached %-5v  trial %d  TTFT %9.1f ms  loaded %5d\n",
				r.Prefix, r.Cached, r.Trial, float64(r.TTFT)/float64(time.Millisecond), r.L)
		}
		writeCSV(*csvTTFT, func(f *os.File) error { return bench.WritePrefixCSV(f, rows) })
		check(err)
	}
	if *exp == "k" || *exp == "all" {
		rows, err := bench.CheckpointSweep(ctx, lc, ints(*ks), *promptLen, *maxTokens, *killAt, *trials, *seed)
		for _, r := range rows {
			fmt.Printf("k %4d  trial %d  %7.1f tok/s  acks %3d  killed at %d  loaded %4d  reprefill %4d  pause %8.1f ms\n",
				r.K, r.Trial, r.Throughput, r.Acks, r.KilledAt, r.L, r.Reprefill, float64(r.Pause)/float64(time.Millisecond))
		}
		writeCSV(*csvK, func(f *os.File) error { return bench.WriteKCSV(f, rows) })
		check(err)
	}
}

func ints(s string) []int {
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		check(err)
		out = append(out, n)
	}
	return out
}

// writeCSV writes the rows measured so far, even if the run then failed.
func writeCSV(path string, write func(*os.File) error) {
	if path == "" {
		return
	}
	f, err := os.Create(path)
	check(err)
	defer f.Close()
	check(write(f))
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "cachebench:", err)
		os.Exit(1)
	}
}
