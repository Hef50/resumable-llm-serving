// Command bench runs the Sprint 2 core benchmarks that vary a parameter (task
// 2.13a, John) and writes one CSV per benchmark. It is a thin wrapper: the
// measurements come from internal/bench and the trace.
//
//	go run ./cmd/bench throughput -workers 1,2,4,8 -csv bench/results/throughput.csv
//	go run ./cmd/bench failover -prompts 64,256,1024 -csv bench/results/failover.csv
//	go run ./cmd/bench failover -cache 0,3 -csv bench/results/failover-cache.csv
//
// Both run a router and mock workers in this process over localhost TCP. The mock's
// per-token costs default to the ones measured for GPT-2 small on our laptops.
package main

import (
	"context"
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"p3/internal/bench"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "throughput":
		err = throughput(os.Args[2:])
	case "failover":
		err = failover(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "bench:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: bench throughput|failover [flags]   (-h lists a benchmark's flags)")
	os.Exit(2)
}

// costs are the mock model's simulated compute costs.
type costs struct {
	prefill, decode *time.Duration
	payload         *int
}

func costFlags(fs *flag.FlagSet) costs {
	return costs{
		prefill: fs.Duration("prefill", 1690*time.Microsecond, "mock: compute per prefilled token (GPT-2 measured)"),
		decode:  fs.Duration("decode", 28920*time.Microsecond, "mock: compute per decoded token (GPT-2 measured)"),
		payload: fs.Int("payload", 1179648, "mock: KV bytes per cache block (default = GPT-2 small)"),
	}
}

// model has no EOS, so every request generates exactly its token limit.
func (c costs) model(string) model.Model {
	return mock.New(mock.Config{PrefillPerToken: *c.prefill, DecodePerToken: *c.decode, PayloadBytes: *c.payload, EOSProb: -1})
}

// ints parses a comma-separated list of integers, each at least min.
func ints(s string, min int) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < min {
			return nil, fmt.Errorf("bad list %q: want integers >= %d separated by commas", s, min)
		}
		out = append(out, n)
	}
	return out, nil
}

func ms(d time.Duration) string { return strconv.FormatFloat(d.Seconds()*1000, 'f', 1, 64) }

// writeCSV writes rows to path, or does nothing if path is empty.
func writeCSV(path string, rows [][]string) error {
	if path == "" {
		return nil
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	if err := w.WriteAll(rows); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// throughput measures aggregate tokens per second and the per-request decode rate
// for each worker count, under the same offered load.
func throughput(args []string) error {
	fs := flag.NewFlagSet("throughput", flag.ExitOnError)
	workersFlag := fs.String("workers", "1,2,4,8", "worker counts to measure")
	slots := fs.Int("slots", 4, "concurrent requests per worker")
	conc := fs.Int("concurrency", 16, "requests in flight")
	reqs := fs.Int("requests", 32, "requests per worker count")
	promptLen := fs.Int("prompt", 128, "prompt length in tokens")
	maxTokens := fs.Int("max-tokens", 48, "tokens generated per request")
	csvPath := fs.String("csv", "", "write results here")
	c := costFlags(fs)
	fs.Parse(args)
	counts, err := ints(*workersFlag, 1)
	if err != nil {
		return err
	}

	rows := [][]string{{"workers", "slots", "concurrency", "requests", "prompt", "max_tokens", "prefill_ms_per_token", "decode_ms_per_token",
		"tokens", "wall_s", "throughput_tok_s", "request_decode_tok_s_p50", "ttft_p50_ms", "ttft_p99_ms"}}
	fmt.Printf("%8s %10s %18s %22s %12s %12s\n", "workers", "wall", "throughput tok/s", "per-request tok/s p50", "TTFT p50", "TTFT p99")
	for _, n := range counts {
		cfg := config.Default()
		cfg.WorkerSlots = *slots
		local, err := bench.StartLocal(bench.LocalConfig{Workers: n, Config: cfg, Model: c.model})
		if err != nil {
			return err
		}
		if err := local.WaitWorkers(n, 10*time.Second); err != nil {
			local.Close()
			return err
		}
		load := bench.Load{
			IDPrefix: fmt.Sprintf("tp-%d-%d", n, time.Now().UnixNano()), Concurrency: *conc, Requests: *reqs,
			PromptLen: *promptLen, MaxTokens: *maxTokens, Seed: 1,
		}
		err = bench.Run(context.Background(), local.Client, load)
		stats := bench.Streams(local.Trace.Events())
		local.Close()
		if err != nil {
			return fmt.Errorf("%d workers: %w", n, err)
		}
		s := bench.Summarize(stats)
		// A request's decode rate: tokens after the first, over the time they took.
		var rates []float64
		for _, st := range stats {
			if d := st.Total - st.TTFT; st.Tokens > 1 && d > 0 {
				rates = append(rates, float64(st.Tokens-1)/d.Seconds())
			}
		}
		slices.Sort(rates)
		rate := 0.0
		if len(rates) > 0 {
			rate = rates[len(rates)/2]
		}
		fmt.Printf("%8d %10v %18.1f %22.1f %12v %12v\n", n, s.Wall.Round(time.Millisecond), s.Throughput, rate,
			s.TTFTp50.Round(time.Millisecond), s.TTFTp99.Round(time.Millisecond))
		rows = append(rows, []string{strconv.Itoa(n), strconv.Itoa(*slots), strconv.Itoa(*conc), strconv.Itoa(*reqs),
			strconv.Itoa(*promptLen), strconv.Itoa(*maxTokens), ms(*c.prefill), ms(*c.decode),
			strconv.Itoa(s.Tokens), strconv.FormatFloat(s.Wall.Seconds(), 'f', 2, 64),
			strconv.FormatFloat(s.Throughput, 'f', 1, 64), strconv.FormatFloat(rate, 'f', 1, 64),
			ms(s.TTFTp50), ms(s.TTFTp99)})
	}
	return writeCSV(*csvPath, rows)
}

// failover kills the worker serving a request mid-answer and splits the pause the
// client sees into its phases, for each prompt length and each cache tier size (0 =
// no cache: the new worker recomputes the whole context).
func failover(args []string) error {
	fs := flag.NewFlagSet("failover", flag.ExitOnError)
	promptsFlag := fs.String("prompts", "64,256,1024", "prompt lengths to measure")
	cacheFlag := fs.String("cache", "0", "cache node counts to measure (0 = no cache tier; else at least R+F = 3)")
	k := fs.Int("k", 32, "checkpoint interval in tokens, with a cache tier")
	trials := fs.Int("trials", 5, "failovers per prompt length")
	workers := fs.Int("workers", 4, "workers")
	crashAfter := fs.Int("crash-after", 16, "kill the serving worker once this many tokens were delivered")
	maxTokens := fs.Int("max-tokens", 32, "tokens generated per request")
	csvPath := fs.String("csv", "", "write results here")
	c := costFlags(fs)
	fs.Parse(args)
	prompts, err := ints(*promptsFlag, 1)
	if err != nil {
		return err
	}
	caches, err := ints(*cacheFlag, 0)
	if err != nil {
		return err
	}
	if *crashAfter >= *maxTokens {
		return errors.New("-crash-after must be below -max-tokens")
	}

	rows := [][]string{{"cache_nodes", "prompt", "trial", "context", "loaded", "reprefill", "detection_ms", "reassign_ms",
		"fetch_ms", "prefill_ms", "first_token_ms", "total_ms", "client_stall_ms"}}
	fmt.Printf("%6s %8s %8s %8s %10s %10s %9s %9s %9s %9s %13s\n", "cache", "prompt", "context", "loaded", "reprefill", "detection", "reassign", "fetch", "prefill", "total", "client stall")
	for _, nodes := range caches {
		for _, p := range prompts {
			var med [6][]time.Duration
			var last bench.Failover
			for trial := range *trials {
				f, stall, err := oneFailover(c, *workers, nodes, *k, p, *crashAfter, *maxTokens, trial)
				if err != nil {
					return fmt.Errorf("%d cache nodes, prompt %d, trial %d: %w", nodes, p, trial, err)
				}
				last = f
				for i, d := range []time.Duration{f.Detection, f.Reassign, f.Fetch, f.Prefill, f.Total, stall} {
					med[i] = append(med[i], d)
				}
				rows = append(rows, []string{strconv.Itoa(nodes), strconv.Itoa(p), strconv.Itoa(trial), strconv.Itoa(f.Context), strconv.Itoa(f.Loaded),
					strconv.Itoa(f.Reprefill), ms(f.Detection), ms(f.Reassign), ms(f.Fetch), ms(f.Prefill), ms(f.FirstToken), ms(f.Total), ms(stall)})
			}
			m := func(i int) time.Duration { return bench.Percentile(med[i], 50).Round(time.Millisecond) }
			fmt.Printf("%6d %8d %8d %8d %10d %10v %9v %9v %9v %9v %13v   (medians of %d)\n",
				nodes, p, last.Context, last.Loaded, last.Reprefill, m(0), m(1), m(2), m(3), m(4), m(5), *trials)
		}
	}
	return writeCSV(*csvPath, rows)
}

// oneFailover runs one request on a fresh cluster, kills its worker after
// crashAfter tokens, and returns the failover's timeline and the longest pause the
// client saw. With cacheNodes > 0 the workers checkpoint every k tokens, so the new
// worker loads cached blocks instead of recomputing the whole context.
func oneFailover(c costs, workers, cacheNodes, k, promptLen, crashAfter, maxTokens, trial int) (bench.Failover, time.Duration, error) {
	cfg := config.Default()
	cfg.CheckpointK = 0
	if cacheNodes > 0 {
		cfg.CheckpointK = k
	}
	local, err := bench.StartLocal(bench.LocalConfig{Workers: workers, CacheNodes: cacheNodes, Config: cfg, Model: c.model})
	if err != nil {
		return bench.Failover{}, 0, err
	}
	defer local.Close()
	if err := local.WaitWorkers(workers, 10*time.Second); err != nil {
		return bench.Failover{}, 0, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	reqID := fmt.Sprintf("fo-%d-%d", promptLen, trial)
	prompt := bench.Load{PromptLen: promptLen, Seed: uint64(trial) + 1}.Prompt(0)
	st, err := local.Client.Generate(ctx, client.Request{ReqID: reqID, Prompt: prompt, MaxTokens: maxTokens})
	if err != nil {
		return bench.Failover{}, 0, err
	}
	for n := 1; ; n++ {
		if _, err := st.Next(ctx); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return bench.Failover{}, 0, err
		}
		if n == crashAfter && local.KillHolder(reqID) == "" {
			return bench.Failover{}, 0, errors.New("no live worker was serving the request")
		}
	}
	events := local.Trace.Events()
	fos := bench.Failovers(events)
	if len(fos) != 1 {
		return bench.Failover{}, 0, fmt.Errorf("want 1 failover in the trace, found %d", len(fos))
	}
	return fos[0], bench.Streams(events)[0].MaxGap, nil
}
