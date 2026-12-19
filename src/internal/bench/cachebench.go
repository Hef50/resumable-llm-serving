// cachebench.go holds the two cache benchmarks: time to first token with a cached
// prefix, and the checkpoint interval's cost and payoff. cmd/cachebench runs them.

package bench

import (
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
	"strconv"
	"time"

	"p3/internal/client"
	"p3/internal/trace"
)

// The two cache benchmarks of task 2.13b. Both run on whatever model the
// LocalConfig builds (cmd/cachebench uses the mock with GPT-2's measured costs, or
// GPT-2 itself), and both need cache nodes.

// registerTimeout bounds the wait for the workers to register before load is sent.
const registerTimeout = 10 * time.Second

// PrefixRow is one time-to-first-token measurement.
type PrefixRow struct {
	Prefix int           // shared prefix length in tokens
	Cached bool          // the prefix was already in the cache tier
	Trial  int           // which prefix (each trial uses a fresh one)
	TTFT   time.Duration // Generate call to first token, at the client
	L      int           // tokens the worker loaded from the cache
}

// PrefixTTFT measures how much a cached shared prefix (a long system prompt or
// document) cuts time to first token. For each prefix length and trial it sends two
// requests that share a fresh prefix and differ only in their suffix: the first
// finds nothing cached and prefills everything; its checkpoint 0 stores the prompt's
// blocks, so the second loads the prefix and prefills only the suffix.
func PrefixTTFT(ctx context.Context, lc LocalConfig, prefixes []int, suffix, trials int, seed uint64) ([]PrefixRow, error) {
	if lc.CacheNodes == 0 {
		return nil, errors.New("bench: PrefixTTFT needs cache nodes")
	}
	l, err := StartLocal(lc)
	if err != nil {
		return nil, err
	}
	defer l.Close()
	if err := l.WaitWorkers(lc.Workers, registerTimeout); err != nil {
		return nil, err
	}
	var rows []PrefixRow
	for _, p := range prefixes {
		for trial := range trials {
			shared := tokens(seed, uint64(p)<<20|uint64(trial), p)
			for i, cached := range []bool{false, true} {
				id := fmt.Sprintf("ttft-%d-%d-%d", p, trial, i)
				prompt := append(slices.Clone(shared), tokens(seed+1, uint64(p)<<20|uint64(trial)<<1|uint64(i), suffix)...)
				ttft, _, err := firstToken(ctx, l.Client, id, prompt, 4)
				if err != nil {
					return rows, err
				}
				rows = append(rows, PrefixRow{Prefix: p, Cached: cached, Trial: trial, TTFT: ttft, L: resumeOf(l.Trace, id, 1).L})
			}
		}
	}
	return rows, nil
}

// KRow is one checkpoint interval: its cost in a failure-free run and its payoff
// after a worker crash.
type KRow struct {
	K          int           // checkpoint interval in tokens; 0 = no checkpoints
	Trial      int           // which prompts (each trial uses its own)
	Throughput float64       // tokens/s of a failure-free request (lower = checkpoint overhead)
	Acks       int           // checkpoints the router acknowledged in that run
	KilledAt   int           // tokens the client had when the worker was killed
	L          int           // tokens the takeover loaded from the cache
	Reprefill  int           // tokens the takeover recomputed
	Pause      time.Duration // longest gap the client saw: detection + reassignment + fetch + prefill
}

// CheckpointSweep runs, for each trial and each k, one failure-free request (overhead)
// and one request whose worker is killed after killAt tokens reach the client
// (recovery). Every k of a trial gets the same prompts. It needs at least two workers
// so the request has somewhere to go.
func CheckpointSweep(ctx context.Context, base LocalConfig, ks []int, promptLen, maxTokens, killAt, trials int, seed uint64) ([]KRow, error) {
	if base.Workers < 2 || base.CacheNodes == 0 {
		return nil, errors.New("bench: CheckpointSweep needs at least 2 workers and cache nodes")
	}
	var rows []KRow
	for trial := range trials {
		for _, k := range ks {
			lc := base
			lc.Config.CheckpointK = k
			row, err := sweepOne(ctx, lc, promptLen, maxTokens, killAt, seed+uint64(trial))
			if err != nil {
				return rows, fmt.Errorf("k=%d, trial %d: %w", k, trial, err)
			}
			row.Trial = trial
			rows = append(rows, row)
		}
	}
	return rows, nil
}

func sweepOne(ctx context.Context, lc LocalConfig, promptLen, maxTokens, killAt int, seed uint64) (KRow, error) {
	row := KRow{K: lc.Config.CheckpointK, KilledAt: killAt}
	l, err := StartLocal(lc)
	if err != nil {
		return row, err
	}
	defer l.Close()
	if err := l.WaitWorkers(lc.Workers, registerTimeout); err != nil {
		return row, err
	}

	clean := fmt.Sprintf("k%d-clean", row.K)
	start := time.Now()
	_, n, err := firstToken(ctx, l.Client, clean, tokens(seed, 1, promptLen), maxTokens)
	if err != nil {
		return row, err
	}
	row.Throughput = float64(n) / time.Since(start).Seconds()
	for _, e := range l.Trace.Events() {
		if e.Kind == trace.KCheckpointAck && e.ReqID == clean {
			row.Acks++
		}
	}

	crash := fmt.Sprintf("k%d-crash", row.K)
	s, err := l.Client.Generate(ctx, client.Request{ReqID: crash, Prompt: tokens(seed, 2, promptLen), MaxTokens: maxTokens})
	if err != nil {
		return row, err
	}
	defer s.Close()
	last := time.Now()
	for n := 1; ; n++ {
		_, err := s.Next(ctx)
		if errors.Is(err, io.EOF) {
			if n <= killAt { // GPT-2 may end an answer early; the mock here never does
				return row, fmt.Errorf("the answer ended after %d tokens, before the kill at %d", n-1, killAt)
			}
			break
		}
		if err != nil {
			return row, err
		}
		if n > 1 { // the gap before token 1 is the prefill, not a pause
			row.Pause = max(row.Pause, time.Since(last))
		}
		last = time.Now()
		if n == killAt && l.KillHolder(crash) == "" {
			return row, errors.New("the request was not assigned when it had to be killed")
		}
	}
	r := resumeOf(l.Trace, crash, 2)
	if r.Epoch < 2 { // the kill came after the worker had generated the whole answer
		return row, errors.New("no takeover happened: the answer was finished before the kill")
	}
	row.L, row.Reprefill = r.L, r.Reprefill
	return row, nil
}

// firstToken runs one request to its Final token. It returns the time to the first
// token and the number of tokens.
func firstToken(ctx context.Context, cl *client.Client, id string, prompt []int32, maxTokens int) (ttft time.Duration, n int, err error) {
	start := time.Now()
	s, err := cl.Generate(ctx, client.Request{ReqID: id, Prompt: prompt, MaxTokens: maxTokens})
	if err != nil {
		return 0, 0, err
	}
	defer s.Close()
	for ; ; n++ {
		_, err := s.Next(ctx)
		if errors.Is(err, io.EOF) {
			return ttft, n, nil
		}
		if err != nil {
			return ttft, n, fmt.Errorf("%s: %w", id, err)
		}
		if n == 0 {
			ttft = time.Since(start)
		}
	}
}

// resumeOf returns the last resume event of reqID with at least the given epoch.
func resumeOf(tr *trace.Log, reqID string, epoch uint64) trace.Event {
	var out trace.Event
	for _, e := range tr.Events() {
		if e.Kind == trace.KResume && e.ReqID == reqID && e.Epoch >= epoch {
			out = e
		}
	}
	return out
}

// tokens returns n tokens of stream (seed, stream), all below the mock's EOS.
func tokens(seed, stream uint64, n int) []int32 {
	r := rand.New(rand.NewPCG(seed, stream))
	out := make([]int32, n)
	for i := range out {
		out[i] = r.Int32N(511)
	}
	return out
}

// WritePrefixCSV writes PrefixTTFT's rows for plotting, times in milliseconds.
func WritePrefixCSV(w io.Writer, rows []PrefixRow) error {
	cw := csv.NewWriter(w)
	cw.Write([]string{"prefix", "cached", "trial", "ttft_ms", "loaded"})
	for _, r := range rows {
		cw.Write([]string{strconv.Itoa(r.Prefix), strconv.FormatBool(r.Cached), strconv.Itoa(r.Trial), ms(r.TTFT), strconv.Itoa(r.L)})
	}
	cw.Flush()
	return cw.Error()
}

// WriteKCSV writes CheckpointSweep's rows for plotting, times in milliseconds.
func WriteKCSV(w io.Writer, rows []KRow) error {
	cw := csv.NewWriter(w)
	cw.Write([]string{"k", "trial", "throughput_tok_s", "acks", "killed_at", "loaded", "reprefill", "pause_ms"})
	for _, r := range rows {
		cw.Write([]string{strconv.Itoa(r.K), strconv.Itoa(r.Trial), strconv.FormatFloat(r.Throughput, 'f', 2, 64), strconv.Itoa(r.Acks),
			strconv.Itoa(r.KilledAt), strconv.Itoa(r.L), strconv.Itoa(r.Reprefill), ms(r.Pause)})
	}
	cw.Flush()
	return cw.Error()
}

func ms(d time.Duration) string {
	return strconv.FormatFloat(float64(d)/float64(time.Millisecond), 'f', 3, 64)
}
