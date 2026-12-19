// Package bench computes benchmark metrics from a trace and drives load (task 1.11,
// Haresh; the failover breakdown is 2.13a, John; cache benchmarks are 2.13b, Haresh).
//
// The stream metrics in this file are measured between two events from the same client
// node, so each uses one clock. The failover breakdown (failover.go) compares times
// across nodes, which is valid only because a benchmark runs every node in one process.
package bench

import (
	"encoding/csv"
	"io"
	"math"
	"slices"
	"strconv"
	"time"

	"p3/internal/trace"
)

// StreamStats summarizes one client stream.
type StreamStats struct {
	Node, ReqID, Stream string
	Start               time.Time     // the client's generate event
	TTFT                time.Duration // first app_deliver - Start
	Total               time.Duration // last app_deliver - Start
	Tokens              int
	MaxGap              time.Duration // longest pause between two tokens; a failover shows up here
	Done                bool          // the Final token was delivered
}

// Streams builds one StreamStats per client stream. events must be in each node's
// append order, which both the memory log and a JSONL file keep.
func Streams(events []trace.Event) []StreamStats {
	type key struct{ node, stream string }
	pos := map[key]int{}        // stream -> its index in out
	last := map[key]time.Time{} // stream -> time of its latest token
	var out []StreamStats
	for _, e := range events {
		k := key{e.Node, e.Stream}
		switch e.Kind {
		case trace.KGenerate:
			if _, seen := pos[k]; !seen {
				pos[k] = len(out)
				out = append(out, StreamStats{Node: e.Node, ReqID: e.ReqID, Stream: e.Stream, Start: e.Time})
			}
		case trace.KAppDeliver:
			i, ok := pos[k]
			if !ok {
				continue // its generate event is not in this trace
			}
			s := &out[i]
			if s.Tokens == 0 {
				s.TTFT = e.Time.Sub(s.Start)
			} else {
				s.MaxGap = max(s.MaxGap, e.Time.Sub(last[k]))
			}
			last[k] = e.Time
			s.Tokens++
			s.Total = e.Time.Sub(s.Start)
			s.Done = s.Done || e.Final
		}
	}
	return out
}

// Summary aggregates a run. Wall and Throughput compare start times across streams,
// so they assume all streams come from one client process (one clock).
type Summary struct {
	Streams, Done, Tokens int
	Wall                  time.Duration // earliest Start to the last token delivered
	Throughput            float64       // tokens per second over Wall
	TTFTp50, TTFTp99      time.Duration
	MaxGapP99             time.Duration
}

// Summarize aggregates per-stream stats into run totals and latency percentiles.
func Summarize(ss []StreamStats) Summary {
	var sum Summary
	var ttft, gaps []time.Duration
	var first, last time.Time
	for _, s := range ss {
		sum.Streams++
		sum.Tokens += s.Tokens
		if s.Done {
			sum.Done++
		}
		if s.Tokens == 0 {
			continue // no first token, so no TTFT
		}
		ttft = append(ttft, s.TTFT)
		gaps = append(gaps, s.MaxGap)
		if first.IsZero() || s.Start.Before(first) {
			first = s.Start
		}
		if end := s.Start.Add(s.Total); end.After(last) {
			last = end
		}
	}
	sum.Wall = last.Sub(first)
	if sum.Wall > 0 {
		sum.Throughput = float64(sum.Tokens) / sum.Wall.Seconds()
	}
	sum.TTFTp50, sum.TTFTp99 = Percentile(ttft, 50), Percentile(ttft, 99)
	sum.MaxGapP99 = Percentile(gaps, 99)
	return sum
}

// Percentile is the nearest-rank p-th percentile (0 for no data).
func Percentile(ds []time.Duration, p float64) time.Duration {
	if len(ds) == 0 {
		return 0
	}
	s := slices.Sorted(slices.Values(ds))
	i := int(math.Ceil(p/100*float64(len(s)))) - 1
	return s[max(0, min(i, len(s)-1))]
}

// WriteCSV writes one row per stream, with times in milliseconds.
func WriteCSV(w io.Writer, ss []StreamStats) error {
	cw := csv.NewWriter(w)
	ms := func(d time.Duration) string { return strconv.FormatFloat(d.Seconds()*1000, 'f', 3, 64) }
	cw.Write([]string{"node", "req", "stream", "ttft_ms", "total_ms", "tokens", "max_gap_ms", "done"})
	for _, s := range ss {
		cw.Write([]string{s.Node, s.ReqID, s.Stream, ms(s.TTFT), ms(s.Total),
			strconv.Itoa(s.Tokens), ms(s.MaxGap), strconv.FormatBool(s.Done)})
	}
	cw.Flush()
	return cw.Error()
}
