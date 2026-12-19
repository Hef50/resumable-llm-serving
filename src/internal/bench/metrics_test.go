// Tests of the stream metrics and of the load generator's prompts.

package bench

import (
	"bytes"
	"slices"
	"strings"
	"testing"
	"time"

	"p3/internal/trace"
)

func TestStreamsAndSummary(t *testing.T) {
	t0 := time.Unix(1000, 0)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	ev := []trace.Event{
		{Time: at(0), Node: "client-c", Kind: trace.KGenerate, ReqID: "r1", Stream: "s1"},
		{Time: at(5), Node: "client-c", Kind: trace.KGenerate, ReqID: "r2", Stream: "s2"},
		{Time: at(40), Node: "client-c", Kind: trace.KAppDeliver, Stream: "s1", Idx: 1},
		{Time: at(50), Node: "client-c", Kind: trace.KAppDeliver, Stream: "s1", Idx: 2},
		{Time: at(60), Node: "client-c", Kind: trace.KAppDeliver, Stream: "s2", Idx: 1},
		{Time: at(400), Node: "client-c", Kind: trace.KAppDeliver, Stream: "s1", Idx: 3, Final: true}, // a failover pause
		{Time: at(500), Node: "router", Kind: trace.KCommit, ReqID: "r1"},                             // other kinds are ignored
	}
	ss := Streams(ev)
	if len(ss) != 2 {
		t.Fatalf("%d streams, want 2", len(ss))
	}
	s1, s2 := ss[0], ss[1]
	if s1.TTFT != 40*time.Millisecond || s1.Tokens != 3 || s1.MaxGap != 350*time.Millisecond || !s1.Done || s1.Total != 400*time.Millisecond {
		t.Fatalf("s1 = %+v", s1)
	}
	if s2.TTFT != 55*time.Millisecond || s2.Tokens != 1 || s2.Done {
		t.Fatalf("s2 = %+v", s2)
	}
	sum := Summarize(ss)
	if sum.Streams != 2 || sum.Done != 1 || sum.Tokens != 4 || sum.Wall != 400*time.Millisecond || sum.Throughput != 10 {
		t.Fatalf("summary %+v", sum)
	}
	var buf bytes.Buffer
	if err := WriteCSV(&buf, ss); err != nil || strings.Count(buf.String(), "\n") != 3 {
		t.Fatalf("CSV (err %v):\n%s", err, buf.String())
	}
}

func TestPercentile(t *testing.T) {
	var ds []time.Duration
	for i := 1; i <= 100; i++ {
		ds = append(ds, time.Duration(i))
	}
	if Percentile(ds, 50) != 50 || Percentile(ds, 99) != 99 || Percentile(ds, 100) != 100 || Percentile(nil, 50) != 0 {
		t.Fatal("nearest-rank percentile is wrong")
	}
}

func TestPromptSharesExactlyThePrefix(t *testing.T) {
	l := Load{PromptLen: 100, SharedPrefix: 0.25, Seed: 9}
	a, b := l.Prompt(0), l.Prompt(1)
	if !slices.Equal(a[:25], b[:25]) || slices.Equal(a[25:], b[25:]) || !slices.Equal(a, l.Prompt(0)) {
		t.Fatal("want an identical 25-token prefix, different suffixes, and deterministic prompts")
	}
	for _, tok := range a {
		if tok < 0 || tok >= 511 {
			t.Fatalf("token %d would collide with the mock's EOS", tok)
		}
	}
}
