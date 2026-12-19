package checker_test

import (
	"strings"
	"testing"

	"p3/internal/checker"
	"p3/internal/model"
	"p3/internal/testkit"
	"p3/internal/trace"
)

var m = testkit.HashModel{Vocab: 64, EOSProb: 0}

// cleanTrace is a correct run: one stream, epoch 1 on w1 commits 1..2, w1 dies,
// epoch 2 on w2 commits 3..n, and every token reaches the app once, in order.
func cleanTrace(t *testing.T, n int) []trace.Event {
	prompt := []int32{1, 2, 3}
	ref, err := model.Ref(m, prompt, n)
	if err != nil {
		t.Fatal(err)
	}
	ev := []trace.Event{
		{Kind: trace.KGenerate, ReqID: "r", Stream: "s", Tokens: prompt, N: n},
		{Kind: trace.KAssign, ReqID: "r", Epoch: 1, Worker: "w1"},
	}
	for i := 1; i <= n; i++ {
		ep := uint64(1)
		if i == 3 {
			ev = append(ev, trace.Event{Kind: trace.KAssign, ReqID: "r", Epoch: 2, Worker: "w2"})
		}
		if i >= 3 {
			ep = 2
		}
		ev = append(ev, trace.Event{Kind: trace.KCommit, ReqID: "r", Epoch: ep, Idx: int32(i), Tok: ref[i-1], Final: i == n})
	}
	for i := 1; i <= n; i++ {
		ev = append(ev, trace.Event{Kind: trace.KAppDeliver, ReqID: "r", Stream: "s", Idx: int32(i), Tok: ref[i-1], Final: i == n})
	}
	return ev
}

func expect(t *testing.T, ev []trace.Event, prop checker.Property, substr string) {
	t.Helper()
	vs := checker.Check(ev, checker.Options{Ref: m})
	for _, v := range vs {
		if v.Prop == prop && strings.Contains(v.Detail, substr) {
			return
		}
	}
	t.Fatalf("expected a P%d violation containing %q, got %v", prop, substr, vs)
}

func TestCleanTracePasses(t *testing.T) {
	if vs := checker.Check(cleanTrace(t, 8), checker.Options{Ref: m}); vs != nil {
		t.Fatalf("clean trace flagged: %v", vs)
	}
}

func TestCatchesDuplicateDelivery(t *testing.T) {
	ev := cleanTrace(t, 8)
	var dup trace.Event
	for _, e := range ev {
		if e.Kind == trace.KAppDeliver && e.Idx == 4 {
			dup = e
		}
	}
	expect(t, append(ev[:len(ev)-2:len(ev)-2], append([]trace.Event{dup}, ev[len(ev)-2:]...)...), checker.P2, "expected")
}

func TestCatchesGapAndReorder(t *testing.T) {
	ev := cleanTrace(t, 8)
	var cut []trace.Event
	for _, e := range ev {
		if !(e.Kind == trace.KAppDeliver && e.Idx == 5) {
			cut = append(cut, e)
		}
	}
	expect(t, cut, checker.P2, "delivered idx 6, expected 5")
}

func TestCatchesStaleEpochCommit(t *testing.T) {
	ev := cleanTrace(t, 8)
	for i, e := range ev {
		if e.Kind == trace.KCommit && e.Idx == 5 {
			ev[i].Epoch = 1 // committed from the old epoch after epoch 2 was assigned
		}
	}
	expect(t, ev, checker.P4, "from epoch 1 after epoch 2")
}

func TestCatchesWrongToken(t *testing.T) {
	ev := cleanTrace(t, 8)
	for i, e := range ev {
		if e.Kind == trace.KAppDeliver && e.Idx == 2 {
			ev[i].Tok = (e.Tok + 1) % 63
		}
	}
	expect(t, ev, checker.P1, "token 2 is")
}

func TestCatchesUnfinishedStream(t *testing.T) {
	ev := cleanTrace(t, 8)
	expect(t, ev[:len(ev)-1], checker.P5, "never completed")
}

func TestCatchesRouterDoubleCommit(t *testing.T) {
	ev := cleanTrace(t, 8)
	var c4 trace.Event
	for _, e := range ev {
		if e.Kind == trace.KCommit && e.Idx == 4 {
			c4 = e
		}
	}
	ev = append([]trace.Event{}, ev...)
	ev = append(ev[:2+5], append([]trace.Event{c4}, ev[2+5:]...)...)
	expect(t, ev, checker.P2, "router committed idx 4, expected")
}

func TestRejectedStreamNotRequiredToFinish(t *testing.T) {
	ev := []trace.Event{
		{Kind: trace.KGenerate, ReqID: "r", Stream: "s", Tokens: []int32{1}, N: 4},
		{Kind: trace.KReject, ReqID: "r", Stream: "s", N: 1},
	}
	if vs := checker.Check(ev, checker.Options{Ref: m}); vs != nil {
		t.Fatalf("rejected stream flagged: %v", vs)
	}
}

func TestStreamStartingAtTheEndIsComplete(t *testing.T) {
	ev := cleanTrace(t, 8)
	ev = append(ev, trace.Event{Kind: trace.KGenerate, ReqID: "r", Stream: "late", Tokens: []int32{1, 2, 3}, N: 8, Have: 8})
	if vs := checker.Check(ev, checker.Options{Ref: m}); vs != nil {
		t.Fatalf("a stream that already has every token was flagged: %v", vs)
	}
	// One that starts before the end and gets nothing is still a liveness failure.
	ev = append(ev, trace.Event{Kind: trace.KGenerate, ReqID: "r", Stream: "stuck", Tokens: []int32{1, 2, 3}, N: 8, Have: 5})
	expect(t, ev, checker.P5, "never completed")
}
