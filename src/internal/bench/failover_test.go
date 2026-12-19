package bench

import (
	"testing"
	"time"

	"p3/internal/trace"
)

func TestFailoversSplitsThePhases(t *testing.T) {
	t0 := time.Unix(1000, 0)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	ev := []trace.Event{
		{Time: at(0), Kind: trace.KAssign, ReqID: "r", Epoch: 1, Worker: "w1", Incarnation: 7},
		{Time: at(10), Kind: trace.KCommit, ReqID: "r", Epoch: 1, Idx: 1},
		{Time: at(100), Kind: trace.KWorkerCrash, Worker: "w1", Incarnation: 7},
		{Time: at(1000), Kind: trace.KDeclaredDead, Worker: "w1", Incarnation: 7},
		{Time: at(1005), Kind: trace.KAssign, ReqID: "r", Epoch: 2, Worker: "w2", Incarnation: 9},
		{Time: at(1105), Kind: trace.KResume, ReqID: "r", Epoch: 2, N: 300, L: 256, Reprefill: 44, FetchMicros: 30_000},
		{Time: at(1107), Kind: trace.KCommit, ReqID: "r", Epoch: 2, Idx: 2},
		{Time: at(1200), Kind: trace.KCommit, ReqID: "r", Epoch: 2, Idx: 3},
		// A falsely suspected worker: declared dead with no crash. Not a failover.
		{Time: at(0), Kind: trace.KAssign, ReqID: "q", Epoch: 1, Worker: "w3", Incarnation: 1},
		{Time: at(900), Kind: trace.KDeclaredDead, Worker: "w3", Incarnation: 1},
		{Time: at(905), Kind: trace.KAssign, ReqID: "q", Epoch: 2, Worker: "w2", Incarnation: 9},
		{Time: at(950), Kind: trace.KResume, ReqID: "q", Epoch: 2, N: 10, Reprefill: 10},
		{Time: at(960), Kind: trace.KCommit, ReqID: "q", Epoch: 2, Idx: 1},
	}
	fs := Failovers(ev)
	if len(fs) != 1 {
		t.Fatalf("want 1 failover, got %+v", fs)
	}
	ms := time.Millisecond
	want := Failover{ReqID: "r", Epoch: 2, From: "w1", To: "w2", Context: 300, Loaded: 256, Reprefill: 44,
		Detection: 900 * ms, Reassign: 5 * ms, Fetch: 30 * ms, Prefill: 70 * ms, FirstToken: 2 * ms, Total: 1007 * ms}
	if fs[0] != want {
		t.Fatalf("got  %+v\nwant %+v", fs[0], want)
	}
	if sum := want.Detection + want.Reassign + want.Fetch + want.Prefill + want.FirstToken; sum != want.Total {
		t.Fatalf("phases add up to %v, total is %v", sum, want.Total)
	}
}
