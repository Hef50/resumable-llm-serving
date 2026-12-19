package worker

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// These tests drive one worker against a scripted fake router over transport.Pipe,
// so they need neither TCP nor the real router.

var mockCfg = mock.Config{EOSProb: -1} // no EOS, so every request runs to MaxTokens

// msg is one message the worker sent, tagged with the connection it came on (1 = the
// first dial).
type msg struct {
	conn int
	m    proto.Message
}

type fakeRouter struct {
	t     *testing.T
	mu    sync.Mutex
	cur   transport.Conn // router end of the newest pipe
	dials int
	in    chan msg
	first *proto.Heartbeat // the heartbeat that registered the worker
}

// dial is the worker's Config.Dial: every call makes a new pipe, like a new TCP connection.
func (f *fakeRouter) dial(context.Context) (transport.Conn, error) {
	wEnd, rEnd := transport.Pipe("w1", "router")
	f.mu.Lock()
	f.dials++
	n := f.dials
	f.cur = rEnd
	f.mu.Unlock()
	go func() {
		for {
			m, err := rEnd.Recv(context.Background())
			if err != nil {
				return
			}
			f.in <- msg{n, m}
		}
	}()
	return wEnd, nil
}

func (f *fakeRouter) send(m proto.Message) {
	f.mu.Lock()
	c := f.cur
	f.mu.Unlock()
	c.Send(m)
}

// expect waits for the first message that matches and fails the test after 2s.
func (f *fakeRouter) expect(what string, match func(msg) bool) msg {
	f.t.Helper()
	deadline := time.After(2 * time.Second)
	for {
		select {
		case m := <-f.in:
			if match(m) {
				return m
			}
		case <-deadline:
			f.t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// quiet fails if a matching message arrives within d.
func (f *fakeRouter) quiet(what string, d time.Duration, match func(msg) bool) {
	f.t.Helper()
	deadline := time.After(d)
	for {
		select {
		case m := <-f.in:
			if match(m) {
				f.t.Fatalf("unexpected %s: %#v", what, m.m)
			}
		case <-deadline:
			return
		}
	}
}

// drain discards everything received so far.
func (f *fakeRouter) drain() {
	for {
		select {
		case <-f.in:
		default:
			return
		}
	}
}

// stream plays the router's commit rule for (reqID, epoch) starting at index from:
// it accepts only the next index, acks cumulatively, and returns the tokens through
// Final.
func (f *fakeRouter) stream(reqID string, epoch uint64, from int32) []int32 {
	f.t.Helper()
	var out []int32
	next := from
	for {
		m := f.expect("a token", isToken(reqID, epoch)).m.(*proto.Token)
		if m.Idx == next {
			out = append(out, m.Tok)
			next++
		}
		f.send(&proto.Ack{ReqID: reqID, Epoch: epoch, Idx: next - 1})
		if m.Idx == next-1 && m.Final {
			return out
		}
	}
}

func isToken(reqID string, epoch uint64) func(msg) bool {
	return func(m msg) bool {
		t, ok := m.m.(*proto.Token)
		return ok && t.ReqID == reqID && t.Epoch == epoch
	}
}

func isHeartbeat(m msg) bool { _, ok := m.m.(*proto.Heartbeat); return ok }

// heartbeatWith matches a heartbeat whose Active list does (or does not) hold reqID.
func heartbeatWith(reqID string, held bool) func(msg) bool {
	return func(m msg) bool {
		hb, ok := m.m.(*proto.Heartbeat)
		return ok && slices.ContainsFunc(hb.Active, func(a proto.ActiveReq) bool { return a.ReqID == reqID }) == held
	}
}

func start(t *testing.T, cfg config.Config, hooks *Hooks) (*Worker, *fakeRouter, *trace.Log) {
	t.Helper()
	return startWith(t, "w1", cfg, nil, trace.NewMemory(), hooks)
}

// startWith starts a worker with an ID, a cache client (nil = none) and a trace of
// the caller's choosing.
func startWith(t *testing.T, id string, cfg config.Config, cc cache.Client, tr *trace.Log, hooks *Hooks) (*Worker, *fakeRouter, *trace.Log) {
	t.Helper()
	f := &fakeRouter{t: t, in: make(chan msg, 100000)}
	w, err := New(Config{ID: id, Config: cfg, Dial: f.dial}, mock.New(mockCfg), cc, tr, hooks)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(w.Kill)
	// Like the real router, talk to the worker only after it has registered.
	f.first = f.expect("the registering heartbeat", isHeartbeat).m.(*proto.Heartbeat)
	return w, f, tr
}

func ref(t *testing.T, prompt []int32, n int) []int32 {
	t.Helper()
	out, err := model.Ref(mock.New(mockCfg), prompt, n)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func count(tr *trace.Log, kind trace.Kind) int {
	n := 0
	for _, e := range tr.Events() {
		if e.Kind == kind {
			n++
		}
	}
	return n
}

var prompt = []int32{5, 17, 99, 3, 250, 8, 41}

func TestRegistersThenStreamsRef(t *testing.T) {
	w, f, _ := start(t, config.ForTests(), nil)
	if hb := f.first; hb.WorkerID != "w1" || hb.Incarnation != w.Incarnation() || hb.Slots != 4 || len(hb.Active) != 0 {
		t.Fatalf("registering heartbeat %+v", hb)
	}
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 30})
	if got, want := f.stream("r1", 1, 1), ref(t, prompt, 30); !slices.Equal(got, want) {
		t.Fatalf("tokens %v, want Ref %v", got, want)
	}
	f.expect("a heartbeat without r1 once Final is acked", heartbeatWith("r1", false))
}

func TestResumesAfterCommittedTokens(t *testing.T) {
	_, f, tr := start(t, config.ForTests(), nil)
	want := ref(t, prompt, 30)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 2, Prompt: prompt, Committed: want[:10], MaxTokens: 30})
	if got := f.stream("r1", 2, 11); !slices.Equal(got, want[10:]) {
		t.Fatalf("tokens 11..30 = %v, want %v", got, want[10:])
	}
	if n := count(tr, trace.KResume); n != 1 {
		t.Fatalf("%d resume events, want 1", n)
	}
	for _, e := range tr.Events() {
		if e.Kind == trace.KResume && (e.N != len(prompt)+10 || e.L != 0 || e.Reprefill != e.N) {
			t.Fatalf("resume event %+v: want a full re-prefill of prompt ‖ committed", e)
		}
	}
}

func TestRetransmitsUntilAcked(t *testing.T) {
	_, f, _ := start(t, config.ForTests(), nil)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 1})
	first := func(m msg) bool { return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx == 1 }
	for range 3 {
		f.expect("token 1 again", first)
	}
	f.send(&proto.Ack{ReqID: "r1", Epoch: 1, Idx: 1})
	time.Sleep(50 * time.Millisecond) // let the ack land, then forget what was in flight
	f.drain()
	f.quiet("a retransmission after the ack", 100*time.Millisecond, first)
}

func TestWindowBoundsUnackedTokens(t *testing.T) {
	cfg := config.ForTests()
	cfg.Window = 4
	_, f, _ := start(t, cfg, nil)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 20})
	f.expect("token 4", func(m msg) bool { return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx == 4 })
	f.quiet("a token past the window", 150*time.Millisecond, func(m msg) bool {
		return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx > 4
	})
	f.send(&proto.Ack{ReqID: "r1", Epoch: 1, Idx: 4})
	f.expect("token 8 after acking 4", func(m msg) bool { return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx == 8 })
}

func TestFenceStopsTheSession(t *testing.T) {
	cfg := config.ForTests()
	cfg.Window = 4 // never acked, so the session stays alive until fenced
	_, f, tr := start(t, cfg, nil)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 1000})
	f.expect("a token", isToken("r1", 1))
	f.send(&proto.Fence{ReqID: "r1", Epoch: 2})
	f.expect("a heartbeat without r1", heartbeatWith("r1", false))
	f.drain()
	f.quiet("a token after the fence", 100*time.Millisecond, isToken("r1", 1))
	if count(tr, trace.KFenced) != 1 {
		t.Fatal("want one fenced event")
	}
	// A late Assign for the fenced epoch must not restart it.
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 1000})
	f.quiet("a token from a fenced epoch", 100*time.Millisecond, isToken("r1", 1))
}

func TestDuplicateStaleAndNewerAssigns(t *testing.T) {
	cfg := config.ForTests()
	cfg.Window = 4
	_, f, tr := start(t, cfg, nil)
	a1 := &proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 50}
	f.send(a1)
	f.expect("an epoch-1 token", isToken("r1", 1))
	f.send(a1) // duplicate: ignored, no second prefill
	time.Sleep(50 * time.Millisecond)
	if n := count(tr, trace.KResume); n != 1 {
		t.Fatalf("%d resumes after a duplicate Assign, want 1", n)
	}
	want := ref(t, prompt, 50)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 2, Prompt: prompt, Committed: want[:2], MaxTokens: 50})
	if got := f.stream("r1", 2, 3); !slices.Equal(got, want[2:]) {
		t.Fatal("epoch 2 did not continue from the committed tokens")
	}
	f.send(a1) // stale, arriving late: ignored
	f.drain()
	f.quiet("an epoch-1 token after epoch 2", 100*time.Millisecond, isToken("r1", 1))
}

func TestSlotsLimitConcurrentRequests(t *testing.T) {
	cfg := config.ForTests()
	cfg.WorkerSlots = 1
	_, f, _ := start(t, cfg, nil)
	r2 := &proto.Assign{ReqID: "r2", Epoch: 1, Prompt: prompt, MaxTokens: 5}
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 5})
	f.expect("a heartbeat holding r1", heartbeatWith("r1", true))
	f.send(r2) // no free slot: ignored
	f.quiet("an r2 token while full", 60*time.Millisecond, isToken("r2", 1))
	f.stream("r1", 1, 1)
	f.expect("a heartbeat with the slot free", heartbeatWith("r1", false))
	f.send(r2) // the router's retransmission now finds a free slot
	f.stream("r2", 1, 1)
}

func TestReconnectResendsHeartbeatAndTokens(t *testing.T) {
	cfg := config.ForTests()
	cfg.Window = 4
	_, f, _ := start(t, cfg, nil)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 50})
	f.expect("token 1", isToken("r1", 1))
	f.mu.Lock()
	f.cur.Close() // the connection dies
	f.mu.Unlock()
	onConn2 := func(match func(msg) bool) func(msg) bool {
		return func(m msg) bool { return m.conn == 2 && match(m) }
	}
	f.expect("a heartbeat holding r1 on the new connection", onConn2(heartbeatWith("r1", true)))
	// Token 1 was already sent on the first connection, so this is a retransmission.
	f.expect("the unacked token 1 resent on the new connection", onConn2(func(m msg) bool {
		return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx == 1
	}))
}

func TestAfterTokenCrashHook(t *testing.T) {
	hooks := &Hooks{AfterToken: func(_ string, _ uint64, idx int32) Action {
		if idx == 3 {
			return Crash
		}
		return Continue
	}}
	_, f, tr := start(t, config.ForTests(), hooks)
	f.send(&proto.Assign{ReqID: "r1", Epoch: 1, Prompt: prompt, MaxTokens: 10})
	for deadline := time.Now().Add(5 * time.Second); count(tr, trace.KWorkerCrash) == 0; {
		if time.Now().After(deadline) {
			t.Fatal("want a worker_crash event")
		}
		time.Sleep(time.Millisecond)
	}
	f.quiet("token 3 or later", 100*time.Millisecond, func(m msg) bool {
		return isToken("r1", 1)(m) && m.m.(*proto.Token).Idx >= 3
	})
	f.quiet("anything from a dead worker", 100*time.Millisecond, func(msg) bool { return true })
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.dials != 1 {
		t.Fatalf("a dead worker redialed (%d dials)", f.dials)
	}
}
