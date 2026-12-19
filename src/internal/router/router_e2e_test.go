package router_test

// End-to-end tests of the router, client library, transport and checker, using
// testkit's fake workers (the real worker is task 1.7). Every test ends with the
// P1/P2/P4/P5 checker over the whole trace.

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/config"
	"p3/internal/proto"
	"p3/internal/router"
	"p3/internal/testkit"
	"p3/internal/trace"
	"p3/internal/transport"
)

const liveness = 30 * time.Second // generous: P5 is checked by "finishes at all"

func prompt(seed int64, n int) []int32 {
	r := rand.New(rand.NewSource(seed))
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(r.Intn(500))
	}
	return p
}

// runAll starts n requests on one client and returns each request's tokens.
func runAll(t *testing.T, c *testkit.Cluster, cl *client.Client, n, maxTokens int) [][]int32 {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	out := make([][]int32, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		s, err := cl.Generate(ctx, client.Request{ReqID: fmt.Sprintf("r%d", i), Prompt: prompt(int64(i), 8), MaxTokens: maxTokens})
		if err != nil {
			t.Fatal(err)
		}
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			toks, err := testkit.Collect(ctx, s)
			if err != nil {
				t.Errorf("r%d: %v after %d tokens", i, err, len(toks))
			}
			out[i] = toks
		}(i)
	}
	wg.Wait()
	for i, toks := range out {
		if want := c.RefOf(prompt(int64(i), 8), maxTokens); !slices.Equal(toks, want) {
			t.Errorf("r%d: got %d tokens, want Ref with %d", i, len(toks), len(want))
		}
	}
	return out
}

func count(events []trace.Event, kind trace.Kind, req string) int {
	n := 0
	for _, e := range events {
		if e.Kind == kind && (req == "" || e.ReqID == req) {
			n++
		}
	}
	return n
}

func TestNormalCase(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 1, Workers: 3})
	runAll(t, c, c.NewClient("c1"), 12, 40)
	c.Check()
	st := c.Router.Status()
	if len(st.Workers) != 3 || st.Queued != 0 {
		t.Fatalf("status: %+v", st)
	}
}

func TestMessageFaultsOnEveryLink(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 2, Workers: 3})
	c.Inj.Set(transport.Link{From: "*", To: "*"}, transport.Faults{
		Drop: 0.2, Dup: 0.2, Reorder: 0.2, Jitter: 2 * time.Millisecond,
	})
	runAll(t, c, c.NewClient("c1"), 8, 60)
	c.Check()
}

func TestWorkerCrashFailsOver(t *testing.T) {
	var crashed atomic.Bool
	c := testkit.Start(t, testkit.Options{Seed: 3, Workers: 3, AfterToken: func(c *testkit.Cluster, w, req string, ep uint64, idx int32) bool {
		return req == "r0" && idx == 17 && !crashed.Swap(true)
	}})
	runAll(t, c, c.NewClient("c1"), 4, 50)
	c.Check()
	ev := c.Trace.Events()
	if !crashed.Load() || count(ev, trace.KDeclaredDead, "") == 0 || count(ev, trace.KAssign, "r0") < 2 {
		t.Fatalf("expected a crash, a declared-dead worker and a reassignment of r0")
	}
}

func TestRestartedWorkerFailsOverWithoutTimeout(t *testing.T) {
	var crashed atomic.Bool
	c := testkit.Start(t, testkit.Options{Seed: 4, Workers: 1, AfterToken: func(c *testkit.Cluster, w, req string, ep uint64, idx int32) bool {
		if idx == 10 && !crashed.Swap(true) {
			go c.StartWorker(w) // restart at once with a new incarnation
			return true
		}
		return false
	}})
	start := time.Now()
	runAll(t, c, c.NewClient("c1"), 1, 30)
	c.Check()
	if count(c.Trace.Events(), trace.KAssign, "r0") < 2 {
		t.Fatal("no reassignment after restart")
	}
	t.Logf("finished in %v", time.Since(start))
}

func TestFalseSuspicionIsFenced(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 5, Workers: 2, Model: testkit.HashModel{Vocab: 512, Delay: 2 * time.Millisecond}})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	s, _ := cl.Generate(ctx, client.Request{ReqID: "r0", Prompt: prompt(0, 8), MaxTokens: 200})
	// Wait until r0 is running, then partition its worker (still alive and
	// generating) from the router until it is declared dead, and heal.
	var holder string
	for holder == "" {
		for _, r := range c.Router.Status().Requests {
			if r.ReqID == "r0" && r.Committed > 5 {
				holder = r.Worker
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	heal := c.Inj.Partition([]string{holder}, []string{router.NodeName})
	for count(c.Trace.Events(), trace.KDeclaredDead, "") == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	time.Sleep(30 * time.Millisecond) // the old worker keeps generating meanwhile
	heal()
	toks, err := testkit.Collect(ctx, s)
	if err != nil || !slices.Equal(toks, c.RefOf(prompt(0, 8), 200)) {
		t.Fatalf("stream: err=%v, %d tokens", err, len(toks))
	}
	c.Check()
	ev := c.Trace.Events()
	if count(ev, trace.KFenced, "r0") == 0 && count(ev, trace.KFenceDrop, "r0") == 0 {
		t.Fatal("the falsely suspected worker was never fenced")
	}
	alive := 0
	for _, w := range c.Router.Status().Workers {
		if w.Alive {
			alive++
		}
	}
	if alive != 2 {
		t.Fatalf("the falsely suspected worker should be live again: %+v", c.Router.Status().Workers)
	}
}

func TestStaleIncarnationHeartbeatIgnored(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 6})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	raw, err := transport.Dial(ctx, c.Addr(), transport.Config{Node: "w9"})
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	raw.Send(&proto.Heartbeat{WorkerID: "w9", Incarnation: 200, Slots: 1})
	raw.Send(&proto.Heartbeat{WorkerID: "w9", Incarnation: 100, Slots: 1}) // delayed, from a dead process
	time.Sleep(50 * time.Millisecond)
	for _, w := range c.Router.Status().Workers {
		if w.ID == "w9" && (w.Incarnation != 200 || !w.Alive) {
			t.Fatalf("stale incarnation changed the worker: %+v", w)
		}
	}
	if count(c.Trace.Events(), trace.KDeclaredDead, "") != 0 {
		t.Fatal("stale heartbeat caused a failover")
	}
}

func TestRejects(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 7, Workers: 1})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	ok, _ := cl.Generate(ctx, client.Request{ReqID: "r0", Prompt: []int32{1, 2}, MaxTokens: 5})
	if _, err := testkit.Collect(ctx, ok); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		req  client.Request
		code proto.RejectCode
	}{
		{client.Request{ReqID: "r0", Prompt: []int32{1, 3}, MaxTokens: 5}, proto.RejectParamMismatch},
		{client.Request{ReqID: "r0", Prompt: []int32{1, 2}, MaxTokens: 6}, proto.RejectParamMismatch},
		{client.Request{ReqID: "r1", Prompt: nil, MaxTokens: 5}, proto.RejectBadRequest},
		{client.Request{ReqID: "r2", Prompt: []int32{1}, MaxTokens: 0}, proto.RejectBadRequest},
	}
	for _, tc := range cases {
		s, _ := cl.Generate(ctx, tc.req)
		_, err := s.Next(ctx)
		var rj *client.RejectError
		if !errors.As(err, &rj) || rj.Code != tc.code {
			t.Errorf("%+v: got %v, want reject code %d", tc.req, err, tc.code)
		}
	}
	c.Check()
}

func TestContextTooLongRejected(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 8, Workers: 1})
	c.Router.Close()
	l, _ := transport.Listen("127.0.0.1:0", transport.Config{Node: router.NodeName})
	r, err := router.New(router.Config{Config: c.Cfg, MaxContext: 10}, l, c.Trace)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	cl, _ := client.New(client.Config{Name: "client-x", RouterAddr: l.Addr(), Config: c.Cfg}, c.Trace)
	defer cl.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	s, _ := cl.Generate(ctx, client.Request{ReqID: "r", Prompt: make([]int32, 8), MaxTokens: 3})
	var rj *client.RejectError
	if _, err := s.Next(ctx); !errors.As(err, &rj) || rj.Code != proto.RejectContextTooLong {
		t.Fatalf("got %v", err)
	}
}

func TestClientReconnectMidStream(t *testing.T) {
	var kills atomic.Int32
	c := testkit.Start(t, testkit.Options{Seed: 9, Workers: 2})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	s, _ := cl.Generate(ctx, client.Request{ReqID: "r0", Prompt: prompt(0, 8), MaxTokens: 150})
	var got []int32
	for {
		tok, err := s.Next(ctx)
		if err != nil {
			break
		}
		got = append(got, tok.Tok)
		if tok.Idx%25 == 0 {
			c.Inj.KillConns("client-c1") // right after a burst of tokens
			kills.Add(1)
		}
	}
	if !slices.Equal(got, c.RefOf(prompt(0, 8), 150)) || kills.Load() == 0 {
		t.Fatalf("got %d tokens after %d kills", len(got), kills.Load())
	}
	c.Check()
	if count(c.Trace.Events(), trace.KClientResume, "r0") == 0 {
		t.Fatal("client never resumed")
	}
}

func TestDroppedClientAcks(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 10, Workers: 2})
	c.Inj.DropIf(transport.Link{From: "client-*", To: "*"}, func(m proto.Message) bool {
		_, ok := m.(*proto.ClientAck)
		return ok && rand.Float64() < 0.8
	})
	runAll(t, c, c.NewClient("c1"), 4, 80)
	c.Check()
}

func TestRequestFinishesWhileClientAway(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 11, Workers: 1})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	s, _ := cl.Generate(ctx, client.Request{ReqID: "r0", Prompt: prompt(0, 8), MaxTokens: 60})
	if _, err := s.Next(ctx); err != nil {
		t.Fatal(err)
	}
	heal := c.Inj.Partition([]string{"client-c1"}, []string{router.NodeName})
	c.Inj.KillConns("client-c1")
	for count(c.Trace.Events(), trace.KRequestDone, "r0") == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	heal()
	rest, err := testkit.Collect(ctx, s)
	if err != nil || len(rest) != len(c.RefOf(prompt(0, 8), 60))-1 {
		t.Fatalf("after reconnect: err=%v, %d tokens", err, len(rest))
	}
	c.Check()
}

func TestTwoStreamsOneGeneration(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 12, Workers: 2})
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	req := client.Request{ReqID: "shared", Prompt: prompt(3, 8), MaxTokens: 70}
	a, _ := c.NewClient("a").Generate(ctx, req)
	b, _ := c.NewClient("b").Generate(ctx, req)
	var wg sync.WaitGroup
	res := make([][]int32, 2)
	for i, s := range []*client.Stream{a, b} {
		wg.Add(1)
		go func(i int, s *client.Stream) {
			defer wg.Done()
			res[i], _ = testkit.Collect(ctx, s)
		}(i, s)
	}
	wg.Wait()
	want := c.RefOf(req.Prompt, req.MaxTokens)
	if !slices.Equal(res[0], want) || !slices.Equal(res[1], want) {
		t.Fatalf("streams: %d and %d tokens, want %d each", len(res[0]), len(res[1]), len(want))
	}
	ev := c.Trace.Events()
	if count(ev, trace.KAssign, "shared") != 1 || count(ev, trace.KCommit, "shared") != len(want) {
		t.Fatal("two streams must share one generation")
	}
	c.Check()
}

func TestQueueWhenNoFreeSlot(t *testing.T) {
	cfg := config.ForTests()
	cfg.WorkerSlots = 1
	c2 := testkit.Start(t, testkit.Options{Seed: 13, Workers: 1, Config: cfg})
	runAll(t, c2, c2.NewClient("c1"), 5, 20)
	c2.Check()
	if count(c2.Trace.Events(), trace.KQueued, "") == 0 {
		t.Fatal("with one slot, later requests should queue")
	}
}

// A caller that already has every token of a finished request gets an empty stream
// that ends, not one that waits forever.
func TestGenerateAtOrPastTheEndFinishes(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 14, Workers: 1})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req := client.Request{ReqID: "r0", Prompt: prompt(0, 8), MaxTokens: 30}
	first, _ := cl.Generate(ctx, req)
	all, err := testkit.Collect(ctx, first)
	if err != nil {
		t.Fatal(err)
	}
	for _, have := range []int{len(all), len(all) + 5} {
		req.Have = have
		s, _ := cl.Generate(ctx, req)
		if got, err := testkit.Collect(ctx, s); err != nil || len(got) != 0 {
			t.Fatalf("Have=%d of %d: got %d tokens, err=%v; want an empty stream that ends", have, len(all), len(got), err)
		}
	}
	req.Have = len(all) - 3
	s, _ := cl.Generate(ctx, req)
	if got, err := testkit.Collect(ctx, s); err != nil || !slices.Equal(got, all[len(all)-3:]) {
		t.Fatalf("Have=%d: got %d tokens, err=%v; want the last 3", req.Have, len(got), err)
	}
	c.Check()
}

// Closing a stream removes its reader at the router. The generation continues, and
// a later stream still gets all of it.
func TestClosedStreamStopsBeingAReader(t *testing.T) {
	c := testkit.Start(t, testkit.Options{Seed: 15, Workers: 1, Model: testkit.HashModel{Vocab: 512, Delay: 2 * time.Millisecond}})
	cl := c.NewClient("c1")
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	req := client.Request{ReqID: "r0", Prompt: prompt(0, 8), MaxTokens: 150}
	readers := func() int {
		for _, r := range c.Router.Status().Requests {
			if r.ReqID == "r0" {
				return r.Readers
			}
		}
		return -1
	}
	s, _ := cl.Generate(ctx, req)
	for range 5 {
		if _, err := s.Next(ctx); err != nil {
			t.Fatal(err)
		}
	}
	if n := readers(); n != 1 {
		t.Fatalf("an open stream is one reader, got %d", n)
	}
	s.Close()
	for deadline := time.Now().Add(2 * time.Second); readers() != 0; {
		if time.Now().After(deadline) {
			t.Fatalf("the router still has %d readers after Close", readers())
		}
		time.Sleep(5 * time.Millisecond)
	}
	if _, err := s.Next(ctx); !errors.Is(err, client.ErrClosed) {
		t.Fatalf("Next after Close: %v", err)
	}
	again, _ := cl.Generate(ctx, req)
	if got, err := testkit.Collect(ctx, again); err != nil || !slices.Equal(got, c.RefOf(req.Prompt, req.MaxTokens)) {
		t.Fatalf("a new stream after Close: %d tokens, err=%v", len(got), err)
	}
	// The closed stream never finished, which P5 would flag, so check the rest.
	if vs := checker.Check(c.Trace.Events(), checker.Options{Ref: c.Ref(), Props: []checker.Property{checker.P1, checker.P2, checker.P4}}); vs != nil {
		t.Fatal(vs)
	}
}

// TestRandomized is the multi-seed protocol stress: message faults on every link,
// random worker crashes (with restarts) and client connection kills, many
// concurrent requests. Each seed is checked for P1, P2, P4 and P5.
func TestRandomized(t *testing.T) {
	seeds := 50
	if testing.Short() {
		seeds = 10
	}
	for seed := int64(1); seed <= int64(seeds); seed++ {
		seed := seed
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewSource(seed))
			var mu sync.Mutex
			crashAt := map[string]int32{}
			for i := 0; i < 3; i++ {
				crashAt[fmt.Sprintf("r%d", rng.Intn(6))] = int32(1 + rng.Intn(40))
			}
			c := testkit.Start(t, testkit.Options{Seed: seed, Workers: 3,
				AfterToken: func(c *testkit.Cluster, w, req string, ep uint64, idx int32) bool {
					mu.Lock()
					defer mu.Unlock()
					if crashAt[req] == idx {
						delete(crashAt, req)
						go func() { time.Sleep(50 * time.Millisecond); c.StartWorker(w) }()
						return true
					}
					return false
				}})
			c.Inj.Set(transport.Link{From: "*", To: "*"}, transport.Faults{
				Drop: 0.1 * rng.Float64(), Dup: 0.1 * rng.Float64(), Reorder: 0.1 * rng.Float64(),
				Jitter: time.Duration(rng.Intn(3)) * time.Millisecond,
			})
			stop := make(chan struct{})
			// False suspicion: cut a live worker off from the router for longer than
			// FailureTimeout, then heal while it is still generating.
			victim := fmt.Sprintf("w%d", 1+rng.Intn(3))
			cutAt := time.Duration(rng.Intn(150)) * time.Millisecond
			cutFor := c.Cfg.Timing.FailureTimeout + time.Duration(50+rng.Intn(150))*time.Millisecond
			go func() {
				select {
				case <-stop:
					return
				case <-time.After(cutAt):
				}
				heal := c.Inj.Partition([]string{victim}, []string{router.NodeName})
				time.Sleep(cutFor)
				heal()
			}()
			go func() {
				for {
					select {
					case <-stop:
						return
					case <-time.After(time.Duration(50+rng.Intn(100)) * time.Millisecond):
						c.Inj.KillConns("client-c1")
					}
				}
			}()
			runAll(t, c, c.NewClient("c1"), 6, 50)
			close(stop)
			c.Check()
			ev := c.Trace.Events()
			t.Logf("crashes=%d declared_dead=%d assigns=%d stale_dropped=%d client_resumes=%d",
				count(ev, trace.KWorkerCrash, ""), count(ev, trace.KDeclaredDead, ""), count(ev, trace.KAssign, ""),
				count(ev, trace.KFenceDrop, ""), count(ev, trace.KClientResume, ""))
		})
	}
}
