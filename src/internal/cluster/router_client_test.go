package cluster_test

// Haresh's half of task 1.10: tests of John's transport, router and client (plan §5).
// Every test ends with the checker (P1, P2, P4, P5), so it checks the specification,
// not just "it didn't crash". Rerun one seed with -run 'TestName/seed=7'.

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// P1, P2: drops, duplicates, reordering and delay on every link at once.
func TestMessageFaultsEveryLink(t *testing.T) {
	for seed := int64(1); seed <= int64(*seeds); seed++ {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			c := cluster.New(t, cluster.Options{Seed: seed, Workers: 3})
			c.Injector().Set(transport.Link{From: "*", To: "*"},
				transport.Faults{Drop: 0.2, Dup: 0.2, Reorder: 0.2, Jitter: 2 * time.Millisecond})
			runAll(t, c, seed, 8, 40)
			requireOK(t, c, seed)
		})
	}
}

// P2, client receipt (TA feedback): every ClientAck is lost, so the router never
// learns what arrived and keeps retransmitting. The client must still deliver each
// token exactly once.
func TestDroppedClientAcks(t *testing.T) {
	c := cluster.New(t, cluster.Options{Seed: 1, Workers: 2})
	c.Injector().DropIf(transport.Link{From: "client-*", To: "router"}, func(m proto.Message) bool {
		_, ok := m.(*proto.ClientAck)
		return ok
	})
	runAll(t, c, 1, 4, 60)
	requireOK(t, c, 1)
}

// P2, client receipt: the connection dies right after a burst of Delivers. The
// client must reconnect and resume from what it actually handed to the app.
func TestKillClientConnAfterBurst(t *testing.T) {
	models, ref := slowMock(2 * time.Millisecond)
	c := cluster.New(t, cluster.Options{Seed: 2, Workers: 2, Model: models, Ref: ref})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt(2, 12), MaxTokens: 100})
	if err != nil {
		t.Fatal(err)
	}
	for range 10 {
		if _, err := s.Next(ctx); err != nil {
			t.Fatal(err)
		}
	}
	c.Injector().KillConns("client-c1")
	if _, err := cluster.Drain(ctx, s); err != nil {
		t.Fatal(err)
	}
	if len(events(c, trace.KClientResume, "r1")) == 0 {
		t.Fatal("the client never resent Generate after its connection died")
	}
	requireOK(t, c, 2)
}

// P1, P2, P5, client receipt: the client is cut off until the request finishes at
// the router, then reconnects and gets the rest from the committed log.
func TestRequestFinishesWhileClientAway(t *testing.T) {
	models, ref := slowMock(time.Millisecond)
	c := cluster.New(t, cluster.Options{Seed: 3, Workers: 2, Model: models, Ref: ref})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt(3, 10), MaxTokens: 60})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Next(ctx); err != nil { // the stream has started
		t.Fatal(err)
	}
	heal := c.Injector().Partition([]string{"client-c1"}, []string{"router"})
	c.Injector().KillConns("client-c1") // force the reconnect path; nothing gets through until heal
	waitFor(t, "r1 to finish at the router", func() bool {
		st, ok := reqStatus(c, "r1")
		return ok && st.Done
	})
	heal()
	rest, err := cluster.Drain(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	if len(rest) != 59 {
		t.Fatalf("got %d more tokens after reconnecting, want 59", len(rest))
	}
	if len(events(c, trace.KClientResume, "r1")) == 0 {
		t.Fatal("the client never resent Generate after the partition")
	}
	requireOK(t, c, 3)
}

// P1, P2, client receipt: three readers of one reqID at once (two clients, and two
// streams on one client). Each gets the full stream, and there is one generation.
func TestConcurrentReadersShareOneGeneration(t *testing.T) {
	models, ref := slowMock(time.Millisecond)
	c := cluster.New(t, cluster.Options{Seed: 4, Workers: 2, Model: models, Ref: ref})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	a, b := c.NewClient("a"), c.NewClient("b")
	req := client.Request{ReqID: "shared", Prompt: prompt(4, 10), MaxTokens: 50}
	var streams []*client.Stream
	for _, cl := range []*client.Client{a, b, a} {
		s, err := cl.Generate(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		streams = append(streams, s)
	}
	got := make([][]client.Token, len(streams))
	var wg sync.WaitGroup
	for i, s := range streams {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i], _ = cluster.Drain(ctx, s)
		}()
	}
	wg.Wait()
	for i := range got {
		if len(got[i]) != 50 || !slices.Equal(got[i], got[0]) {
			t.Fatalf("stream %d got %d tokens, different from stream 0", i, len(got[i]))
		}
	}
	if n := len(events(c, trace.KAssign, "shared")); n != 1 {
		t.Fatalf("%d assignments for one reqID with no failures; want one generation", n)
	}
	requireOK(t, c, 4)
}

// P4 variant (a), false suspicion (TA feedback): partition a live worker until the
// router declares it dead and reassigns its request, then heal while the old worker
// is still retransmitting epoch-1 tokens. None of them may be committed, and the old
// worker must stop once it is fenced.
func TestFalseSuspicionOldWorkerKeepsSending(t *testing.T) {
	models, ref := slowMock(3 * time.Millisecond)
	c := cluster.New(t, cluster.Options{Seed: 5, Workers: 2, Model: models, Ref: ref})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt(5, 10), MaxTokens: 200})
	if err != nil {
		t.Fatal(err)
	}
	for range 5 {
		if _, err := s.Next(ctx); err != nil {
			t.Fatal(err)
		}
	}
	st, _ := reqStatus(c, "r1")
	old := st.Worker
	heal := c.Injector().Partition([]string{old}, []string{"router"})
	waitFor(t, "the router to reassign r1", func() bool {
		st, _ := reqStatus(c, "r1")
		return st.Epoch >= 2
	})
	heal() // the old worker is alive and still holds epoch 1
	if _, err := cluster.Drain(ctx, s); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the old worker to stop epoch 1 after a Fence", func() bool {
		return slices.ContainsFunc(events(c, trace.KFenced, "r1"), func(e trace.Event) bool {
			return e.Node == old && e.Epoch == 1
		})
	})
	requireOK(t, c, 5) // P4: no commit under epoch 1 after epoch 2 was assigned
}

// Client retries: a second Generate with the same reqID replays the same output
// without generating again. One with different parameters is rejected.
func TestDuplicateGenerate(t *testing.T) {
	c := cluster.New(t, cluster.Options{Seed: 6, Workers: 2})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cl := c.NewClient("c1")
	req := client.Request{ReqID: "r1", Prompt: prompt(6, 9), MaxTokens: 30}
	run := func(r client.Request) ([]client.Token, error) {
		s, err := cl.Generate(ctx, r)
		if err != nil {
			return nil, err
		}
		return cluster.Drain(ctx, s)
	}
	first, err := run(req)
	if err != nil {
		t.Fatal(err)
	}
	second, err := run(req) // the request is already done: this is a replay
	if err != nil || !slices.Equal(first, second) {
		t.Fatalf("retry got %v (err %v), want the first run's tokens", second, err)
	}
	if n := len(events(c, trace.KAssign, "r1")); n != 1 {
		t.Fatalf("%d assignments; a retry must not generate again", n)
	}
	bad := req
	bad.MaxTokens++
	var rej *client.RejectError
	if _, err := run(bad); !errors.As(err, &rej) || rej.Code != proto.RejectParamMismatch {
		t.Fatalf("same reqID with a different MaxTokens: got err %v, want RejectParamMismatch", err)
	}
	requireOK(t, c, 6)
}

// Shared randomized test: message faults on every link at random rates, plus worker
// crashes and restarts at random times, across many seeds (P1, P2, P4, P5).
func TestRandomizedFaultsAndCrashes(t *testing.T) {
	for seed := int64(1); seed <= int64(*seeds); seed++ {
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			r := rand.New(rand.NewPCG(uint64(seed), 2))
			models, ref := slowMock(3 * time.Millisecond)
			c := cluster.New(t, cluster.Options{Seed: seed, Workers: 3, Model: models, Ref: ref})
			c.Injector().Set(transport.Link{From: "*", To: "*"}, transport.Faults{
				Drop: 0.2 * r.Float64(), Dup: 0.2 * r.Float64(), Reorder: 0.2 * r.Float64(),
				Jitter: time.Duration(r.IntN(3)) * time.Millisecond,
			})
			done, stopped := make(chan struct{}), make(chan struct{})
			go func() {
				defer close(stopped)
				chaos(c, seed, done)
			}()
			stop := sync.OnceFunc(func() { close(done); <-stopped })
			defer stop() // also on t.Fatal, so no goroutine outlives the test
			runAll(t, c, seed, 10, 50)
			stop()
			requireOK(t, c, seed)
		})
	}
}

// chaos repeatedly kills a random live worker and restarts it after a random delay,
// always leaving at least one worker alive (the failure model's assumption).
func chaos(c *cluster.Cluster, seed int64, done <-chan struct{}) {
	r := rand.New(rand.NewPCG(uint64(seed), 3))
	sleep := func(base, spread int) bool { // base + [0, spread) ms, or false once done
		select {
		case <-done:
			return false
		case <-time.After(time.Duration(base+r.IntN(spread)) * time.Millisecond):
			return true
		}
	}
	for sleep(50, 100) {
		var alive []string
		for _, id := range []string{"w1", "w2", "w3"} {
			if c.Worker(id) != nil {
				alive = append(alive, id)
			}
		}
		if len(alive) < 2 {
			continue
		}
		id := alive[r.IntN(len(alive))]
		c.KillWorker(id)
		ok := sleep(100, 200)
		c.RestartWorker(id) // restart even when done, so Close sees a consistent cluster
		if !ok {
			return
		}
	}
}
