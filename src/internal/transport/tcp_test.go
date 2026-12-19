package transport

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	"p3/internal/proto"
)

// pair dials a fresh TCP connection between "w1" and "router".
func pair(t *testing.T, inj *Injector) (client, server Conn) {
	t.Helper()
	l, err := Listen("127.0.0.1:0", Config{Node: "router", Injector: inj})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, err := Dial(ctx, l.Addr(), Config{Node: "w1", Injector: inj})
	if err != nil {
		t.Fatal(err)
	}
	s, err := l.Accept(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close(); s.Close() })
	return c, s
}

// drain collects messages until none arrives for quiet.
func drain(c Conn, quiet time.Duration) []int32 {
	var idx []int32
	for {
		ctx, cancel := context.WithTimeout(context.Background(), quiet)
		m, err := c.Recv(ctx)
		cancel()
		if err != nil {
			return idx
		}
		idx = append(idx, m.(*proto.Token).Idx)
	}
}

func sendN(t *testing.T, c Conn, n int) {
	t.Helper()
	for i := 1; i <= n; i++ {
		if err := c.Send(&proto.Token{ReqID: "r", Epoch: 1, Idx: int32(i)}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestTCPRoundTripAndNames(t *testing.T) {
	c, s := pair(t, nil)
	if c.PeerNode() != "router" || s.PeerNode() != "w1" {
		t.Fatalf("names: %q %q", c.PeerNode(), s.PeerNode())
	}
	sendN(t, c, 200)
	got := drain(s, 200*time.Millisecond)
	if len(got) != 200 {
		t.Fatalf("got %d messages", len(got))
	}
	for i, x := range got {
		if x != int32(i+1) {
			t.Fatalf("out of order without faults at %d: %d", i, x)
		}
	}
	big := &proto.Put{RPCID: 1, Name: "b", Blob: make([]byte, 1_200_000)}
	s.Send(big)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	m, err := c.Recv(ctx)
	if err != nil || len(m.(*proto.Put).Blob) != 1_200_000 {
		t.Fatalf("big message: %v", err)
	}
}

func TestDropDupReorder(t *testing.T) {
	inj := NewInjector(1)
	c, s := pair(t, inj)
	inj.Set(Link{"w1", "router"}, Faults{Drop: 0.3})
	sendN(t, c, 1000)
	got := drain(s, 200*time.Millisecond)
	if len(got) < 600 || len(got) > 800 {
		t.Fatalf("drop 0.3: delivered %d of 1000", len(got))
	}

	inj.Set(Link{"w1", "router"}, Faults{Dup: 0.5})
	sendN(t, c, 1000)
	if got := drain(s, 200*time.Millisecond); len(got) < 1400 || len(got) > 1600 {
		t.Fatalf("dup 0.5: delivered %d of 1000", len(got))
	}

	inj.Set(Link{"w1", "router"}, Faults{Reorder: 0.2})
	sendN(t, c, 300)
	got = drain(s, 300*time.Millisecond)
	inversions := 0
	for i := 1; i < len(got); i++ {
		if got[i] < got[i-1] {
			inversions++
		}
	}
	if len(got) != 300 || inversions == 0 {
		t.Fatalf("reorder: delivered %d, %d inversions", len(got), inversions)
	}
}

func TestMostSpecificPatternWins(t *testing.T) {
	inj := NewInjector(1)
	c, s := pair(t, inj)
	inj.Set(Link{"*", "*"}, Faults{Drop: 1})
	inj.Set(Link{"w1", "router"}, Faults{}) // exact beats wildcard
	sendN(t, c, 50)
	if got := drain(s, 100*time.Millisecond); len(got) != 50 {
		t.Fatalf("exact link should override *: got %d", len(got))
	}
	s.Send(&proto.Token{Idx: 1}) // router -> w1 matches only "*"
	if got := drain(c, 100*time.Millisecond); len(got) != 0 {
		t.Fatal("router->w1 should be dropped")
	}
	inj.Clear(Link{"w1", "router"}) // the wildcard applies again
	sendN(t, c, 50)
	if got := drain(s, 100*time.Millisecond); len(got) != 0 {
		t.Fatalf("after Clear the wildcard should drop w1->router: got %d", len(got))
	}
}

func TestPartitionDropIfAndKill(t *testing.T) {
	inj := NewInjector(1)
	c, s := pair(t, inj)
	heal := inj.Partition([]string{"w*"}, []string{"router"})
	sendN(t, c, 10)
	s.Send(&proto.Token{Idx: 1})
	if len(drain(s, 100*time.Millisecond))+len(drain(c, 50*time.Millisecond)) != 0 {
		t.Fatal("partition leaked a message")
	}
	heal()
	sendN(t, c, 10)
	if got := drain(s, 100*time.Millisecond); len(got) != 10 {
		t.Fatalf("after heal: %d", len(got))
	}

	remove := inj.DropIf(Link{"*", "*"}, func(m proto.Message) bool { return m.(*proto.Token).Idx%2 == 0 })
	sendN(t, c, 10)
	if got := drain(s, 100*time.Millisecond); !reflect.DeepEqual(got, []int32{1, 3, 5, 7, 9}) {
		t.Fatalf("DropIf: %v", got)
	}
	remove()

	inj.KillConns("router")
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if _, err := c.Recv(ctx); !errors.Is(err, ErrClosed) {
		t.Fatalf("after KillConns: %v", err)
	}
	if err := c.Send(&proto.Ack{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("send after kill: %v", err)
	}
}

func TestDecisionsReproducible(t *testing.T) {
	run := func(seed int64) []int {
		inj := NewInjector(seed)
		inj.Set(Link{"*", "*"}, Faults{Drop: 0.3, Dup: 0.2, Reorder: 0.1, Jitter: time.Millisecond})
		var out []int
		for i := 0; i < 500; i++ {
			out = append(out, len(inj.decide("w1", "router", &proto.Ack{})))
		}
		return out
	}
	if !reflect.DeepEqual(run(7), run(7)) {
		t.Fatal("same seed gave different decisions")
	}
	if reflect.DeepEqual(run(7), run(8)) {
		t.Fatal("different seeds gave identical decisions")
	}
}
