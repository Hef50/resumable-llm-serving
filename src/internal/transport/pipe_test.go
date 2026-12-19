package transport

import (
	"context"
	"errors"
	"testing"
	"time"

	"p3/internal/proto"
)

func TestPipe(t *testing.T) {
	w, r := Pipe("w1", "router")
	if w.PeerNode() != "router" || r.PeerNode() != "w1" {
		t.Fatal("wrong node names")
	}
	if err := w.Send(&proto.Token{ReqID: "r1", Epoch: 1, Idx: 1, Tok: 42}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	m, err := r.Recv(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if tok, ok := m.(*proto.Token); !ok || tok.Tok != 42 {
		t.Fatalf("got %#v", m)
	}
	r.Close()
	if _, err := w.Recv(ctx); !errors.Is(err, ErrClosed) {
		t.Fatalf("Recv after peer close: %v", err)
	}
	if err := w.Send(&proto.Ack{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Send after close: %v", err)
	}
}
