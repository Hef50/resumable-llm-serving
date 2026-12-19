// Package transport carries proto messages between named nodes over TCP, with the
// fault injector in the send path. Tasks 1.1–1.2 (John).
//
// Node names: "router", worker IDs ("w1", "w2", ...), cache node IDs ("cache0", ...),
// and client names ("client-<name>"). Dial sends the local node name in a hello
// frame, so both ends know PeerNode, and the injector can match links and
// partitions by name.
//
// A Conn is one connection and does NOT redial by itself. When Recv returns an
// error, the owner redials with backoff and repeats its handshake: the client
// resends Generate for every open stream, and the worker sends a Heartbeat at once.
// The caller must know when a reconnect happened, which is why redialing is not
// hidden inside the Conn.
package transport

import (
	"context"
	"errors"

	"p3/internal/proto"
)

// ErrClosed is returned by Recv once the connection is gone.
var ErrClosed = errors.New("transport: connection closed")

// Conn is one connection between two named nodes.
type Conn interface {
	// Send queues m and returns without waiting for the network. It may drop m
	// silently (fault injection or a dying connection). Every protocol above
	// retransmits, so a nil error does not mean delivery.
	Send(m proto.Message) error
	// Recv blocks for the next message. It returns ErrClosed (or another error) once
	// the connection is gone. After that the Conn is dead.
	Recv(ctx context.Context) (proto.Message, error)
	Close() error
	LocalNode() string
	PeerNode() string
}

// Listener accepts connections for one node.
type Listener interface {
	Accept(ctx context.Context) (Conn, error)
	Addr() string
	Close() error
}

// Config names the local node and the injector its links go through.
type Config struct {
	Node     string    // this process's node name
	Injector *Injector // nil = no faults
}
