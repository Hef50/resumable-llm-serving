package transport

import (
	"context"
	"sync"

	"p3/internal/proto"
)

// Pipe returns two connected in-memory Conns, with no fault injection and no
// encoding. It exists so unit tests can drive one component against a scripted fake
// peer (for example, a worker against a fake router) before or without TCP. Closing
// either end closes both, as with a TCP connection.
func Pipe(a, b string) (Conn, Conn) {
	ab := make(chan proto.Message, 1024)
	ba := make(chan proto.Message, 1024)
	done := make(chan struct{})
	once := new(sync.Once)
	return &pipeConn{local: a, peer: b, in: ba, out: ab, done: done, once: once},
		&pipeConn{local: b, peer: a, in: ab, out: ba, done: done, once: once}
}

type pipeConn struct {
	local, peer string
	in          <-chan proto.Message
	out         chan<- proto.Message
	done        chan struct{}
	once        *sync.Once
}

func (p *pipeConn) Send(m proto.Message) error {
	select {
	case <-p.done:
		return ErrClosed
	default:
	}
	select {
	case p.out <- m:
		return nil
	case <-p.done:
		return ErrClosed
	}
}

func (p *pipeConn) Recv(ctx context.Context) (proto.Message, error) {
	select {
	case m := <-p.in:
		return m, nil
	case <-p.done:
		return nil, ErrClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (p *pipeConn) Close() error {
	p.once.Do(func() { close(p.done) })
	return nil
}

func (p *pipeConn) LocalNode() string { return p.local }
func (p *pipeConn) PeerNode() string  { return p.peer }
