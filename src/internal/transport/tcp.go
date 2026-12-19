package transport

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"

	"p3/internal/proto"
	"p3/internal/wire"
)

const (
	helloType        = 0 // handshake frame; proto message types start at 1
	queueLen         = 8192
	handshakeTimeout = 5 * time.Second
	writeTimeout     = 10 * time.Second
)

type frame struct {
	typ     uint8
	payload []byte
}

// tcpConn has one writer goroutine draining out and one reader goroutine filling in.
// Send never blocks: if the outgoing queue is full, the message is dropped (every
// protocol above retransmits).
type tcpConn struct {
	local, peer string
	nc          net.Conn
	inj         *Injector
	out         chan frame
	in          chan proto.Message
	done        chan struct{}
	once        sync.Once
}

func newTCPConn(nc net.Conn, local, peer string, inj *Injector) *tcpConn {
	c := &tcpConn{
		local: local, peer: peer, nc: nc, inj: inj,
		out:  make(chan frame, queueLen),
		in:   make(chan proto.Message, queueLen),
		done: make(chan struct{}),
	}
	if inj != nil {
		inj.register(c)
	}
	go c.writeLoop()
	go c.readLoop()
	return c
}

func (c *tcpConn) Send(m proto.Message) error {
	select {
	case <-c.done:
		return ErrClosed
	default:
	}
	payload, err := proto.Encode(m)
	if err != nil {
		return err
	}
	f := frame{uint8(m.Type()), payload}
	if c.inj == nil {
		c.enqueue(f)
		return nil
	}
	for _, d := range c.inj.decide(c.local, c.peer, m) {
		if d == 0 {
			c.enqueue(f)
		} else {
			time.AfterFunc(d, func() { c.enqueue(f) })
		}
	}
	return nil
}

func (c *tcpConn) enqueue(f frame) {
	select {
	case c.out <- f:
	case <-c.done:
	default: // queue full: drop
	}
}

func (c *tcpConn) writeLoop() {
	for {
		select {
		case f := <-c.out:
			_ = c.nc.SetWriteDeadline(time.Now().Add(writeTimeout))
			if err := wire.WriteFrame(c.nc, f.typ, f.payload); err != nil {
				c.Close()
				return
			}
		case <-c.done:
			return
		}
	}
}

func (c *tcpConn) readLoop() {
	defer c.Close()
	for {
		typ, payload, err := wire.ReadFrame(c.nc)
		if err != nil {
			return
		}
		m, err := proto.Decode(proto.MsgType(typ), payload)
		if err != nil {
			return // protocol error: drop the connection
		}
		select {
		case c.in <- m:
		case <-c.done:
			return
		}
	}
}

func (c *tcpConn) Recv(ctx context.Context) (proto.Message, error) {
	select {
	case m := <-c.in:
		return m, nil
	default:
	}
	select {
	case m := <-c.in:
		return m, nil
	case <-c.done:
		select {
		case m := <-c.in: // deliver what arrived before the close
			return m, nil
		default:
			return nil, ErrClosed
		}
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (c *tcpConn) Close() error {
	c.once.Do(func() {
		close(c.done)
		c.nc.Close()
		if c.inj != nil {
			c.inj.unregister(c)
		}
	})
	return nil
}

func (c *tcpConn) LocalNode() string { return c.local }
func (c *tcpConn) PeerNode() string  { return c.peer }

// Dial connects to addr and performs the hello exchange.
func Dial(ctx context.Context, addr string, cfg Config) (Conn, error) {
	var d net.Dialer
	nc, err := d.DialContext(ctx, "tcp", addr)
	if err != nil {
		return nil, err
	}
	deadline := time.Now().Add(handshakeTimeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	_ = nc.SetDeadline(deadline)
	if err := wire.WriteFrame(nc, helloType, []byte(cfg.Node)); err != nil {
		nc.Close()
		return nil, err
	}
	peer, err := readHello(nc)
	if err != nil {
		nc.Close()
		return nil, err
	}
	_ = nc.SetDeadline(time.Time{})
	return newTCPConn(nc, cfg.Node, peer, cfg.Injector), nil
}

func readHello(nc net.Conn) (string, error) {
	typ, payload, err := wire.ReadFrame(nc)
	if err != nil {
		return "", err
	}
	if typ != helloType {
		return "", fmt.Errorf("transport: expected hello, got frame type %d", typ)
	}
	return string(payload), nil
}

type tcpListener struct {
	nl   net.Listener
	cfg  Config
	acc  chan *tcpConn
	done chan struct{}
	once sync.Once
}

// Listen opens a TCP listener ("127.0.0.1:0" picks a free port).
func Listen(addr string, cfg Config) (Listener, error) {
	nl, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	l := &tcpListener{nl: nl, cfg: cfg, acc: make(chan *tcpConn), done: make(chan struct{})}
	go l.acceptLoop()
	return l, nil
}

func (l *tcpListener) acceptLoop() {
	for {
		nc, err := l.nl.Accept()
		if err != nil {
			select {
			case <-l.done:
				return
			default:
			}
			var ne net.Error
			if errors.As(err, &ne) && ne.Timeout() {
				continue
			}
			time.Sleep(10 * time.Millisecond)
			continue
		}
		go l.handshake(nc)
	}
}

func (l *tcpListener) handshake(nc net.Conn) {
	_ = nc.SetDeadline(time.Now().Add(handshakeTimeout))
	peer, err := readHello(nc)
	if err == nil {
		err = wire.WriteFrame(nc, helloType, []byte(l.cfg.Node))
	}
	if err != nil {
		nc.Close()
		return
	}
	_ = nc.SetDeadline(time.Time{})
	c := newTCPConn(nc, l.cfg.Node, peer, l.cfg.Injector)
	select {
	case l.acc <- c:
	case <-l.done:
		c.Close()
	}
}

func (l *tcpListener) Accept(ctx context.Context) (Conn, error) {
	select {
	case c := <-l.acc:
		return c, nil
	case <-l.done:
		return nil, ErrClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (l *tcpListener) Addr() string { return l.nl.Addr().String() }

func (l *tcpListener) Close() error {
	l.once.Do(func() {
		close(l.done)
		l.nl.Close()
	})
	return nil
}
