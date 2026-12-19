// Package router is the single coordinator (tasks 1.3 and 1.5, John). These policies
// are frozen, because the other partner's tests check them:
//
// Requests and readers (plan §2.5, §3 item 8)
//   - One generation per ReqID. Each StreamID is a reader with its own cursor, and
//     every reader gets the full stream. A Generate with a known StreamID moves that
//     reader to the sending connection and replays from Have+1. A reader is dropped
//     when its connection dies (it comes back when the client resends Generate) or
//     when the client sends Cancel for it.
//   - A Generate whose Have covers a finished request gets the Final token again as
//     an end marker, so the caller's stream ends instead of waiting.
//   - The committed log is append-only and kept for CommittedTTL after completion.
//     Client acks never trim it.
//   - Reject: a known ReqID with a different prompt or MaxTokens, a context longer
//     than the model's MaxContext, or a malformed request.
//
// Assignment (§3 item 15)
//   - Least-loaded worker with a free slot (load = active requests, out of Slots).
//     If no slot is free, the request waits in a FIFO queue and is assigned when a
//     slot frees up.
//
// Commit and fencing (§3 items 10 and 14)
//   - A Token is committed only if its Epoch equals the request's current epoch and
//     its Idx is the next one. Later indices of the current epoch wait in a reorder
//     buffer. Any other epoch is dropped (fence_drop), even when its value is correct.
//
// Failure detection
//   - A worker is declared dead after FailureTimeout with no Heartbeat. Each of its
//     requests gets epoch+1 and is reassigned (or queued) with Committed = the log so
//     far.
//   - False suspicion: if a worker declared dead heartbeats again with the same
//     Incarnation, the router answers each stale (ReqID, Epoch) in Active with
//     Fence{ReqID, current epoch} and treats the worker as live again, with only its
//     non-stale work counted as load. It does not have to re-register.
//   - A Heartbeat with a higher Incarnation for a known WorkerID means the old process
//     crashed. Its requests fail over immediately, without waiting for the timeout.
//     A Heartbeat with a lower Incarnation is a delayed message from a dead process:
//     its work is fenced, and it changes nothing else.
//   - Old-epoch Heartbeat entries and Checkpointed messages are ignored and answered
//     with Fence.
//   - On completion, the router sends Fence{ReqID, current+1} to the worker.
package router

import (
	"context"
	"sync"
	"time"

	"p3/internal/config"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// NodeName is the router's node name in traces and in the transport handshake.
const NodeName = "router"

// Config configures the router.
type Config struct {
	Config config.Config
	// MaxContext is the model's context limit, for Reject (0 = no limit). Every
	// worker runs the same model (proposal §3), so the router takes it as config.
	MaxContext int
}

// Router runs one event loop that owns all state. Connection readers, timer ticks
// and Status calls all feed it through channels, so no state is shared between
// goroutines.
type Router struct {
	cfg    Config
	l      transport.Listener
	tr     *trace.Log
	events chan event
	status chan chan Status
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	connMu sync.Mutex
	conns  map[transport.Conn]struct{}

	// Owned by the loop goroutine.
	workers map[string]*workerState
	reqs    map[string]*request
	queue   []string
	now     time.Time
}

type event struct {
	conn   transport.Conn
	msg    proto.Message
	closed bool
}

// New starts serving on l (both clients and workers connect to it) and returns
// immediately.
func New(cfg Config, l transport.Listener, tr *trace.Log) (*Router, error) {
	if err := cfg.Config.Validate(); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &Router{
		cfg: cfg, l: l, tr: tr,
		events:  make(chan event, 4096),
		status:  make(chan chan Status),
		ctx:     ctx,
		cancel:  cancel,
		conns:   map[transport.Conn]struct{}{},
		workers: map[string]*workerState{},
		reqs:    map[string]*request{},
	}
	r.wg.Add(2)
	go r.acceptLoop()
	go r.loop()
	return r, nil
}

// Close stops the router. The router is not fault tolerant (proposal §3), so this is
// only for shutting a test down.
func (r *Router) Close() error {
	r.cancel()
	r.l.Close()
	r.connMu.Lock()
	for c := range r.conns {
		c.Close()
	}
	r.connMu.Unlock()
	r.wg.Wait()
	return nil
}

// Status is a snapshot for the gateway's /status endpoint and for tests.
type Status struct {
	Workers  []WorkerStatus
	Requests []RequestStatus
	Queued   int
}

// WorkerStatus is one worker as the router sees it: its incarnation, whether it is
// alive, and how many of its slots are in use.
type WorkerStatus struct {
	ID          string
	Incarnation uint64
	Alive       bool
	Slots       int
	Active      int
}

// RequestStatus is one request as the router sees it: its current epoch and worker,
// how many tokens it has committed, and how many readers it has.
type RequestStatus struct {
	ReqID     string
	Epoch     uint64
	Worker    string
	Committed int
	Done      bool
	Readers   int
}

// Status returns a snapshot, or the zero Status after Close.
func (r *Router) Status() Status {
	ch := make(chan Status, 1)
	select {
	case r.status <- ch:
		return <-ch
	case <-r.ctx.Done():
		return Status{}
	}
}

func (r *Router) acceptLoop() {
	defer r.wg.Done()
	for {
		c, err := r.l.Accept(r.ctx)
		if err != nil {
			return
		}
		r.connMu.Lock()
		if r.ctx.Err() != nil {
			r.connMu.Unlock()
			c.Close()
			return
		}
		r.conns[c] = struct{}{}
		r.connMu.Unlock()
		r.wg.Add(1)
		go r.readLoop(c)
	}
}

func (r *Router) readLoop(c transport.Conn) {
	defer r.wg.Done()
	for {
		m, err := c.Recv(r.ctx)
		if err != nil {
			c.Close()
			r.connMu.Lock()
			delete(r.conns, c)
			r.connMu.Unlock()
			select {
			case r.events <- event{conn: c, closed: true}:
			case <-r.ctx.Done():
			}
			return
		}
		select {
		case r.events <- event{conn: c, msg: m}:
		case <-r.ctx.Done():
			return
		}
	}
}

func (r *Router) loop() {
	defer r.wg.Done()
	t := r.cfg.Config.Timing
	tick := t.RetransmitInterval
	if t.HeartbeatInterval < tick {
		tick = t.HeartbeatInterval
	}
	ticker := time.NewTicker(tick / 2)
	defer ticker.Stop()
	for {
		select {
		case ev := <-r.events:
			r.now = time.Now()
			if ev.closed {
				r.onClosed(ev.conn)
			} else {
				r.onMessage(ev.conn, ev.msg)
			}
		case <-ticker.C:
			r.now = time.Now()
			r.onTick()
		case ch := <-r.status:
			ch <- r.snapshot()
		case <-r.ctx.Done():
			return
		}
	}
}
