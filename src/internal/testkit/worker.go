package testkit

import (
	"context"
	"sync"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// Worker speaks the worker side of the protocol frozen in proto, router and worker:
// it heartbeats (which registers it), runs Assign with ctx = prompt ‖ committed,
// streams Tokens within a window, retransmits until acked, and obeys Fence.
//
// With a cache client it also does what tasks 2.3–2.4 specify for the real worker:
// it resumes from the longest cached prefix, checkpoints after the first token of a
// session and then every CheckpointK tokens, pauses decoding during a checkpoint,
// and sends Checkpointed only when every block was confirmed by R nodes. It runs
// the same worker.Hooks as the real worker, so one test can drive either.
type Worker struct {
	ID    string
	inc   uint64
	m     model.Model
	cfg   config.Config
	tr    *trace.Log
	dial  func(ctx context.Context) (transport.Conn, error)
	cc    cache.Client
	hooks worker.Hooks
	ctx   context.Context
	stop  context.CancelFunc
	mu    sync.Mutex
	conn  transport.Conn
	runs  map[string]*run
	dead  bool
}

// WorkerOptions configures one fake worker.
type WorkerOptions struct {
	ID     string
	Model  model.Model
	Config config.Config
	Trace  *trace.Log
	Dial   func(ctx context.Context) (transport.Conn, error)
	Cache  cache.Client  // nil = no cache: full prefill, no checkpoints
	Hooks  *worker.Hooks // nil = no crash points
}

type run struct {
	reqID    string
	epoch    uint64
	base     int32   // len(committed) at assignment
	toks     []int32 // generated tokens; toks[i] has idx base+1+i
	acked    int32
	final    bool
	lastSend time.Time
	lastCkpt int32 // NTokens of the latest Checkpointed sent, resent with heartbeats
	cancel   context.CancelFunc
	wake     chan struct{}
}

// StartWorker connects to the router and starts heartbeating.
func StartWorker(o WorkerOptions) *Worker {
	ctx, stop := context.WithCancel(context.Background())
	w := &Worker{
		ID: o.ID, inc: uint64(time.Now().UnixNano()), m: o.Model, cfg: o.Config, tr: o.Trace,
		dial: o.Dial, cc: o.Cache, ctx: ctx, stop: stop, runs: map[string]*run{},
	}
	if o.Hooks != nil {
		w.hooks = *o.Hooks
	}
	w.emit(trace.Event{Kind: trace.KWorkerStart})
	go w.connLoop()
	go w.tickLoop()
	return w
}

func (w *Worker) emit(e trace.Event) {
	e.Node, e.Worker, e.Incarnation = w.ID, w.ID, w.inc
	w.tr.Emit(e)
}

// Kill is a fail-stop crash. It is safe to call from a hook.
func (w *Worker) Kill() {
	w.mu.Lock()
	if w.dead {
		w.mu.Unlock()
		return
	}
	w.dead = true
	conn := w.conn
	for _, r := range w.runs {
		r.cancel()
	}
	w.runs = nil
	w.mu.Unlock()
	w.stop()
	if conn != nil {
		conn.Close()
	}
	w.emit(trace.Event{Kind: trace.KWorkerCrash})
}

// Incarnation is this process's start time, as its heartbeats carry it.
func (w *Worker) Incarnation() uint64 { return w.inc }

// Dead reports whether the worker has crashed.
func (w *Worker) Dead() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.dead
}

func (w *Worker) send(msgs ...proto.Message) {
	w.mu.Lock()
	c := w.conn
	w.mu.Unlock()
	if c == nil {
		return
	}
	for _, m := range msgs {
		c.Send(m)
	}
}

// heartbeat also resends each session's latest Checkpointed. Nothing acks that
// message, so without the resend one dropped Checkpointed would leave the router's
// last acknowledged checkpoint a whole interval behind.
func (w *Worker) heartbeat() {
	w.mu.Lock()
	msgs := []proto.Message{nil}
	hb := &proto.Heartbeat{WorkerID: w.ID, Incarnation: w.inc, Slots: int32(w.cfg.WorkerSlots)}
	for _, r := range w.runs {
		hb.Active = append(hb.Active, proto.ActiveReq{ReqID: r.reqID, Epoch: r.epoch})
		if r.lastCkpt > 0 {
			msgs = append(msgs, &proto.Checkpointed{ReqID: r.reqID, Epoch: r.epoch, NTokens: r.lastCkpt})
		}
	}
	msgs[0] = hb
	w.mu.Unlock()
	w.send(msgs...)
}

func (w *Worker) connLoop() {
	for w.ctx.Err() == nil {
		dctx, cancel := context.WithTimeout(w.ctx, 2*time.Second)
		c, err := w.dial(dctx)
		cancel()
		if err != nil {
			select {
			case <-time.After(w.cfg.Timing.ReconnectBackoff):
			case <-w.ctx.Done():
			}
			continue
		}
		w.mu.Lock()
		if w.dead {
			w.mu.Unlock()
			c.Close()
			return
		}
		w.conn = c
		w.mu.Unlock()
		w.heartbeat()
		for {
			m, err := c.Recv(w.ctx)
			if err != nil {
				break
			}
			w.onMessage(m)
		}
		w.mu.Lock()
		if w.conn == c {
			w.conn = nil
		}
		w.mu.Unlock()
		c.Close()
	}
}

func (w *Worker) tickLoop() {
	hb := time.NewTicker(w.cfg.Timing.HeartbeatInterval)
	rt := time.NewTicker(w.cfg.Timing.RetransmitInterval)
	defer hb.Stop()
	defer rt.Stop()
	for {
		select {
		case <-hb.C:
			w.heartbeat()
		case <-rt.C:
			w.retransmit()
		case <-w.ctx.Done():
			return
		}
	}
}

func (w *Worker) retransmit() {
	now := time.Now()
	var out []proto.Message
	w.mu.Lock()
	for _, r := range w.runs {
		if now.Sub(r.lastSend) < w.cfg.Timing.RetransmitInterval {
			continue
		}
		for i := r.acked - r.base; i < int32(len(r.toks)); i++ {
			idx := r.base + i + 1
			out = append(out, &proto.Token{ReqID: r.reqID, Epoch: r.epoch, Idx: idx, Tok: r.toks[i],
				Final: r.final && i == int32(len(r.toks))-1})
		}
		r.lastSend = now
	}
	w.mu.Unlock()
	w.send(out...)
}

func (w *Worker) onMessage(m proto.Message) {
	switch m := m.(type) {
	case *proto.Assign:
		w.onAssign(m)
	case *proto.Ack:
		w.mu.Lock()
		if r := w.runs[m.ReqID]; r != nil && r.epoch == m.Epoch && m.Idx > r.acked {
			r.acked = m.Idx
			select {
			case r.wake <- struct{}{}:
			default:
			}
			if r.final && r.acked == r.base+int32(len(r.toks)) {
				r.cancel()
				delete(w.runs, r.reqID)
			}
		}
		w.mu.Unlock()
	case *proto.Fence:
		w.mu.Lock()
		if r := w.runs[m.ReqID]; r != nil && r.epoch < m.Epoch {
			r.cancel()
			delete(w.runs, m.ReqID)
			w.emit(trace.Event{Kind: trace.KFenced, ReqID: m.ReqID, Epoch: r.epoch})
		}
		w.mu.Unlock()
	}
}

func (w *Worker) onAssign(a *proto.Assign) {
	w.mu.Lock()
	if w.dead {
		w.mu.Unlock()
		return
	}
	if old := w.runs[a.ReqID]; old != nil {
		if old.epoch >= a.Epoch {
			w.mu.Unlock()
			return // duplicate (or stale) Assign
		}
		old.cancel()
	}
	ctx, cancel := context.WithCancel(w.ctx)
	r := &run{reqID: a.ReqID, epoch: a.Epoch, base: int32(len(a.Committed)), acked: int32(len(a.Committed)),
		cancel: cancel, wake: make(chan struct{}, 1)}
	w.runs[a.ReqID] = r
	w.mu.Unlock()
	go w.generate(ctx, r, a)
}

// crashed runs a hook's verdict: on worker.Crash it kills the worker.
func (w *Worker) crashed(a worker.Action) bool {
	if a == worker.Crash {
		w.Kill()
		return true
	}
	return false
}

func (w *Worker) generate(ctx context.Context, r *run, a *proto.Assign) {
	all := append(append([]int32(nil), a.Prompt...), a.Committed...) // every token fed to the model
	sess, next, ok := w.resume(ctx, r, all)
	if !ok {
		return
	}
	defer sess.Close()

	idx := int32(len(a.Committed))
	ckptBlocks := 0 // blocks this session has confirmed on R nodes
	sinceCkpt := -1 // tokens since the last checkpoint attempt; -1 = none yet
	for ctx.Err() == nil {
		idx++
		tok := next
		final := tok == w.m.EOS() || idx >= a.MaxTokens
		if w.hooks.AfterToken != nil && w.crashed(w.hooks.AfterToken(a.ReqID, a.Epoch, idx)) {
			return
		}
		w.mu.Lock()
		if ctx.Err() != nil { // fenced or killed meanwhile
			w.mu.Unlock()
			return
		}
		r.toks = append(r.toks, tok)
		r.final = final
		r.lastSend = time.Now()
		w.mu.Unlock()
		w.send(&proto.Token{ReqID: a.ReqID, Epoch: a.Epoch, Idx: idx, Tok: tok, Final: final})
		if final {
			return
		}
		if w.cc != nil && w.cfg.CheckpointK > 0 {
			if sinceCkpt++; sinceCkpt == 0 || sinceCkpt >= w.cfg.CheckpointK {
				sinceCkpt = 0
				if !w.checkpoint(ctx, r, sess, all, &ckptBlocks) {
					return
				}
			}
		}
		for { // flow control: at most Window unacked tokens
			w.mu.Lock()
			ahead := idx - r.acked
			w.mu.Unlock()
			if ahead < int32(w.cfg.Window) {
				break
			}
			select {
			case <-r.wake:
			case <-ctx.Done():
				return
			}
		}
		var err error
		if next, err = sess.Extend([]int32{tok}, model.Sequential); err != nil {
			return
		}
		all = append(all, tok)
	}
}

// resume builds a session holding ctx and returns the next token. It loads the
// longest cached prefix of ctx[:len-1] (the last token must be re-prefilled to get
// its logits) and re-prefills the rest.
func (w *Worker) resume(ctx context.Context, r *run, ctxToks []int32) (model.Session, int32, bool) {
	stopAt := func(p worker.ResumePhase) bool {
		if ctx.Err() != nil {
			return true
		}
		return w.hooks.DuringResume != nil && w.crashed(w.hooks.DuringResume(r.reqID, r.epoch, p))
	}
	L, payloads := 0, [][]byte(nil)
	fetchStart := time.Now()
	if w.cc != nil && len(ctxToks) > 1 {
		if l, p, err := w.cc.LookupLongest(ctx, w.m.ID(), ctxToks[:len(ctxToks)-1]); err == nil {
			L, payloads = l, p
		}
	}
	if stopAt(worker.AfterLookup) {
		return nil, 0, false
	}
	sess, err := w.m.NewSession()
	if err != nil {
		return nil, 0, false
	}
	if L > 0 {
		if err := sess.Load(ctxToks[:L], payloads); err != nil {
			// A bad block only costs recomputation.
			sess.Close()
			if sess, err = w.m.NewSession(); err != nil {
				return nil, 0, false
			}
			L = 0
		}
	}
	fetch := time.Since(fetchStart)
	if stopAt(worker.AfterLoad) {
		sess.Close()
		return nil, 0, false
	}
	next, err := sess.Extend(ctxToks[L:], model.Batch)
	if err != nil {
		sess.Close()
		return nil, 0, false
	}
	if ctx.Err() == nil {
		w.emit(trace.Event{Kind: trace.KResume, ReqID: r.reqID, Epoch: r.epoch, L: L, Reprefill: len(ctxToks) - L, N: len(ctxToks),
			FetchMicros: fetch.Microseconds()})
	}
	if stopAt(worker.AfterReprefill) {
		sess.Close()
		return nil, 0, false
	}
	return sess, next, true
}

// checkpoint stores every full block of the session's context that this session
// has not yet confirmed. It runs on the request's goroutine, so decoding is paused
// meanwhile. If any block is not confirmed by R nodes, the checkpoint is not
// acknowledged and the next one retries from that block. It returns false if the
// worker crashed at a hook.
func (w *Worker) checkpoint(ctx context.Context, r *run, sess model.Session, all []int32, confirmed *int) bool {
	nb := sess.Len() / cache.B
	if nb <= *confirmed {
		return true
	}
	nTok := nb * cache.B
	if w.hooks.BeforeCheckpointPut != nil && w.crashed(w.hooks.BeforeCheckpointPut(r.reqID, r.epoch, nTok)) {
		return false
	}
	hashes := cache.ChainHashes(w.m.ID(), all[:nTok])
	for i := *confirmed; i < nb; i++ {
		payload, err := sess.ExportBlock(i)
		if err != nil {
			return true
		}
		hdr := cache.Header{Index: uint32(i), Hash: hashes[i], Parent: cache.Root(w.m.ID())}
		if i > 0 {
			hdr.Parent = hashes[i-1]
		}
		copy(hdr.Tokens[:], all[i*cache.B:(i+1)*cache.B])
		if err := w.cc.Put(ctx, hashes[i], cache.EncodeBlock(hdr, payload)); err != nil {
			return true // partially replicated: no Checkpointed
		}
		*confirmed = i + 1
		if w.hooks.DuringCheckpoint != nil && w.crashed(w.hooks.DuringCheckpoint(r.reqID, r.epoch, nTok, i+1)) {
			return false
		}
	}
	if ctx.Err() != nil {
		return true
	}
	w.mu.Lock()
	r.lastCkpt = int32(nTok)
	w.mu.Unlock()
	w.send(&proto.Checkpointed{ReqID: r.reqID, Epoch: r.epoch, NTokens: int32(nTok)})
	return true
}
