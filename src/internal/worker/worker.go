// Package worker runs requests assigned by the router (task 1.7, Haresh; checkpoint
// and resume in 2.3–2.4).
//
// Behavior the router and the system tests rely on:
//   - It dials the router and sends a Heartbeat immediately (that registers it), then
//     every HeartbeatInterval. After a reconnect it sends a Heartbeat at once.
//   - On Assign: if it already holds ReqID under an older epoch, it drops that
//     session. If it holds the same (ReqID, Epoch), it ignores the duplicate. Then:
//     resume (LookupLongest on ctx[:len-1], Load, re-prefill the rest; this is just a
//     full prefill when there is no cache), decode, send Token. It retransmits
//     unacked tokens every RetransmitInterval and runs at most Window tokens past the
//     last Ack.
//   - Checkpoint 0 runs right after the session's first token is sent (token 1, or
//     the first new token after a takeover), then every CheckpointK tokens.
//     Checkpoints are synchronous: decoding pauses until the checkpoint is fully
//     replicated or fails. It sends Checkpointed only when every block is confirmed
//     by R nodes (§3 items 3–5).
//   - On Fence{ReqID, E}: it stops all work on ReqID with epoch < E and frees the slot.
//     The router also ends a finished request this way: it sends Fence{epoch+1} when
//     it commits the Final token.
//   - It runs at most Slots sessions. A model is one instance per worker.
//
// Implementation notes:
//   - Three kinds of goroutine: connLoop (dial, receive, dispatch), tickLoop
//     (heartbeats, retransmissions) and one runSession per request (model calls).
//     All shared state is guarded by Worker.mu. Model calls, hooks and network
//     sends happen without holding it.
//   - Safety (P2, P4) never depends on the worker: the router commits only
//     current-epoch tokens in order. The worker's job is liveness and not wasting work.
//   - Without a cache tier (cc == nil) every assignment is a full prefill of
//     prompt ‖ committed, and there are no checkpoints.
//   - Correctness never depends on the cache either: a missing or bad block only
//     costs recomputation.
package worker

import (
	"context"
	"errors"
	"io"
	"log"
	"math"
	"slices"
	"sync"
	"time"

	"p3/internal/cache"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// Config configures a worker.
type Config struct {
	ID         string // node name, e.g. "w1"
	RouterAddr string
	Config     config.Config
	Transport  transport.Config // Node = ID
	// Dial overrides how the worker connects to the router. Unit tests set it to
	// return one end of transport.Pipe and script a fake router on the other end.
	// nil = transport.Dial(RouterAddr).
	Dial func(ctx context.Context) (transport.Conn, error)
}

// Action is what a crash hook tells the worker to do.
type Action int

// The actions a hook can return.
const (
	Continue Action = iota
	Crash           // fail-stop now, exactly as if the process died at this point
)

// ResumePhase is a point inside a resume where the DuringResume hook runs.
type ResumePhase int

// The resume phases, in the order a resume reaches them.
const (
	AfterLookup    ResumePhase = iota // LookupLongest returned, nothing loaded yet
	AfterLoad                         // cached KV loaded, suffix not yet re-prefilled
	AfterReprefill                    // context rebuilt, no new token yet
)

// Hooks let tests crash the worker at precise points (proposal §5). Each hook runs
// synchronously on the request's goroutine. It may call cluster methods on other
// nodes (for example, kill another worker during this one's resume). A nil field
// means Continue.
type Hooks struct {
	// AfterToken runs after token idx is generated and before it is sent.
	AfterToken func(reqID string, epoch uint64, idx int32) Action
	// BeforeCheckpointPut runs before the first Put of a checkpoint covering nTokens.
	BeforeCheckpointPut func(reqID string, epoch uint64, nTokens int) Action
	// DuringCheckpoint runs after each block's Put is confirmed, before the
	// checkpoint is complete. done counts the blocks confirmed so far.
	DuringCheckpoint func(reqID string, epoch uint64, nTokens, done int) Action
	// DuringResume runs at each resume phase. It runs for every assignment, the
	// first one included (a first assignment is a resume with nothing committed),
	// so a test that wants only real failovers checks epoch > 1.
	DuringResume func(reqID string, epoch uint64, phase ResumePhase) Action
}

// Worker is one worker process: a connection to the router, up to Slots sessions,
// and an optional cache client.
type Worker struct {
	cfg   Config
	tm    config.Timing
	m     model.Model
	cc    cache.Client // nil = no cache tier
	tr    *trace.Log
	hooks Hooks
	inc   uint64

	ctx    context.Context // cancelled by Kill; every goroutine stops on it
	cancel context.CancelFunc

	mu       sync.Mutex
	conn     transport.Conn       // nil while disconnected and after Kill
	sessions map[string]*session  // by ReqID; a worker holds one epoch per request
	fenced   map[string]tombstone // by ReqID: epochs below .below are dead here
}

// tombstone remembers a fence, so a late or reordered Assign for an epoch that was
// already fenced or finished is ignored instead of restarting dead work.
type tombstone struct {
	below uint64
	at    time.Time
}

// session is one assignment: a request under one epoch, from Assign until it is done,
// fenced or superseded.
type session struct {
	reqID     string
	epoch     uint64
	prompt    []int32
	committed []int32
	maxTokens int32

	ctx    context.Context // cancelled when the session is fenced, superseded, done or killed
	cancel context.CancelFunc
	wake   chan struct{} // capacity 1: poked when acked advances

	// Guarded by Worker.mu. Invariant: sent holds exactly the tokens
	// acked+1 .. acked+len(sent), in order.
	acked    int32
	sent     []pending
	finalIdx int32 // index of the Final token once it is generated, else 0
	ckpt     int32 // NTokens of the last Checkpointed sent (0 = none); heartbeats resend it

	// Used only by the session's own goroutine.
	putDone int // leading blocks of the context confirmed by R cache nodes
}

// pending is a token that was sent and is not acked yet, with the time it was last sent.
type pending struct {
	tok    proto.Token
	sentAt time.Time
}

// New starts the worker and returns immediately. cc may be nil (no cache tier:
// no checkpoints, and a resume re-prefills everything). hooks may be nil.
func New(cfg Config, m model.Model, cc cache.Client, tr *trace.Log, hooks *Hooks) (*Worker, error) {
	switch {
	case cfg.ID == "":
		return nil, errors.New("worker: empty ID")
	case m == nil:
		return nil, errors.New("worker: nil model")
	case cfg.Dial == nil && cfg.RouterAddr == "":
		return nil, errors.New("worker: no RouterAddr and no Dial")
	}
	if err := cfg.Config.Validate(); err != nil {
		return nil, err
	}
	if cfg.Transport.Node == "" {
		cfg.Transport.Node = cfg.ID
	}
	ctx, cancel := context.WithCancel(context.Background())
	w := &Worker{
		cfg: cfg, tm: cfg.Config.Timing, m: m, cc: cc, tr: tr,
		inc: newIncarnation(), ctx: ctx, cancel: cancel,
		sessions: map[string]*session{}, fenced: map[string]tombstone{},
	}
	if hooks != nil {
		w.hooks = *hooks
	}
	w.emit(trace.Event{Kind: trace.KWorkerStart})
	go w.connLoop()
	go w.tickLoop()
	return w, nil
}

// newIncarnation is the process start time in Unix nanoseconds. It increases on
// every restart, so the router can tell a restart (higher) from a delayed heartbeat
// of a dead process (lower); see proto.Heartbeat. This assumes the machine's clock
// does not step backwards between two starts of the same worker.
func newIncarnation() uint64 {
	return uint64(time.Now().UnixNano())
}

// Dead reports whether the worker has crashed (Kill or a hook's Crash).
func (w *Worker) Dead() bool { return w.ctx.Err() != nil }

// Done is closed when the worker is dead. The worker binary waits on it, so a worker
// that stops itself after a model error also ends its process.
func (w *Worker) Done() <-chan struct{} { return w.ctx.Done() }

// Kill is a fail-stop crash: it closes every connection, stops every goroutine and
// drops all state (it emits worker_crash). A restart is a fresh New with the same
// ID, which gets a new incarnation. It does not wait for goroutines to exit, so it
// is safe to call from a hook running on one of them.
func (w *Worker) Kill() {
	w.mu.Lock()
	if w.ctx.Err() != nil { // already dead
		w.mu.Unlock()
		return
	}
	w.cancel() // under mu, so a handler that checks ctx under mu sees it
	conn := w.conn
	w.conn = nil
	for _, s := range w.sessions {
		s.cancel()
	}
	clear(w.sessions)
	clear(w.fenced)
	w.mu.Unlock()
	if conn != nil {
		conn.Close()
	}
	if c, ok := w.cc.(io.Closer); ok { // a crashed process's cache connections die too
		c.Close()
	}
	w.emit(trace.Event{Kind: trace.KWorkerCrash})
}

// ID is the worker's node name.
func (w *Worker) ID() string { return w.cfg.ID }

// Incarnation is this process's start time, as its heartbeats carry it.
func (w *Worker) Incarnation() uint64 { return w.inc }

// emit logs an event as this worker.
func (w *Worker) emit(e trace.Event) {
	e.Node, e.Worker, e.Incarnation = w.cfg.ID, w.cfg.ID, w.inc
	w.tr.Emit(e)
}

// ---- connection ----

// connLoop keeps one connection to the router, redialing with doubling backoff.
func (w *Worker) connLoop() {
	first := max(w.tm.ReconnectBackoff, time.Millisecond) // never spin on a zero backoff
	backoff := first
	for w.ctx.Err() == nil {
		conn, err := w.dial()
		if err != nil {
			if !sleepCtx(w.ctx, backoff) {
				return
			}
			backoff = min(2*backoff, time.Second)
			continue
		}
		backoff = first
		if !w.setConn(conn) { // killed while dialing
			conn.Close()
			return
		}
		w.sendHeartbeat() // registers us, or tells the router we are back
		w.serve(conn)     // returns when the connection dies
		w.clearConn(conn)
		conn.Close()
	}
}

// dial connects to the router, giving up after FailureTimeout.
func (w *Worker) dial() (transport.Conn, error) {
	ctx, cancel := context.WithTimeout(w.ctx, w.tm.FailureTimeout)
	defer cancel()
	if w.cfg.Dial != nil {
		return w.cfg.Dial(ctx)
	}
	return transport.Dial(ctx, w.cfg.RouterAddr, w.cfg.Transport)
}

// setConn makes c the connection that send uses. It returns false if the worker was
// killed meanwhile.
func (w *Worker) setConn(c transport.Conn) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.ctx.Err() != nil {
		return false
	}
	w.conn = c
	return true
}

// clearConn forgets c once it has failed, unless a newer connection replaced it.
func (w *Worker) clearConn(c transport.Conn) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.conn == c {
		w.conn = nil
	}
}

// serve dispatches messages from one connection until it fails.
func (w *Worker) serve(conn transport.Conn) {
	for {
		m, err := conn.Recv(w.ctx)
		if err != nil {
			return
		}
		switch m := m.(type) {
		case *proto.Assign:
			w.onAssign(m)
		case *proto.Ack:
			w.onAck(m)
		case *proto.Fence:
			w.onFence(m)
		}
	}
}

// send hands messages to the current connection. While disconnected they are lost;
// retransmission and the next heartbeat make up for it.
func (w *Worker) send(msgs ...proto.Message) {
	w.mu.Lock()
	conn := w.conn
	w.mu.Unlock()
	if conn == nil {
		return
	}
	for _, m := range msgs {
		_ = conn.Send(m)
	}
}

// ---- timers ----

// tickLoop sends heartbeats and retransmits unacked tokens until the worker is killed.
func (w *Worker) tickLoop() {
	hb := time.NewTicker(w.tm.HeartbeatInterval)
	defer hb.Stop()
	rt := time.NewTicker(w.tm.RetransmitInterval)
	defer rt.Stop()
	for {
		select {
		case <-w.ctx.Done():
			return
		case <-hb.C:
			w.sendHeartbeat()
			w.gcTombstones()
		case <-rt.C:
			w.retransmit()
		}
	}
}

// sendHeartbeat reports the sessions this worker holds. For the router this is also
// the ack of an Assign, and it carries each session's last Checkpointed again.
func (w *Worker) sendHeartbeat() {
	w.mu.Lock()
	hb := &proto.Heartbeat{WorkerID: w.cfg.ID, Incarnation: w.inc, Slots: int32(w.cfg.Config.WorkerSlots)}
	msgs := []proto.Message{hb}
	for _, s := range w.sessions {
		hb.Active = append(hb.Active, proto.ActiveReq{ReqID: s.reqID, Epoch: s.epoch})
		if s.ckpt > 0 {
			// Checkpointed has no ack, so it rides along with every heartbeat until the
			// session ends. The router ignores a repeat.
			msgs = append(msgs, &proto.Checkpointed{ReqID: s.reqID, Epoch: s.epoch, NTokens: s.ckpt})
		}
	}
	w.mu.Unlock()
	w.send(msgs...)
}

// retransmit resends every unacked token that has waited RetransmitInterval.
func (w *Worker) retransmit() {
	now := time.Now()
	var msgs []proto.Message
	w.mu.Lock()
	for _, s := range w.sessions {
		for i := range s.sent {
			if p := &s.sent[i]; now.Sub(p.sentAt) >= w.tm.RetransmitInterval {
				p.sentAt = now
				tok := p.tok // a fresh copy per send: the transport owns what it is given
				msgs = append(msgs, &tok)
			}
		}
	}
	w.mu.Unlock()
	w.send(msgs...)
}

// gcTombstones forgets old fences. They only absorb late duplicates, which arrive
// within a few heartbeats, and safety never depends on them, so a short life is
// enough, and it lets a reqID the router has forgotten be reused.
func (w *Worker) gcTombstones() {
	ttl := 10 * w.tm.FailureTimeout
	w.mu.Lock()
	defer w.mu.Unlock()
	for id, ts := range w.fenced {
		if time.Since(ts.at) > ttl {
			delete(w.fenced, id)
		}
	}
}

// ---- router messages ----

// onAssign starts a session for a new assignment. It ignores a duplicate, an Assign
// for an epoch that was already fenced here, and any Assign while every slot is taken
// (the router retransmits it). A newer epoch of a request replaces the older session.
func (w *Worker) onAssign(a *proto.Assign) {
	w.mu.Lock()
	if w.ctx.Err() != nil {
		w.mu.Unlock()
		return
	}
	if a.Epoch < w.fenced[a.ReqID].below { // a missing entry has below = 0
		w.mu.Unlock() // this epoch was already fenced or finished here
		return
	}
	if old := w.sessions[a.ReqID]; old != nil {
		if old.epoch >= a.Epoch {
			w.mu.Unlock() // a duplicate (==) or a stale, reordered Assign (<)
			return
		}
		w.stopLocked(old) // a newer epoch supersedes the old session
	} else if len(w.sessions) >= w.cfg.Config.WorkerSlots {
		w.mu.Unlock() // full: the router retransmits Assign until a slot frees up
		return
	}
	s := newSession(w.ctx, a)
	w.sessions[a.ReqID] = s
	w.mu.Unlock()
	w.sendHeartbeat() // Active now lists (ReqID, Epoch): this acks the Assign at once
	go w.runSession(s)
}

// newSession copies the Assign, so the session owns its prompt and committed tokens.
func newSession(parent context.Context, a *proto.Assign) *session {
	ctx, cancel := context.WithCancel(parent)
	return &session{
		reqID: a.ReqID, epoch: a.Epoch, maxTokens: a.MaxTokens,
		prompt:    slices.Clone(a.Prompt),
		committed: slices.Clone(a.Committed),
		ctx:       ctx, cancel: cancel,
		wake:  make(chan struct{}, 1),
		acked: int32(len(a.Committed)), // the router has already committed these
	}
}

// onAck drops the tokens the router has committed from the retransmit buffer and
// lets a session that was waiting for window space continue. Acks are cumulative.
func (w *Worker) onAck(a *proto.Ack) {
	w.mu.Lock()
	defer w.mu.Unlock()
	s := w.sessions[a.ReqID]
	if s == nil || s.epoch != a.Epoch || a.Idx <= s.acked {
		return // unknown request, another epoch, or an old cumulative ack
	}
	s.acked = min(a.Idx, s.acked+int32(len(s.sent))) // never past what was generated
	k := 0
	for k < len(s.sent) && s.sent[k].tok.Idx <= s.acked {
		k++
	}
	s.sent = s.sent[k:]
	select { // let a session waiting for window space continue
	case s.wake <- struct{}{}:
	default:
	}
	if s.finalIdx != 0 && s.acked >= s.finalIdx {
		// The router committed every token through Final: this request is done here.
		s.cancel()
		delete(w.sessions, s.reqID)
		w.fenced[s.reqID] = tombstone{below: s.epoch + 1, at: time.Now()}
	}
}

// onFence stops the session of f.ReqID if its epoch is below f.Epoch, and remembers
// the fence so a late Assign for an older epoch is ignored.
func (w *Worker) onFence(f *proto.Fence) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.ctx.Err() != nil {
		return
	}
	// MaxUint64 means the router no longer knows the request. There is no epoch to
	// remember, and a tombstone could block a later request that reuses the reqID.
	if f.Epoch != math.MaxUint64 && f.Epoch > w.fenced[f.ReqID].below {
		w.fenced[f.ReqID] = tombstone{below: f.Epoch, at: time.Now()}
	}
	if s := w.sessions[f.ReqID]; s != nil && s.epoch < f.Epoch {
		w.stopLocked(s)
	}
}

// stopLocked ends a session because a Fence or a newer Assign replaced it. A request
// that finished normally ends here too (the router fences it when it commits the
// Final token), so a fenced event does not by itself mean a failure.
func (w *Worker) stopLocked(s *session) {
	s.cancel()
	delete(w.sessions, s.reqID)
	w.emit(trace.Event{Kind: trace.KFenced, ReqID: s.reqID, Epoch: s.epoch})
}

// ---- generation ----

// runSession rebuilds the context, then decodes and sends tokens until Final.
func (w *Worker) runSession(s *session) {
	// ctxToks is every token the model session holds: prompt ‖ committed, then each
	// token as it is fed back. Checkpoints hash and label blocks from it.
	ctxToks := append(slices.Clone(s.prompt), s.committed...)
	sess, next, ok := w.resume(s, ctxToks)
	if !ok {
		return
	}
	defer sess.Close()

	first := int32(len(s.committed)) + 1
	idx := first
	for {
		final := next == w.m.EOS() || idx >= s.maxTokens
		if w.hooks.AfterToken != nil && w.hooks.AfterToken(s.reqID, s.epoch, idx) == Crash {
			w.Kill()
			return
		}
		if !w.record(s, proto.Token{ReqID: s.reqID, Epoch: s.epoch, Idx: idx, Tok: next, Final: final}) {
			return
		}
		if final {
			return // the session stays in the map until Final is acked or it is fenced
		}
		// Checkpoint 0 right after this session's first token is sent (so it never
		// delays that token), then one every CheckpointK tokens (plan §3 items 3–4).
		if w.checkpointDue(idx-first) && !w.checkpoint(s, sess, ctxToks) {
			return
		}
		if !w.waitWindow(s, idx) {
			return
		}
		ctxToks = append(ctxToks, next)
		var err error
		if next, err = sess.Extend([]int32{next}, model.Sequential); err != nil {
			w.modelFailed(err)
			return
		}
		idx++
	}
}

// checkpointDue reports whether a checkpoint follows the session's n-th token after
// its first one.
func (w *Worker) checkpointDue(n int32) bool {
	k := int32(w.cfg.Config.CheckpointK)
	return w.cc != nil && k > 0 && n%k == 0
}

// checkpoint stores every complete block of the context that is not confirmed yet,
// then sends Checkpointed if all of them are. It is synchronous: decoding waits for
// it, which is what bounds a resume's re-prefill by k + B (plan §3 item 4). A block
// that fewer than R nodes confirm ends the checkpoint without Checkpointed, and the
// next checkpoint retries from that block (plan §3 item 5). After a resume, the
// first checkpoint stores the loaded blocks again, because they may have only one
// copy left. A node that already holds a block confirms the Put without storing it
// again. It returns false if the session must stop (fenced, killed by a hook, or the
// model failed).
func (w *Worker) checkpoint(s *session, sess model.Session, ctxToks []int32) bool {
	nBlocks := sess.Len() / cache.B
	if nBlocks <= s.putDone {
		return true // no new complete block since the last checkpoint
	}
	nTokens := nBlocks * cache.B
	if w.hooks.BeforeCheckpointPut != nil && w.hooks.BeforeCheckpointPut(s.reqID, s.epoch, nTokens) == Crash {
		w.Kill()
		return false
	}
	hashes := cache.ChainHashes(w.m.ID(), ctxToks[:nTokens])
	start := s.putDone
	for j := start; j < nBlocks; j++ {
		payload, err := sess.ExportBlock(j)
		if err != nil {
			w.modelFailed(err)
			return false
		}
		parent := cache.Root(w.m.ID())
		if j > 0 {
			parent = hashes[j-1]
		}
		hdr := cache.Header{Index: uint32(j), Hash: hashes[j], Parent: parent, Tokens: [cache.B]int32(ctxToks[j*cache.B:])}
		if err := w.cc.Put(s.ctx, hashes[j], cache.EncodeBlock(hdr, payload)); err != nil {
			return s.ctx.Err() == nil // partially replicated: keep decoding, report nothing
		}
		s.putDone = j + 1
		if w.hooks.DuringCheckpoint != nil && w.hooks.DuringCheckpoint(s.reqID, s.epoch, nTokens, j+1-start) == Crash {
			w.Kill()
			return false
		}
	}
	w.mu.Lock()
	if s.ctx.Err() != nil { // fenced while storing: the router would ignore it anyway
		w.mu.Unlock()
		return false
	}
	s.ckpt = int32(nTokens)
	w.mu.Unlock()
	w.send(&proto.Checkpointed{ReqID: s.reqID, Epoch: s.epoch, NTokens: int32(nTokens)})
	return true
}

// resume builds a model session holding prompt ‖ committed and returns the first new
// token. It fetches the longest cached prefix, loads it, and re-prefills the rest.
// Without a cache tier this is a full prefill.
func (w *Worker) resume(s *session, ctxToks []int32) (model.Session, int32, bool) {
	// FetchMicros covers the lookup and the load. The failover benchmark reports it
	// separately from the prefill.
	fetchStart := time.Now()
	L, payloads := 0, [][]byte(nil)
	if w.cc != nil && len(ctxToks) > 1 {
		// Look up ctx[:len-1]: the last token must be re-prefilled to get its logits.
		if l, p, err := w.cc.LookupLongest(s.ctx, w.m.ID(), ctxToks[:len(ctxToks)-1]); err == nil {
			L, payloads = l, p
		}
	}
	if w.stopAt(s, AfterLookup) {
		return nil, 0, false
	}
	sess, err := w.m.NewSession()
	if err != nil {
		w.modelFailed(err)
		return nil, 0, false
	}
	if L > 0 {
		if err := sess.Load(ctxToks[:L], payloads); err != nil {
			// A bad block only costs recomputation: correctness never depends on the cache.
			sess.Close()
			if sess, err = w.m.NewSession(); err != nil {
				w.modelFailed(err)
				return nil, 0, false
			}
			L = 0
		}
	}
	fetch := time.Since(fetchStart)
	if w.stopAt(s, AfterLoad) {
		sess.Close()
		return nil, 0, false
	}
	next, err := sess.Extend(ctxToks[L:], model.Batch)
	if err != nil {
		sess.Close()
		w.modelFailed(err)
		return nil, 0, false
	}
	if s.ctx.Err() == nil { // a session fenced during its prefill did no useful resume
		w.emit(trace.Event{Kind: trace.KResume, ReqID: s.reqID, Epoch: s.epoch,
			L: L, Reprefill: len(ctxToks) - L, N: len(ctxToks), FetchMicros: fetch.Microseconds()})
	}
	if w.stopAt(s, AfterReprefill) {
		sess.Close()
		return nil, 0, false
	}
	return sess, next, true
}

// stopAt reports whether the session must stop at this resume phase: it was fenced
// or the worker was killed meanwhile, or the test hook crashes the worker here.
func (w *Worker) stopAt(s *session, p ResumePhase) bool {
	if s.ctx.Err() != nil {
		return true
	}
	if w.hooks.DuringResume != nil && w.hooks.DuringResume(s.reqID, s.epoch, p) == Crash {
		w.Kill()
		return true
	}
	return false
}

// record adds a token to the retransmit buffer and sends it. It returns false if the
// session was stopped meanwhile, so a fenced session sends nothing new.
func (w *Worker) record(s *session, tok proto.Token) bool {
	w.mu.Lock()
	if s.ctx.Err() != nil {
		w.mu.Unlock()
		return false
	}
	s.sent = append(s.sent, pending{tok: tok, sentAt: time.Now()})
	if tok.Final {
		s.finalIdx = tok.Idx
	}
	w.mu.Unlock()
	w.send(&tok)
	return true
}

// waitWindow blocks until token idx+1 is within Window of the last Ack.
func (w *Worker) waitWindow(s *session, idx int32) bool {
	for {
		w.mu.Lock()
		room := idx-s.acked < int32(w.cfg.Config.Window)
		w.mu.Unlock()
		if room {
			return true
		}
		select {
		case <-s.wake:
		case <-s.ctx.Done():
			return false
		}
	}
}

// modelFailed fail-stops the worker. The failure model is fail-stop, and a worker
// whose model fails (for GPT-2, a dead sidecar) cannot serve. The router fails its
// requests over to other workers. A context longer than the model allows is a model
// error too, so the router must be given the limit (router.Config.MaxContext) and
// reject such requests before they reach a worker.
func (w *Worker) modelFailed(err error) {
	log.Printf("worker %s: model error, stopping: %v", w.cfg.ID, err)
	w.Kill()
}

// sleepCtx waits for d. It returns false if ctx ended first.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}
