package router

import (
	"math"
	"slices"
	"sort"
	"time"

	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// Everything in this file runs on the loop goroutine.

type workerState struct {
	id     string
	inc    uint64
	slots  int
	conn   transport.Conn // nil while disconnected
	lastHB time.Time
	alive  bool
	active map[string]uint64 // reqID -> epoch the router assigned to this worker
}

// reader is one client stream's cursor into a request's committed log (§2.5).
type reader struct {
	conn     transport.Conn
	acked    int32 // client has everything up to here
	sent     int32 // highest idx sent since the last reset
	lastSend time.Time
}

type request struct {
	id        string
	prompt    []int32
	maxTokens int32

	// epoch is the current epoch. epochUsed is false between a failover (which bumps
	// the epoch at once, fencing the old holder) and the next assignment.
	epoch     uint64
	epochUsed bool
	worker    string // holder of the current epoch; "" while queued

	assignAcked bool
	lastAssign  time.Time

	committed []int32 // append-only (§2.5 rule 1)
	reorder   map[int32]*proto.Token
	done      bool
	doneAt    time.Time
	lastCkpt  int32

	readers map[string]*reader
}

func (r *Router) onMessage(c transport.Conn, m proto.Message) {
	switch m := m.(type) {
	case *proto.Generate:
		r.onGenerate(c, m)
	case *proto.ClientAck:
		r.onClientAck(m)
	case *proto.Cancel:
		if req := r.reqs[m.ReqID]; req != nil {
			delete(req.readers, m.StreamID)
		}
	case *proto.Heartbeat:
		r.onHeartbeat(c, m)
	case *proto.Token:
		r.onToken(c, m)
	case *proto.Checkpointed:
		r.onCheckpointed(c, m)
	}
}

func (r *Router) emit(e trace.Event) {
	e.Node = NodeName
	r.tr.Emit(e)
}

// ---- clients ----

func (r *Router) onGenerate(c transport.Conn, g *proto.Generate) {
	reject := func(code proto.RejectCode, detail string) {
		c.Send(&proto.Reject{ReqID: g.ReqID, StreamID: g.StreamID, Code: code, Detail: detail})
	}
	switch {
	case g.ReqID == "" || g.StreamID == "" || len(g.Prompt) == 0 || g.MaxTokens < 1 || g.Have < 0:
		reject(proto.RejectBadRequest, "need ReqID, StreamID, a non-empty prompt, MaxTokens >= 1 and Have >= 0")
		return
	case r.cfg.MaxContext > 0 && len(g.Prompt)+int(g.MaxTokens) > r.cfg.MaxContext:
		reject(proto.RejectContextTooLong, "prompt + MaxTokens exceeds the model context")
		return
	}
	req := r.reqs[g.ReqID]
	if req != nil && (req.maxTokens != g.MaxTokens || !slices.Equal(req.prompt, g.Prompt)) {
		reject(proto.RejectParamMismatch, "ReqID already used with a different prompt or MaxTokens")
		return
	}
	if req == nil {
		req = &request{
			id:        g.ReqID,
			prompt:    slices.Clone(g.Prompt),
			maxTokens: g.MaxTokens,
			epoch:     1,
			readers:   map[string]*reader{},
		}
		r.reqs[req.id] = req
		r.queue = append(r.queue, req.id)
		r.dispatch()
		if req.worker == "" {
			r.emit(trace.Event{Kind: trace.KQueued, ReqID: req.id})
		}
	}
	// A new stream, or a known stream after a reconnect: (re)bind it to this
	// connection and replay from Have+1.
	rd := req.readers[g.StreamID]
	if rd == nil {
		rd = &reader{}
		req.readers[g.StreamID] = rd
	}
	rd.conn = c
	rd.acked = g.Have
	rd.sent = g.Have
	r.pump(req, g.StreamID, rd, false)
	if n := int32(len(req.committed)); req.done && g.Have >= n {
		// The caller already has everything. Repeat the Final token as an end marker,
		// or its stream would wait forever.
		c.Send(&proto.Deliver{ReqID: req.id, StreamID: g.StreamID, Idx: n, Tok: req.committed[n-1], Final: true})
	}
}

func (r *Router) onClientAck(a *proto.ClientAck) {
	req := r.reqs[a.ReqID]
	if req == nil {
		return
	}
	rd := req.readers[a.StreamID]
	if rd == nil || a.Idx <= rd.acked {
		return
	}
	rd.acked = min(a.Idx, int32(len(req.committed)))
	if req.done && rd.acked == int32(len(req.committed)) {
		delete(req.readers, a.StreamID) // it has the whole answer: nothing more to send
		return
	}
	r.pump(req, a.StreamID, rd, false)
}

// pump sends committed tokens to one reader, keeping at most Window unacked. With
// force, it resends everything unacked in the window (retransmission).
func (r *Router) pump(req *request, stream string, rd *reader, force bool) {
	if rd.conn == nil {
		return
	}
	n := int32(len(req.committed))
	limit := min(n, rd.acked+int32(r.cfg.Config.Window))
	from := rd.sent + 1
	if force {
		from = rd.acked + 1
	}
	if from > limit {
		return
	}
	for i := from; i <= limit; i++ {
		rd.conn.Send(&proto.Deliver{
			ReqID: req.id, StreamID: stream, Idx: i, Tok: req.committed[i-1],
			Final: req.done && i == n,
		})
	}
	rd.sent = max(rd.sent, limit)
	rd.lastSend = r.now
}

func (r *Router) onClosed(c transport.Conn) {
	for _, req := range r.reqs {
		for id, rd := range req.readers {
			if rd.conn == c {
				delete(req.readers, id) // comes back when the client resends Generate
			}
		}
	}
	for _, w := range r.workers {
		if w.conn == c {
			w.conn = nil // the failure detector decides about the worker itself
		}
	}
}

// ---- workers ----

func (r *Router) onHeartbeat(c transport.Conn, hb *proto.Heartbeat) {
	w := r.workers[hb.WorkerID]
	if w != nil && hb.Incarnation < w.inc {
		// A delayed message from a process that has since restarted: everything it
		// runs is stale, and it must not touch the live incarnation's state.
		for _, a := range hb.Active {
			c.Send(&proto.Fence{ReqID: a.ReqID, Epoch: math.MaxUint64})
		}
		return
	}
	switch {
	case w == nil:
		w = &workerState{id: hb.WorkerID, inc: hb.Incarnation, alive: true, active: map[string]uint64{}}
		r.workers[w.id] = w
	case w.inc != hb.Incarnation:
		// The old process crashed and restarted: fail over at once.
		if w.alive {
			r.declareDead(w)
		}
		w.inc = hb.Incarnation
		w.active = map[string]uint64{}
		w.alive = true
	case !w.alive:
		// False suspicion: the same process is back. Its old work is fenced below.
		w.alive = true
	}
	w.conn = c
	w.lastHB = r.now
	w.slots = max(1, int(hb.Slots))

	for _, a := range hb.Active {
		req := r.reqs[a.ReqID]
		switch {
		case req == nil:
			c.Send(&proto.Fence{ReqID: a.ReqID, Epoch: math.MaxUint64})
		case req.done:
			c.Send(&proto.Fence{ReqID: a.ReqID, Epoch: req.epoch + 1})
		case a.Epoch < req.epoch:
			c.Send(&proto.Fence{ReqID: a.ReqID, Epoch: req.epoch})
		case a.Epoch == req.epoch && req.worker == w.id:
			req.assignAcked = true
		}
	}
	r.dispatch()
}

func (r *Router) onToken(c transport.Conn, t *proto.Token) {
	req := r.reqs[t.ReqID]
	if req == nil {
		c.Send(&proto.Fence{ReqID: t.ReqID, Epoch: math.MaxUint64})
		return
	}
	if t.Epoch != req.epoch || !req.epochUsed {
		// P4 (restated): nothing from another epoch is committed, even a correct value.
		r.emit(trace.Event{Kind: trace.KFenceDrop, ReqID: t.ReqID, Epoch: t.Epoch, Idx: t.Idx, Worker: c.PeerNode()})
		if t.Epoch < req.epoch {
			c.Send(&proto.Fence{ReqID: t.ReqID, Epoch: req.epoch})
		}
		return
	}
	n := int32(len(req.committed))
	if req.done {
		c.Send(&proto.Ack{ReqID: req.id, Epoch: req.epoch, Idx: n})
		c.Send(&proto.Fence{ReqID: req.id, Epoch: req.epoch + 1})
		return
	}
	req.assignAcked = true
	switch {
	case t.Idx <= n:
		// duplicate: re-ack below
	case t.Idx > n+1:
		if t.Idx <= n+2*int32(r.cfg.Config.Window) {
			req.reorder[t.Idx] = t
		}
	default:
		r.commit(req, t)
		for !req.done {
			next, ok := req.reorder[int32(len(req.committed))+1]
			if !ok {
				break
			}
			r.commit(req, next)
		}
	}
	c.Send(&proto.Ack{ReqID: req.id, Epoch: req.epoch, Idx: int32(len(req.committed))})
	if req.done {
		c.Send(&proto.Fence{ReqID: req.id, Epoch: req.epoch + 1})
	}
}

// commit records the epoch the token was sent under (not req.epoch), so the
// checker can see a stale token if one ever got through.
func (r *Router) commit(req *request, t *proto.Token) {
	req.committed = append(req.committed, t.Tok)
	delete(req.reorder, t.Idx)
	final := t.Final || int32(len(req.committed)) >= req.maxTokens
	r.emit(trace.Event{Kind: trace.KCommit, ReqID: req.id, Epoch: t.Epoch, Idx: t.Idx, Tok: t.Tok, Final: final})
	if final {
		r.finish(req)
	}
	for id, rd := range req.readers {
		r.pump(req, id, rd, false)
	}
}

func (r *Router) finish(req *request) {
	req.done = true
	req.doneAt = r.now
	req.reorder = nil
	r.emit(trace.Event{Kind: trace.KRequestDone, ReqID: req.id, N: len(req.committed)})
	if w := r.workers[req.worker]; w != nil {
		delete(w.active, req.id)
		if w.conn != nil {
			w.conn.Send(&proto.Fence{ReqID: req.id, Epoch: req.epoch + 1})
		}
	}
	r.dispatch()
}

func (r *Router) onCheckpointed(c transport.Conn, m *proto.Checkpointed) {
	req := r.reqs[m.ReqID]
	switch {
	case req == nil:
		c.Send(&proto.Fence{ReqID: m.ReqID, Epoch: math.MaxUint64})
	case m.Epoch != req.epoch:
		if m.Epoch < req.epoch {
			c.Send(&proto.Fence{ReqID: m.ReqID, Epoch: req.epoch})
		}
	case m.NTokens > req.lastCkpt:
		req.lastCkpt = m.NTokens
		r.emit(trace.Event{Kind: trace.KCheckpointAck, ReqID: req.id, Epoch: req.epoch, N: int(m.NTokens)})
	}
}

// ---- assignment and failover ----

// dispatch assigns queued requests to the least-loaded connected live workers with
// a free slot. Ties go to the smallest worker ID, so runs are reproducible.
func (r *Router) dispatch() {
	for len(r.queue) > 0 {
		w := r.pickWorker()
		if w == nil {
			return
		}
		id := r.queue[0]
		r.queue = r.queue[1:]
		if req := r.reqs[id]; req != nil && !req.done && req.worker == "" {
			r.assign(req, w)
		}
	}
}

func (r *Router) pickWorker() *workerState {
	var best *workerState
	for _, w := range r.workers {
		if !w.alive || w.conn == nil || len(w.active) >= w.slots {
			continue
		}
		if best == nil || len(w.active) < len(best.active) ||
			(len(w.active) == len(best.active) && w.id < best.id) {
			best = w
		}
	}
	return best
}

func (r *Router) assign(req *request, w *workerState) {
	if req.epochUsed {
		req.epoch++
	}
	req.epochUsed = true
	req.worker = w.id
	req.assignAcked = false
	req.reorder = map[int32]*proto.Token{}
	w.active[req.id] = req.epoch
	r.emit(trace.Event{Kind: trace.KAssign, ReqID: req.id, Epoch: req.epoch, Worker: w.id, Incarnation: w.inc, N: len(req.committed)})
	r.sendAssign(req, w)
}

func (r *Router) sendAssign(req *request, w *workerState) {
	req.lastAssign = r.now
	if w.conn == nil {
		return
	}
	w.conn.Send(&proto.Assign{
		ReqID: req.id, Epoch: req.epoch, Prompt: req.prompt,
		Committed: slices.Clone(req.committed), MaxTokens: req.maxTokens,
	})
}

// declareDead fails over every request the worker holds. Each gets a new epoch at
// once, so the old holder's tokens are refused from now on, and goes to the front
// of the queue.
func (r *Router) declareDead(w *workerState) {
	w.alive = false
	r.emit(trace.Event{Kind: trace.KDeclaredDead, Worker: w.id, Incarnation: w.inc})
	ids := make([]string, 0, len(w.active))
	for id := range w.active {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var failed []string
	for _, id := range ids {
		req := r.reqs[id]
		if req == nil || req.done || req.worker != w.id {
			continue
		}
		req.epoch++
		req.epochUsed = false
		req.worker = ""
		req.assignAcked = false
		req.reorder = nil
		failed = append(failed, id)
		if w.conn != nil { // it may still be alive (false suspicion): tell it to stop
			w.conn.Send(&proto.Fence{ReqID: id, Epoch: req.epoch})
		}
	}
	w.active = map[string]uint64{}
	r.queue = append(failed, r.queue...)
	r.dispatch()
	for _, id := range failed {
		if r.reqs[id].worker == "" {
			r.emit(trace.Event{Kind: trace.KQueued, ReqID: id})
		}
	}
}

func (r *Router) onTick() {
	t := r.cfg.Config.Timing
	var dead []*workerState
	for _, w := range r.workers {
		if w.alive && r.now.Sub(w.lastHB) > t.FailureTimeout {
			dead = append(dead, w)
		}
	}
	sort.Slice(dead, func(i, j int) bool { return dead[i].id < dead[j].id })
	for _, w := range dead {
		r.declareDead(w)
	}
	for id, req := range r.reqs {
		if req.done {
			if r.now.Sub(req.doneAt) > r.cfg.Config.CommittedTTL {
				delete(r.reqs, id)
				continue
			}
		} else if req.worker != "" && !req.assignAcked && r.now.Sub(req.lastAssign) >= t.RetransmitInterval {
			r.sendAssign(req, r.workers[req.worker])
		}
		for sid, rd := range req.readers {
			if rd.acked < int32(len(req.committed)) && r.now.Sub(rd.lastSend) >= t.RetransmitInterval {
				r.pump(req, sid, rd, true)
			}
		}
	}
	r.dispatch()
}

func (r *Router) snapshot() Status {
	var s Status
	for _, w := range r.workers {
		s.Workers = append(s.Workers, WorkerStatus{ID: w.id, Incarnation: w.inc, Alive: w.alive, Slots: w.slots, Active: len(w.active)})
	}
	sort.Slice(s.Workers, func(i, j int) bool { return s.Workers[i].ID < s.Workers[j].ID })
	for _, req := range r.reqs {
		s.Requests = append(s.Requests, RequestStatus{
			ReqID: req.id, Epoch: req.epoch, Worker: req.worker, Committed: len(req.committed),
			Done: req.done, Readers: len(req.readers),
		})
	}
	sort.Slice(s.Requests, func(i, j int) bool { return s.Requests[i].ReqID < s.Requests[j].ReqID })
	s.Queued = len(r.queue)
	return s
}
