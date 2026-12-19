package checker

import (
	"fmt"
	"slices"

	"p3/internal/cache"
	"p3/internal/trace"
)

// P6Claim says how P6 applies to one resume (one worker taking over, or starting,
// one request).
//
// P6 is claimed for a resume when a checkpoint of the request was acknowledged
// before it and every block of that checkpoint that the resume can use was
// available: some cache node stored the block before the request was assigned to
// this worker and neither evicted it nor crashed before the resume finished, and
// no lookup of the block by this worker timed out. A claimed resume must load at
// least those blocks. Then it re-prefills at most the tokens generated since that
// checkpoint plus one block, which is at most K+B when checkpoints are acknowledged
// on schedule.
type P6Claim struct {
	ReqID      string
	Epoch      uint64
	Worker     string
	N          int    // context length at the resume
	L          int    // tokens loaded from the cache
	Reprefill  int    // N - L
	Checkpoint int    // tokens covered by the last acknowledged checkpoint; 0 = none
	Need       int    // tokens the resume had to load, if Claimed
	Claimed    bool   // P6 applies to this resume
	Reason     string // why it does not, if !Claimed
}

// copyOf is one stored copy of a block: on node, from log position put until end
// (the node evicted the block or crashed), or forever if end is -1.
type copyOf struct {
	node     string
	put, end int
	tokens   []int32
}

// cacheView indexes the cache events of a trace by block hash.
type cacheView struct {
	copies   map[string][]copyOf
	timeouts map[string][]timeout // by hash
}

type timeout struct {
	worker string
	pos    int
}

func newCacheView(events []trace.Event) *cacheView {
	v := &cacheView{copies: map[string][]copyOf{}, timeouts: map[string][]timeout{}}
	live := map[string]map[string]int{} // node -> hash -> index into copies[hash]
	for pos, e := range events {
		switch e.Kind {
		case trace.KCachePut:
			if live[e.Node] == nil {
				live[e.Node] = map[string]int{}
			}
			live[e.Node][e.Hash] = len(v.copies[e.Hash])
			v.copies[e.Hash] = append(v.copies[e.Hash], copyOf{node: e.Node, put: pos, end: -1, tokens: e.Tokens})
		case trace.KCacheEvict:
			if i, ok := live[e.Node][e.Hash]; ok {
				v.copies[e.Hash][i].end = pos
				delete(live[e.Node], e.Hash)
			}
		case trace.KCacheCrash:
			for h, i := range live[e.Node] {
				v.copies[h][i].end = pos
			}
			delete(live, e.Node)
		case trace.KCacheTimeout:
			v.timeouts[e.Hash] = append(v.timeouts[e.Hash], timeout{e.Node, pos})
		}
	}
	return v
}

// stored reports whether a Put stored the block with these tokens before pos.
func (v *cacheView) stored(hash string, toks []int32, pos int) bool {
	for _, c := range v.copies[hash] {
		if c.put < pos && slices.Equal(c.tokens, toks) {
			return true
		}
	}
	return false
}

// available reports whether one copy of the block existed for the whole window
// [from, to] and no lookup of it by worker timed out inside the window.
func (v *cacheView) available(hash, worker string, from, to int) bool {
	for _, t := range v.timeouts[hash] {
		if t.worker == worker && t.pos > from && t.pos < to {
			return false
		}
	}
	for _, c := range v.copies[hash] {
		if c.put < from && (c.end == -1 || c.end > to) {
			return true
		}
	}
	return false
}

// resume is one resume event with the context it rebuilt.
type resume struct {
	e      trace.Event
	pos    int
	assign int     // position of the router's assign of this epoch (0 if not in the trace)
	ctx    []int32 // prompt ‖ committed, e.N tokens; nil if the trace cannot rebuild it
	ckpt   int     // tokens covered by the last checkpoint acknowledged before pos
}

func resumes(events []trace.Event) []resume {
	prompts := map[string][]int32{}
	commits := map[string][]int32{}
	assigns := map[string]map[uint64]int{}
	ckpts := map[string]int{}
	var out []resume
	for pos, e := range events {
		switch e.Kind {
		case trace.KGenerate:
			if _, ok := prompts[e.ReqID]; !ok {
				prompts[e.ReqID] = e.Tokens
			}
		case trace.KCommit:
			commits[e.ReqID] = append(commits[e.ReqID], e.Tok)
		case trace.KAssign:
			if assigns[e.ReqID] == nil {
				assigns[e.ReqID] = map[uint64]int{}
			}
			assigns[e.ReqID][e.Epoch] = pos
		case trace.KCheckpointAck:
			ckpts[e.ReqID] = max(ckpts[e.ReqID], e.N)
		case trace.KResume:
			r := resume{e: e, pos: pos, assign: assigns[e.ReqID][e.Epoch], ckpt: ckpts[e.ReqID]}
			p, c := prompts[e.ReqID], commits[e.ReqID]
			if n := e.N - len(p); p != nil && n >= 0 && n <= len(c) {
				r.ctx = append(slices.Clone(p), c[:n]...)
			}
			out = append(out, r)
		}
	}
	return out
}

// checkP3 verifies cache safety: every block a resume loaded was stored by a Put
// under the chain hash of that prefix of the context, with the same tokens.
func checkP3(events []trace.Event, modelID string, add func(Property, string, string, string, ...any)) {
	view := newCacheView(events)
	for _, r := range resumes(events) {
		e := r.e
		switch {
		case e.L == 0:
			continue
		case e.L%cache.B != 0 || e.L >= e.N:
			add(P3, e.ReqID, "", "epoch %d loaded %d tokens of a %d-token context: not whole blocks of a proper prefix", e.Epoch, e.L, e.N)
			continue
		case r.ctx == nil:
			add(P3, e.ReqID, "", "epoch %d: the trace cannot rebuild the %d-token context", e.Epoch, e.N)
			continue
		}
		for i, h := range cache.ChainHashes(modelID, r.ctx[:e.L]) {
			if !view.stored(h.String(), r.ctx[i*cache.B:(i+1)*cache.B], r.pos) {
				add(P3, e.ReqID, "", "epoch %d loaded block %d (%.12s), which no Put stored with those tokens", e.Epoch, i, h.String())
			}
		}
	}
}

// P6Claims evaluates P6 for every resume in the trace. It needs opt.Ref for the
// model ID.
func P6Claims(events []trace.Event, opt Options) []P6Claim {
	view := newCacheView(events)
	var out []P6Claim
	for _, r := range resumes(events) {
		e := r.e
		c := P6Claim{ReqID: e.ReqID, Epoch: e.Epoch, Worker: e.Node, N: e.N, L: e.L, Reprefill: e.Reprefill, Checkpoint: r.ckpt}
		switch {
		case r.ckpt == 0:
			c.Reason = "no acknowledged checkpoint"
		case r.ctx == nil:
			c.Reason = "the trace cannot rebuild the context"
		default:
			// The resume looks up ctx[:N-1], so it can use at most that many whole
			// blocks, and the checkpoint may cover tokens the router never committed.
			c.Need = min(r.ckpt, (e.N-1)/cache.B*cache.B)
			c.Claimed = true
			for i, h := range cache.ChainHashes(opt.Ref.ID(), r.ctx[:c.Need]) {
				if !view.available(h.String(), e.Node, r.assign, r.pos) {
					c.Claimed = false
					c.Reason = fmt.Sprintf("block %d of the checkpoint was not available", i)
					break
				}
			}
		}
		out = append(out, c)
	}
	return out
}

func checkP6(events []trace.Event, opt Options, add func(Property, string, string, string, ...any)) {
	for _, c := range P6Claims(events, opt) {
		if !c.Claimed {
			continue
		}
		if c.L < c.Need {
			add(P6, c.ReqID, "", "epoch %d loaded %d tokens, but the acknowledged checkpoint (%d tokens) was available: it had to load %d and re-prefill at most %d, not %d",
				c.Epoch, c.L, c.Checkpoint, c.Need, c.N-c.Need, c.Reprefill)
		} else if opt.StrictP6 && c.Reprefill > opt.K+cache.B {
			add(P6, c.ReqID, "", "epoch %d re-prefilled %d tokens, more than K+B = %d", c.Epoch, c.Reprefill, opt.K+cache.B)
		}
	}
}
