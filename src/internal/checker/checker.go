// Package checker verifies the specification over a trace (task 1.9: P1, P2, P4, P5;
// task 2.7: P3, P6; John). It reads only the events: requests come from the clients'
// generate events, and ordering comes from append order within one node.
//
//   - P1: each stream's app_deliver tokens equal Ref(prompt, n) (mock model only).
//   - P2: each stream delivers indices 1..m once, in order, with no gaps, ending at
//     Final.
//   - P3: every block a resume loaded was stored by a cache_put with the same hash
//     and tokens.
//   - P4 (restated, plan §3 item 14): after the router's assign of epoch e+1, there is
//     no commit with epoch <= e for that request.
//   - P5: every non-rejected stream reaches Final (the test calls Check after
//     quiescence).
//   - P6: if a checkpoint was acknowledged and its blocks were available to a
//     resume, the resume loads at least that checkpoint. Otherwise P6 is not claimed
//     for that resume. See P6Claim for the exact rule.
package checker

import (
	"fmt"
	"sort"

	"p3/internal/model"
	"p3/internal/trace"
)

// Property is one of the specification's properties P1–P6.
type Property int

// The properties, numbered as in the proposal.
const (
	P1 Property = iota + 1
	P2
	P3
	P4
	P5
	P6
)

// Violation is one property broken by one request (and, for P2, one stream).
type Violation struct {
	Prop   Property
	ReqID  string
	Stream string
	Detail string
}

// String formats the violation for a test failure message.
func (v Violation) String() string {
	return fmt.Sprintf("P%d violated (req %s, stream %s): %s", v.Prop, v.ReqID, v.Stream, v.Detail)
}

// Options says what Check verifies and what it needs to do so.
type Options struct {
	// Ref computes Ref(p, n). Use a zero-cost mock with the same ID as the workers'.
	// Nil skips P1.
	Ref   model.Model
	K     int        // checkpoint interval, for StrictP6
	Props []Property // nil = P1, P2, P4, P5
	// StrictP6 also requires every claimed resume to re-prefill at most K+B tokens.
	// That holds only while checkpoints are acknowledged on schedule, so use it in
	// tests that do not make Puts or Checkpointed messages fail.
	StrictP6 bool
}

type stream struct {
	id, req   string
	prompt    []int32
	maxTokens int
	have      int32
	delivered []trace.Event
	rejected  bool
}

// Check returns every violation found (nil = all checked properties hold).
func Check(events []trace.Event, opt Options) []Violation {
	props := opt.Props
	if props == nil {
		props = []Property{P1, P2, P4, P5}
	}
	want := map[Property]bool{}
	for _, p := range props {
		want[p] = true
	}

	streams := map[string]*stream{}
	var order []string
	routerEvents := map[string][]trace.Event{} // per request, in log order
	finalIdx := map[string]int32{}             // per finished request, the index of its Final token
	for _, e := range events {
		switch e.Kind {
		case trace.KGenerate:
			if streams[e.Stream] == nil {
				streams[e.Stream] = &stream{id: e.Stream, req: e.ReqID, prompt: e.Tokens, maxTokens: e.N, have: e.Have}
				order = append(order, e.Stream)
			}
		case trace.KAppDeliver:
			if s := streams[e.Stream]; s != nil {
				s.delivered = append(s.delivered, e)
			}
		case trace.KReject:
			if s := streams[e.Stream]; s != nil {
				s.rejected = true
			}
		case trace.KAssign, trace.KCommit:
			routerEvents[e.ReqID] = append(routerEvents[e.ReqID], e)
			if e.Kind == trace.KCommit && e.Final {
				finalIdx[e.ReqID] = e.Idx
			}
		}
	}

	var out []Violation
	add := func(p Property, req, st, format string, args ...any) {
		out = append(out, Violation{p, req, st, fmt.Sprintf(format, args...)})
	}
	if want[P3] || want[P6] {
		switch {
		case opt.Ref == nil:
			add(P3, "", "", "P3 and P6 need Options.Ref for the model ID")
		default:
			if want[P3] {
				checkP3(events, opt.Ref.ID(), add)
			}
			if want[P6] {
				checkP6(events, opt, add)
			}
		}
	}

	refs := map[string][]int32{}
	ref := func(s *stream) []int32 {
		if r, ok := refs[s.req]; ok {
			return r
		}
		r, err := model.Ref(opt.Ref, s.prompt, s.maxTokens)
		if err != nil {
			add(P1, s.req, s.id, "cannot compute Ref: %v", err)
		}
		refs[s.req] = r
		return r
	}

	for _, id := range order {
		s := streams[id]
		if want[P1] && opt.Ref != nil && !s.rejected {
			r := ref(s)
			for _, d := range s.delivered {
				if d.Idx < 1 || int(d.Idx) > len(r) {
					add(P1, s.req, s.id, "token idx %d is past the end of Ref (length %d)", d.Idx, len(r))
				} else if d.Tok != r[d.Idx-1] {
					add(P1, s.req, s.id, "token %d is %d, Ref has %d", d.Idx, d.Tok, r[d.Idx-1])
				}
			}
			if n := len(s.delivered); n > 0 && s.delivered[n-1].Final && int(s.delivered[n-1].Idx) != len(r) {
				add(P1, s.req, s.id, "stream ended at %d, Ref has %d tokens", s.delivered[n-1].Idx, len(r))
			}
		}
		if want[P2] {
			next := s.have + 1
			ended := false
			for _, d := range s.delivered {
				switch {
				case ended:
					add(P2, s.req, s.id, "token %d delivered after the final token", d.Idx)
				case d.Idx != next:
					add(P2, s.req, s.id, "delivered idx %d, expected %d (gap, duplicate or reorder)", d.Idx, next)
				}
				if d.Idx > int32(s.maxTokens) {
					add(P2, s.req, s.id, "delivered idx %d beyond MaxTokens %d", d.Idx, s.maxTokens)
				}
				next = d.Idx + 1
				ended = ended || d.Final
			}
			if n := len(s.delivered); n > 0 && !s.delivered[n-1].Final && int(s.delivered[n-1].Idx) == s.maxTokens {
				add(P2, s.req, s.id, "token MaxTokens=%d was not marked final", s.maxTokens)
			}
		}
		// A stream that started at or past the end of a finished request is complete
		// with no deliveries.
		startedAtEnd := len(s.delivered) == 0 && finalIdx[s.req] > 0 && s.have >= finalIdx[s.req]
		if want[P5] && !s.rejected && !startedAtEnd {
			if n := len(s.delivered); n == 0 || !s.delivered[n-1].Final {
				add(P5, s.req, s.id, "stream never completed (%d tokens delivered)", len(s.delivered))
			}
		}
	}

	reqIDs := make([]string, 0, len(routerEvents))
	for id := range routerEvents {
		reqIDs = append(reqIDs, id)
	}
	sort.Strings(reqIDs)
	for _, id := range reqIDs {
		var maxAssigned uint64
		var nextIdx int32 = 1
		ended := false
		for _, e := range routerEvents[id] {
			switch e.Kind {
			case trace.KAssign:
				maxAssigned = max(maxAssigned, e.Epoch)
			case trace.KCommit:
				if want[P4] && e.Epoch < maxAssigned {
					add(P4, id, "", "committed idx %d from epoch %d after epoch %d was assigned", e.Idx, e.Epoch, maxAssigned)
				}
				if want[P2] {
					if ended {
						add(P2, id, "", "router committed idx %d after the final token", e.Idx)
					} else if e.Idx != nextIdx {
						add(P2, id, "", "router committed idx %d, expected %d", e.Idx, nextIdx)
					}
				}
				nextIdx = e.Idx + 1
				ended = ended || e.Final
			}
		}
	}
	return out
}
