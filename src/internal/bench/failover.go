package bench

import (
	"encoding/csv"
	"fmt"
	"io"
	"strconv"
	"time"

	"p3/internal/trace"
)

// Failover is the timeline of one request moving to a new worker after the worker
// serving it crashed (task 2.13a). The phases add up to Total:
//
//	crash ─Detection─▶ declared dead ─Reassign─▶ assign ─Fetch+Prefill─▶ resume ─FirstToken─▶ commit
type Failover struct {
	ReqID      string
	Epoch      uint64        // the new epoch
	From, To   string        // old and new worker
	Context    int           // tokens in the context the new worker rebuilt
	Loaded     int           // of those, tokens loaded from the cache
	Reprefill  int           // and tokens recomputed
	Detection  time.Duration // the router noticed the missing heartbeats
	Reassign   time.Duration // the router picked a worker (waiting for a free slot counts)
	Fetch      time.Duration // the new worker looked up and loaded cached blocks
	Prefill    time.Duration // the new worker received the Assign and recomputed the rest
	FirstToken time.Duration // the first token of the new epoch reached the router
	Total      time.Duration // crash to that first commit
}

// Failovers extracts every complete failover from a trace. It skips reassignments
// with no crash event (a falsely suspected worker) and ones that never produced a
// token. Times come from several nodes' clocks, so the nodes must share a clock (one
// machine).
func Failovers(events []trace.Event) []Failover {
	type holder struct {
		worker string
		inc    uint64
	}
	type open struct {
		f               Failover
		crash, assigned time.Time
		resumed         time.Time
	}
	crashed, dead := map[holder]time.Time{}, map[holder]time.Time{}
	last := map[string]holder{}
	pending := map[string]*open{}
	var out []Failover
	for _, e := range events {
		switch e.Kind {
		case trace.KWorkerCrash:
			crashed[holder{e.Worker, e.Incarnation}] = e.Time
		case trace.KDeclaredDead:
			dead[holder{e.Worker, e.Incarnation}] = e.Time
		case trace.KAssign:
			prev, had := last[e.ReqID]
			last[e.ReqID] = holder{e.Worker, e.Incarnation}
			delete(pending, e.ReqID)
			tc, okC := crashed[prev]
			td, okD := dead[prev]
			if !had || !okC || !okD || td.Before(tc) {
				continue
			}
			pending[e.ReqID] = &open{
				f: Failover{ReqID: e.ReqID, Epoch: e.Epoch, From: prev.worker, To: e.Worker,
					Detection: td.Sub(tc), Reassign: e.Time.Sub(td)},
				crash: tc, assigned: e.Time,
			}
		case trace.KResume:
			if o := pending[e.ReqID]; o != nil && o.f.Epoch == e.Epoch && o.resumed.IsZero() {
				o.resumed = e.Time
				o.f.Context, o.f.Loaded, o.f.Reprefill = e.N, e.L, e.Reprefill
				o.f.Fetch = time.Duration(e.FetchMicros) * time.Microsecond
				o.f.Prefill = e.Time.Sub(o.assigned) - o.f.Fetch
			}
		case trace.KCommit:
			if o := pending[e.ReqID]; o != nil && o.f.Epoch == e.Epoch && !o.resumed.IsZero() {
				o.f.FirstToken = e.Time.Sub(o.resumed)
				o.f.Total = e.Time.Sub(o.crash)
				out = append(out, o.f)
				delete(pending, e.ReqID)
			}
		}
	}
	return out
}

// WriteFailoverCSV writes one row per failover, with times in milliseconds.
func WriteFailoverCSV(w io.Writer, fs []Failover) error {
	cw := csv.NewWriter(w)
	ms := func(d time.Duration) string { return strconv.FormatFloat(d.Seconds()*1000, 'f', 3, 64) }
	cw.Write([]string{"req", "epoch", "from", "to", "context", "loaded", "reprefill",
		"detection_ms", "reassign_ms", "fetch_ms", "prefill_ms", "first_token_ms", "total_ms"})
	for _, f := range fs {
		cw.Write([]string{f.ReqID, strconv.FormatUint(f.Epoch, 10), f.From, f.To,
			strconv.Itoa(f.Context), strconv.Itoa(f.Loaded), strconv.Itoa(f.Reprefill),
			ms(f.Detection), ms(f.Reassign), ms(f.Fetch), ms(f.Prefill), ms(f.FirstToken), ms(f.Total)})
	}
	cw.Flush()
	return cw.Error()
}

// KillHolder crashes the worker that currently serves reqID and returns its ID, or
// "" if no live worker of this Local holds it.
func (l *Local) KillHolder(reqID string) string {
	for _, r := range l.rt.Status().Requests {
		if r.ReqID != reqID {
			continue
		}
		for _, w := range l.workers {
			if w.ID() == r.Worker && !w.Dead() {
				w.Kill()
				return w.ID()
			}
		}
	}
	return ""
}

// WaitWorkers blocks until n workers have registered with the router, or the
// timeout passes. A benchmark calls it before sending load: requests that arrive
// while only some workers are registered all go to those workers, and the router
// never moves a request afterwards, so the run would measure a lopsided cluster.
func (l *Local) WaitWorkers(n int, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		alive := 0
		for _, w := range l.rt.Status().Workers {
			if w.Alive {
				alive++
			}
		}
		if alive >= n {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("only %d of %d workers registered within %v", alive, n, timeout)
		}
		time.Sleep(5 * time.Millisecond)
	}
}
