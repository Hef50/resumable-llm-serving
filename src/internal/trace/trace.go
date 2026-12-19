// Package trace is the event log every component writes and the checker and
// benchmarks read (docs/implementation-plan.md §2.4). Tests use an in-memory Log
// shared by all in-process components, whose append order is a real-time order.
// Multi-process runs write one JSONL file per process. Cross-file times come from
// unsynchronized clocks, so the checker never orders events from different nodes by
// Time.
//
// Adding a field or a Kind is backward compatible. Changing the meaning of an
// existing one needs both partners' review.
package trace

import (
	"bufio"
	"encoding/json"
	"io"
	"sync"
	"time"
)

// Kind names what an event records.
type Kind string

// Each Kind lists the node that emits it and the fields it sets.
const (
	// client
	KGenerate     Kind = "generate"      // ReqID, Stream, Tokens=prompt, N=maxTokens, Have
	KClientResume Kind = "client_resume" // ReqID, Stream, Have  (resent Generate after reconnect)
	KAppDeliver   Kind = "app_deliver"   // ReqID, Stream, Idx, Tok, Final  (handed to the application)
	KReject       Kind = "reject"        // ReqID, Stream, N=code

	// router
	KAssign        Kind = "assign"         // ReqID, Epoch, Worker, Incarnation, N=len(committed)
	KCommit        Kind = "commit"         // ReqID, Epoch, Idx, Tok, Final
	KFenceDrop     Kind = "fence_drop"     // ReqID, Epoch (stale), Idx, Worker  (stale token not committed)
	KCheckpointAck Kind = "checkpoint_ack" // ReqID, Epoch, N=nTokens
	KDeclaredDead  Kind = "declared_dead"  // Worker, Incarnation
	KRequestDone   Kind = "request_done"   // ReqID, N=number of tokens
	KQueued        Kind = "queued"         // ReqID  (no free slot)

	// worker
	KWorkerStart Kind = "worker_start" // Worker, Incarnation
	KWorkerCrash Kind = "worker_crash" // Worker, Incarnation
	KResume      Kind = "resume"       // ReqID, Epoch, L (tokens loaded from cache), Reprefill, N=len(ctx), FetchMicros
	KFenced      Kind = "fenced"       // ReqID, Epoch (the epoch it stopped)

	// cache node
	KCachePut   Kind = "cache_put"   // Hash, Tokens=block tokens  (first store of a name on this node)
	KCacheEvict Kind = "cache_evict" // Hash
	KCacheCrash Kind = "cache_crash" // (Node is the cache node)

	// cache client (Node is the worker that owns the client)
	//
	// A Get for Hash found no copy and at least one candidate node did not answer
	// within CacheGetTimeout. The checker needs it for P6: a block whose lookup
	// timed out counts as unavailable to that resume, even if a slow or partitioned
	// node still holds it.
	KCacheTimeout Kind = "cache_timeout" // Hash, ReqID (if known)
)

// Event is one record in the log. Each Kind sets only the fields listed next to it
// above; the rest stay zero and are left out of JSONL.
type Event struct {
	Time        time.Time `json:"t"`
	Node        string    `json:"node"`
	Kind        Kind      `json:"kind"`
	ReqID       string    `json:"req,omitempty"`
	Stream      string    `json:"stream,omitempty"`
	Epoch       uint64    `json:"epoch,omitempty"`
	Idx         int32     `json:"idx,omitempty"`
	Tok         int32     `json:"tok,omitempty"`
	Final       bool      `json:"final,omitempty"`
	N           int       `json:"n,omitempty"`
	Have        int32     `json:"have,omitempty"`
	L           int       `json:"l,omitempty"`
	Reprefill   int       `json:"reprefill,omitempty"`
	FetchMicros int64     `json:"fetch_us,omitempty"` // resume: time spent looking up and loading cached blocks
	Hash        string    `json:"hash,omitempty"`
	Worker      string    `json:"worker,omitempty"`
	Incarnation uint64    `json:"inc,omitempty"`
	Tokens      []int32   `json:"tokens,omitempty"`
}

// Log is safe for concurrent use. A nil *Log discards events, so components can
// run without tracing.
type Log struct {
	mu     sync.Mutex
	keep   bool
	events []Event
	w      *bufio.Writer
	enc    *json.Encoder
}

// NewMemory returns a Log that keeps events in memory (tests).
func NewMemory() *Log { return &Log{keep: true} }

// NewJSONL returns a Log that writes one JSON object per line to w. Call Flush before
// exiting.
func NewJSONL(w io.Writer) *Log {
	bw := bufio.NewWriter(w)
	return &Log{w: bw, enc: json.NewEncoder(bw)}
}

// Emit appends e and fills in Time if it is zero.
func (l *Log) Emit(e Event) {
	if l == nil {
		return
	}
	if e.Time.IsZero() {
		e.Time = time.Now()
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.keep {
		l.events = append(l.events, e)
	}
	if l.enc != nil {
		_ = l.enc.Encode(e)
	}
}

// Events returns a copy of the in-memory events, in append order.
func (l *Log) Events() []Event {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]Event(nil), l.events...)
}

// Flush writes buffered JSONL output.
func (l *Log) Flush() error {
	if l == nil || l.w == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Flush()
}

// ReadJSONL parses a file written by a JSONL Log.
func ReadJSONL(r io.Reader) ([]Event, error) {
	var out []Event
	dec := json.NewDecoder(r)
	for {
		var e Event
		if err := dec.Decode(&e); err == io.EOF {
			return out, nil
		} else if err != nil {
			return out, err
		}
		out = append(out, e)
	}
}
