package transport

import (
	"encoding/binary"
	"hash/fnv"
	"strings"
	"sync"
	"time"

	"p3/internal/proto"
)

// Link selects messages by sender and receiver node name. A pattern is an exact name,
// "*" for any node, or a prefix ending in "*" ("w*" = every worker, "cache*").
type Link struct {
	From, To string
}

// Faults are applied independently to each message on a link. Each decision is
// derived from (seed, from, to, per-link message sequence number), not from a shared
// RNG, so a seed reproduces the same decisions (plan §3 item 11).
type Faults struct {
	Drop    float64       // probability the message is discarded
	Dup     float64       // probability it is sent twice
	Reorder float64       // probability it is held back behind later messages
	Delay   time.Duration // base delay added to every message
	Jitter  time.Duration // extra uniform random delay in [0, Jitter)
}

// reorderHold is the extra delay for a message picked for reordering, on top of
// Delay and Jitter. It is long enough that later messages overtake it.
const reorderHold = 15 * time.Millisecond

// Injector is shared by every Conn in one test cluster. All methods are safe for
// concurrent use and take effect immediately.
type Injector struct {
	seed int64

	mu         sync.Mutex
	faults     map[Link]Faults
	rules      map[int]dropRule
	partitions map[int]partition
	nextID     int
	seq        map[[2]string]uint64
	conns      map[*tcpConn]struct{}
}

type dropRule struct {
	link Link
	pred func(proto.Message) bool
}

type partition struct{ a, b []string }

// NewInjector returns an injector with no faults. Every fault decision derives from
// seed, the link and the message's sequence number on that link.
func NewInjector(seed int64) *Injector {
	return &Injector{
		seed:       seed,
		faults:     map[Link]Faults{},
		rules:      map[int]dropRule{},
		partitions: map[int]partition{},
		seq:        map[[2]string]uint64{},
		conns:      map[*tcpConn]struct{}{},
	}
}

// Seed is logged by tests on failure so the run can be replayed.
func (in *Injector) Seed() int64 { return in.seed }

// Set replaces the faults for a link pattern. The most specific matching pattern wins.
func (in *Injector) Set(l Link, f Faults) {
	in.mu.Lock()
	defer in.mu.Unlock()
	in.faults[l] = f
}

// Clear removes the faults set for exactly this link pattern, so a less specific
// pattern applies again.
func (in *Injector) Clear(l Link) {
	in.mu.Lock()
	defer in.mu.Unlock()
	delete(in.faults, l)
}

// DropIf drops every message on l for which pred returns true, e.g. Puts to one
// cache node or only PutResps. It returns a function that removes the rule.
func (in *Injector) DropIf(l Link, pred func(proto.Message) bool) (remove func()) {
	in.mu.Lock()
	defer in.mu.Unlock()
	id := in.nextID
	in.nextID++
	in.rules[id] = dropRule{l, pred}
	return func() {
		in.mu.Lock()
		defer in.mu.Unlock()
		delete(in.rules, id)
	}
}

// Partition drops all messages in both directions between every node in a and every
// node in b, until the returned heal function (or HealAll) is called. Entries may be
// patterns.
func (in *Injector) Partition(a, b []string) (heal func()) {
	in.mu.Lock()
	defer in.mu.Unlock()
	id := in.nextID
	in.nextID++
	in.partitions[id] = partition{append([]string(nil), a...), append([]string(nil), b...)}
	return func() {
		in.mu.Lock()
		defer in.mu.Unlock()
		delete(in.partitions, id)
	}
}

// HealAll removes every partition. Fault rates set with Set are kept.
func (in *Injector) HealAll() {
	in.mu.Lock()
	defer in.mu.Unlock()
	in.partitions = map[int]partition{}
}

// KillConns closes every open Conn with node as an endpoint. This forces the
// redial path. New dials succeed unless the node is partitioned.
func (in *Injector) KillConns(node string) {
	in.mu.Lock()
	var victims []*tcpConn
	for c := range in.conns {
		if c.local == node || c.peer == node {
			victims = append(victims, c)
		}
	}
	in.mu.Unlock()
	for _, c := range victims {
		c.Close()
	}
}

func (in *Injector) register(c *tcpConn) {
	in.mu.Lock()
	defer in.mu.Unlock()
	in.conns[c] = struct{}{}
}

func (in *Injector) unregister(c *tcpConn) {
	in.mu.Lock()
	defer in.mu.Unlock()
	delete(in.conns, c)
}

// Partitioned reports whether messages between a and b are currently blocked.
func (in *Injector) Partitioned(a, b string) bool {
	in.mu.Lock()
	defer in.mu.Unlock()
	return in.partitionedLocked(a, b)
}

func (in *Injector) partitionedLocked(from, to string) bool {
	for _, p := range in.partitions {
		if (anyMatch(p.a, from) && anyMatch(p.b, to)) || (anyMatch(p.b, from) && anyMatch(p.a, to)) {
			return true
		}
	}
	return false
}

// decide returns one delay per copy to deliver: none = drop, two = duplicate.
func (in *Injector) decide(from, to string, m proto.Message) []time.Duration {
	in.mu.Lock()
	defer in.mu.Unlock()
	key := [2]string{from, to}
	seq := in.seq[key]
	in.seq[key] = seq + 1

	if in.partitionedLocked(from, to) {
		return nil
	}
	for _, r := range in.rules {
		if match(r.link.From, from) && match(r.link.To, to) && r.pred(m) {
			return nil
		}
	}
	f, ok := in.bestFaults(from, to)
	if !ok {
		return []time.Duration{0}
	}
	rng := newDecisionRNG(in.seed, from, to, seq)
	if rng.float() < f.Drop {
		return nil
	}
	copies := 1
	if rng.float() < f.Dup {
		copies = 2
	}
	out := make([]time.Duration, copies)
	for i := range out {
		d := f.Delay
		if f.Jitter > 0 {
			d += time.Duration(rng.float() * float64(f.Jitter))
		}
		if rng.float() < f.Reorder {
			d += reorderHold + time.Duration(rng.float()*float64(reorderHold))
		}
		out[i] = d
	}
	return out
}

func (in *Injector) bestFaults(from, to string) (Faults, bool) {
	best, bestScore := Faults{}, -1
	for l, f := range in.faults {
		if !match(l.From, from) || !match(l.To, to) {
			continue
		}
		if s := specificity(l.From) + specificity(l.To); s > bestScore {
			best, bestScore = f, s
		}
	}
	return best, bestScore >= 0
}

func match(pattern, name string) bool {
	if pattern == "*" {
		return true
	}
	if strings.HasSuffix(pattern, "*") {
		return strings.HasPrefix(name, strings.TrimSuffix(pattern, "*"))
	}
	return pattern == name
}

func anyMatch(patterns []string, name string) bool {
	for _, p := range patterns {
		if match(p, name) {
			return true
		}
	}
	return false
}

// specificity ranks patterns: exact name > prefix > "*". Longer prefixes win.
func specificity(p string) int {
	switch {
	case p == "*":
		return 0
	case strings.HasSuffix(p, "*"):
		return 1 + len(p)
	default:
		return 1 << 16
	}
}

// decisionRNG is splitmix64 seeded from (seed, from, to, seq).
type decisionRNG struct{ s uint64 }

func newDecisionRNG(seed int64, from, to string, seq uint64) *decisionRNG {
	h := fnv.New64a()
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(seed))
	h.Write(b[:])
	h.Write([]byte(from))
	h.Write([]byte{0})
	h.Write([]byte(to))
	binary.LittleEndian.PutUint64(b[:], seq)
	h.Write(b[:])
	return &decisionRNG{s: h.Sum64()}
}

func (r *decisionRNG) next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// float returns a uniform value in [0, 1).
func (r *decisionRNG) float() float64 {
	return float64(r.next()>>11) / float64(uint64(1)<<53)
}
