// ring.go places block names on cache nodes by consistent hashing.

package cache

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"slices"
	"strconv"
)

// Ring places names on cache nodes by consistent hashing with virtual nodes. Every
// worker builds the same Ring from the same static node list. Task 2.1 (Haresh).
//
// Each node owns vnodes points on a circle of 2^64 positions. A name's position is
// a hash of the name, and its candidates are the distinct nodes met walking
// clockwise from there. Adding or removing a node only moves the names whose
// candidates included it, and with many points per node each node gets a nearly
// even share.
type Ring struct {
	points []point // sorted by pos; vnodes points per node
	nodes  int     // distinct nodes
}

type point struct {
	pos  uint64
	node string
}

// NewRing places vnodes points per node on the circle. Duplicate names count once,
// and the result does not depend on the order of nodes.
func NewRing(nodes []string, vnodes int) *Ring {
	vnodes = max(vnodes, 1)
	r := &Ring{}
	seen := map[string]bool{}
	for _, n := range nodes {
		if seen[n] {
			continue
		}
		seen[n] = true
		for v := range vnodes {
			r.points = append(r.points, point{pos: position(n + "#" + strconv.Itoa(v)), node: n})
		}
	}
	r.nodes = len(seen)
	slices.SortFunc(r.points, func(a, b point) int {
		return cmp.Or(cmp.Compare(a.pos, b.pos), cmp.Compare(a.node, b.node))
	})
	return r
}

// position maps a string onto the circle. SHA-256 is uniform and identical on every
// machine, so every worker computes the same placement.
func position(s string) uint64 {
	h := sha256.Sum256([]byte(s))
	return binary.BigEndian.Uint64(h[:8])
}

// Candidates returns the first n distinct nodes clockwise from name's position: the
// first R are the preferred replicas, and the next F are fallbacks. It returns fewer
// than n only when the ring has fewer than n nodes.
func (r *Ring) Candidates(name string, n int) []string {
	n = min(n, r.nodes)
	out := make([]string, 0, max(n, 0))
	start, _ := slices.BinarySearchFunc(r.points, position(name), func(p point, pos uint64) int {
		return cmp.Compare(p.pos, pos)
	})
	for i := 0; i < len(r.points) && len(out) < n; i++ {
		p := r.points[(start+i)%len(r.points)]
		if !slices.Contains(out, p.node) {
			out = append(out, p.node)
		}
	}
	return out
}
