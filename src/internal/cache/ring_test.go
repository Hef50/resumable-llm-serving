// Tests of the consistent-hash ring: distinct and deterministic candidates, balance,
// and what moves when a node leaves.

package cache

import (
	"fmt"
	"slices"
	"testing"
)

func names(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = fmt.Sprintf("block-%d", i)
	}
	return out
}

func TestCandidatesAreDistinctAndDeterministic(t *testing.T) {
	a := NewRing([]string{"cache0", "cache1", "cache2", "cache3"}, 64)
	b := NewRing([]string{"cache3", "cache1", "cache0", "cache2", "cache1"}, 64) // other order, a duplicate
	for _, name := range names(500) {
		ca, cb := a.Candidates(name, 3), b.Candidates(name, 3)
		if !slices.Equal(ca, cb) {
			t.Fatalf("%s: %v vs %v; placement must not depend on list order", name, ca, cb)
		}
		if len(ca) != 3 || ca[0] == ca[1] || ca[0] == ca[2] || ca[1] == ca[2] {
			t.Fatalf("%s: %v, want 3 distinct nodes", name, ca)
		}
	}
}

func TestCandidatesWithFewNodes(t *testing.T) {
	if got := NewRing([]string{"cache0", "cache1"}, 8).Candidates("x", 3); len(got) != 2 {
		t.Fatalf("2 nodes, asked for 3: got %v", got)
	}
	if got := NewRing(nil, 8).Candidates("x", 3); len(got) != 0 {
		t.Fatalf("empty ring: got %v", got)
	}
}

func TestPlacementIsBalanced(t *testing.T) {
	nodes := []string{"cache0", "cache1", "cache2"}
	r := NewRing(nodes, 64)
	share := map[string]int{}
	const n = 30000
	for _, name := range names(n) {
		share[r.Candidates(name, 1)[0]]++
	}
	for _, node := range nodes {
		if f := float64(share[node]) / n; f < 0.25 || f > 0.42 {
			t.Errorf("%s is the first candidate for %.1f%% of blocks, want about 33%%", node, 100*f)
		}
	}
}

func TestRemovingANodeMovesOnlyItsBlocks(t *testing.T) {
	full := NewRing([]string{"cache0", "cache1", "cache2", "cache3"}, 64)
	less := NewRing([]string{"cache0", "cache1", "cache2"}, 64)
	moved := 0
	for _, name := range names(5000) {
		before, after := full.Candidates(name, 1)[0], less.Candidates(name, 1)[0]
		if before == "cache3" {
			moved++
		} else if before != after {
			t.Fatalf("%s moved from %s to %s although %s is still there", name, before, after, before)
		}
	}
	if moved == 0 {
		t.Fatal("cache3 owned nothing; the test proves nothing")
	}
}
