package cluster_test

import (
	"slices"
	"testing"

	"p3/internal/cache"
	"p3/internal/cluster"
)

// TestCacheNodeLifecycle checks the harness's cache-node controls.
func TestCacheNodeLifecycle(t *testing.T) {
	c := cluster.New(t, cluster.Options{Seed: 1, Workers: 1, CacheNodes: 4})
	nodes := c.CacheNodes()
	if !slices.Equal(nodes, []string{"cache0", "cache1", "cache2", "cache3"}) {
		t.Fatalf("cache nodes: %v", nodes)
	}
	h := cache.ChainHashes("m", make([]int32, cache.B))[0]
	cands := c.Candidates(h)
	if want := c.Config().R + c.Config().F; len(cands) != want {
		t.Fatalf("want %d candidates, got %v", want, cands)
	}
	if distinct := slices.Compact(slices.Sorted(slices.Values(cands))); len(distinct) != len(cands) {
		t.Fatalf("candidates must be distinct nodes: %v", cands)
	}
	c.KillCacheNode(cands[0])
	c.RestartCacheNode(cands[0]) // must be able to listen on its old address again
	if t.Failed() {
		t.Fatal("kill and restart of a cache node failed")
	}
}
