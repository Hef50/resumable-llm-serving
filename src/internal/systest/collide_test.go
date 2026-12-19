//go:build collide

package systest

// Run with: go test -tags collide -run TestNameCollisions ./internal/systest/
//
// In the collide build cache.Name keeps one byte of the hash, so different blocks
// often share a name. A cache node stores only the first block under a name, and a
// lookup of the other one gets the wrong blob back. Header verification must
// reject it (P3), and everything else must still hold.

import (
	"fmt"
	"sync"
	"testing"

	"p3/internal/cache"
	"p3/internal/worker"
)

func TestNameCollisions(t *testing.T) {
	const requests, promptLen, maxTokens = 8, 40, 60
	// Setup check: the requests' blocks really do collide.
	names, blocks := map[string]bool{}, 0
	for i := range requests {
		for _, h := range chainOf(cMock, seqPrompt(promptLen, i), maxTokens) {
			names[cache.Name(h)] = true
			blocks++
		}
	}
	if len(names) == blocks {
		t.Fatalf("setup: %d blocks have %d distinct names, so nothing collides", blocks, len(names))
	}
	t.Logf("%d blocks share %d names", blocks, len(names))

	// Crash the worker of every other request mid-answer, so resumes look up
	// blocks whose names are taken by other blocks.
	var mu sync.Mutex
	crashed := map[string]bool{}
	hooks := func(sys, string) *worker.Hooks {
		return &worker.Hooks{AfterToken: func(reqID string, epoch uint64, idx int32) worker.Action {
			mu.Lock()
			defer mu.Unlock()
			if epoch == 1 && idx == 45 && !crashed[reqID] && (reqID[len(reqID)-1]-'0')%2 == 1 {
				crashed[reqID] = true
				return worker.Crash
			}
			return worker.Continue
		}}
	}
	opt := sysOptions{Seed: 1, Workers: 3, CacheNodes: 4, Mock: cMock, Hooks: hooks}
	forEachBackend(t, opt, func(t *testing.T, s sys) {
		mu.Lock()
		clear(crashed)
		mu.Unlock()
		cl := s.NewClient("c1")
		for i := range requests {
			ask(t, s, cl, fmt.Sprintf("r%d", i), seqPrompt(promptLen, i), maxTokens)
			for w := 1; w <= 3; w++ {
				if id := fmt.Sprintf("w%d", w); !s.WorkerAlive(id) {
					s.RestartWorker(id)
				}
			}
		}
		requireNoViolations(t, s, false)
		mu.Lock()
		defer mu.Unlock()
		if len(crashed) != requests/2 {
			t.Fatalf("setup: %d of %d planned crashes happened", len(crashed), requests/2)
		}
	})
}
