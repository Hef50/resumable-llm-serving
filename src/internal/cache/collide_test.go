//go:build collide

package cache

import (
	"errors"
	"testing"
)

// With -tags collide, Name keeps one byte of the hash, so two different blocks soon
// share a name. A node keyed by name would then return the wrong block, and Verify
// must reject it (P3).
func TestVerifyCatchesNameCollision(t *testing.T) {
	stored := map[string][]byte{} // what a cache node would hold, keyed by Name
	byName := map[string]int{}    // name -> which prompt first produced it
	for p := 0; ; p++ {
		toks := seq(p*B, B) // a different one-block prompt each time
		blob, want, parent, _ := block(toks, 0)
		name := Name(want)
		if first, ok := byName[name]; ok {
			// Prompt p asks for its block by name and gets prompt first's block.
			if _, err := Verify(stored[name], want, parent, toks); !errors.Is(err, ErrBadBlock) {
				t.Fatalf("prompts %d and %d collide on %q, and Verify accepted the wrong block", first, p, name)
			}
			return
		}
		byName[name] = p
		stored[name] = blob
		if p > 1000 {
			t.Fatal("no collision in 1000 blocks; is Name truncated in this build?")
		}
	}
}
