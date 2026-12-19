//go:build !collide

package cache

// Name is the key a block is stored under on cache nodes and placed by on the ring.
// Normal builds use the full hash. Build with -tags collide to truncate it and force
// collisions (P3 tests).
func Name(h Hash) string { return h.String() }
