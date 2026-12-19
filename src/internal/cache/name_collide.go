//go:build collide

package cache

// Name keeps only the first byte of the hash, so distinct blocks collide often and
// Verify has to catch them.
func Name(h Hash) string { return h.String()[:2] }
