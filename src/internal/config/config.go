// Package config holds the tunables shared by every component. Tests use
// ForTests(); binaries, benchmarks and the demo use Default().
package config

import (
	"fmt"
	"time"
)

// B is the cache block size in tokens. It is fixed (proposal §2).
const B = 16

// Timing holds every timeout and period, so tests can shorten them all at once.
type Timing struct {
	HeartbeatInterval  time.Duration // worker -> router
	FailureTimeout     time.Duration // no Heartbeat for this long => worker declared dead
	RetransmitInterval time.Duration // Assign, Token, Deliver, Generate resend period
	ReconnectBackoff   time.Duration // first redial delay; doubles up to 1s
	CacheGetTimeout    time.Duration // a timed-out Get counts as a miss
	CachePutTimeout    time.Duration // per attempt
	CachePutRetries    int           // attempts per candidate before moving to the next one
}

// Config is the set of tunables every node in one system must agree on.
type Config struct {
	Timing       Timing
	Window       int           // W: max unacked tokens a worker may run ahead
	CheckpointK  int           // k: tokens between checkpoints; multiple of B; 0 = no checkpoints
	WorkerSlots  int           // S: concurrent requests per worker (1 for GPT-2)
	CommittedTTL time.Duration // how long the router keeps a finished request's log
	R            int           // cache replicas that must confirm a Put
	F            int           // extra fallback candidates (sloppy quorum)
	VNodes       int           // virtual nodes per cache node on the ring
}

// Default is for multi-process runs (benchmarks, demo).
func Default() Config {
	return Config{
		Timing: Timing{
			HeartbeatInterval:  200 * time.Millisecond,
			FailureTimeout:     1 * time.Second,
			RetransmitInterval: 100 * time.Millisecond,
			ReconnectBackoff:   100 * time.Millisecond,
			CacheGetTimeout:    500 * time.Millisecond,
			CachePutTimeout:    1 * time.Second,
			CachePutRetries:    3,
		},
		Window:       64,
		CheckpointK:  2 * B,
		WorkerSlots:  4,
		CommittedTTL: 10 * time.Minute,
		R:            2,
		F:            1,
		VNodes:       64,
	}
}

// ForTests uses short timeouts so in-process tests finish quickly. FailureTimeout is
// 10 heartbeats, so false suspicion stays rare even at high drop rates.
func ForTests() Config {
	c := Default()
	c.Timing = Timing{
		HeartbeatInterval:  20 * time.Millisecond,
		FailureTimeout:     200 * time.Millisecond,
		RetransmitInterval: 20 * time.Millisecond,
		ReconnectBackoff:   10 * time.Millisecond,
		CacheGetTimeout:    100 * time.Millisecond,
		CachePutTimeout:    200 * time.Millisecond,
		CachePutRetries:    3,
	}
	c.CommittedTTL = time.Minute
	return c
}

// Validate checks the invariants the components rely on.
func (c Config) Validate() error {
	switch {
	case c.CheckpointK < 0 || c.CheckpointK%B != 0:
		return fmt.Errorf("config: CheckpointK=%d must be a non-negative multiple of B=%d", c.CheckpointK, B)
	case c.Window < 1:
		return fmt.Errorf("config: Window=%d must be >= 1", c.Window)
	case c.WorkerSlots < 1:
		return fmt.Errorf("config: WorkerSlots=%d must be >= 1", c.WorkerSlots)
	case c.R < 1 || c.F < 0:
		return fmt.Errorf("config: R=%d must be >= 1 and F=%d >= 0", c.R, c.F)
	case c.Timing.FailureTimeout <= c.Timing.HeartbeatInterval:
		return fmt.Errorf("config: FailureTimeout must exceed HeartbeatInterval")
	}
	return nil
}
