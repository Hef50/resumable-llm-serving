// Package systest holds whole-system tests over the real worker, mock model and
// cluster harness (tasks 1.6–1.8, Haresh). John's half of task 1.10 lives here:
// worker crashes at random token indices, and crashes during another worker's
// resume, plus the multi-seed randomized test.
package systest

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/transport"
	"p3/internal/worker"
)

const liveness = 60 * time.Second

// modelCfg is shared by the workers and the checker's Ref, so Ref matches exactly.
var modelCfg = mock.Config{EOSProb: 0.01, PayloadBytes: 1024}

// newCluster starts a cluster whose workers run modelCfg's mock unless opt says
// otherwise, so the checker's Ref matches them.
func newCluster(t *testing.T, opt cluster.Options) *cluster.Cluster {
	t.Helper()
	if opt.Model == nil {
		opt.Model = func(string) model.Model { return mock.New(modelCfg) }
	}
	return cluster.New(t, opt)
}

func check(t *testing.T, c *cluster.Cluster, seed int64) {
	t.Helper()
	vs := checker.Check(c.Trace().Events(), checker.Options{Ref: mock.New(modelCfg)})
	for i, v := range vs {
		if i == 10 {
			t.Errorf("... and %d more", len(vs)-10)
			break
		}
		t.Errorf("seed %d: %v", seed, v)
	}
}

func prompt(rng *rand.Rand, n int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(rng.Intn(400))
	}
	return p
}

// runAll runs n concurrent requests to completion and fails on any error.
func runAll(t *testing.T, cl *client.Client, rng *rand.Rand, n, maxTokens int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		s, err := cl.Generate(ctx, client.Request{ReqID: fmt.Sprintf("r%d", i), Prompt: prompt(rng, 12), MaxTokens: maxTokens})
		if err != nil {
			t.Fatal(err)
		}
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for {
				if _, err := s.Next(ctx); errors.Is(err, io.EOF) {
					return
				} else if err != nil {
					t.Errorf("r%d: %v", i, err)
					return
				}
			}
		}(i)
	}
	wg.Wait()
}

// crashOnce returns AfterToken hooks that crash whichever worker holds reqID when it
// generates token idx, once per entry of plan (reqID -> idx).
func crashOnce(plan map[string]int32) func(string) *worker.Hooks {
	var mu sync.Mutex
	return func(string) *worker.Hooks {
		return &worker.Hooks{AfterToken: func(reqID string, _ uint64, idx int32) worker.Action {
			mu.Lock()
			defer mu.Unlock()
			if at, ok := plan[reqID]; ok && at == idx {
				delete(plan, reqID)
				return worker.Crash
			}
			return worker.Continue
		}}
	}
}

// TestWorkerCrashAtRandomIdx: each seed crashes the workers serving two requests
// at random token indices. Every request must still deliver exactly Ref (P1),
// exactly once and in order (P2), never commit a stale epoch (P4), and finish (P5).
func TestWorkerCrashAtRandomIdx(t *testing.T) {
	for seed := int64(1); seed <= 20; seed++ {
		seed := seed
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			rng := rand.New(rand.NewSource(seed))
			plan := map[string]int32{
				fmt.Sprintf("r%d", rng.Intn(4)): int32(1 + rng.Intn(60)),
				fmt.Sprintf("r%d", rng.Intn(4)): int32(1 + rng.Intn(60)),
			}
			c := newCluster(t, cluster.Options{Seed: seed, Workers: 3, Hooks: crashOnce(plan)})
			runAll(t, c.NewClient("c1"), rng, 4, 64)
			check(t, c, seed)
		})
	}
}

// TestCrashDuringAnotherWorkersResume: r0's worker crashes; while another worker
// is resuming r0, a third worker (serving r1) is killed, so two failovers overlap.
// A second variant crashes the resuming worker itself at each resume phase.
func TestCrashDuringAnotherWorkersResume(t *testing.T) {
	cfg := config.ForTests()
	cfg.WorkerSlots = 1 // spread requests one per worker, leaving spares
	for _, self := range []bool{false, true} {
		for _, phase := range []worker.ResumePhase{worker.AfterLookup, worker.AfterLoad, worker.AfterReprefill} {
			self, phase := self, phase
			t.Run(fmt.Sprintf("self=%v/phase=%d", self, phase), func(t *testing.T) {
				var once sync.Once
				var c *cluster.Cluster
				var crashed atomic.Bool
				hooks := func(id string) *worker.Hooks {
					return &worker.Hooks{
						AfterToken: func(reqID string, epoch uint64, idx int32) worker.Action {
							if reqID == "r0" && epoch == 1 && idx == 20 {
								return worker.Crash
							}
							return worker.Continue
						},
						DuringResume: func(reqID string, epoch uint64, p worker.ResumePhase) worker.Action {
							if reqID != "r0" || epoch < 2 || p != phase {
								return worker.Continue
							}
							act := worker.Continue
							once.Do(func() {
								crashed.Store(true)
								if self {
									act = worker.Crash
									return
								}
								for _, r := range c.Router().Status().Requests {
									if r.ReqID == "r1" && r.Worker != "" && r.Worker != id {
										c.KillWorker(r.Worker)
									}
								}
							})
							return act
						},
					}
				}
				c = newCluster(t, cluster.Options{Seed: 1, Workers: 5, Config: cfg, Hooks: hooks})
				runAll(t, c.NewClient("c1"), rand.New(rand.NewSource(1)), 3, 64)
				check(t, c, 1)
				if !crashed.Load() {
					t.Fatal("the resume hook never fired: r0 was not resumed at that phase")
				}
			})
		}
	}
}

// TestRandomizedSystem is the multi-seed stress over the real worker: message
// faults on every link, worker crashes with restarts, and client connection kills.
func TestRandomizedSystem(t *testing.T) {
	seeds := 50
	if testing.Short() {
		seeds = 10
	}
	for seed := int64(1); seed <= int64(seeds); seed++ {
		seed := seed
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewSource(seed))
			plan := map[string]int32{}
			for i := 0; i < 3; i++ {
				plan[fmt.Sprintf("r%d", rng.Intn(6))] = int32(1 + rng.Intn(40))
			}
			c := newCluster(t, cluster.Options{Seed: seed, Workers: 3, Hooks: crashOnce(plan)})
			c.Injector().Set(transport.Link{From: "*", To: "*"}, transport.Faults{
				Drop: 0.1 * rng.Float64(), Dup: 0.1 * rng.Float64(), Reorder: 0.1 * rng.Float64(),
			})
			stop := make(chan struct{})
			defer close(stop)
			go func() { // restart crashed workers, and kill client connections now and then
				for {
					select {
					case <-stop:
						return
					case <-time.After(100 * time.Millisecond):
					}
					for i := 1; i <= 3; i++ {
						if id := fmt.Sprintf("w%d", i); c.Worker(id) == nil {
							c.RestartWorker(id)
						}
					}
					c.Injector().KillConns("client-c1")
				}
			}()
			runAll(t, c.NewClient("c1"), rng, 6, 50)
			check(t, c, seed)
		})
	}
}
