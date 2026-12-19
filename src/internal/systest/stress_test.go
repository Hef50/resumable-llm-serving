package systest

// Combined-fault stress (task 2.10): message faults on every link, worker crashes
// at random tokens, inside checkpoints and inside resumes, workers falsely
// suspected while still running, client disconnects, and cache nodes that crash,
// evict, drop Puts, lose confirmations and stall, all in the same run. Each seed
// ends with the checker for P1-P6.

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math/rand"
	"slices"
	"sync"
	"testing"
	"time"

	"p3/internal/cache"
	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

var (
	stressSeeds = flag.Int("stress-seeds", 100, "seeds for TestCombinedFaults (the Sprint 2 bar is 100)")
	// A wide sweep must run in batches. Every seed opens dozens of TCP connections,
	// and closed ones hold their local port for a minute, so about 500 seeds in a
	// row use up the machine's ports and later seeds stall on failed dials.
	stressFirst = flag.Int64("stress-first", 1, "first seed for TestCombinedFaults; run wide sweeps in batches of at most 500")
)

const (
	stressWorkers  = 3
	stressRequests = 6
	stressMax      = 60
)

// stressPrompt is a 32-token prefix shared by every request, then 8 tokens of its
// own, so requests hit each other's cached prefix blocks.
func stressPrompt(i int) []int32 {
	return append(seqPrompt(32, 0), seqPrompt(8, i+1)...)
}

// crashPlan holds one seed's planned worker crashes. Each fires at most once.
type crashPlan struct {
	mu          sync.Mutex
	atToken     map[string]int32 // request -> token index
	inCkpt      string           // request whose worker dies inside a checkpoint
	inResume    string           // request whose replacement dies while resuming
	resumePhase worker.ResumePhase
}

// clone copies the plan, so each backend gets every planned crash: hooks forget a
// crash once it fires.
func (p *crashPlan) clone() *crashPlan {
	p.mu.Lock()
	defer p.mu.Unlock()
	return &crashPlan{atToken: maps.Clone(p.atToken), inCkpt: p.inCkpt, inResume: p.inResume, resumePhase: p.resumePhase}
}

func (p *crashPlan) hooks(sys, string) *worker.Hooks {
	once := func(hit bool, clear func()) worker.Action {
		if !hit {
			return worker.Continue
		}
		clear()
		return worker.Crash
	}
	return &worker.Hooks{
		AfterToken: func(reqID string, _ uint64, idx int32) worker.Action {
			p.mu.Lock()
			defer p.mu.Unlock()
			at, ok := p.atToken[reqID]
			return once(ok && at == idx, func() { delete(p.atToken, reqID) })
		},
		DuringCheckpoint: func(reqID string, _ uint64, _, _ int) worker.Action {
			p.mu.Lock()
			defer p.mu.Unlock()
			return once(p.inCkpt == reqID, func() { p.inCkpt = "" })
		},
		DuringResume: func(reqID string, epoch uint64, phase worker.ResumePhase) worker.Action {
			p.mu.Lock()
			defer p.mu.Unlock()
			return once(epoch > 1 && p.inResume == reqID && phase == p.resumePhase, func() { p.inResume = "" })
		},
	}
}

func TestCombinedFaults(t *testing.T) {
	seeds := *stressSeeds
	if testing.Short() {
		seeds = min(seeds, 10)
	}
	for seed := *stressFirst; seed < *stressFirst+int64(seeds); seed++ {
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewSource(seed))
			req := func() string { return fmt.Sprintf("r%d", rng.Intn(stressRequests)) }
			plan := &crashPlan{
				atToken:  map[string]int32{req(): int32(1 + rng.Intn(50)), req(): int32(1 + rng.Intn(50))},
				inCkpt:   req(),
				inResume: req(), resumePhase: worker.ResumePhase(rng.Intn(3)),
			}
			cfg := cacheCfg()
			cfg.CheckpointK = cache.B * (1 + rng.Intn(2))
			cfg.Timing.CacheGetTimeout = 40 * time.Millisecond
			cfg.Timing.CachePutTimeout = 40 * time.Millisecond
			opt := sysOptions{
				Seed: seed, Workers: stressWorkers, CacheNodes: 5, Config: cfg,
				Mock:     mock.Config{DecodePerToken: 300 * time.Microsecond},
				NewHooks: func() func(sys, string) *worker.Hooks { return plan.clone().hooks },
			}
			if rng.Intn(2) == 0 { // half the seeds also evict
				opt.CacheCapacity = 6 * int64(cache.HeaderSize+1024)
			}
			faults := transport.Faults{
				Drop: 0.08 * rng.Float64(), Dup: 0.08 * rng.Float64(), Reorder: 0.08 * rng.Float64(),
				Jitter: time.Duration(rng.Intn(3)) * time.Millisecond,
			}
			chaosSeed := rng.Int63()
			forEachBackend(t, opt, func(t *testing.T, s sys) {
				s.Injector().Set(transport.Link{From: "*", To: "*"}, faults)
				stop := chaos(s, chaosSeed)
				stressRun(t, s)
				stop()
				requireNoViolations(t, s, false)
				logCoverage(t, s)
				if t.Failed() {
					t.Logf("seed %d: faults %+v, K=%d, capacity=%d", seed, faults, cfg.CheckpointK, opt.CacheCapacity)
				}
			})
		})
	}
}

// chaos injects cache faults and client disconnects at random until stop is called.
// It also restarts crashed workers. stop undoes every fault still in effect.
func chaos(s sys, seed int64) (stop func()) {
	rng := rand.New(rand.NewSource(seed))
	nodes := s.CacheNodes()
	done := make(chan struct{})
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		type pending struct {
			at   time.Time
			undo func()
		}
		var undos []pending
		later := func(d time.Duration, undo func()) { undos = append(undos, pending{time.Now().Add(d), undo}) }
		down := map[string]bool{}
		for {
			select {
			case <-done:
				for _, p := range undos {
					p.undo()
				}
				return
			case <-time.After(time.Duration(15+rng.Intn(30)) * time.Millisecond):
			}
			now := time.Now()
			undos = slices.DeleteFunc(undos, func(p pending) bool {
				if now.Before(p.at) {
					return false
				}
				p.undo()
				return true
			})
			for i := 1; i <= stressWorkers; i++ {
				if id := fmt.Sprintf("w%d", i); !s.WorkerAlive(id) {
					s.RestartWorker(id)
				}
			}
			node := nodes[rng.Intn(len(nodes))]
			hold := time.Duration(40+rng.Intn(80)) * time.Millisecond
			switch rng.Intn(7) {
			case 0:
				if !down[node] {
					down[node] = true
					s.KillCacheNode(node)
					later(hold, func() { s.RestartCacheNode(node); down[node] = false })
				}
			case 1:
				later(hold, s.DropPuts(node))
			case 2:
				later(hold, s.DropPutResps(node))
			case 3:
				if !down[node] {
					later(hold, s.SlowCacheNode(node, 2*s.Config().Timing.CacheGetTimeout))
				}
			case 4:
				s.Injector().KillConns("client-c1")
			case 5: // false suspicion: cut a live worker off for longer than the failure timeout
				w := fmt.Sprintf("w%d", 1+rng.Intn(stressWorkers))
				later(s.Config().Timing.FailureTimeout+hold, s.Injector().Partition([]string{w}, []string{"router"}))
			}
		}
	}()
	return func() {
		close(done)
		<-finished
	}
}

// stressRun runs every request at once on one client and checks each against Ref.
func stressRun(t *testing.T, s sys) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), liveness)
	defer cancel()
	cl := s.NewClient("c1")
	var wg sync.WaitGroup
	for i := range stressRequests {
		prompt := stressPrompt(i)
		st, err := cl.Generate(ctx, client.Request{ReqID: fmt.Sprintf("r%d", i), Prompt: prompt, MaxTokens: stressMax})
		if err != nil {
			t.Fatal(err)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			var got []int32
			for {
				tok, err := st.Next(ctx)
				if errors.Is(err, io.EOF) {
					break
				}
				if err != nil {
					t.Errorf("r%d: %v after %d tokens", i, err, len(got))
					return
				}
				got = append(got, tok.Tok)
			}
			if want, _ := model.Ref(s.Ref(), prompt, stressMax); !slices.Equal(got, want) {
				t.Errorf("r%d: output differs from Ref (%d tokens, want %d)", i, len(got), len(want))
			}
		}()
	}
	wg.Wait()
}

// logCoverage reports what a seed exercised, so a run can be checked for coverage
// with -v.
func logCoverage(t *testing.T, s sys) {
	n := map[trace.Kind]int{}
	loaded := 0
	for _, e := range s.Trace().Events() {
		n[e.Kind]++
		if e.Kind == trace.KResume && e.L > 0 {
			loaded++
		}
	}
	claimed := 0
	claims := checker.P6Claims(s.Trace().Events(), checker.Options{Ref: s.Ref(), K: s.Config().CheckpointK})
	for _, c := range claims {
		if c.Claimed {
			claimed++
		}
	}
	t.Logf("coverage: worker_crash=%d cache_crash=%d evict=%d cache_timeout=%d ckpt_ack=%d resumes=%d from_cache=%d p6_claimed=%d stale_dropped=%d",
		n[trace.KWorkerCrash], n[trace.KCacheCrash], n[trace.KCacheEvict], n[trace.KCacheTimeout],
		n[trace.KCheckpointAck], n[trace.KResume], loaded, claimed, n[trace.KFenceDrop])
}
