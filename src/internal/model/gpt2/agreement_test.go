package gpt2_test

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/client"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/gpt2"
	"p3/internal/trace"
	"p3/internal/worker"
)

// The GPT-2 agreement rate (plan task F2): how often an answer that was resumed after
// a worker crash equals Ref, the failure-free run. P1 is exact on the mock, but a
// GPT-2 takeover recomputes several tokens in one batch, and floating-point results
// can depend on how tokens are grouped, so on GPT-2 we measure it instead.
var (
	agreementCSV     = flag.String("agreement-csv", "", "TestGPT2Agreement: write one row per run to this file")
	agreementPrompts = flag.Int("agreement-prompts", 20, "TestGPT2Agreement: how many of testdata's prompts to use")
	agreementCrashes = flag.Int("agreement-crashes", 2, "TestGPT2Agreement: random crash points per prompt")
)

// agreementTokens is the answer length of every run.
const agreementTokens = 64

// run is one answer whose worker crashed, compared with Ref.
type run struct {
	prompt    int    // index into testdata/prompts.json
	mode      string // "cache" or "no-cache"
	crashAt   int32  // the worker crashed after generating this token, before sending it
	context   int    // tokens in the takeover's context
	loaded    int    // of those, tokens loaded from the cache
	reprefill int    // and tokens recomputed in one batch
	length    int    // tokens in Ref
	matching  int    // leading tokens equal to Ref's
}

func (r run) identical() bool { return r.matching == r.length }

// sidecars starts one GPT-2 process per name and reuses it across runs, because
// loading GPT-2 takes seconds. A worker's crash still loses its whole session: the
// process that survives holds only the model's weights.
type sidecars struct {
	t   *testing.T
	cfg gpt2.Config
	m   map[string]*gpt2.Model
}

func newSidecars(t *testing.T, cfg gpt2.Config) *sidecars {
	s := &sidecars{t: t, cfg: cfg, m: map[string]*gpt2.Model{}}
	t.Cleanup(func() {
		for _, m := range s.m {
			m.Close()
		}
	})
	return s
}

// get is called from the test goroutine only: no worker restarts in these tests.
func (s *sidecars) get(name string) *gpt2.Model {
	s.t.Helper()
	if s.m[name] == nil {
		m, err := gpt2.New(s.cfg)
		if err != nil {
			s.t.Fatal(err)
		}
		s.m[name] = m
	}
	return s.m[name]
}

// crashedRun runs one request through a fresh two-worker cluster, crashes its worker
// at token crashAt, and compares the finished answer with want. It also checks every
// property that must hold exactly on GPT-2: all but P1.
func crashedRun(t *testing.T, sc *sidecars, prompt, want []int32, crashAt int32, cacheNodes int) run {
	t.Helper()
	cfg := config.ForTests()
	cfg.WorkerSlots = 1
	cfg.Timing.FailureTimeout = time.Second // the CPU is busy running GPT-2
	cfg.Timing.CacheGetTimeout = 2 * time.Second
	cfg.Timing.CachePutTimeout = 2 * time.Second
	ref := sc.get("ref")
	c := cluster.New(t, cluster.Options{
		Workers: 2, CacheNodes: cacheNodes, Config: cfg, Ref: ref, MaxContext: ref.MaxContext(),
		Model: func(id string) model.Model { return sc.get(id) },
		Hooks: func(string) *worker.Hooks {
			return &worker.Hooks{AfterToken: func(_ string, epoch uint64, idx int32) worker.Action {
				if epoch == 1 && idx == crashAt {
					return worker.Crash
				}
				return worker.Continue
			}}
		},
	})
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	s, err := c.NewClient("c1").Generate(ctx, client.Request{ReqID: "r1", Prompt: prompt, MaxTokens: agreementTokens})
	if err != nil {
		t.Fatal(err)
	}
	got, err := cluster.Drain(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	if v := c.Check(checker.P2, checker.P3, checker.P4, checker.P5, checker.P6); len(v) > 0 {
		t.Fatalf("checker: %v", v)
	}

	r := run{crashAt: crashAt, length: len(want)}
	for _, e := range c.Trace().Events() {
		if e.Kind == trace.KResume && e.Epoch > 1 {
			r.context, r.loaded, r.reprefill = e.N, e.L, e.Reprefill
		}
	}
	if r.context == 0 {
		t.Fatalf("no takeover happened after the crash at token %d", crashAt)
	}
	for r.matching < min(len(got), len(want)) && got[r.matching].Tok == want[r.matching] {
		r.matching++
	}
	return r
}

// agreement measures crashes random crash points for each prompt, each once with
// three cache nodes and once with none. The no-cache runs are the control: they
// recompute the whole context, so a difference there cannot come from cached blocks.
func agreement(t *testing.T, sc *sidecars, prompts [][]int32, crashes int) []run {
	t.Helper()
	rng := rand.New(rand.NewPCG(440, 2)) // fixed, so a run can be repeated
	var runs []run
	for i, p := range prompts {
		want, err := model.Ref(sc.get("ref"), p, agreementTokens)
		if err != nil {
			t.Fatal(err)
		}
		if len(want) < 2 {
			t.Logf("prompt %d: the answer is one token, so there is nothing to crash into; skipped", i)
			continue
		}
		for range crashes {
			crashAt := 2 + rng.Int32N(int32(len(want))-1) // 2 .. len(want)
			for _, mode := range []string{"cache", "no-cache"} {
				nodes := 0
				if mode == "cache" {
					nodes = 3
				}
				r := crashedRun(t, sc, p, want, crashAt, nodes)
				r.prompt, r.mode = i, mode
				runs = append(runs, r)
				t.Logf("prompt %2d, crash at %2d, %-8s: loaded %3d, re-prefilled %3d of %3d, %d of %d tokens match",
					i, crashAt, mode, r.loaded, r.reprefill, r.context, r.matching, r.length)
			}
		}
	}
	return runs
}

// loadPrompts reads the prompts as token IDs. The file also has their text; the IDs are
// GPT-2's tokenizer's, stored so that the test does not need it.
func loadPrompts(t *testing.T) [][]int32 {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "prompts.json"))
	if err != nil {
		t.Fatal(err)
	}
	var in []struct{ Tokens []int32 }
	if err := json.Unmarshal(data, &in); err != nil {
		t.Fatal(err)
	}
	out := make([][]int32, len(in))
	for i, p := range in {
		out[i] = p.Tokens
	}
	return out
}

// TestGPT2Agreement measures the agreement rate on real GPT-2. Like
// TestRealGPT2CrashAndResume it runs only when P3_GPT2_PYTHON is set. The rate is
// reported, not asserted.
func TestGPT2Agreement(t *testing.T) {
	python := os.Getenv("P3_GPT2_PYTHON")
	if python == "" {
		t.Skip("set P3_GPT2_PYTHON to a Python with torch and transformers to run real GPT-2")
	}
	prompts := loadPrompts(t)
	prompts = prompts[:min(*agreementPrompts, len(prompts))]
	sc := newSidecars(t, gpt2.Config{Python: python, Script: gpt2.SidecarScript, Threads: 4})
	runs := agreement(t, sc, prompts, *agreementCrashes)

	t.Logf("model %s", sc.get("ref").ID())
	for _, mode := range []string{"cache", "no-cache"} {
		n, same := 0, 0
		for _, r := range runs {
			if r.mode == mode {
				n++
				if r.identical() {
					same++
				}
			}
		}
		t.Logf("%s: %d of %d resumed answers are identical to Ref (%.1f%%)", mode, same, n, 100*float64(same)/float64(max(n, 1)))
	}
	if *agreementCSV != "" {
		if err := writeAgreement(*agreementCSV, runs); err != nil {
			t.Fatal(err)
		}
	}
}

// TestAgreementOnTheFakeSidecar keeps the measurement itself tested without torch.
// The fake is deterministic, so every resumed answer must equal Ref, and the cache
// runs must really load cached blocks.
func TestAgreementOnTheFakeSidecar(t *testing.T) {
	sc := newSidecars(t, gpt2.Config{Python: gpt2.FindPython(t), Script: gpt2.SidecarScript, Fake: true, FakePayload: 256})
	runs := agreement(t, sc, loadPrompts(t)[:2], 2)
	if len(runs) != 8 {
		t.Fatalf("%d runs, want 2 prompts x 2 crashes x 2 modes", len(runs))
	}
	for _, r := range runs {
		if !r.identical() {
			t.Errorf("%+v: the deterministic fake must agree with Ref", r)
		}
		if (r.loaded > 0) != (r.mode == "cache") {
			t.Errorf("%+v: only the cache runs must load cached tokens", r)
		}
	}
	path := filepath.Join(t.TempDir(), "agreement.csv")
	if err := writeAgreement(path, runs); err != nil {
		t.Fatal(err)
	}
}

func writeAgreement(path string, runs []run) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	w.Write([]string{"prompt", "mode", "crash_at", "context", "loaded", "reprefill", "length", "matching", "identical"})
	for _, r := range runs {
		w.Write([]string{strconv.Itoa(r.prompt), r.mode, fmt.Sprint(r.crashAt), strconv.Itoa(r.context), strconv.Itoa(r.loaded),
			strconv.Itoa(r.reprefill), strconv.Itoa(r.length), strconv.Itoa(r.matching), strconv.FormatBool(r.identical())})
	}
	w.Flush()
	if err := w.Error(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
