package gateway_test

// Tests for the demo polish (task F4): cache node kill and restart, and the resume
// information /status reports for each request.

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/gateway"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/trace"
)

// fakeNode is a pool instance that only records whether it is dead.
type fakeNode struct{ dead atomic.Bool }

func (n *fakeNode) Kill()      { n.dead.Store(true) }
func (n *fakeNode) Dead() bool { return n.dead.Load() }

func TestCacheNodeKillAndRestart(t *testing.T) {
	starts := map[string]int{}
	pool, err := gateway.NewPool([]string{"cache0", "cache1"}, func(id string) (gateway.Instance, error) {
		starts[id]++
		return &fakeNode{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	url := serve(t, gateway.Config{Caches: pool, CacheNodes: map[string]string{"cache0": "127.0.0.1:1", "other": "127.0.0.1:1"}})

	for _, step := range []struct {
		path string
		want int
	}{
		{"/cache/cache0/restart", http.StatusConflict}, // still running
		{"/cache/cache0/kill", http.StatusOK},
		{"/cache/cache0/kill", http.StatusConflict}, // already dead
		{"/cache/cache0/restart", http.StatusOK},
		{"/cache/nope/kill", http.StatusNotFound},
		{"/workers/cache0/kill", http.StatusNotImplemented}, // no worker control here
	} {
		if code := post(t, url+step.path, ""); code != step.want {
			t.Errorf("POST %s: status %d, want %d", step.path, code, step.want)
		}
	}
	if starts["cache0"] != 2 || starts["cache1"] != 1 {
		t.Errorf("starts: %v; want cache0 started twice (once restarted) and cache1 once", starts)
	}

	var st struct {
		CacheNodes []struct {
			ID      string `json:"id"`
			Managed bool   `json:"managed"`
		} `json:"cache_nodes"`
	}
	getJSON(t, url+"/status", &st)
	got := map[string]bool{}
	for _, n := range st.CacheNodes {
		got[n.ID] = n.Managed
	}
	if want := map[string]bool{"cache0": true, "other": false}; !reflect.DeepEqual(got, want) {
		t.Errorf("managed flags: %v, want %v", got, want)
	}
}

func TestCacheEndpointsWithoutControl(t *testing.T) {
	url := serve(t, gateway.Config{})
	if code := post(t, url+"/cache/cache0/kill", ""); code != http.StatusNotImplemented {
		t.Errorf("status %d, want 501", code)
	}
}

func resumeLine(t *testing.T, req, worker string, epoch uint64, n, l int) []byte {
	t.Helper()
	b, err := json.Marshal(trace.Event{Node: worker, Kind: trace.KResume, ReqID: req, Epoch: epoch, N: n, L: l, Reprefill: n - l, FetchMicros: 2500})
	if err != nil {
		t.Fatal(err)
	}
	return append(b, '\n')
}

func TestResumeLogFollowsFilesAndLogs(t *testing.T) {
	log := gateway.NewResumeLog()
	path := filepath.Join(t.TempDir(), "w1.jsonl")
	log.AddFile(path) // not written yet
	if got := log.Resumes("r"); len(got) != 0 {
		t.Fatalf("before any trace: %v", got)
	}

	// A complete line, another kind of event, and half of a second resume.
	second := resumeLine(t, "r", "w1", 3, 100, 96)
	other, _ := json.Marshal(trace.Event{Node: "w1", Kind: trace.KWorkerStart})
	first := append(resumeLine(t, "r", "w1", 1, 40, 0), append(other, '\n')...)
	if err := os.WriteFile(path, append(first, second[:10]...), 0o644); err != nil {
		t.Fatal(err)
	}
	want := []gateway.Resume{{Epoch: 1, Worker: "w1", Context: 40, Loaded: 0, Reprefill: 40, FetchMS: 2.5}}
	if got := log.Resumes("r"); !reflect.DeepEqual(got, want) {
		t.Fatalf("after one line and a half: %v", got)
	}

	// The rest of the line arrives.
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	f.Write(second[10:])
	f.Close()
	want = append(want, gateway.Resume{Epoch: 3, Worker: "w1", Context: 100, Loaded: 96, Reprefill: 4, FetchMS: 2.5})
	if got := log.Resumes("r"); !reflect.DeepEqual(got, want) {
		t.Fatalf("after the line was completed: %v", got)
	}

	// A restarted worker truncates its file and writes from the start. Earlier
	// resumes are kept.
	if err := os.WriteFile(path, resumeLine(t, "q", "w1", 1, 8, 0), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := log.Resumes("q"); len(got) != 1 || got[0].Context != 8 {
		t.Fatalf("after the file was truncated: %v", got)
	}
	if got := log.Resumes("r"); !reflect.DeepEqual(got, want) {
		t.Fatalf("resumes read before the truncation were lost: %v", got)
	}

	// An in-memory trace, as in-process workers use.
	mem := trace.NewMemory()
	log.AddLog(mem)
	mem.Emit(trace.Event{Node: "w2", Kind: trace.KResume, ReqID: "r", Epoch: 4, N: 120, L: 112, Reprefill: 8})
	if got := log.Resumes("r"); len(got) != 3 || got[2].Worker != "w2" || got[2].Loaded != 112 {
		t.Fatalf("after an in-memory event: %v", got)
	}
	if got := log.Resumes("r"); len(got) != 3 {
		t.Fatalf("a second read repeated events: %v", got)
	}
}

// With a cache tier, /status shows that the worker that took over loaded the
// checkpointed tokens from the cache.
func TestStatusShowsWhatATakeoverLoaded(t *testing.T) {
	mcfg := mock.Config{PayloadBytes: 1024, EOSProb: -1}
	ref := mock.New(mcfg)
	mcfg.DecodePerToken = 3 * time.Millisecond
	cfg := config.ForTests()
	cfg.CheckpointK = config.B
	c := cluster.New(t, cluster.Options{
		Seed: 1, Workers: 2, CacheNodes: 3, Config: cfg, Ref: ref,
		Model: func(string) model.Model { return mock.New(mcfg) },
	})
	resumes := gateway.NewResumeLog()
	resumes.AddLog(c.Trace())
	url := serve(t, gateway.Config{Client: c.NewClient("gw"), Status: c.Router().Status, Resumes: resumes.Resumes})

	prompt := make([]int32, 40)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	s := open(t, generateURL(url, "r1", 120, prompt), "")
	for range 60 {
		s.token()
	}
	c.KillWorker(getStatus(t, url).Requests[0].Worker)
	s.rest()

	var st struct {
		Requests []struct {
			Resumes []gateway.Resume `json:"resumes"`
		} `json:"requests"`
	}
	getJSON(t, url+"/status", &st)
	rs := st.Requests[0].Resumes
	if len(rs) != 2 {
		t.Fatalf("want 2 resumes (the start and the takeover), got %+v", rs)
	}
	if rs[0].Epoch != 1 || rs[0].Loaded != 0 || rs[0].Context != 40 {
		t.Errorf("the first worker had nothing to load: %+v", rs[0])
	}
	if rs[1].Epoch < 2 || rs[1].Worker == rs[0].Worker || rs[1].Loaded < 64 || rs[1].Loaded+rs[1].Reprefill != rs[1].Context {
		t.Errorf("the takeover should have loaded the checkpointed prefix: %+v", rs[1])
	}
}
