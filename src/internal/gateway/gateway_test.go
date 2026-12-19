package gateway_test

// Tests of the gateway over a real in-process cluster (task 2.11). The workers run a
// mock that spends a few milliseconds per token, so a stream is still running when a
// test drops the HTTP connection or kills a worker.

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"p3/internal/checker"
	"p3/internal/cluster"
	"p3/internal/config"
	"p3/internal/gateway"
	"p3/internal/model"
	"p3/internal/model/mock"
	"p3/internal/proto"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
	"p3/internal/worker"
)

// clusterControl is a WorkerControl over the test cluster's workers.
type clusterControl struct {
	c   *cluster.Cluster
	ids []string
}

func (cc *clusterControl) Managed() []string { return cc.ids }

func (cc *clusterControl) Kill(id string) error {
	if cc.c.Worker(id) == nil {
		return fmt.Errorf("worker %s is already dead", id)
	}
	cc.c.KillWorker(id)
	return nil
}

func (cc *clusterControl) Restart(id string) error {
	if cc.c.Worker(id) != nil {
		return fmt.Errorf("worker %s is still running", id)
	}
	cc.c.RestartWorker(id)
	return nil
}

type fixture struct {
	t   *testing.T
	c   *cluster.Cluster
	ref model.Model // zero-cost copy of the workers' model
	url string
}

// newFixture starts a cluster whose workers spend decode per token and never emit
// EOS (so every answer has exactly max tokens), with a gateway in front of it.
func newFixture(t *testing.T, workers int, decode time.Duration) *fixture {
	t.Helper()
	mcfg := mock.Config{PayloadBytes: 1024, EOSProb: -1}
	ref := mock.New(mcfg)
	mcfg.DecodePerToken = decode
	c := cluster.New(t, cluster.Options{
		Seed: 1, Workers: workers, Ref: ref,
		Model: func(string) model.Model { return mock.New(mcfg) },
	})
	cc := &clusterControl{c: c}
	for i := 1; i <= workers; i++ {
		cc.ids = append(cc.ids, fmt.Sprintf("w%d", i))
	}
	return &fixture{t: t, c: c, ref: ref, url: serve(t, gateway.Config{
		Client: c.NewClient("gw"), Status: c.Router().Status, Workers: cc,
	})}
}

// serve runs a gateway on a test HTTP server and returns its base URL. The server is
// closed before the cluster. Its Close waits for running handlers, so the client
// connections are cut first.
func serve(t *testing.T, cfg gateway.Config) string {
	t.Helper()
	srv := httptest.NewServer(gateway.New(cfg).Handler())
	t.Cleanup(func() {
		srv.CloseClientConnections()
		srv.Close()
	})
	return srv.URL
}

func (f *fixture) wantRef(got, prompt []int32, max int) {
	f.t.Helper()
	want, err := model.Ref(f.ref, prompt, max)
	if err != nil {
		f.t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		f.t.Fatalf("stream differs from Ref:\n got %v\nwant %v", got, want)
	}
}

// requireOK fails the test if the checker finds a violation. No props = P1, P2, P4
// and P5.
func (f *fixture) requireOK(props ...checker.Property) {
	f.t.Helper()
	if v := f.c.Check(props...); len(v) > 0 {
		for _, x := range v[:min(5, len(v))] {
			f.t.Error(x)
		}
		f.t.FailNow()
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// httpClient has a deadline so a stream that hangs fails the test instead of
// blocking it.
var httpClient = &http.Client{Timeout: 30 * time.Second}

func promptParam(p []int32) string {
	parts := make([]string, len(p))
	for i, t := range p {
		parts[i] = strconv.Itoa(int(t))
	}
	return strings.Join(parts, ",")
}

func generateURL(base, req string, max int, prompt []int32) string {
	return fmt.Sprintf("%s/generate?req=%s&max=%d&prompt=%s", base, req, max, promptParam(prompt))
}

// sse is one open /generate response.
type sse struct {
	t    *testing.T
	resp *http.Response
	br   *bufio.Reader
}

type event struct {
	name, id, data string
}

type token struct {
	Idx   int32 `json:"idx"`
	Tok   int32 `json:"tok"`
	Final bool  `json:"final"`
}

// open sends a GET and expects an event stream. lastEventID "" = no header.
func open(t *testing.T, url, lastEventID string) *sse {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		t.Fatal(err)
	}
	if lastEventID != "" {
		req.Header.Set("Last-Event-ID", lastEventID)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return newSSE(t, resp)
}

func newSSE(t *testing.T, resp *http.Response) *sse {
	t.Helper()
	t.Cleanup(func() { resp.Body.Close() })
	if ct := resp.Header.Get("Content-Type"); resp.StatusCode != http.StatusOK || ct != "text/event-stream" {
		t.Fatalf("status %d, Content-Type %q; want 200 text/event-stream", resp.StatusCode, ct)
	}
	return &sse{t: t, resp: resp, br: bufio.NewReader(resp.Body)}
}

// next reads one event. It returns io.EOF when the response ended cleanly between
// events.
func (s *sse) next() (event, error) {
	var ev event
	seen := false
	for {
		line, err := s.br.ReadString('\n')
		if err != nil {
			if seen && errors.Is(err, io.EOF) {
				err = io.ErrUnexpectedEOF
			}
			return event{}, err
		}
		line = strings.TrimSuffix(line, "\n")
		if line == "" {
			if seen {
				return ev, nil
			}
			continue
		}
		seen = true
		field, value, _ := strings.Cut(line, ": ")
		switch field {
		case "event":
			ev.name = value
		case "id":
			ev.id = value
		case "data":
			ev.data = value
		default:
			s.t.Fatalf("unexpected SSE line %q", line)
		}
	}
}

// token reads one token event and checks that the SSE id is the token index.
func (s *sse) token() token {
	s.t.Helper()
	ev, err := s.next()
	if err != nil {
		s.t.Fatalf("reading a token event: %v", err)
	}
	var tok token
	if err := json.Unmarshal([]byte(ev.data), &tok); err != nil || ev.name != "" {
		s.t.Fatalf("not a token event: %+v (%v)", ev, err)
	}
	if ev.id != strconv.Itoa(int(tok.Idx)) {
		s.t.Fatalf("SSE id %q for token idx %d", ev.id, tok.Idx)
	}
	return tok
}

// rest reads token events up to the Final one and checks that the response ends
// right after it.
func (s *sse) rest() []token {
	s.t.Helper()
	var out []token
	for {
		tok := s.token()
		out = append(out, tok)
		if tok.Final {
			break
		}
	}
	if ev, err := s.next(); err != io.EOF {
		s.t.Fatalf("after the final token: event %+v, err %v; want the response to end", ev, err)
	}
	return out
}

func (s *sse) close() { s.resp.Body.Close() }

// toks checks that the events carry indices from..from+len-1 in order, with Final on
// the last one only, and returns the token IDs.
func toks(t *testing.T, events []token, from int32) []int32 {
	t.Helper()
	out := make([]int32, len(events))
	for i, e := range events {
		if e.Idx != from+int32(i) {
			t.Fatalf("event %d has idx %d, want %d", i, e.Idx, from+int32(i))
		}
		if e.Final != (i == len(events)-1) {
			t.Fatalf("event idx %d has final=%v", e.Idx, e.Final)
		}
		out[i] = e.Tok
	}
	return out
}

type statusBody struct {
	Router  bool `json:"router"`
	Workers []struct {
		ID          string `json:"id"`
		Incarnation uint64 `json:"incarnation"`
		Alive       bool   `json:"alive"`
		Slots       int    `json:"slots"`
		Active      int    `json:"active"`
		Managed     bool   `json:"managed"`
	} `json:"workers"`
	Requests []struct {
		Req       string `json:"req"`
		Epoch     uint64 `json:"epoch"`
		Worker    string `json:"worker"`
		Committed int    `json:"committed"`
		Done      bool   `json:"done"`
		Readers   int    `json:"readers"`
	} `json:"requests"`
	Queued     int `json:"queued"`
	CacheNodes []struct {
		ID   string `json:"id"`
		Addr string `json:"addr"`
		Up   bool   `json:"up"`
	} `json:"cache_nodes"`
}

func getJSON(t *testing.T, url string, v any) {
	t.Helper()
	resp, err := httpClient.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s: status %d", url, resp.StatusCode)
	}
	if err := json.NewDecoder(resp.Body).Decode(v); err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
}

func getStatus(t *testing.T, base string) statusBody {
	t.Helper()
	var st statusBody
	getJSON(t, base+"/status", &st)
	return st
}

// post sends a POST with an optional JSON body and returns the status code.
func post(t *testing.T, url, body string) int {
	t.Helper()
	resp, err := httpClient.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	return resp.StatusCode
}

func getCode(t *testing.T, url string, header ...string) int {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i+1 < len(header); i += 2 {
		req.Header.Set(header[i], header[i+1])
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	return resp.StatusCode
}

// A whole stream over GET, and the same request over POST: both equal Ref, with
// event ids 1..m and final on the last event.
func TestStreamEqualsRef(t *testing.T) {
	f := newFixture(t, 2, time.Millisecond)
	prompt := []int32{5, 17, 300, 42}
	const max = 40

	s := open(t, generateURL(f.url, "r1", max, prompt), "")
	if got := s.resp.Header.Get("Access-Control-Allow-Origin"); got != "*" {
		t.Errorf("Access-Control-Allow-Origin = %q, want *", got)
	}
	got := toks(t, s.rest(), 1)
	f.wantRef(got, prompt, max)

	// The POST form attaches a second reader to the same generation.
	body, _ := json.Marshal(map[string]any{"req": "r1", "max": max, "prompt": prompt})
	resp, err := httpClient.Post(f.url+"/generate", "application/json", strings.NewReader(string(body)))
	if err != nil {
		t.Fatal(err)
	}
	f.wantRef(toks(t, newSSE(t, resp).rest(), 1), prompt, max)

	if st := getStatus(t, f.url); len(st.Requests) != 1 || !st.Requests[0].Done || st.Requests[0].Committed != max {
		t.Errorf("status after two readers of r1: %+v; want one finished request", st.Requests)
	}
	f.requireOK()
}

// Plan §2.5 one hop further: the HTTP connection drops mid-stream and the caller
// reconnects with Last-Event-ID. Every index arrives exactly once, in order.
func TestReconnectWithLastEventID(t *testing.T) {
	f := newFixture(t, 2, 4*time.Millisecond)
	prompt := []int32{9, 8, 7, 6, 5}
	const max = 100
	url := generateURL(f.url, "r1", max, prompt)

	s := open(t, url, "")
	var events []token
	for range 10 {
		events = append(events, s.token())
	}
	s.close() // the browser lost its connection after event 10

	s = open(t, url, "10")
	events = append(events, s.rest()...)
	f.wantRef(toks(t, events, 1), prompt, max)

	// The have query parameter does the same as the header, and the header wins.
	tail := toks(t, open(t, url+"&have=95", "").rest(), 96)
	tail2 := toks(t, open(t, url+"&have=3", "98").rest(), 99)
	want, _ := model.Ref(f.ref, prompt, max)
	if !slices.Equal(tail, want[95:]) || !slices.Equal(tail2, want[98:]) {
		t.Fatalf("resumed tails %v and %v differ from Ref", tail, tail2)
	}

	// A caller that already has the whole finished answer gets 204, not a stream
	// that never ends.
	if code := getCode(t, url, "Last-Event-ID", strconv.Itoa(max)); code != http.StatusNoContent {
		t.Errorf("reconnect after the final token: status %d, want 204", code)
	}

	// The gateway closed the dropped connection's stream instead of reading it to
	// the end: the first stream in the trace stops well before the final token.
	var first string
	delivered := 0
	for _, e := range f.c.Trace().Events() {
		if e.Kind == trace.KGenerate && first == "" {
			first = e.Stream
		}
		if e.Kind == trace.KAppDeliver && e.Stream == first {
			delivered++
		}
	}
	if delivered < 10 || delivered >= max {
		t.Errorf("the dropped connection's stream delivered %d tokens; want at least 10 and fewer than %d", delivered, max)
	}

	// P5 is left out: that stream was abandoned on purpose.
	f.requireOK(checker.P1, checker.P2, checker.P4)
}

// Kill the worker serving the request through the HTTP endpoint while the stream is
// open. The stream finishes on another worker and still equals Ref.
func TestKillWorkerMidStream(t *testing.T) {
	f := newFixture(t, 3, 3*time.Millisecond)
	prompt := []int32{100, 200, 300}
	const max = 150

	s := open(t, generateURL(f.url, "r1", max, prompt), "")
	var events []token
	for range 10 {
		events = append(events, s.token())
	}
	st := getStatus(t, f.url)
	if len(st.Requests) != 1 || st.Requests[0].Worker == "" || st.Requests[0].Done {
		t.Fatalf("status mid-stream: %+v; want r1 running on a worker", st.Requests)
	}
	victim := st.Requests[0].Worker
	if code := post(t, f.url+"/workers/"+victim+"/kill", ""); code != http.StatusOK {
		t.Fatalf("kill %s: status %d", victim, code)
	}
	if code := post(t, f.url+"/workers/"+victim+"/kill", ""); code != http.StatusConflict {
		t.Errorf("second kill of %s: status %d, want 409", victim, code)
	}

	events = append(events, s.rest()...)
	f.wantRef(toks(t, events, 1), prompt, max)

	st = getStatus(t, f.url)
	if r := st.Requests[0]; r.Epoch < 2 || r.Worker == victim || !r.Done {
		t.Errorf("request after the kill: %+v; want it finished under a later epoch on another worker", r)
	}
	for _, w := range st.Workers {
		if w.ID == victim && w.Alive {
			t.Errorf("status still shows %s alive after its request failed over", victim)
		}
	}

	if code := post(t, f.url+"/workers/"+victim+"/restart", ""); code != http.StatusOK {
		t.Fatalf("restart %s: status %d", victim, code)
	}
	if code := post(t, f.url+"/workers/"+victim+"/restart", ""); code != http.StatusConflict {
		t.Errorf("restart of the running %s: status %d, want 409", victim, code)
	}
	waitFor(t, victim+" to be alive again", func() bool {
		for _, w := range getStatus(t, f.url).Workers {
			if w.ID == victim {
				return w.Alive
			}
		}
		return false
	})
	if code := post(t, f.url+"/workers/w9/kill", ""); code != http.StatusNotFound {
		t.Errorf("kill of an unknown worker: status %d, want 404", code)
	}
	f.requireOK()
}

// A router Reject arrives as one "reject" event and ends the response.
func TestReject(t *testing.T) {
	f := newFixture(t, 1, 0)
	reject := func(s *sse) proto.RejectCode {
		t.Helper()
		ev, err := s.next()
		if err != nil || ev.name != "reject" || ev.id != "" {
			t.Fatalf("event %+v, err %v; want a reject event", ev, err)
		}
		var body struct {
			Code   proto.RejectCode `json:"code"`
			Detail string           `json:"detail"`
		}
		if err := json.Unmarshal([]byte(ev.data), &body); err != nil || body.Detail == "" {
			t.Fatalf("reject data %q (%v)", ev.data, err)
		}
		if ev, err := s.next(); err != io.EOF {
			t.Fatalf("after the reject: event %+v, err %v; want the response to end", ev, err)
		}
		return body.Code
	}

	if code := reject(open(t, f.url+"/generate?req=r1&max=10&prompt=", "")); code != proto.RejectBadRequest {
		t.Errorf("empty prompt: reject code %d, want %d", code, proto.RejectBadRequest)
	}
	open(t, generateURL(f.url, "r2", 10, []int32{1, 2, 3}), "").rest()
	if code := reject(open(t, generateURL(f.url, "r2", 10, []int32{4, 5}), "")); code != proto.RejectParamMismatch {
		t.Errorf("reused req with another prompt: reject code %d, want %d", code, proto.RejectParamMismatch)
	}
}

func TestBadInput(t *testing.T) {
	f := newFixture(t, 1, 0)
	for _, query := range []string{
		"max=10&prompt=1,2",               // no req
		"req=r1&prompt=1,2",               // no max
		"req=r1&max=ten&prompt=1,2",       // max is not a number
		"req=r1&max=0&prompt=1,2",         // max below 1
		"req=r1&max=10&prompt=1,x",        // prompt is not all numbers
		"req=r1&max=10&prompt=1,,2",       // empty prompt entry
		"req=r1&max=10&prompt=4294967296", // prompt entry is not an int32
		"req=r1&max=10&prompt=1,2&have=-1",
		"req=r1&max=10&prompt=1,2&have=x",
	} {
		if code := getCode(t, f.url+"/generate?"+query); code != http.StatusBadRequest {
			t.Errorf("GET /generate?%s: status %d, want 400", query, code)
		}
	}
	if code := getCode(t, f.url+"/generate?req=r1&max=10&prompt=1,2", "Last-Event-ID", "abc"); code != http.StatusBadRequest {
		t.Errorf("Last-Event-ID abc: status %d, want 400", code)
	}
	for _, body := range []string{``, `{"req":`, `{"req":"r1","max":"ten","prompt":[1]}`, `{"max":10,"prompt":[1]}`} {
		if code := post(t, f.url+"/generate", body); code != http.StatusBadRequest {
			t.Errorf("POST /generate %q: status %d, want 400", body, code)
		}
	}
	if st := getStatus(t, f.url); len(st.Requests) != 0 {
		t.Errorf("bad input reached the router: %+v", st.Requests)
	}
}

func TestStatusListsWorkersAndCacheNodes(t *testing.T) {
	c := cluster.New(t, cluster.Options{Seed: 1, Workers: 3})
	up, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer up.Close()
	down, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	downAddr := down.Addr().String()
	down.Close() // nothing listens here any more

	url := serve(t, gateway.Config{
		Client: c.NewClient("gw"), Status: c.Router().Status,
		// w3 is not managed, and w4 is managed but never started.
		Workers:    &clusterControl{c: c, ids: []string{"w1", "w2", "w4"}},
		CacheNodes: map[string]string{"cache0": up.Addr().String(), "cache1": downAddr},
	})

	var st statusBody
	waitFor(t, "three workers to register", func() bool {
		st = getStatus(t, url)
		alive := 0
		for _, w := range st.Workers {
			if w.Alive {
				alive++
			}
		}
		return alive == 3
	})
	if !st.Router || st.Queued != 0 || len(st.Requests) != 0 {
		t.Errorf("idle status: router=%v queued=%d requests=%+v", st.Router, st.Queued, st.Requests)
	}
	var got []string
	for _, w := range st.Workers {
		got = append(got, fmt.Sprintf("%s alive=%v managed=%v", w.ID, w.Alive, w.Managed))
		if w.Alive && (w.Slots != c.Config().WorkerSlots || w.Incarnation == 0 || w.Active != 0) {
			t.Errorf("worker %+v; want %d slots, an incarnation and no active requests", w, c.Config().WorkerSlots)
		}
	}
	want := []string{
		"w1 alive=true managed=true", "w2 alive=true managed=true",
		"w3 alive=true managed=false", "w4 alive=false managed=true",
	}
	if !slices.Equal(got, want) {
		t.Errorf("workers:\n got %v\nwant %v", got, want)
	}
	if n := st.CacheNodes; len(n) != 2 || n[0].ID != "cache0" || !n[0].Up || n[1].ID != "cache1" || n[1].Up {
		t.Errorf("cache nodes: %+v; want cache0 up and cache1 down", n)
	}

	if code := getCode(t, url+"/healthz"); code != http.StatusOK {
		t.Errorf("/healthz: status %d", code)
	}
}

// With no router status and no worker control, the gateway still answers.
func TestWithoutStatusOrWorkerControl(t *testing.T) {
	c := cluster.New(t, cluster.Options{Seed: 1, Workers: 1})
	url := serve(t, gateway.Config{Client: c.NewClient("gw")})

	st := getStatus(t, url)
	if st.Router || len(st.Workers) != 0 || len(st.Requests) != 0 || len(st.CacheNodes) != 0 {
		t.Errorf("status: %+v; want it empty with router=false", st)
	}
	var raw map[string]json.RawMessage
	getJSON(t, url+"/status", &raw)
	for _, k := range []string{"workers", "requests", "cache_nodes"} {
		if string(raw[k]) != "[]" {
			t.Errorf("status field %s = %s, want []", k, raw[k])
		}
	}
	for _, action := range []string{"kill", "restart"} {
		if code := post(t, url+"/workers/w1/"+action, ""); code != http.StatusNotImplemented {
			t.Errorf("%s without a WorkerControl: status %d, want 501", action, code)
		}
	}
	// Streaming does not need either of them.
	prompt := []int32{1, 2, 3}
	got := toks(t, open(t, generateURL(url, "r1", 20, prompt), "").rest(), 1)
	want, err := model.Ref(mock.New(mock.Config{PayloadBytes: 1024}), prompt, 20)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("stream %v, want %v (%v)", got, want, err)
	}
}

func TestVocab(t *testing.T) {
	url := serve(t, gateway.Config{})
	var words []string
	getJSON(t, url+"/vocab", &words)
	if len(words) != 512 {
		t.Fatalf("/vocab has %d words, want 512", len(words))
	}
	seen := map[string]bool{}
	for i, w := range words {
		if w != mock.Word(int32(i)) || w == "" || seen[w] {
			t.Fatalf("word %d is %q: want mock.Word's, non-empty and distinct", i, w)
		}
		seen[w] = true
	}
}

// WorkerPool over in-process workers and a real router: kill and restart change
// what the router sees.
func TestWorkerPool(t *testing.T) {
	cfg := config.ForTests()
	ln, err := transport.Listen("127.0.0.1:0", transport.Config{Node: router.NodeName})
	if err != nil {
		t.Fatal(err)
	}
	rt, err := router.New(router.Config{Config: cfg}, ln, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	pool, err := gateway.NewWorkerPool(2, func(id string) (gateway.Instance, error) {
		w, err := worker.New(worker.Config{ID: id, RouterAddr: ln.Addr(), Config: cfg}, mock.New(mock.Config{}), nil, nil, nil)
		if err != nil {
			return nil, err
		}
		return w, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	if got := pool.Managed(); !slices.Equal(got, []string{"w1", "w2"}) {
		t.Fatalf("Managed() = %v", got)
	}
	alive := func(id string) (bool, uint64) {
		for _, w := range rt.Status().Workers {
			if w.ID == id {
				return w.Alive, w.Incarnation
			}
		}
		return false, 0
	}
	waitFor(t, "both workers to register", func() bool {
		a1, _ := alive("w1")
		a2, _ := alive("w2")
		return a1 && a2
	})
	_, inc := alive("w1")

	if err := pool.Restart("w1"); err == nil {
		t.Error("Restart of a running worker succeeded")
	}
	if err := pool.Kill("w1"); err != nil {
		t.Fatal(err)
	}
	if err := pool.Kill("w1"); err == nil {
		t.Error("Kill of a dead worker succeeded")
	}
	waitFor(t, "the router to declare w1 dead", func() bool { a, _ := alive("w1"); return !a })
	if err := pool.Restart("w1"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "w1 to register with a new incarnation", func() bool {
		a, i := alive("w1")
		return a && i != inc
	})
	if pool.Kill("w3") == nil || pool.Restart("w3") == nil {
		t.Error("Kill or Restart of an unknown worker succeeded")
	}
}

// StartProcess kills with SIGKILL and notices a process that exits by itself.
func TestStartProcess(t *testing.T) {
	sleep, err := exec.LookPath("sleep")
	if err != nil {
		t.Skip("no sleep binary")
	}
	p, err := gateway.StartProcess(sleep, "60")
	if err != nil {
		t.Fatal(err)
	}
	if p.Dead() {
		t.Fatal("a running process reports Dead")
	}
	p.Kill()
	if !p.Dead() {
		t.Fatal("a killed process does not report Dead")
	}

	p, err = gateway.StartProcess(sleep, "0")
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the process to exit by itself", p.Dead)

	if _, err := gateway.StartProcess("/nonexistent/worker"); err == nil {
		t.Error("starting a missing binary succeeded")
	}
}
