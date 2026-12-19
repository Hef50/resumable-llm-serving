// Package gateway is the HTTP front end for the demo (task 2.11, John). It turns a
// client.Stream into Server-Sent Events and exposes the router's status and the
// worker kill and restart controls.
//
// The SSE event id is the token index. When a browser's EventSource reconnects it
// sends Last-Event-ID: k, and the gateway calls Generate with Have = k, so the stream
// continues at k+1 with no duplicate and no gap (plan §2.5). The gateway keeps no
// state per request: the browser is the authority on what it received, the same way
// the client library is one hop earlier.
//
// Tokens stay int32 IDs here. Text is the demo's business (GET /vocab gives it the
// mock model's word list).
package gateway

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"p3/internal/client"
	"p3/internal/model/mock"
	"p3/internal/proto"
	"p3/internal/router"
)

// WorkerControl lets the demo crash and restart workers.
type WorkerControl interface {
	Kill(id string) error    // fail-stop crash of a running worker
	Restart(id string) error // start a killed worker again
	Managed() []string       // the IDs Kill and Restart accept
}

// Config is what the gateway serves from.
type Config struct {
	Client *client.Client
	// Status is the router's snapshot. nil (the router runs in another process) makes
	// /status report only what the gateway knows: managed workers and cache nodes.
	Status func() router.Status
	// Workers backs the kill and restart endpoints. nil makes them answer 501.
	Workers WorkerControl
	// Caches backs the cache node kill and restart endpoints. nil makes them answer
	// 501.
	Caches WorkerControl
	// Resumes returns how each worker that served a request rebuilt its context
	// (ResumeLog.Resumes). nil leaves the field out of /status.
	Resumes func(reqID string) []Resume
	// CacheNodes maps a cache node's ID to its address. /status reports a node as up
	// when a TCP dial to it succeeds.
	CacheNodes map[string]string
}

// vocabSize is the mock model's default Vocab, the size of its word list.
const vocabSize = 512

// maxBody bounds a POST /generate body.
const maxBody = 16 << 20

// dialTimeout is how long /status waits for one cache node to accept a connection.
const dialTimeout = 200 * time.Millisecond

// Server is the gateway's HTTP handler.
type Server struct {
	cfg   Config
	mux   *http.ServeMux
	vocab []byte // the /vocab response body
}

// New builds the gateway's routes. It precomputes the /vocab body, which never
// changes.
func New(cfg Config) *Server {
	words := make([]string, vocabSize)
	for i := range words {
		words[i] = mock.Word(int32(i))
	}
	vocab, err := json.Marshal(words)
	if err != nil {
		panic(err) // a []string always marshals
	}
	s := &Server{cfg: cfg, mux: http.NewServeMux(), vocab: vocab}
	s.mux.HandleFunc("GET /generate", s.generate)
	s.mux.HandleFunc("POST /generate", s.generate)
	s.mux.HandleFunc("GET /status", s.status)
	s.mux.HandleFunc("POST /workers/{id}/kill", nodeAction(cfg.Workers, "workers", WorkerControl.Kill))
	s.mux.HandleFunc("POST /workers/{id}/restart", nodeAction(cfg.Workers, "workers", WorkerControl.Restart))
	s.mux.HandleFunc("POST /cache/{id}/kill", nodeAction(cfg.Caches, "cache nodes", WorkerControl.Kill))
	s.mux.HandleFunc("POST /cache/{id}/restart", nodeAction(cfg.Caches, "cache nodes", WorkerControl.Restart))
	s.mux.HandleFunc("GET /vocab", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write(s.vocab)
	})
	s.mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	})
	return s
}

// Handler serves every endpoint and allows requests from any origin, so a page
// served from somewhere else can use the gateway directly.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		if r.Method == http.MethodOptions { // CORS preflight for the JSON POST
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Last-Event-ID")
			w.WriteHeader(http.StatusNoContent)
			return
		}
		s.mux.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}

// ---- /generate ----

// generateBody is the JSON body of POST /generate.
type generateBody struct {
	Req    string  `json:"req"`
	Max    int     `json:"max"`
	Prompt []int32 `json:"prompt"`
	Have   int     `json:"have"`
}

type tokenEvent struct {
	Idx   int32 `json:"idx"`
	Tok   int32 `json:"tok"`
	Final bool  `json:"final"`
}

type rejectEvent struct {
	Code   proto.RejectCode `json:"code"`
	Detail string           `json:"detail"`
}

// parseGenerate reads a request from the query string (GET) or a JSON body (POST).
// The resume point comes from the body, then the have query parameter, then the
// Last-Event-ID header: the header is what the browser really received, so it wins.
// An empty prompt is passed on, because refusing it is the router's job (Reject).
func parseGenerate(w http.ResponseWriter, r *http.Request) (client.Request, error) {
	var b generateBody
	q := r.URL.Query()
	if r.Method == http.MethodPost {
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(&b); err != nil {
			return client.Request{}, fmt.Errorf("bad JSON body: %v", err)
		}
	} else {
		b.Req = q.Get("req")
		var err error
		if b.Max, err = strconv.Atoi(q.Get("max")); err != nil {
			return client.Request{}, fmt.Errorf("max must be an integer, got %q", q.Get("max"))
		}
		if p := q.Get("prompt"); p != "" {
			for f := range strings.SplitSeq(p, ",") {
				t, err := strconv.ParseInt(strings.TrimSpace(f), 10, 32)
				if err != nil {
					return client.Request{}, fmt.Errorf("prompt must be comma-separated int32s, got %q", f)
				}
				b.Prompt = append(b.Prompt, int32(t))
			}
		}
	}
	for _, have := range []string{q.Get("have"), r.Header.Get("Last-Event-ID")} {
		if have == "" {
			continue
		}
		n, err := strconv.Atoi(have)
		if err != nil {
			return client.Request{}, fmt.Errorf("have / Last-Event-ID must be an integer, got %q", have)
		}
		b.Have = n
	}
	switch {
	case b.Req == "":
		return client.Request{}, errors.New("req is required")
	case b.Max < 1 || b.Max > math.MaxInt32:
		return client.Request{}, fmt.Errorf("max must be in [1, %d], got %d", math.MaxInt32, b.Max)
	case b.Have < 0 || b.Have > math.MaxInt32:
		return client.Request{}, fmt.Errorf("have must be in [0, %d], got %d", math.MaxInt32, b.Have)
	}
	return client.Request{ReqID: b.Req, Prompt: b.Prompt, MaxTokens: b.Max, Have: b.Have}, nil
}

// generate streams one request as Server-Sent Events, one event per token, flushed
// as it arrives. A Reject becomes one "reject" event. When the HTTP client goes away
// the stream is closed; the generation keeps running at the router and a later
// request with the same req picks it up.
//
// A new stream (have = 0) sends its headers at once, so the client sees it open
// before the first token exists. A resumed stream waits for the first result: if the
// caller already has every token of a finished request, the stream ends with none,
// and the answer is 204, which tells an EventSource to stop reconnecting.
func (s *Server) generate(w http.ResponseWriter, r *http.Request) {
	req, err := parseGenerate(w, r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	stream, err := s.cfg.Client.Generate(r.Context(), req)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, err)
		return
	}
	defer stream.Close()

	rc := http.NewResponseController(w)
	open := false
	start := func() {
		if open {
			return
		}
		open = true
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		rc.Flush()
	}
	if req.Have == 0 {
		start()
	}
	for {
		tok, err := stream.Next(r.Context())
		var rej *client.RejectError
		switch {
		case errors.As(err, &rej):
			start()
			data, _ := json.Marshal(rejectEvent{rej.Code, rej.Detail})
			fmt.Fprintf(w, "event: reject\ndata: %s\n\n", data)
			return
		case err != nil: // io.EOF after the Final token, or the HTTP client left
			if !open && errors.Is(err, io.EOF) {
				w.WriteHeader(http.StatusNoContent)
			}
			return
		}
		start()
		data, _ := json.Marshal(tokenEvent{tok.Idx, tok.Tok, tok.Final})
		if _, err := fmt.Fprintf(w, "id: %d\ndata: %s\n\n", tok.Idx, data); err != nil {
			return
		}
		if err := rc.Flush(); err != nil {
			return
		}
	}
}

// ---- /status ----

type statusBody struct {
	// Router is false when the gateway has no router status. Then the workers are
	// only the managed ones, their state fields are unknown (zero), and Requests is
	// empty.
	Router     bool            `json:"router"`
	Workers    []workerBody    `json:"workers"`
	Requests   []requestBody   `json:"requests"`
	Queued     int             `json:"queued"`
	CacheNodes []cacheNodeBody `json:"cache_nodes"`
}

type workerBody struct {
	ID          string `json:"id"`
	Incarnation uint64 `json:"incarnation"`
	Alive       bool   `json:"alive"`
	Slots       int    `json:"slots"`
	Active      int    `json:"active"`
	Managed     bool   `json:"managed"` // the kill and restart endpoints accept this ID
}

type requestBody struct {
	Req       string `json:"req"`
	Epoch     uint64 `json:"epoch"`
	Worker    string `json:"worker"` // "" while the request waits for a free slot
	Committed int    `json:"committed"`
	Done      bool   `json:"done"`
	Readers   int    `json:"readers"`
	// Resumes is how each worker that served the request rebuilt its context, oldest
	// first. It is absent when the gateway has no worker traces.
	Resumes []Resume `json:"resumes,omitempty"`
}

type cacheNodeBody struct {
	ID      string `json:"id"`
	Addr    string `json:"addr"`
	Up      bool   `json:"up"`
	Managed bool   `json:"managed"` // the cache kill and restart endpoints accept this ID
}

func (s *Server) status(w http.ResponseWriter, r *http.Request) {
	body := statusBody{
		Router:   s.cfg.Status != nil,
		Workers:  []workerBody{},
		Requests: []requestBody{},
	}
	var managed []string
	if s.cfg.Workers != nil {
		managed = s.cfg.Workers.Managed()
	}
	known := map[string]bool{}
	if s.cfg.Status != nil {
		st := s.cfg.Status()
		for _, ws := range st.Workers {
			known[ws.ID] = true
			body.Workers = append(body.Workers, workerBody{
				ID: ws.ID, Incarnation: ws.Incarnation, Alive: ws.Alive, Slots: ws.Slots, Active: ws.Active,
				Managed: slices.Contains(managed, ws.ID),
			})
		}
		for _, rs := range st.Requests {
			rb := requestBody{
				Req: rs.ReqID, Epoch: rs.Epoch, Worker: rs.Worker, Committed: rs.Committed,
				Done: rs.Done, Readers: rs.Readers,
			}
			if s.cfg.Resumes != nil {
				rb.Resumes = s.cfg.Resumes(rs.ReqID)
			}
			body.Requests = append(body.Requests, rb)
		}
		body.Queued = st.Queued
	}
	for _, id := range managed { // not registered with the router yet, or no router status
		if !known[id] {
			body.Workers = append(body.Workers, workerBody{ID: id, Managed: true})
		}
	}
	sort.Slice(body.Workers, func(i, j int) bool { return body.Workers[i].ID < body.Workers[j].ID })
	body.CacheNodes = s.probeCacheNodes()
	writeJSON(w, http.StatusOK, body)
}

// probeCacheNodes dials every cache node at once and reports which ones accepted.
func (s *Server) probeCacheNodes() []cacheNodeBody {
	var managed []string
	if s.cfg.Caches != nil {
		managed = s.cfg.Caches.Managed()
	}
	nodes := make([]cacheNodeBody, 0, len(s.cfg.CacheNodes))
	for id, addr := range s.cfg.CacheNodes {
		nodes = append(nodes, cacheNodeBody{ID: id, Addr: addr, Managed: slices.Contains(managed, id)})
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].ID < nodes[j].ID })
	var wg sync.WaitGroup
	for i := range nodes {
		wg.Go(func() {
			c, err := net.DialTimeout("tcp", nodes[i].Addr, dialTimeout)
			if err == nil {
				c.Close()
				nodes[i].Up = true
			}
		})
	}
	wg.Wait()
	return nodes
}

// ---- /workers ----

// nodeAction serves kill or restart for workers or cache nodes: 501 without a
// control, 404 for an ID it does not manage, 409 when the node is in the wrong state
// (for example a restart of a running one).
func nodeAction(ctl WorkerControl, what string, act func(WorkerControl, string) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		switch {
		case ctl == nil:
			writeError(w, http.StatusNotImplemented, fmt.Errorf("this gateway does not manage %s", what))
		case !slices.Contains(ctl.Managed(), id):
			writeError(w, http.StatusNotFound, fmt.Errorf("unknown node %q", id))
		default:
			if err := act(ctl, id); err != nil {
				writeError(w, http.StatusConflict, err)
				return
			}
			writeJSON(w, http.StatusOK, map[string]string{"id": id})
		}
	}
}
