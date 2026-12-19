package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"sync"

	"p3/internal/trace"
)

// Resume says how one worker rebuilt a request's context when it started or took
// over the request: how much it loaded from the cache and how much it recomputed.
// The demo shows it next to each answer.
type Resume struct {
	Epoch     uint64  `json:"epoch"`
	Worker    string  `json:"worker"`
	Context   int     `json:"context"`   // tokens in the context
	Loaded    int     `json:"loaded"`    // of those, loaded from the cache
	Reprefill int     `json:"reprefill"` // and recomputed
	FetchMS   float64 `json:"fetch_ms"`  // time spent looking up and loading blocks
}

// ResumeLog collects the workers' resume events from their traces: JSONL files that
// worker processes keep writing (cmd/worker -trace), and in-memory logs of workers in
// this process. It keeps every resume it has seen, which is fine for a demo's
// lifetime.
type ResumeLog struct {
	mu    sync.Mutex
	files map[string]*fileTail
	logs  []*logTail
	byReq map[string][]Resume
}

// fileTail remembers how far a trace file has been read.
type fileTail struct {
	off  int64
	rest []byte // an unfinished last line
}

type logTail struct {
	log  *trace.Log
	seen int
}

func NewResumeLog() *ResumeLog {
	return &ResumeLog{files: map[string]*fileTail{}, byReq: map[string][]Resume{}}
}

// AddFile starts following a JSONL trace file. The file need not exist yet. A
// restarted worker truncates its file; reading then starts over from the beginning.
func (l *ResumeLog) AddFile(path string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.files[path] == nil {
		l.files[path] = &fileTail{}
	}
}

// AddLog starts following an in-memory trace.
func (l *ResumeLog) AddLog(log *trace.Log) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.logs = append(l.logs, &logTail{log: log})
}

// Resumes returns the request's resumes so far, oldest first.
func (l *ResumeLog) Resumes(reqID string) []Resume {
	l.mu.Lock()
	defer l.mu.Unlock()
	for path, t := range l.files {
		l.readFile(path, t)
	}
	for _, t := range l.logs {
		events := t.log.Events()
		for _, e := range events[min(t.seen, len(events)):] {
			l.add(e)
		}
		t.seen = len(events)
	}
	return append([]Resume(nil), l.byReq[reqID]...)
}

func (l *ResumeLog) add(e trace.Event) {
	if e.Kind != trace.KResume {
		return
	}
	l.byReq[e.ReqID] = append(l.byReq[e.ReqID], Resume{
		Epoch: e.Epoch, Worker: e.Node, Context: e.N, Loaded: e.L, Reprefill: e.Reprefill,
		FetchMS: float64(e.FetchMicros) / 1000,
	})
}

// readFile parses the complete lines added to a trace file since the last call.
func (l *ResumeLog) readFile(path string, t *fileTail) {
	f, err := os.Open(path)
	if err != nil {
		return // not written yet
	}
	defer f.Close()
	if st, err := f.Stat(); err != nil {
		return
	} else if st.Size() < t.off { // truncated by a restarted worker
		t.off, t.rest = 0, nil
	}
	if _, err := f.Seek(t.off, io.SeekStart); err != nil {
		return
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return
	}
	t.off += int64(len(data))
	data = append(t.rest, data...)
	for {
		i := bytes.IndexByte(data, '\n')
		if i < 0 {
			break
		}
		var e trace.Event
		if json.Unmarshal(data[:i], &e) == nil {
			l.add(e)
		}
		data = data[i+1:]
	}
	t.rest = append([]byte(nil), data...)
}
