package gateway

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"sync"
)

// Instance is one running worker: an OS process (StartProcess) or an in-process
// worker.Worker.
type Instance interface {
	Kill() // fail-stop crash
	Dead() bool
}

// WorkerPool is a WorkerControl over nodes that it starts itself: the workers
// "w1".."wN" (NewWorkerPool), or any named nodes such as cache nodes (NewPool).
type WorkerPool struct {
	start func(id string) (Instance, error)

	mu   sync.Mutex
	ids  []string
	inst map[string]Instance // the latest instance of each worker, dead or alive
}

// NewWorkerPool starts n workers with start. A restart calls start again with the
// same ID, so the new instance has no state from the old one, as after a real crash.
// If a start fails, the workers already started are killed.
func NewWorkerPool(n int, start func(id string) (Instance, error)) (*WorkerPool, error) {
	ids := make([]string, n)
	for i := range ids {
		ids[i] = fmt.Sprintf("w%d", i+1)
	}
	return NewPool(ids, start)
}

// NewPool starts one node per ID with start, in order. Kill and Restart work as for
// workers.
func NewPool(ids []string, start func(id string) (Instance, error)) (*WorkerPool, error) {
	p := &WorkerPool{start: start, inst: map[string]Instance{}}
	for _, id := range ids {
		in, err := start(id)
		if err != nil {
			p.Close()
			return nil, fmt.Errorf("start %s: %w", id, err)
		}
		p.ids = append(p.ids, id)
		p.inst[id] = in
	}
	return p, nil
}

// Managed lists the worker IDs the pool started.
func (p *WorkerPool) Managed() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return slices.Clone(p.ids)
}

// Kill crashes a running worker. It fails for an unknown or already dead worker.
func (p *WorkerPool) Kill(id string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	in := p.inst[id]
	switch {
	case in == nil:
		return fmt.Errorf("unknown node %q", id)
	case in.Dead():
		return fmt.Errorf("%s is already dead", id)
	}
	in.Kill()
	return nil
}

// Restart starts a fresh instance of a dead worker under the same ID. It fails for an
// unknown or still running worker.
func (p *WorkerPool) Restart(id string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	in := p.inst[id]
	switch {
	case in == nil:
		return fmt.Errorf("unknown node %q", id)
	case !in.Dead():
		return fmt.Errorf("%s is still running", id)
	}
	in, err := p.start(id)
	if err != nil {
		return fmt.Errorf("restart %s: %w", id, err)
	}
	p.inst[id] = in
	return nil
}

// Close kills every worker that is still running.
func (p *WorkerPool) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, in := range p.inst {
		if !in.Dead() {
			in.Kill()
		}
	}
}

// process is a worker running as a child process.
type process struct {
	cmd  *exec.Cmd
	done chan struct{} // closed when the process has exited
}

// StartProcess runs bin as a child process. Its Kill sends SIGKILL, so the worker
// gets no chance to clean up or say goodbye: a real fail-stop crash. The child's
// output goes to this process's stderr.
func StartProcess(bin string, args ...string) (Instance, error) {
	cmd := exec.Command(bin, args...)
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	p := &process{cmd: cmd, done: make(chan struct{})}
	go func() {
		cmd.Wait() // also notices a worker that exits by itself
		close(p.done)
	}()
	return p, nil
}

// Kill returns once the process is gone.
func (p *process) Kill() {
	p.cmd.Process.Kill()
	<-p.done
}

func (p *process) Dead() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}
