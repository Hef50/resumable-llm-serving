// client.go is the worker's side of the cache tier: one connection per cache node with
// redial, RPCs matched by ID, the sloppy-quorum Put, and Get and LookupLongest.

package cache

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"p3/internal/config"
	"p3/internal/proto"
	"p3/internal/trace"
	"p3/internal/transport"
)

// Client is what the worker uses. A nil Client means "no cache tier": the worker skips
// checkpoints and resumes by re-prefilling the whole context.
type Client interface {
	// Put stores blob under Name(h) using the sloppy quorum (plan §2.3). It sends to
	// the first R candidates, moves on to the next candidate after a candidate's
	// retries time out, and returns nil once R distinct nodes confirm. It returns an
	// error when the R+F candidates run out (partially replicated).
	Put(ctx context.Context, h Hash, blob []byte) error
	// Get asks all R+F candidates in parallel and returns the first blob whose header
	// carries hash h. A miss or a timeout returns (nil, nil). The worker uses
	// LookupLongest, which also checks the parent hash and the tokens.
	Get(ctx context.Context, h Hash) ([]byte, error)
	// LookupLongest returns the longest contiguous verified prefix of toks that is
	// cached: L = j*B and j payloads. It stops at the first block that is missing,
	// times out, or fails Verify, even if later blocks exist. It fetches a few blocks
	// at once, but only blocks before that first gap count. Pass the context without
	// its last token, so at least one token is left to re-prefill (see
	// model.Session.Extend).
	LookupLongest(ctx context.Context, modelID string, toks []int32) (L int, payloads [][]byte, err error)
}

// ClientConfig configures a cache client. Every worker gets the same node list, so
// every worker builds the same ring.
type ClientConfig struct {
	Nodes     map[string]string // cache node ID -> address; static (proposal §3)
	Config    config.Config     // R, F, VNodes, Timing
	Transport transport.Config  // Node = the owning worker's ID
}

// ErrPartial means fewer than R distinct nodes confirmed a Put: the block is only
// partially replicated, so a checkpoint containing it must not be acknowledged.
var ErrPartial = errors.New("cache: put not confirmed by R nodes")

var errConnLost = errors.New("cache: connection lost")

// NewClient dials cache nodes lazily and redials on failure. Task 2.2 (Haresh).
//
// The returned value also has a Close method; the worker calls it when it is killed,
// so a crashed worker's cache connections die with it.
func NewClient(cfg ClientConfig, tr *trace.Log) (Client, error) {
	if len(cfg.Nodes) < cfg.Config.R {
		return nil, fmt.Errorf("cache: %d cache nodes, but a Put needs R=%d to confirm", len(cfg.Nodes), cfg.Config.R)
	}
	if err := cfg.Config.Validate(); err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(cfg.Nodes))
	peers := map[string]*peer{}
	for id, addr := range cfg.Nodes {
		ids = append(ids, id)
		peers[id] = &peer{addr: addr}
	}
	return &client{
		cfg: cfg, tm: cfg.Config.Timing, tr: tr,
		ring: NewRing(ids, cfg.Config.VNodes), peers: peers,
	}, nil
}

type client struct {
	cfg    ClientConfig
	tm     config.Timing
	tr     *trace.Log
	ring   *Ring
	peers  map[string]*peer // fixed after NewClient
	nextID atomic.Uint64    // RPCIDs; unique per client
	closed atomic.Bool
}

// peer is the client's view of one cache node: at most one live connection, dialed
// on first use and redialed after it fails.
type peer struct {
	addr string
	mu   sync.Mutex  // held while dialing, so callers share one dial
	cn   *conn       // nil until dialed, and after the connection fails
	down atomic.Bool // a Put used up its retries here, and no Put has been answered since
}

// conn is one connection plus the RPCs waiting for a response on it.
type conn struct {
	tc      transport.Conn
	mu      sync.Mutex
	pending map[uint64]chan proto.Message // by RPCID
	dead    bool
}

// Close drops every connection. Later calls fail. It is idempotent.
func (c *client) Close() error {
	c.closed.Store(true)
	for _, p := range c.peers {
		p.mu.Lock()
		cn := p.cn
		p.cn = nil
		p.mu.Unlock()
		if cn != nil {
			cn.tc.Close()
		}
	}
	return nil
}

// ---- RPC ----

// call sends m (whose RPCID is id) to a node and waits for the matching response,
// until ctx ends. Responses are matched by RPCID, so a duplicated or late response
// is ignored.
func (c *client) call(ctx context.Context, node string, id uint64, m proto.Message) (proto.Message, error) {
	cn, err := c.connect(ctx, node)
	if err != nil {
		return nil, err
	}
	ch := make(chan proto.Message, 1)
	cn.mu.Lock()
	if cn.dead {
		cn.mu.Unlock()
		return nil, errConnLost
	}
	cn.pending[id] = ch
	cn.mu.Unlock()
	cn.tc.Send(m)
	select {
	case r, ok := <-ch:
		if !ok {
			return nil, errConnLost
		}
		return r, nil
	case <-ctx.Done():
		cn.mu.Lock()
		delete(cn.pending, id)
		cn.mu.Unlock()
		return nil, ctx.Err()
	}
}

// connect returns the live connection to node, dialing one if needed.
func (c *client) connect(ctx context.Context, node string) (*conn, error) {
	p := c.peers[node]
	p.mu.Lock()
	defer p.mu.Unlock()
	if c.closed.Load() { // checked under p.mu, so no dial can start after Close
		return nil, errors.New("cache: client closed")
	}
	if p.cn != nil {
		return p.cn, nil
	}
	tc, err := transport.Dial(ctx, p.addr, c.cfg.Transport)
	if err != nil {
		return nil, err
	}
	cn := &conn{tc: tc, pending: map[uint64]chan proto.Message{}}
	p.cn = cn
	go c.readLoop(p, cn)
	return cn, nil
}

// readLoop routes responses to their waiting calls. When the connection fails, it
// wakes every waiting call at once (so it retries without waiting out its timeout)
// and forgets the connection, so the next call redials.
func (c *client) readLoop(p *peer, cn *conn) {
	for {
		m, err := cn.tc.Recv(context.Background())
		if err != nil {
			break
		}
		var id uint64
		switch r := m.(type) {
		case *proto.PutResp:
			id = r.RPCID
		case *proto.GetResp:
			id = r.RPCID
		default:
			continue
		}
		cn.mu.Lock()
		if ch := cn.pending[id]; ch != nil {
			delete(cn.pending, id)
			ch <- m // capacity 1 and one send per id: never blocks
		}
		cn.mu.Unlock()
	}
	cn.mu.Lock()
	cn.dead = true
	for id, ch := range cn.pending {
		close(ch)
		delete(cn.pending, id)
	}
	cn.mu.Unlock()
	p.mu.Lock()
	if p.cn == cn {
		p.cn = nil
	}
	p.mu.Unlock()
	cn.tc.Close()
}

// ---- Put ----

// Put implements Client. NewClient guarantees at least R nodes, so there are always
// R candidates to start with.
func (c *client) Put(ctx context.Context, h Hash, blob []byte) error {
	name := Name(h)
	cands := c.ring.Candidates(name, c.cfg.Config.R+c.cfg.Config.F)
	need := c.cfg.Config.R
	results := make(chan bool, len(cands)) // room for every attempt: no sender blocks
	start := func(node string) { go func() { results <- c.putTo(ctx, node, name, blob) }() }
	for _, node := range cands[:need] {
		start(node)
	}
	next, running, confirmed := need, need, 0
	for running > 0 {
		ok := <-results
		running--
		if ok {
			if confirmed++; confirmed == need {
				return nil
			}
		} else if next < len(cands) && ctx.Err() == nil { // that candidate gave up: try the next one
			start(cands[next])
			next++
			running++
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fmt.Errorf("%w: %d of %d confirmed", ErrPartial, confirmed, need)
}

// putTo tries one node up to CachePutRetries times, each with its own timeout. A node
// that used up its retries gets one attempt per Put until it answers one: otherwise a
// checkpoint of many blocks would wait out a dead node's retries for every block.
func (c *client) putTo(ctx context.Context, node, name string, blob []byte) bool {
	p := c.peers[node]
	tries := max(c.tm.CachePutRetries, 1)
	if p.down.Load() {
		tries = 1
	}
	for i := range tries {
		actx, cancel := context.WithTimeout(ctx, c.tm.CachePutTimeout)
		id := c.nextID.Add(1)
		r, err := c.call(actx, node, id, &proto.Put{RPCID: id, Name: name, Blob: blob})
		cancel()
		if err == nil {
			p.down.Store(false)
			return r.(*proto.PutResp).OK // a refusal (block too large) will not change on retry
		}
		if ctx.Err() != nil {
			return false
		}
		if !isTimeout(err) && i < tries-1 {
			sleepCtx(ctx, c.tm.CachePutTimeout/10) // a refused dial fails at once; don't spin
		}
	}
	p.down.Store(true)
	return false
}

// ---- Get ----

// Get implements Client.
func (c *client) Get(ctx context.Context, h Hash) ([]byte, error) {
	blob, timedOut := c.fetch(ctx, c.tm.CacheGetTimeout, h, func(b []byte) bool {
		hdr, _, err := ParseHeader(b)
		return err == nil && hdr.Hash == h // a different block under a colliding name fails
	})
	if timedOut {
		c.traceTimeout(ctx, h)
	}
	return blob, ctx.Err()
}

// traceTimeout logs that a block was looked up and no copy was found in time: the
// checker then treats the block as unavailable to this worker for P6, even if a slow
// node still holds it. A cancelled caller (fenced session) timed nothing out.
func (c *client) traceTimeout(ctx context.Context, h Hash) {
	if ctx.Err() == nil {
		c.tr.Emit(trace.Event{Node: c.cfg.Transport.Node, Kind: trace.KCacheTimeout, Hash: h.String()})
	}
}

// fetch asks every candidate for Name(h) in parallel and returns the first blob that
// ok accepts. It returns nil when every candidate has missed, failed or not answered
// within timeout. timedOut means that no copy was found and at least one candidate did
// not answer in time; the caller passes it to traceTimeout.
func (c *client) fetch(ctx context.Context, timeout time.Duration, h Hash, ok func([]byte) bool) (blob []byte, timedOut bool) {
	name := Name(h)
	cands := c.ring.Candidates(name, c.cfg.Config.R+c.cfg.Config.F)
	gctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel() // stops the slower candidates once one answered
	type answer struct {
		blob     []byte
		timedOut bool
	}
	answers := make(chan answer, len(cands))
	for _, node := range cands {
		go func() {
			for {
				id := c.nextID.Add(1)
				r, err := c.call(gctx, node, id, &proto.Get{RPCID: id, Name: name})
				if errors.Is(err, errConnLost) && gctx.Err() == nil {
					// The connection broke mid-call, but the node may be alive and hold
					// the block: redial and ask again while the Get timeout lasts. A dead
					// node refuses the redial, which ends the loop.
					sleepCtx(gctx, time.Millisecond)
					continue
				}
				switch {
				case err != nil:
					answers <- answer{timedOut: isTimeout(err) || gctx.Err() == context.DeadlineExceeded}
				case !r.(*proto.GetResp).Found:
					answers <- answer{}
				default:
					answers <- answer{blob: r.(*proto.GetResp).Blob}
				}
				return
			}
		}()
	}
	for range cands {
		a := <-answers
		if a.blob != nil && ok(a.blob) {
			return a.blob, false
		}
		timedOut = timedOut || a.timedOut
	}
	return nil, timedOut
}

// ---- LookupLongest ----

// lookahead is how many blocks LookupLongest fetches at once: a fetch waits behind at
// most this many blocks on a connection.
const lookahead = 4

// LookupLongest implements Client.
func (c *client) LookupLongest(ctx context.Context, modelID string, toks []int32) (int, [][]byte, error) {
	fctx, cancel := context.WithCancel(ctx)
	defer cancel() // stops the fetches past the first gap
	type result struct {
		payload  []byte // nil: no verified copy
		timedOut bool
	}
	hashes := ChainHashes(modelID, toks)
	results := make([]chan result, len(hashes))
	start := func(j int) {
		if j >= len(hashes) {
			return
		}
		parent := Root(modelID)
		if j > 0 {
			parent = hashes[j-1]
		}
		results[j] = make(chan result, 1) // the sender never blocks, even if nobody reads
		go func() {
			var r result
			// Long enough for the blocks before this one to use up their own timeouts.
			_, r.timedOut = c.fetch(fctx, lookahead*c.tm.CacheGetTimeout, hashes[j], func(b []byte) bool {
				p, err := Verify(b, hashes[j], parent, toks[j*B:(j+1)*B])
				r.payload = p
				return err == nil
			})
			results[j] <- r
		}()
	}
	for j := range lookahead {
		start(j)
	}
	var payloads [][]byte
	for j, h := range hashes {
		var r result
		select {
		case r = <-results[j]:
		case <-time.After(c.tm.CacheGetTimeout): // counted from when block j is the next one needed
			r.timedOut = true
		}
		if r.payload == nil { // a gap: later blocks are useless without this one
			if r.timedOut { // only for this block: a lookup one by one would stop here
				c.traceTimeout(ctx, h)
			}
			break
		}
		payloads = append(payloads, r.payload)
		start(j + lookahead)
	}
	return len(payloads) * B, payloads, ctx.Err()
}

// isTimeout reports whether err means "no answer in time". The transport's dial and
// handshake deadlines fail with net timeout errors rather than the context's error,
// and on Windows they can fire a tick before the context's own timer does.
func isTimeout(err error) bool {
	var ne net.Error
	return errors.Is(err, context.DeadlineExceeded) || errors.Is(err, os.ErrDeadlineExceeded) ||
		(errors.As(err, &ne) && ne.Timeout())
}

func sleepCtx(ctx context.Context, d time.Duration) {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
	case <-ctx.Done():
	}
}
