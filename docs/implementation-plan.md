# P3 Implementation Plan — Resumable LLM Serving with a Distributed KV Cache

Team: John Oh, Haresh Muralidharan
Source: our project proposal, which is not in this repository (cited here and in code
comments as "proposal §N"). Written 2026-11-10; revised 2026-11-10 for the TA
feedback (§0); revised 2026-11-11 to keep GPT-2 as a committed deliverable.

The repo has no starter code, so we build everything from scratch.

---

## 0. TA feedback and how this plan responds

| Feedback | Response | Where |
|---|---|---|
| Explain how the router knows which tokens the client actually received when a connection drops | The router does not need to know. Generation follows the router's append-only *committed* log, and the *client* is the authority on what it received: it reconnects with `Generate(…, have)` and the router replays from `have + 1`. | §2.5; tests in 1.10 |
| Add failure cases: a checkpoint that is only partially replicated | Test that the checkpoint is never acknowledged, the resume is still correct, and P6 is judged against the previous acked checkpoint | §5, task 2.9 |
| …both cached copies become unavailable | Test with both replicas dead, evicted, or too slow: `LookupLongest` stops at the gap, the worker recomputes, and P1–P5 still hold | §5, task 2.9 |
| …an old worker keeps sending tokens after failover | Four variants: false suspicion, stale tokens delayed in the network, old-epoch control messages, old worker still writing to the cache | §5, task 2.9b |
| Project is ambitious; keep only one GPT-2 resume mode at first | GPT-2 implements Batch resume only. Sequential mode is a stretch goal. | §4; §3 item 7 |
| Real-model integration could become a time sink; finish the whole design on mock KV state first | **We keep GPT-2 as a committed deliverable (team decision), but follow the advice on how to build it.** Every correctness test runs on the mock model. GPT-2 sits behind the same `Session` interface, so it never blocks mock work. Within Sprint 2 it comes after the mock cache and resume path is green. A small Sprint 1 spike de-risks KV export and reload early. If GPT-2 slips, a fallback ladder trims its scope instead of dropping it. | §4 "GPT-2 rules"; §3 item 6 |

Spec changes: P1 for GPT-2 is measured for one resume
mode (Batch); Sequential is a stretch goal. P4 is restated in terms of commits (§3 item 14).
Items 3–7 in §3 also change or clarify the spec.

---

## 1. Architecture at a glance

```
  Python demo ──HTTP/SSE──► Go gateway ──► client lib ──┐
                                                         │  Generate / Deliver / ClientAck
                                                         ▼
                                                     ┌────────┐  Assign / Ack / Fence
                                                     │ Router │◄─────────────────────────┐
                                                     └────────┘  Token / Heartbeat /     │
                                                                 Checkpointed            │
                                        ┌────────────────────────────────────────────┐   │
                                        │ Worker (Go) ── mock model (in-process)     │───┘
                                        │   └─ or: GPT-2 sidecar over local TCP      │
                                        └──────────────┬─────────────────────────────┘
                                                       │ Put / Get   (r = 2 replicas,
                                                       ▼              consistent hashing)
                                      ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
                                      │ cache0 │ │ cache1 │ │ cache2 │ │ cache3 │  LRU, capacity-bounded
                                      └────────┘ └────────┘ └────────┘ └────────┘
```

All three link types (client–router, router–worker, worker–cache) go through the
fault-injecting transport. The worker–sidecar link does not: the sidecar is a local
co-process that fail-stops together with its worker.

### Proposed repo layout (`src/`)

```
src/
  go.mod
  cmd/
    router/  worker/  cachenode/  gateway/  loadgen/      # thin mains; all logic in internal/
  internal/
    proto/      message structs + binary codec (shared contract, frozen in week 1)
    wire/       framing: [u32 len][u8 type][payload][u32 crc32]
    transport/  Conn with redial, fault injector (drop/dup/delay/reorder/kill/partition)
    router/     worker registry, failure detector, request table, epochs, committed log
    client/     Generate(), dedup/reorder, ClientAck, reconnect-and-resume
    worker/     assignment loop, token streaming, retransmit, checkpoint, resume, crash hooks
    model/      Model/Session interface; mock/ ; gpt2/ (Go client for the sidecar)
    cache/      chain hash, block format + verify, ring, node server, client, LookupLongest
    trace/      event log shared by every component (feeds the checker and benchmarks)
    checker/    Ref(p, n) and P1–P6 verification over a trace
    cluster/    in-process test harness: start/kill/restart/partition any node
  demo/         Python chat app
  bench/        benchmark drivers, CSV output, plotting scripts
  sidecar/      gpt2_server.py, spike scripts, requirements.txt with pinned torch + transformers
```

---

## 2. Interfaces to freeze at the first meeting (target Wed Nov 11)

The proposal says we fix message formats first so both of us can build against the mock
model in parallel. This is the concrete list. Once these compile as stubs, nobody should be
blocked on the other person.

### 2.1 Messages (`internal/proto`)

Token indices are 1-based, as in P2. All acks are cumulative.

| Link | Message | Fields | Notes |
|---|---|---|---|
| client→router | `Generate` | reqID, streamID, prompt []int32, maxTokens, have | Idempotent on reqID: one generation per reqID. Each connection that sends it becomes a reader with its own cursor. `have` = last idx the client already handed to the app, so a retry resumes the stream instead of restarting (§2.5). |
| router→client | `Deliver` | reqID, streamID, idx, tok, final | Retransmitted to each reader until that reader's `ClientAck`. |
| router→client | `Reject` | reqID, streamID, code, detail | The Generate reuses a reqID with a different prompt or maxTokens, or prompt + maxTokens exceeds the model's context (§3 item 8). |
| client→router | `ClientAck` | reqID, streamID, idx | Only a retransmit hint for the router (§2.5). |
| client→router | `Cancel` | reqID, streamID | The stream is gone (closed by the application, or finished). The router drops that reader. Added in Sprint 2 (§2.7). |
| worker→router | `Heartbeat` | workerID, incarnation, slots, active [](reqID, epoch) | Worker dials the router (as in P1). The first Heartbeat registers the worker, so there is no separate Register to lose. Incarnation = process start time in Unix nanoseconds, so it increases on every restart and a delayed Heartbeat from a dead process (lower incarnation) is ignored. `slots` = S (§3 item 15). `active` doubles as the Assign ack and lets the router spot stale work. |
| router→worker | `Assign` | reqID, epoch, prompt, committed []int32, maxTokens | ctx = prompt ‖ committed. Retransmitted until it shows up in a heartbeat or a Token arrives. |
| worker→router | `Token` | reqID, epoch, idx, tok, final | Retransmitted until acked. |
| router→worker | `Ack` | reqID, epoch, idx | |
| router→worker | `Fence` | reqID, epoch | "Stop everything below this epoch for this request": Fence{current} after a reassignment, Fence{current+1} when a request completes. Not in the proposal; needed so a falsely suspected worker stops. |
| worker→router | `Checkpointed` | reqID, epoch, nTokens | Not in the proposal; the router needs it so the checker can judge P6 against the last *acknowledged* checkpoint. |
| worker→cache | `Put` / `PutResp` | rpcID, name, blob / rpcID, ok | Idempotent; first writer wins (blocks are immutable). |
| worker→cache | `Get` / `GetResp` | rpcID, name / rpcID, found, blob | |

Encoding: a hand-written binary codec (varints + length-prefixed byte slices). It is
deterministic and fast, and it counts as "our own framing" as the proposal promises.

### 2.2 Model interface (`internal/model`)

```go
type Model interface {
    ID() string          // feeds h0 = H(modelID)
    EOS() int32
    NewSession() (Session, error)
}

type ExtendMode int // Batch (one forward pass) or Sequential (one token at a time, matches Ref)

type Session interface {
    Len() int                                              // tokens whose KV is computed
    Load(tokens []int32, payloads [][]byte) error          // install KV for len(payloads)*B tokens
    Extend(tokens []int32, mode ExtendMode) (next int32, err error) // append, return greedy next
    ExportBlock(i int) ([]byte, error)                     // raw KV for tokens [iB, (i+1)B)
    Close() error
}
```

`Ref(p, n)` is just: `Extend(p, Batch)`, then repeatedly `Extend([last], Sequential)`.
`ExtendMode` stays in the interface so Sequential can be added to GPT-2 later; for the mock
model the two modes give identical results.

**Mock model (the vehicle for every correctness test):**
- **Next token:** `H(modelID ‖ prefix) mod V`, with an EOS chance per token so the m < n
  path gets exercised.
- **Cost:** prefill and decode cost per token are configurable sleeps. Set them to the GPT-2
  costs measured by the Sprint 1 spike (task 1.12), so mock benchmarks at 4–8 workers stand
  in for GPT-2 at a scale our CPUs can't run. Each worker's mock compute runs behind one
  lock, so concurrent sessions on a worker take turns and the sleeps cost real time, as
  they would on a busy CPU (§3 item 15).
- **KV state:** the payload for block i is bytes derived from the chain hash h_i, at a
  configurable size (1 KB for tests, 1.2 MB for benchmarks). `Load` checks the payload
  against the expected bytes, so a wrong block shows up immediately.
- **Readable output:** for the demo, token IDs map onto a fixed word list, so the text reads
  as words and a repeated or missing word is visible.

**GPT-2 sidecar (spike in Sprint 1, integrated in Sprint 2):**
- **Protocol:** OpenSession / Load / Extend(Batch) / ExportBlock / Close over localhost TCP.
- **Payload:** raw fp32 `[12 layers][K,V][12 heads][16 tok][64]` = 1,179,648 bytes per block.
- **Block header:** owned by the Go side. The sidecar only ever sees raw KV payloads, so
  block verification (P3) is the same code for the mock model and GPT-2.
- **Things to get right:** convert between HF `DynamicCache` and per-block tensors.
  Continuing after a reload must use position ids starting at L.

### 2.3 Cache (`internal/cache`)

```go
const B = 16
type Hash [32]byte                                   // SHA-256
func ChainHashes(modelID string, toks []int32) []Hash // h_i = H(h_{i-1} ‖ LE-int32 tokens of block i)
func Name(h Hash) string                             // = h in normal builds; truncated in the collision-test build

// Block blob = header{magic, version, index, fullHash, parentHash, tokens[B], payloadLen, payloadCRC} ‖ payload
func EncodeBlock(hdr Header, payload []byte) []byte
func Verify(blob []byte, want, parent Hash, toks []int32) (payload []byte, err error)

type Client interface {
    Put(ctx context.Context, h Hash, blob []byte) error  // nil only after r distinct nodes ack (sloppy quorum, below)
    Get(ctx context.Context, h Hash) ([]byte, error)     // all r + F candidates in parallel, first verified wins
    LookupLongest(ctx context.Context, modelID string, toks []int32) (L int, payloads [][]byte, err error)
}
```

Nodes are keyed by `Name(h)` and the header carries the full hash. In the truncated-hash
test build, collisions happen at the name level and `Verify` catches them by comparing the
full hash and the token IDs. That gives P3 a real test.

`LookupLongest` returns only a *contiguous* verified prefix. If block j is missing on every
candidate node or fails verification, it returns L = j·B even when later blocks exist. Each
Get has a timeout, and a timeout counts as a miss, so slow or partitioned cache nodes cost
about one timeout per lookup. They can never block a resume. Up to four blocks are fetched
at once (F11) and read in order, so a block past the gap never counts and is never traced
as a timeout. A block's timeout counts from when it is the next one needed, so waiting for
the blocks before it never uses it up.

**Placement is a sloppy quorum**, as in Amazon's Dynamo, Cassandra, and Riak. A block's
candidates are the first r + F distinct nodes clockwise from its hash on the ring (r = 2,
F = 1). Put sends to the first r candidates. When a Put to a candidate times out after its
retries, the client moves on to the next candidate. That candidate then gets one attempt per
Put until it answers again, so a dead node doesn't delay every block of a checkpoint. Put
succeeds once r distinct nodes confirm, and fails (the block is partially replicated) when the r + F candidates run out.
Get asks all r + F candidates in parallel. This keeps checkpoints acknowledged while one
cache node is down. Dynamo's hard parts don't apply here. Blocks are immutable and
content-addressed, so there are no conflicting versions to reconcile. A restarted node comes
back empty, so there is nothing to hand back to it (no hinted handoff). A slow node that
confirms late only creates an extra copy, which is harmless.

### 2.4 Trace events (`internal/trace`): the checker's input

Every component appends `{time, node, kind, reqID, epoch, idx, tok, n, stream}` to a shared
in-process log (in tests) or a JSONL file (in multi-process runs). Kinds: `assign`,
`commit`, `app_deliver`, `client_resume{have}`, `fence_drop`, `checkpoint_ack`,
`resume{L, reprefill}`, `cache_put`, `cache_evict`, `cache_crash`, `worker_crash`.
Benchmarks read the same log for failover breakdowns and TTFT. `stream` identifies the
client stream on `app_deliver` and `client_resume`, because one reqID can have several
readers (§2.5 rule 3), and P2 is checked per stream.

### 2.5 How the router knows what the client received (TA feedback)

There are two different notions of "delivered", and the proposal's text blurs them:

| | Committed | Client-received |
|---|---|---|
| Meaning | The router accepted token `idx` from the current-epoch worker and appended it to the request's log | The client library handed token `idx` to the application |
| Who knows it exactly | The router | Only the client |
| What it drives | Generation. On failover, ctx = prompt ‖ committed. | Replay after a reconnect |

The protocol rests on four rules:

1. **The committed log is append-only and kept for the request's lifetime, plus a TTL after
   it completes.** The router never trims it based on client acks. So whatever the client
   missed can always be replayed, and generation (P1) never depends on what the client saw.
2. **The client is authoritative about what it received.** The router uses each reader's `ClientAck` only
   as a lower bound to decide what to retransmit. When a connection drops, the router does
   not need to know which Deliver messages arrived or which ClientAcks were lost.
3. **Resuming after a reconnect.** The client reconnects and sends
   `Generate(reqID, prompt, maxTokens, have)`, where `have` is the last idx it handed to the
   application. The router adds this connection as a *reader* of the request with its own
   cursor, replays `committed[have+1 …]` to it, and then keeps streaming live tokens. A
   request can have several readers at once (a reconnect racing the old connection, or two
   callers using the same reqID). Each reader gets the full stream from its own cursor, there
   is still only one generation, and a reader is dropped when its connection dies. This is
   the standard shape for resumable streams: OpenAI's background mode resumes with a
   `starting_after` cursor, and Kafka and Redis Streams give every reader its own offset into
   one log.
4. **The client delivers in order and only once.** It hands token `idx` to the application
   only when `idx == have + 1`, and buffers anything that arrives early. Anything at or below
   `have` is a duplicate and is dropped. Gaps and duplicates therefore cannot reach the
   application (P2).

Generation and delivery are separate. While the client is disconnected, the worker keeps
generating into the committed log (up to maxTokens). A request can even finish while the
client is away, and the client gets the rest when it reconnects.

Because tokens committed under epoch e are still replayed to the client after epoch e + 1
is assigned, P4 is stated over commits rather than client delivery (§3 item 14).

The same rule applies one hop further for the demo. The gateway's SSE stream uses `idx` as
the SSE event id. When the browser reconnects automatically it sends `Last-Event-ID`, and the
gateway calls `Generate` with `have = Last-Event-ID`.

Out of scope (not in the failure model): a crash of the client process itself. Its in-memory
`have` is lost. Because reqID makes Generate idempotent, a restarted client still gets one
generation, replayed from idx 1. Avoiding a re-display would require persisting `have`.

### 2.6 The skeleton (task 1.0)

The frozen interfaces live in `src/` as compiling Go. Each package's doc comment states
its frozen behavior, and every stub panics with its task number and owner. Decisions made
while writing it:

- **Module and toolchain:** module `p3` in `src/go.mod`, pinned to Go 1.27.1 (both partners use this version).
- **No separate Register:** the first Heartbeat registers a worker and carries `slots`.
- **StreamID:** every client↔router message carries `streamID`, so readers (§2.5 rule 3)
  are keyed by stream, not by connection. One client connection multiplexes many streams,
  and a reconnect moves a stream to the new connection.
- **Fence semantics:** "stop all work on reqID with epoch < E." The router sends Fence{current}
  after a reassignment and Fence{current+1} on completion. A Token or Heartbeat for a reqID
  the router no longer knows is answered with Fence{max}.
- **False suspicion:** a worker declared dead that heartbeats again (same incarnation) gets a
  Fence for each stale (reqID, epoch) and is treated as live again, without re-registering.
  A higher incarnation for a known worker ID fails over the old one's requests immediately. A
  lower one is a delayed message from a dead process and only gets Fences. (Changed during
  Sprint 1: a random incarnation could not tell a restart from a delayed old Heartbeat.)
- **Assign to a worker that holds an older epoch of the same request:** the worker drops the
  old session and starts the new one.
- **Redialing belongs to the caller, not the Conn.** After a reconnect the client resends
  Generate for every open stream, and the worker sends a Heartbeat at once.
- **Default timings (`internal/config`):**

  | | `Default()` (binaries) | `ForTests()` |
  |---|---|---|
  | Heartbeat interval | 200 ms | 20 ms |
  | Failure timeout | 1 s | 200 ms (10 heartbeats) |
  | Retransmit interval | 100 ms | 20 ms |
  | Cache Get timeout | 500 ms | 100 ms |
  | Cache Put timeout × retries | 1 s × 3 | 200 ms × 3 |
  | W / k / S | 64 / 2B / 4 (GPT-2: S = 1) | same |
  | Committed-log TTL | 10 min | 1 min |
  | r / F / vnodes | 2 / 1 / 64 | same |
- **Crash hooks** (`worker.Hooks`): AfterToken, BeforeCheckpointPut, DuringCheckpoint (after
  each confirmed block), and DuringResume (after lookup, load, and re-prefill). Each returns
  Continue or Crash and may call cluster methods on other nodes.
- **Testing against fakes:** `transport.Pipe` is a working in-memory Conn pair, and worker and
  client configs take an optional `Dial`. Either side can test against a scripted fake peer
  before the TCP transport lands.
- **Already implemented, because both partners need them on day one:** the trace log (memory
  and JSONL), `model.Ref`, `transport.Pipe`, and config defaults with validation.

### 2.7 Sprint 2: John's half, and what the real cache tier must do

John's Sprint 2 tasks were built before the cache tier (2.1–2.2), checkpoints (2.3) and
GPT-2 (2.5) existed. They run today on a stand-in and switch to the real code with no
test changes.

**The stand-in.** `testkit.CacheTier` is an in-memory cache tier that keeps the
`cache.Client` contract of §2.3 (sloppy-quorum Put over R+F candidates, LRU by bytes,
contiguous verified `LookupLongest`). The testkit fake worker checkpoints and resumes
through it. Neither replaces the real code: there is no network in the stand-in.

**One test suite, two backends.** The cache-fault tests and the combined-fault stress
(`internal/systest`) are written against a small interface. Each test runs as a
`standin` subtest now and as a `real` subtest over `internal/cluster`. The `real`
subtests skip while `cache.NewNode` and `cache.NewClient` are stubs, then run unchanged.

**What the real code must do for the `real` subtests and the checker.** These are
additions to the frozen interfaces, all backward compatible:

| Who | Requirement |
|---|---|
| Cache node (2.1) | Emit `cache_put{Hash, Tokens}` on the first store of a name, `cache_evict{Hash}`, and `cache_crash` on Kill, in the order lookups can observe them. A Put under a name that is already taken confirms without storing (first writer wins). |
| Cache client (2.2) | Emit `cache_timeout{Hash}` (Node = the owning worker) when a Get finds no copy and at least one candidate did not answer in time. |
| Worker (2.3) | Checkpoint after the first token of every session (also after a failover), then every `CheckpointK` tokens. Put only the blocks this session has not confirmed, stop at the first block that fails, and retry from it at the next checkpoint. Send `Checkpointed` only if every block was confirmed. Call the `BeforeCheckpointPut` and `DuringCheckpoint` hooks. |
| Worker (2.3) | Resend the latest `Checkpointed` with each heartbeat. Nothing acknowledges that message, so one drop would otherwise leave the router a whole interval behind. |
| Worker (2.4) | Set `FetchMicros` on the `resume` event (time spent in lookup and load). The failover benchmark uses it to split fetch from prefill. |

**P6, stated precisely (a spec change).** The checker cannot
verify "at most k + B" as the proposal words it, because that bound assumes every
checkpoint is acknowledged on schedule. With the cache degraded, a checkpoint can fail
while the previous one's blocks stay alive, and the request keeps generating (liveness
never waits for the cache). The rule the checker enforces:

- P6 is *claimed* for a resume if a checkpoint of the request was acknowledged before
  it, and every block of that checkpoint inside the resume's context was *available*:
  one copy existed from before the reassignment until the resume finished, and no
  lookup of it by that worker timed out.
- A claimed resume must load at least that checkpoint. It then re-prefills at most the
  tokens generated since that checkpoint plus one block, which is at most k + B when
  checkpoints are acknowledged every k tokens.
- `StrictP6` adds the literal k + B bound, for tests without Put or `Checkpointed` faults.
- A slow or partitioned replica counts as unavailable (`cache_timeout`): "alive" in P6
  means alive and answering within the Get timeout.

`checker.P6Claims` reports the verdict per resume, so a test can assert that P6 is not
claimed after the cache lost a block.

**Client and router changes.** `Cancel` removes a closed stream's reader. A `Generate`
whose `have` already covers a finished request gets the Final token again as an end
marker, and the client ends that stream with no new token. Both were found through the
gateway, where every browser reconnect opens a new stream.

**Harness (2.6).** `cluster.Options.CacheNodes` and `CacheCapacity` start cache nodes.
`KillCacheNode`, `RestartCacheNode` (empty, same address), `Candidates`, `DropPuts`,
`DropPutResps` and `SlowCacheNode` inject the cache faults through the shared Injector.

**Gateway and demo (2.11, 2.12).** `internal/gateway` serves SSE with the token index
as the event id (`Last-Event-ID` → `have`), `/status`, and worker kill and restart.
`cmd/gateway` can run the router in-process and spawn workers as OS processes.
`src/demo` is the Python chat app; see its README.

**Benchmarks (2.13a).** `cmd/bench throughput` and `cmd/bench failover` write CSV.
First results on the mock (2 ms per prefilled token, 30 ms per decoded token, no cache)
are in `src/bench/results/`.

---

## 3. Design decisions and gaps found in the proposal

Each item has a recommended answer. We should confirm these at the first meeting and note
any spec changes.

1. **Token IDs on the wire, not text.** Prompts and outputs are `[]int32` end to end. The
   Python demo tokenizes and detokenizes (with the GPT-2 tokenizer, or a word list for the
   mock model), so Go never needs a BPE tokenizer.
2. **Because the injector drops on every link, every exchange must be retransmit + idempotent.**
   That covers Assign (until it appears in a heartbeat), Token (until Ack), Deliver (until
   ClientAck, see §2.5), and cache Put/Get (timeout and retry). TCP itself never drops or
   reorders, so faults are injected at the message layer above TCP, and "kill connection"
   forces the redial paths.
3. **Prompt blocks must be cached right after the first token ("checkpoint 0").** The
   proposal only checkpoints every k generated tokens. Without checkpoint 0, the
   shared-system-prompt speedup (benchmarks and demo) never happens. P6 also breaks for long
   prompts: with no acked checkpoint, a resume would re-prefill the whole prompt, far more
   than k + B. **The worker sends token 1 first and then runs checkpoint 0**, so the prompt's
   Puts (about 150 MB for a 1024-token GPT-2 prompt at r = 2) never delay the first token.
   Production KV tiers do the same: LMCache offloads asynchronously, and SGLang HiCache
   writes through to lower tiers, both off the time-to-first-token path. **P6 applies only
   once an acked checkpoint exists.** A crash before checkpoint 0 is acked has no acked
   checkpoint, so the checker marks P6 as not claimed for it. The proposal's wording would
   otherwise hold vacuously, because no checkpoint means no blocks to keep alive.
4. **P6 and asynchronous checkpoints.** If decoding keeps going while a checkpoint Put is in
   flight, re-prefill can exceed k + B by the tokens decoded during that Put. Start with
   synchronous checkpoints, where the bound k + B − 1 holds exactly. If we switch to async
   later (at most one in flight), restate P6 as k + B + (tokens decoded during one Put).
   Production systems write asynchronously, so async is the later optimization, not the start.
5. **"Both replicas must ack" and partial replication.** A checkpoint is acknowledged only
   when every block in it has confirmed Puts from r = 2 distinct nodes, using the sloppy
   quorum in §2.3. If one of a block's first two candidates is down or partitioned, its Put
   moves on to the third. A block is partially replicated only when fewer than 2 of its
   r + F = 3 candidates confirm. Then the checkpoint stays unacknowledged, the worker does
   not send `Checkpointed`, and P6 is judged against the previous acked checkpoint. The
   single-copy block still helps `LookupLongest`, but it is never counted on. Without the
   sloppy quorum, one dead cache node would leave nearly every multi-block checkpoint unacked
   until it restarted. Checkpoint ack latency, including the fallback path, goes in the
   benchmarks. This clarifies the proposal's "both replicas", so it goes in the spec changes.
   In P6, a block's "replica" means any node that confirmed its Put.
6. **Mock first, GPT-2 on top.** Every correctness property and failure test runs on the mock
   model, where P1 is exact. GPT-2 plugs in behind the same `Session` interface and is selected
   with a worker flag. So GPT-2 work never blocks the rest of the system, and the system never
   waits on GPT-2. GPT-2 is a committed deliverable: crash-and-resume, an agreement rate with
   Ref, the demo, and a few benchmark points. Its 1024-token context means a 1024-token shared
   prefix leaves no room to generate. Use 256 and 768 tokens for the GPT-2 TTFT points and keep
   1024+ on the mock model. The demo's shared document must fit in about 700 tokens.
7. **GPT-2 resume mode: Batch only.** This is the mode that makes resume cheap, which is the
   point of the cache. We report the agreement rate with Ref. Sequential mode (exact match
   with Ref) is a stretch goal. For determinism: pin the torch and transformers versions, use
   fp32 and `eval()` + `no_grad()`, and fix `torch.set_num_threads(N)` with the same N for
   every worker and for Ref.
8. **Duplicate Generate.** The router keeps completed requests (committed log plus params)
   for a TTL. A Generate for a known reqID, running or finished, adds a reader that replays
   from `have` (§2.5 rule 3), so concurrent duplicates each get the full stream from one
   generation. A Generate with the same reqID but a different prompt or maxTokens gets
   `Reject`, and so does one whose prompt + maxTokens exceeds the model's context (1024 for
   GPT-2).
9. **Flow control.** The worker may run at most W (e.g. 64) unacked tokens ahead. This bounds
   the router's reorder buffer and the worker's retransmit buffer.
10. **Fencing is decided per message, at the router.** A token is committed only if its epoch
    equals the request's *current* epoch and its idx is the next one. A stale-epoch token is
    dropped even when its value is correct and the new worker hasn't reached that idx yet.
    That strictness is what P4 says. A fenced worker that keeps Putting blocks is harmless,
    because blocks are immutable, content-addressed, and first-writer-wins.
11. **Reproducible faults.** Derive each fault decision from `(seed, link, msg seq)` rather
    than one shared RNG, so decisions replay exactly. Goroutine interleavings still vary, so
    on failure, log the seed and fault trace and rerun each seed a few times.
12. **Tests run in-process; benchmarks and the demo run multi-process.** Every component has a
    constructor of the form `New(cfg, listener)` so `cluster/` can run router + N workers +
    M cache nodes as goroutines over real localhost TCP and kill or restart them on cue. The
    `cmd/` binaries are thin wrappers around the same code.
13. **Toolchain.** This Windows machine has no Go and no torch yet. Install Go 1.27.1 and
    `pip install torch transformers` (CPU build), or develop on the Andrew Linux machines.
    Haresh needs torch by the Sprint 1 spike. Pin the versions in `sidecar/requirements.txt`
    so both partners and every worker run identical software (a determinism assumption in
    the proposal).
14. **P4 is restated in terms of commits.** The proposal says: "Once epoch e + 1 is assigned
    to a request, no token sent under an epoch ≤ e is delivered." That conflicts with §2.5:
    a token committed under epoch e before the failover is valid, and it is delivered (or
    replayed to a reconnecting client) after epoch e + 1 exists. Restated P4: **once epoch
    e + 1 is assigned to a request, the router commits no token sent under an epoch ≤ e.**
    Tokens committed before the reassignment stay valid and are delivered normally, and P2
    still governs what the application sees. The checker judges P4 on the router's `assign`
    and `commit` events. Both are logged by the router, so their order is well defined
    without synchronized clocks.
15. **Worker concurrency: S slots, and the queue lives at the router.** Each worker
    advertises S slots in its Heartbeat, and the router assigns at most S active requests to
    it. Requests that don't fit wait in a FIFO queue at the router and are assigned when a
    slot frees up (a completion, or a reassignment after a crash). The queue lives at the
    router rather than the worker because a worker crash would lose a worker-side queue
    anyway, and the router already does the reassigning. In the mock, each worker's compute
    runs behind one lock (§2.2), so S concurrent sessions share one simulated CPU.
    **This is a simplification of continuous batching.** Production engines (vLLM, SGLang,
    TGI) batch many sequences into each forward pass, with the queue inside the engine. We
    don't batch, for two reasons. First, batch composition changes GPT-2's floating-point
    results, which would muddy the agreement rate with Ref. Second, batching ragged
    sequences against our own KV block format on a CPU is open-ended work. The write-up
    states this. Optionally, the mock can charge a + b·(batch size) per step so batching
    shows up in benchmarks. If we do that, the write-up must say that GPT-2 itself does not
    batch, because otherwise those mock numbers no longer stand in for GPT-2. GPT-2 batching
    is a stretch goal.

---

## 4. Work split and schedule

The proposal's division is by component (John: transport, router, streaming, failure
detection, fencing, client, gateway, checker; Haresh: cache tier, blocks, checkpoint/resume,
GPT-2). Taken literally, that puts almost all of Sprint 1 on John and almost all of Sprint 2
on Haresh. The split below keeps each component's owner but **moves the worker process, the
mock model, and the test harness to Haresh**, so both of us ship in every sprint and both
show up in the commit history. As the
proposal says, each partner writes the failure tests for the *other's* components.

### Scope tiers

| Tier | Contents |
|---|---|
| **Must (Sprint 2)** | Whole design on mock KV state: transport + injector, router/FD/fencing, client resume (§2.5), worker, cache tier, checkpoint/resume, checker for P1–P6, every failure test in §5 including the three new TA cases, four core benchmarks, demo v0 on the mock model. **Plus GPT-2 with Batch resume: serves a request end to end and survives a worker crash by resuming from cached blocks.** |
| **Must (Final)** | GPT-2 in the demo; GPT-2 agreement rate with Ref over a prompt set; plots; interview talking points and demo (see Final below for owners and files) |
| **Should** | GPT-2 benchmark points (TTFT cold vs cached at 256 / 768 tokens; one failover breakdown); demo polish; final seed sweep |
| **Stretch** (only after everything above) | GPT-2 Sequential resume mode; GPT-2 batching (§3 item 15); the two optional benchmarks; cache-aware routing; primary-backup router |

**GPT-2 rules** (how we keep GPT-2 without letting it become the time sink the TAs warned
about):
1. **Isolated.** GPT-2 lives only in `sidecar/` and `model/gpt2`, behind `Session`. No test,
   harness, or core benchmark depends on it.
2. **De-risked early.** The Sprint 1 spike (1.12) proves KV export, reload, and continue in
   plain Python before any Go integration. It also measures the per-token costs the mock uses.
3. **Ordered.** In Sprint 2, the GPT-2 adapter (2.5) starts after the mock cache and resume
   path (2.1–2.4) is green. That path is what GPT-2 plugs into.
4. **One mode.** Batch resume only. Sequential is a stretch goal.
5. **Fallback ladder instead of a drop date.** If GPT-2 runs late, cut in this order:
   - first, GPT-2 benchmark points shrink to one TTFT comparison;
   - next, the agreement rate is measured on fewer prompts;
   - at worst, the 2.5 integration moves into the first days of Final.

   The floor is GPT-2 answering in the demo and surviving a worker kill. It is never cut, and
   no mock-based Must item is ever traded for GPT-2 work.

### Sprint 1 (Nov 10 – Nov 16): normal case + failover without cache

| # | Task | Owner | Depends on | Done when |
|---|---|---|---|---|
| 1.0 | Interface freeze: `go.mod`, package skeleton, `proto` structs, `Model`/`Session`, `trace` events, config struct | **Both** (meeting) | — | Skeleton compiles; both branch from it |
| 1.1 | `wire` framing + codec with CRC32; round-trip and corruption tests | John | 1.0 | Fuzz/round-trip tests pass |
| 1.2 | `transport`: Conn with redial; injector for drop/dup/delay/reorder/kill-conn/partition, seeded | John | 1.1 | Injector unit tests show each fault |
| 1.3 | Router: registry, least-loaded assign within each worker's S slots plus a FIFO queue at the router (§3 item 15), request table, append-only committed log with TTL retention, reorder buffer, cumulative Ack, Deliver retransmit, per-connection readers on Generate (§2.5), `Reject` | John | 1.2 | One request streams end to end |
| 1.4 | Client lib: `Generate` → in-order, deduplicated stream; ClientAck; reconnect with `have` (§2.5) | John | 1.2 | Survives kill-conn mid-stream with no gap or duplicate |
| 1.5 | Heartbeat failure detector; epochs; Fence; reassign with ctx = prompt ‖ committed | John | 1.3 | Killed worker's request finishes elsewhere |
| 1.6 | Mock model (compute behind a per-worker lock) + `Ref(p, n)` + word-list mapping; chain hash + block header encode/verify (needed for mock KV) | Haresh | 1.0 | Unit tests incl. truncated-name collision detection |
| 1.7 | Worker: Heartbeat(slots, active) that also registers, up to S concurrent sessions, Assign → prefill → decode → Token, retransmit, window W, Fence, crash hooks (`AfterToken`, `BeforeCheckpointPut`, `DuringResume`) | Haresh | 1.0, 1.2 (Conn API), 1.6; done needs 1.3 | Works against the router from 1.3 |
| 1.8 | `cluster` harness: start/kill/restart router & workers, partition helpers, trace collection | Haresh | 1.2, 1.3, 1.4, 1.7 | Tests can script "kill w1 at idx 37" |
| 1.9 | Checker: P1, P2, P4, P5 over a trace (P4 judged on the router's `assign`/`commit` events, §3 item 14) | John | 1.0 (trace), 1.6 (Ref) | Catches a deliberately injected duplicate or stale-epoch token |
| 1.10 | Tests for the *other's* code. **John:** worker crash at random idx; crash during another worker's resume. **Haresh:** message faults on every link; client-receipt tests from §5 (dropped ClientAcks, kill-conn right after a burst, request finishing while the client is away, two concurrent Generates for one reqID, where both streams must pass P2 and equal Ref); basic false suspicion (partition → declared dead → heal while sending); duplicate Generate. **Both:** a multi-seed randomized test. | Cross | 1.5, 1.8, 1.9 | `go test -race ./...` green over ≥ 50 seeds |
| 1.11 | Benchmark scaffolding: `loadgen` (concurrency, prompt length, shared-prefix ratio), metrics from trace (TTFT p50/p99, tok/s, failover timing), CSV output | Haresh | 1.8 | Prints numbers for the mock model |
| 1.12 | GPT-2 spike (Python only, no Go): load GPT-2 small; batch prefill → decode → export block KV → reload into a fresh cache → continue gives the same tokens as an uninterrupted run; measure prefill and decode ms/token and block bytes; pin `requirements.txt` | Haresh | — (after 1.6–1.8) | Script passes the round-trip check and prints the costs the mock will use |

**Day-by-day target**

| Day | John | Haresh |
|---|---|---|
| Tue 11/10 – Wed 11/11 | 1.0 meeting; 1.1 | 1.0 meeting; 1.6 |
| Thu 11/12 | 1.2; start 1.3 | 1.7 |
| Fri 11/13 | 1.3, 1.4. **Integration: first token end to end** | 1.7 against the real router; start 1.8 |
| Sat 11/14 | 1.5 | 1.8; worker-side resume from ctx (no cache) |
| Sun 11/15 | 1.9; John's half of 1.10 | Haresh's half of 1.10; 1.11 |
| Mon 11/16 | Fix flakes | 1.12 |

### Sprint 2 (Nov 17 – Nov 24): cache, checkpoint/resume, every failure mode, GPT-2 plugged in

With GPT-2 back in Sprint 2, **demo v0 moves from Haresh to John**. John already owns the
gateway, and demo v0 runs on the mock model. Haresh takes the GPT-2 side of the demo in
Final, so the demo stays split evenly overall.

| # | Task | Owner | Depends on | Done when |
|---|---|---|---|---|
| 2.1 | Ring (consistent hashing + vnodes, r + F candidate list per block) and cache node server: immutable Put, Get, byte-capacity LRU, eviction trace | Haresh | 1.2, trace | Unit tests: placement balance, LRU order |
| 2.2 | Cache client: sloppy-quorum Put (first r candidates in parallel with retry, move to the next candidate on timeout, ack when r distinct nodes confirm; §2.3); parallel Get to all r + F candidates with timeout = miss; contiguous `LookupLongest` with header verification | Haresh | 2.1, 1.6 (block verify) | Checkpoints still ack with one cache node dead; returns a short prefix at a gap |
| 2.3 | Checkpoint 0 right after token 1 is sent, then every k tokens (synchronous; §3 item 3); `Checkpointed` sent only when fully replicated; router records the last acked checkpoint | Haresh (router hook: John) | 2.2; router hook (John) | Trace shows acked checkpoints; a partially replicated one is never acked |
| 2.4 | Resume: `LookupLongest(ctx)` → `Load` → re-prefill suffix → continue; log `resume{L, reprefill}` | Haresh | 2.2, 2.3, 1.5 | Re-prefill ≤ k + B in the failure-free cache case |
| 2.5 | **GPT-2 integration:** turn the 1.12 spike into `sidecar/gpt2_server.py` (sessions keyed by id, Batch Extend, ExportBlock, Load); Go `model/gpt2` adapter that starts the sidecar with the worker and kills the worker if the sidecar dies; worker flag `-model=gpt2` | Haresh | 2.4, 1.12 | A GPT-2 request streams end to end; kill its worker mid-answer and it resumes from cached blocks on another worker; first agreement number |
| 2.6 | Harness extensions: cache-node kill/restart, per-node Put blackholing (for partial replication), hooks "during checkpoint Put" and "during resume", truncated-hash build tag | John | 1.8, 2.1, 2.2; hook points in worker code (Haresh) | Usable from tests |
| 2.7 | Checker: P3 (returned blocks match the Put log and header tokens) and P6 (re-prefill ≤ k + B only when an acked checkpoint exists and every block of the last one has a live, unevicted copy on a node that confirmed its Put; otherwise checks that P6 is not claimed) | John | 1.9; trace events from 2.1–2.4 | Catches injected violations |
| 2.8 | Cache-fault tests (Haresh's components): kill one replica, forced collisions, crash with a Put in flight, forced eviction | John | 2.1–2.4, 2.6, 2.7 | P1–P6 green |
| 2.9 | **New TA cases, cache side:** partially replicated checkpoint; both copies unavailable (dead, evicted, too slow, all cache nodes down) | John | 2.1–2.4, 2.6, 2.7 | §5 rows pass |
| 2.9b | **New TA case, router side:** old worker keeps sending after failover (four variants in §5) | Haresh | 1.5, 2.6; variant (d) also 2.2 | §5 rows pass |
| 2.10 | Combined-fault stress over ≥ 100 seeds (message faults + worker crashes + cache crashes) | Both | 2.8, 2.9, 2.9b | Green, and seeds are logged |
| 2.11 | HTTP gateway (SSE with `idx` as event id, `Last-Event-ID` → `have`) + `/status` (workers, cache nodes, request→worker) + kill endpoints | John | 1.4, 1.8 | `curl` streams tokens and resumes after a disconnect |
| 2.12 | Demo v0 **on the mock model**: Python chat UI over the gateway, word-list text, shared "document" prefix, status panel | John | 2.11; the resume-from-cache story needs 2.4 | Kill a worker mid-answer and the answer continues with no repeated or missing word |
| 2.13a | Core benchmarks: throughput vs workers {1, 2, 4, 8}; failover latency split into detection / reassign / cache fetch / prefill | John | 1.11; the fetch/prefill split needs 2.4 | CSV with numbers |
| 2.13b | Core benchmarks: TTFT cold vs cached prefix (256 / 1024); checkpoint interval k ∈ {B, 2B, 4B, 8B, ∞}, overhead vs recovery cost | Haresh | 1.11, 1.12 (mock costs), 2.4 | CSV with numbers |

**Haresh's Sprint 2 order** (GPT-2 comes after the mock path it plugs into):

| Days | Work |
|---|---|
| Tue 11/17 – Wed 11/18 | 2.1, 2.2 |
| Thu 11/19 – Fri 11/20 | 2.3, 2.4. **Fri check-in: resume from cache works on the mock model** |
| Sat 11/21 – Sun 11/22 | 2.5 GPT-2 integration |
| Mon 11/23 – Tue 11/24 | 2.9b, 2.13b (if 2.5 isn't done, fallback-ladder step 3) |

Optional benchmarks (stretch tier): the context length where fetching beats recomputing
(partly visible from the TTFT data), and hit rate vs cache capacity.

### Final (Nov 25 – Dec 4)

**Where we are (Sat 11/29).** Sprint 2 is merged on `main`. The GPT-2 demo with the cache
tier already works on `haresh/gpt2-demo` (not merged yet): a worker killed mid-answer
hands over and the resumed answer matches an uncrashed run. Everything else below is not
started unless its Status says so. **Feature freeze: end of Tue 12/2.** After that, only
fixes and demo practice.

#### Tasks

Each task has one owner, and only the owner edits its files. A blank Status means not
started; the owner updates their own row.

| ID | Task | Owner | Files (owner only) | Status | Due |
|---|---|---|---|---|---|
| F1 | GPT-2 demo with the cache tier: gateway `-model gpt2 -cache N`, app `--model gpt2` | Haresh; John reviews | `cmd/gateway/main.go`, `demo/app.py`, `demo/index.html`, `demo/README.md` | Done | Sat 11/29 |
| F2 | GPT-2 agreement rate with Ref: about 20 prompts, crashes at random indices, Batch resume; one number plus a CSV | Haresh | `internal/model/gpt2/agreement_test.go`, `bench/results/gpt2-agreement.csv` | Done: 40 of 40 cached resumes identical to Ref (and 40 of 40 without the cache) | Sun 11/30 |
| F3 | GPT-2 benchmark points: TTFT cold vs cached at 256 / 768 tokens; one GPT-2 failover | Haresh | `cmd/cachebench/`, `internal/bench/cachebench.go`, `bench/results/gpt2-*.csv` | Done, remeasured with F11: at 768 tokens the first token takes 757 ms cached, 1866 ms cold (medians of 16); a killed worker's pause is 1.7 to 1.8 s with checkpoints, 2.6 s without | Mon 12/1 |
| F4 | Demo polish: kill and restart buttons for cache nodes; each answer's TTFT and "loaded N tokens from cache" after a takeover | John | `internal/gateway/`, `demo/index.html`, `cmd/gateway/main.go` (only after F1 is merged) | Done: cache node buttons, time to first word, and tokens loaded per worker; `demo/app.py` also changed (proxy for the cache endpoints) | Mon 12/1 |
| F5 | Failover breakdown with the cache tier (detection, reassign, fetch, recompute) | John | `cmd/bench/main.go`, `internal/bench/failover.go`, `bench/results/failover-cache.csv` | Done: `bench/results/failover-cache.csv`, remeasured on 12/4 after F11 (1040-token context: 2.58 s without the cache, 1.22 s with it) | Mon 12/1 |
| F6 | Plots for your own benchmarks (John: 2.13a and F5; Haresh: 2.13b, F2, F3) | Each | `bench/plots/john_*.py` and `john-*.png`; `bench/plots/haresh_*.py` and `haresh-*.png` | John: done (`john-throughput.png`, `john-failover.png`). Haresh: done (`haresh-ttft.png`, `haresh-checkpoint.png`) | Mon 12/1 |
| F7 | `go test -race ./...` and a seed sweep on an Andrew Linux machine; fix failures in your own packages | Each | your own packages (below) | John: done on Linux (WSL), not an Andrew machine. Race run passes; stress seeds 1-1000 pass in two batches; cluster cross-tests pass at 100 seeds (needs `-timeout 30m`). Haresh: race run of the whole module passes on Linux (WSL), not an Andrew machine | Mon 12/1 |
| F8 | Correctness talking points. John: protocol, P2, P4, §2.5 client receipt, fencing, gateway. Haresh: cache tier, P3, P6, sloppy quorum, checkpoints, GPT-2 batch resume | Each | none (personal notes) | | Tue 12/2 |
| F10 | README for the final state: a concise overview of the key ideas, and instructions for running it: dependencies, toolchain, specific commands | Haresh; John sends text for his parts | `README.md`, `src/README.md`, `.gitignore` | Done, except John's text if any; build, demo (stand-in and GPT-2) and by-hand commands run on Windows, the race command on Linux (WSL); the GPT-2 setup (pip) command not rerun from scratch | Tue 12/2 |
| F11 | *If time:* faster cache lookups (ask one replica first, the rest after a short wait; fetch blocks ahead). Cut first | Haresh | `internal/cache/client.go` | Done: four blocks are fetched at once. Asking one replica first is left out | Tue 12/2 |

Not planned (stretch, after everything above): GPT-2 Sequential resume and cache-aware
routing (Haresh), primary-backup router (John).

#### Who edits what (so we never collide)

- **Haresh's code:** `internal/cache`, `internal/worker`, `internal/model` (with `mock` and
  `gpt2`), `sidecar/`, `internal/bench/load.go` and `cachebench.go`, `cmd/cachebench`,
  `cmd/worker`, `cmd/loadgen`, `cmd/cachenode`.
- **John's code:** `internal/router`, `internal/client`, `internal/gateway`,
  `internal/checker`, `internal/systest`, `internal/testkit`, `internal/transport`,
  `internal/wire`, `internal/proto`, `internal/bench/failover.go`, `cmd/bench`, `cmd/router`.
- **Gateway and demo:** Haresh's until F1 is merged (Sat 11/29), then John's. After that,
  Haresh sends GPT-2 changes there to John instead of editing them.
- **Shared files, one editor at a time:**
  - `README.md` and `src/README.md`: Haresh, on Tue 12/2 (F10).
  - `docs/implementation-plan.md`: each partner updates only their own Status cells;
    anything else goes through a PR.
  - `internal/cluster` and `internal/config`: used by both; change only through a PR the
    other partner reviews.
  - `bench/results/` and `bench/plots/`: new files only, named as in the task table.
- **Never edit the other partner's files.** If you need a change there, ask; they make it.
- **Branches and PRs:** one branch per task, `haresh/<task>` or `john/<task>`, cut from the
  latest `main`. One PR per task, reviewed by the other partner. Pull `main` and rerun
  `go test ./...` just before merging; merge with a merge commit; delete the branch after.

#### Schedule

| Day | Haresh | John | Together |
|---|---|---|---|
| Sat 11/29 | F1 PR; start F2 | Review and merge F1; start F5 | Agree on this section |
| Sun 11/30 | F2; F3 | F5; F4 (after F1 is merged) | |
| Mon 12/1 | F3, F6, F7 | F4, F6, F7 | Everything merged to `main` by night |
| Tue 12/2 | F10; F11 if time | | **Feature freeze.** First full demo dry run; Haresh records a backup video |
| Wed 12/3 | | | Mock interview: each explains the *other's* components; second dry run; fixes only |
| Thu 12/4 | | | Final check of `main`; buffer |

#### Demo plan

About five minutes, then the design deep dive. Both partners must be able to explain every
step; the split below is only who speaks first.

| Step | What we show | Drives | Explains |
|---|---|---|---|
| 1 | The idea in 30 seconds, with one diagram: client, router, workers, cache nodes | Haresh | Haresh |
| 2 | Ask a question on GPT-2; the answer streams; the status panel shows the serving worker | John | Haresh: GPT-2 behind the model interface |
| 3 | Ask a second question about the same document: the first token comes faster, loaded from the cache (F4 shows it) | John | Haresh: checkpoints and the cache |
| 4 | Kill the serving worker mid-answer: about 2 s pause, then it continues on another worker with every index in order, and the answer equals an uncrashed run | John | John: detection, epochs, fencing. Haresh: the takeover loading cached blocks |
| 5 | Kill a cache node, then a worker: it still recovers | John | Haresh: two copies plus a fallback node |
| 6 | Hand over: the checker and the 100-seed stress test are how we know it is correct under every failure, not just these | | Both |

Setup (Haresh: GPT-2 environment; John: gateway and UI):
- Present from one laptop with prebuilt binaries, and the GPT-2 environment offline
  (`HF_HUB_OFFLINE=1`) so no download can stall.
- Start 3 GPT-2 workers and 3 cache nodes; wait until the status panel shows all three alive.
- Warm up with one question before the interview: it loads the model and caches the document.
- A GPT-2 answer takes about 2.5 s, so kill within the first second or two, or start the
  workers with slower decoding for the demo.
- Backups: the stand-in-model demo, and the recorded video of a good GPT-2 run.
- Close other heavy programs: three GPT-2 processes use about 1.5 GB of memory.

### Cross-partner dependencies

These are the points where one partner waits on the other. The "Depends on" columns above
list every dependency. This table lists only the ones that cross owners, and what to land
first so the waiting partner can start early.

| Waiting task (owner) | Blocked on (owner) | What exactly is needed | Unblock early with |
|---|---|---|---|
| 1.7 worker (Haresh) | 1.2 transport (John) | `Conn` API: dial, send, recv, redial | John lands the `Conn` interface plus a no-fault passthrough first; the injector comes after |
| 1.7 "done" (Haresh) | 1.3 router (John) | Router accepts Heartbeat and Token; sends Assign, Ack, Fence | Haresh tests the worker against a scripted fake router in `worker/` tests |
| Worker resume from ctx (Haresh, Sat) | 1.5 failover (John) | Assign carries `committed` on reassignment | Fake router sends an Assign with a non-empty `committed` |
| 1.8 harness (Haresh) | 1.3, 1.4 (John) | `New(cfg, listener)` constructors and Close for router and client | Constructor signatures frozen in 1.0; the harness compiles against stubs |
| 1.9 checker (John) | 1.6 `Ref` (Haresh); trace events from 1.3, 1.4, 1.7 | `Ref(p, n)`; every component emitting the frozen trace events | Haresh lands `Ref` first (small); John tests the checker on hand-built traces |
| 1.10 John's tests | 1.7 crash hooks, 1.8 kill/restart (Haresh) | "Kill w1 at idx 37" and "crash during resume" from a test | Haresh lands harness kill/restart before the trace and partition helpers |
| 1.10 Haresh's tests | 1.2 injector, 1.4 reconnect, 1.5 FD/Fence (John) | Seeded faults on every link; client reconnect with `have`; false suspicion | John lands the injector before the router polish |
| 1.11 loadgen (Haresh) | 1.4 client (John) | `Generate` stream API | Freeze the client API in 1.0 |
| 2.3 checkpoint ack (Haresh) | Router `Checkpointed` hook (John) | Router records the last acked checkpoint and emits `checkpoint_ack` | Small; John lands it at the start of Sprint 2 |
| 2.6 harness extensions (John) | 2.1, 2.2 (Haresh); hook points in worker code | Cache node constructor and kill; cache client Puts going through the injector; "during checkpoint Put" and "during resume" hooks | Haresh exposes the hook points while writing 2.3 and 2.4 |
| 2.7 P3/P6 checker (John) | Trace events from 2.1–2.4 (Haresh) | `cache_put` (with hash and tokens), `cache_evict`, `cache_crash`, `checkpoint_ack`, `resume{L, reprefill}` | Freeze these event fields in 1.0; test the checker on hand-built traces |
| 2.8, 2.9 cache tests (John) | 2.1–2.4 (Haresh) | Working cache, checkpoint, and resume | Write the tests against the frozen interfaces; run them once 2.4 lands |
| 2.9b old-worker tests (Haresh) | 2.6 (John) | Hooks; per-link delay; old worker Putting blocks | Variants (a)–(c) need only the Sprint 1 injector |
| 2.12 demo resume story, 2.13a failover breakdown (John) | 2.4 (Haresh) | Resume from cache and the `resume` trace event | Both work on no-cache failover until 2.4 lands |
| 2.13b, mock cost calibration (Haresh) | 1.12 spike (Haresh) | Measured GPT-2 ms/token | Placeholder costs until 1.12 reports |
| Final GPT-2 demo (Haresh) | 2.11, 2.12 gateway and UI (John) | Gateway takes token IDs; the demo tokenizes with the GPT-2 tokenizer | Gateway is model-agnostic (§3 item 1) |

**Sprint 2 critical path:** 2.1 → 2.2 → 2.3 → 2.4, all Haresh's. It gates 2.5, 2.7–2.9,
2.12's resume story, 2.13b, and the cache side of 2.13a. The Fri 11/20 check-in looks at it.

---

## 5. Test map (spec property → tests → owner)

All correctness tests run on the mock model, so P1 is checked exactly against Ref. GPT-2
runs measure how often the output agrees with Ref.

| Property / case | Tests | Written by | Sprint |
|---|---|---|---|
| P1 output equivalence | Every test compares the app stream to `Ref` | checker: John | 1 |
| P2 exactly-once, in order | High drop/dup/delay/reorder on every link; forced reconnects; duplicate Generate | Haresh | 1 |
| P2 client receipt (§2.5, TA) | Drop ClientAcks at a high rate; kill the client connection right after a burst of Delivers; partition the client until the request finishes, then reconnect; two concurrent Generates for one reqID (each stream passes P2 and equals Ref, from one generation); gateway SSE reconnect with `Last-Event-ID` | Haresh (gateway case: John) | 1 (SSE: 2) |
| P3 cache safety | Truncated-hash collisions; corrupted payload; wrong-parent block | John | 2 |
| P4 fencing: old worker keeps sending (TA) | **(a)** False suspicion: partition a live worker until it is declared dead, heal while it is still sending. **(b)** Stale tokens in flight: long injected delay on the old worker's link, so old-epoch Tokens arrive *after* new-epoch ones, including indices the new worker hasn't reached yet. They must be dropped even though their values are correct. **(c)** Old-epoch Heartbeat/`Checkpointed` messages are ignored and answered with Fence. **(d)** The old worker keeps Putting blocks and the cache stays correct. Every variant checks restated P4 (§3 item 14): no token is committed under an epoch lower than the request's current epoch at commit time. It also checks that the old worker stops within a bound after it receives Fence. | Haresh | 1 (a), 2 (b–d) |
| P5 liveness | Random worker crashes, including during another worker's resume; every request finishes within a timeout | John | 1 |
| P6 bounded recompute | Crash after an acked checkpoint; crash with a Put in flight; kill one replica; force eviction | John | 2 |
| Partial replication (TA) | Blackhole the Put on two of the three candidates of one block in checkpoint c, so only one confirms (and separately: kill those nodes mid-Put; drop only their PutResps so the retry path runs). Also blackhole just *one* candidate and check that the checkpoint **is** acked through the fallback node. Check that `Checkpointed(c)` is never sent, the router's last acked checkpoint stays at c − 1, a crash then resumes correctly (P1–P5), and P6 is judged against c − 1 | John | 2 |
| Both copies unavailable (TA) | Kill every node holding block j of the acked checkpoint; evict j on all of them; delay all of them past the Get timeout; kill every cache node. Check that `LookupLongest` returns ≤ j·B even though later blocks exist, the resume recomputes from there, P1–P5 hold, the checker marks P6 as not claimed, and resume time stays bounded by one Get timeout | John | 2 |
| Stress | Many concurrent requests × combined faults × ≥ 100 seeds | Both | 2 |
| GPT-2 resume | Spike round-trip check (1.12); one crash-and-resume run (2.5); agreement rate with Ref over a prompt set, Batch resume (Final) | Haresh | 1, 2, Final |

Run `go test -race ./...` on every PR. A GitHub Actions workflow with a seed sweep is cheap
if Actions is enabled on the course org; otherwise run it locally before requesting review.

---

## 6. Process

- **Branches and PRs:** one branch per task (`john/router-fd`, `haresh/cache-ring`); the
  other partner reviews every PR, as the proposal promises. Small PRs, merged daily.
- **Commits under your own name.**
- **Weekly sync** (design, integration, debugging), plus a short integration check-in on
  Fri 11/13 and Fri 11/20. At the 11/20 check-in, look at GPT-2: if 2.1–2.4 aren't green
  yet, decide which fallback-ladder step to take.

## 7. Risks

| Risk | Mitigation |
|---|---|
| GPT-2 integration becomes a time sink (TA feedback) | The "GPT-2 rules" in §4: isolated behind `Session`, a Sprint 1 spike for the hard part (KV export and reload), ordered after the mock path, Batch resume only, and a fallback ladder that trims GPT-2 scope instead of dropping it |
| GPT-2 isn't ready by demo day | Demo v0 already runs on the mock model with readable word-list output, so the demo always works. GPT-2 is switched in with the worker's `-model` flag. |
| Sprint 2 is heavy for both partners | Demo v0 moved to John to make room for GPT-2. The Fri 11/20 check-in decides any fallback step early. |
| Flaky randomized tests from timing | Faults derived from `(seed, link, seq)`; generous liveness timeouts; P1–P4 checks never depend on timing |
| Benchmarks on the mock model look artificial | Mock per-token costs come from the measured GPT-2 numbers (1.12), with 1.2 MB blocks, and the write-up states them. GPT-2 points at 256 / 768 tokens back them up. |
| 1.2 MB blocks × 2 replicas fill memory | Byte-capacity LRU per node; 1 KB mock blocks in tests |
| Router is a single point of failure | Out of scope per the proposal; primary-backup is a stretch goal |
