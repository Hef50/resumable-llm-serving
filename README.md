# Resumable LLM Serving with a Distributed KV Cache

Built by John Oh (@johnyojohn) and Haresh Muralidharan (@Hef50) for CMU 15-440 Distributed Systems, Fall 2026, and shared with course staff permission.

A cluster that serves language-model text generation so that an answer that is halfway
generated survives the crash of the machine generating it. The user sees a short pause,
then the answer continues with no repeated, missing or changed tokens.

This README has, in order: an [overview](#overview) of the project, the
[setup](#setup), and how to run the [tests](#tests), the [demo](#demo) and the
[benchmarks](#benchmarks). The [repository layout](#repository-layout) is at the end.

## Overview

```
client <--> router <--> workers (each runs the model) <--> cache nodes
```

A client sends a prompt to the router. The router gives the request to a worker, which
generates tokens one at a time and sends them back through the router. While it generates,
the worker saves the model's intermediate state (its KV cache) on the cache nodes. If the
worker crashes, the router gives the request to another worker, which loads that state
and continues at the next token.

### Key ideas

- **One router owns the truth.** It assigns each request to a worker and keeps an
  append-only log of the tokens it has accepted. Clients only ever see tokens from that log.
- **Epochs fence old workers.** When a worker misses heartbeats, the router reassigns its
  requests under a new epoch and accepts a token only if it carries the current epoch and
  the next index. A worker that was only slow cannot add to the answer.
- **The client is the authority on what it received.** After a dropped connection it
  reconnects and resends its request with the last index it has, and the router resends
  from the next one. Requests are idempotent by ID.
- **Workers checkpoint model state in blocks.** After the first token and then every 32
  tokens, a worker stores its KV cache in 16-token blocks on two cache nodes, chosen by
  consistent hashing, with a third node as a fallback (a sloppy quorum).
- **Blocks are named by their content.** A block's name is a hash of every token before it,
  and its header carries its parent's hash and its tokens. Blocks never change, so a
  lookup can verify it got exactly the right block.
- **A takeover loads, then recomputes the rest.** The new worker fetches the longest
  verified prefix of its context from the cache and recomputes only the remaining tokens,
  at most one checkpoint interval plus one block.
- **Correctness is checked, not assumed.** Workers run a deterministic stand-in model in
  tests, so every answer can be compared exactly with a failure-free run. A fault
  injector drops, duplicates, delays and reorders messages, and a checker verifies the
  properties below over the event log of the tests. GPT-2 runs behind the same model
  interface.

### Guarantees

| | Property |
|---|---|
| P1 | The output equals a failure-free greedy run of the same model (exact on the stand-in model; on GPT-2 it is measured: 40 of 40 answers resumed from the cache were identical) |
| P2 | The application sees every token exactly once, in order |
| P3 | Every block a lookup returns belongs to that token prefix |
| P4 | Once epoch e+1 is assigned, the router accepts no token sent under epoch e or earlier |
| P5 | With the router and one worker alive, every request finishes |
| P6 | If an acknowledged checkpoint's blocks stay available, a takeover recomputes at most the tokens since it plus one block (at most k + B) |

Failure model: links may drop, delay, duplicate or reorder messages, and connections may
break; workers and cache nodes crash (fail-stop) and restart empty; the router does not
crash. Safety (P1 to P4) never depends on timing.

### Results

Medians from our runs (the files are in `src/bench/results/`; [Benchmarks](#benchmarks)
says how to reproduce them). "Stand-in" is the stand-in model with GPT-2's measured
cost per token.

| Question | Result |
|---|---|
| Does throughput grow with workers? | 30, 60, 120 and 239 tokens/s with 1, 2, 4 and 8 workers (stand-in) |
| How long is the pause after a worker crash, with a 1024-token prompt? | 2.6 s without the cache, 1.2 s with it; 0.8 to 1.0 s of either is detecting the crash (stand-in) |
| What does a cached 768-token prefix save before the first token? | 1.87 s down to 0.76 s on GPT-2; 1.33 s down to 0.30 s on the stand-in |
| What do checkpoints cost and save? | On the stand-in, about 13% of throughput (26 instead of 30 tokens/s); the pause after a crash with a 600-token prompt drops from 2.1 s to 1.3 s. On GPT-2 the pause drops from 2.6 s to 1.7 s |

![Failover time by phase](src/bench/plots/john-failover.png)
![Time to first token with a cached prefix](src/bench/plots/haresh-ttft.png)

## Setup

- **Go 1.27.1** or newer. The module (`src/go.mod`) uses only the standard library, so there
  is nothing else to install for the system, its tests or its benchmarks.
- **Python 3.10 or newer** for the demo's web app (standard library only on the stand-in
  model) and for the tests of the GPT-2 adapter, which run a fake model in Python and
  are skipped if there is no Python.
- **For GPT-2 only:** the pinned CPU packages in `src/sidecar/requirements.txt`
  (`torch==2.15.0`, `transformers==5.24.0`; about 1 GB installed). The first run
  downloads the GPT-2 weights (about 550 MB) from Hugging Face; after that, set
  `HF_HUB_OFFLINE=1` to stay offline.
- **For the plots only:** matplotlib (`pip install matplotlib`).
- **For `go test -race` only:** a C compiler with cgo enabled (included on Linux and macOS;
  on Windows, MinGW-w64 and `CGO_ENABLED=1`).

The commands below are for a bash shell (Linux, macOS, or Git Bash on Windows, where we
developed and tested) and run from `src/`. Build first:

```
cd src
go build ./... && go vet ./...
go build -o ../bin/ ./cmd/...        # the binaries the demo and the manual run use
```

GPT-2 is optional. The GPT-2 test, demo and benchmark below need this one-time setup:

```
python -m venv ../.venv-gpt2
../.venv-gpt2/bin/pip install -r sidecar/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

On Windows the environment's programs are in `../.venv-gpt2/Scripts/` instead of
`../.venv-gpt2/bin/`: use `../.venv-gpt2/Scripts/pip` and `../.venv-gpt2/Scripts/python.exe`
wherever a command below has `../.venv-gpt2/bin/pip` or `../.venv-gpt2/bin/python`.

## Tests

No setup is needed beyond Go: every test starts its own router, workers and cache nodes
inside the test process, on free localhost ports.

```
go test ./...                                                # all tests, including 100 stress seeds (about 2 minutes)
go test -tags collide ./internal/cache/ ./internal/systest/  # forced block-name collisions (P3)
go test -race ./...                                          # needs cgo
```

- Unit tests sit next to the code they test. The system tests are in
  `internal/cluster` (the real router, workers and cache nodes over TCP with injected
  faults) and `internal/systest` (crashes at chosen points, cache faults, and a stress
  test that combines them); see [Repository layout](#repository-layout).
- The system tests run the checker (`internal/checker`) over the event log of each run.
- More seeds: `go test ./internal/systest/ -run TestCombinedFaults -stress-seeds 500` and
  `go test ./internal/cluster/ -seeds 50`. A failure prints its seed.

**Real GPT-2 through a crash and resume** (after the GPT-2 setup above). The path must be
absolute, because Go runs a test in its package's directory:

```
P3_GPT2_PYTHON="$PWD/../.venv-gpt2/bin/python" go test -run TestRealGPT2CrashAndResume -v ./internal/model/gpt2/
```

With the same variable, `-run TestGPT2Agreement -timeout 60m` measures how often a resumed
GPT-2 answer equals the failure-free one (about 5 minutes). Adding
`-agreement-csv <absolute path>` after the package path keeps the rows; ours are in
`src/bench/results/gpt2-agreement.csv`.

## Demo

A chat about a document in the browser, with buttons to kill and restart workers and
cache nodes. Two terminals, both in `src/`, after the build in [Setup](#setup):

```
../bin/gateway -workers 3 -cache 3 -decode 60ms -worker-bin ../bin/worker   # terminal 1: router, gateway, 3 cache nodes, 3 worker processes
python demo/app.py                                                         # terminal 2: the web page
```

Then open http://127.0.0.1:8000 and:

1. Ask a question. The answer streams word by word (the stand-in model's words are made
   up; `-decode 60ms` makes an answer last about 7 seconds).
2. Ask again and press **Kill** on the worker that is serving it. After about a second
   the answer continues on another worker, with no word repeated or missing, and the page
   shows how many tokens the new worker loaded from the cache.
3. Press **Restart** on the dead worker. Kill a cache node as well: answers still resume,
   because every block has two copies.

The ports are 7000 (router), 8080 (gateway) and 8000 (web page). Ctrl-C in terminal 1
stops everything. `src/demo/README.md` has the full script and the HTTP endpoints.

**The demo on GPT-2** (after the GPT-2 setup above):

```
../bin/gateway -model gpt2 -workers 3 -cache 3 -worker-bin ../bin/worker -python ../.venv-gpt2/bin/python   # terminal 1
../.venv-gpt2/bin/python demo/app.py --model gpt2                                                           # terminal 2
```

Wait until the page shows all three workers alive: each takes a few seconds to load GPT-2.
An answer is up to 80 tokens and takes about 5 seconds, so press Kill soon after it starts.

**The whole system by hand,** one process per terminal, from `src/`:

```
../bin/router
../bin/cachenode -id cache0 -listen 127.0.0.1:7100
../bin/cachenode -id cache1 -listen 127.0.0.1:7101
../bin/cachenode -id cache2 -listen 127.0.0.1:7102
../bin/worker -id w1 -decode 30ms -cache cache0=127.0.0.1:7100,cache1=127.0.0.1:7101,cache2=127.0.0.1:7102
../bin/worker -id w2 -decode 30ms -cache cache0=127.0.0.1:7100,cache1=127.0.0.1:7101,cache2=127.0.0.1:7102
../bin/loadgen -router 127.0.0.1:7000 -requests 16 -max-tokens 64
```

`-decode 30ms` makes the stand-in model as slow as GPT-2, so the run takes several seconds:
stop a worker with Ctrl-C while `loadgen` runs, and its requests move to the other worker.
A GPT-2 worker adds `-model gpt2 -python <python with the packages above>`; start the router
with `-max-context 1024` for GPT-2. Every binary lists its flags with `-h`.

## Benchmarks

No setup is needed beyond Go: each benchmark starts a whole cluster in its own process,
prints its results, and writes CSV when given a file. By default the workers run the
stand-in model with GPT-2's measured cost per token, so GPT-2 does not have to be
installed. From `src/`:

```
go run ./cmd/bench throughput      # throughput for 1, 2, 4 and 8 workers (about 2 minutes)
go run ./cmd/bench failover        # pause after a worker crash, by phase (about 1 minute)
go run ./cmd/cachebench            # time to first token with a cached prefix; checkpoint interval (about 5 minutes)
go run ./cmd/loadgen               # a configurable load on an in-process cluster (under 1 minute)
```

The files in `src/bench/results/` come from these commands:

| File | Command |
|---|---|
| `throughput.csv` | `go run ./cmd/bench throughput -workers 1,2,4,8 -csv bench/results/throughput.csv` |
| `failover-cache.csv` | `go run ./cmd/bench failover -cache 0,3 -csv bench/results/failover-cache.csv` |
| `cache-ttft.csv` | `go run ./cmd/cachebench -exp ttft -prefixes 256,512,768,1024 -trials 10 -csv-ttft bench/results/cache-ttft.csv` |
| `cache-k.csv` | `go run ./cmd/cachebench -exp k -prompt 600 -csv-k bench/results/cache-k.csv` |
| `gpt2-ttft.csv` | `go run ./cmd/cachebench -model gpt2 -python ../.venv-gpt2/bin/python -exp ttft -prefixes 256,512,768 -trials 4 -csv-ttft <file>`, four times with different `-seed` values, joined into one file |
| `gpt2-k.csv` | `go run ./cmd/cachebench -model gpt2 -python ../.venv-gpt2/bin/python -exp k -prompt 600 -csv-k bench/results/gpt2-k.csv` |
| `gpt2-agreement.csv` | the `TestGPT2Agreement` run in [Tests](#tests) |

The plots in `src/bench/plots/` are drawn from those files, from `src/`:

```
python bench/plots/john_throughput.py
python bench/plots/john_failover.py
python bench/plots/haresh_ttft.py
python bench/plots/haresh_checkpoint.py
```

## Repository layout

All code is under `src/`, a single Go module (`p3`). Documentation is under `docs/`.

**The distributed system**

| Path | What |
|---|---|
| `src/internal/router` | Request table, accepted-token log, worker registry and heartbeat failure detection, epochs and fencing, reader cursors |
| `src/internal/worker` | Runs requests: resume from cache, decode, retransmit, flow control, checkpoints, crash hooks |
| `src/internal/cache` | Chain hashes and the block format (`block.go`), consistent-hash ring (`ring.go`), cache node (`node.go`), sloppy-quorum client with verified lookups (`client.go`) |
| `src/internal/client` | Client library: reconnect and resume a stream from the last token received |
| `src/internal/transport`, `wire`, `proto` | TCP connections with a fault injector, CRC-checked framing, message types and codec |
| `src/internal/model` | The model interface and `Ref`; `mock/` is the deterministic stand-in, `gpt2/` the GPT-2 adapter |
| `src/sidecar` | GPT-2 in Python (`gpt2_server.py`), started by each GPT-2 worker; `spike_kv_roundtrip.py` is the KV export/reload experiment |
| `src/internal/config`, `trace` | Shared settings, and the event log every component writes |
| `src/cmd/router`, `worker`, `cachenode` | The binaries: thin wrappers around the packages above |

**Tests.** Unit tests sit next to the code they test (`*_test.go`). The system-level tests:

| Path | What |
|---|---|
| `src/internal/checker` | Checks P1 to P6 over the event log |
| `src/internal/cluster` | Router, workers, cache nodes and clients in one process over real TCP with fault injection; tests of message faults, client reconnects, false suspicion, an old worker that keeps sending, and resume from cache |
| `src/internal/systest` | Worker-crash tests, cache-fault tests (dead, slow, evicted and partially replicated blocks; name collisions), and the combined-fault stress test over 100 seeds |
| `src/internal/testkit` | A stand-in worker and cache tier, so the cache-fault tests also run without the real ones |

**Demo, benchmarks and documents**

| Path | What |
|---|---|
| `src/demo`, `src/internal/gateway`, `src/cmd/gateway` | Chat demo in the browser over an HTTP/SSE gateway, with buttons to kill and restart workers and cache nodes |
| `src/internal/bench`, `src/cmd/loadgen`, `src/cmd/bench`, `src/cmd/cachebench` | Load generator, metrics, and the throughput, failover and cache benchmarks |
| `src/bench/results`, `src/bench/plots` | Benchmark results (CSV), and the plots with the scripts that draw them |
| `docs/` | Implementation plan |
