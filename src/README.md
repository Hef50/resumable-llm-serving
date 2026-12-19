# src

Go module `p3`. The project overview, layout and commands are in the
[main README](../README.md). The interfaces between the components are described in
[docs/implementation-plan.md §2](../docs/implementation-plan.md), and each package's doc
comment states the behavior the other components rely on.

Who wrote what (task numbers refer to the implementation plan):

| Package | What | Task / owner |
|---|---|---|
| `internal/proto` | Message structs and the hand-written codec | 1.0 both; codec 1.1 John |
| `internal/wire` | Framing with CRC32 | 1.1 John |
| `internal/transport` | TCP connections, fault injector, in-memory `Pipe` | 1.2 John |
| `internal/config`, `internal/trace`, `internal/model` | Shared settings, event log, model interface and `Ref` | 1.0 both |
| `internal/model/mock` | Deterministic stand-in model, word list | 1.6 Haresh |
| `internal/model/gpt2`, `sidecar/` | GPT-2 adapter and Python sidecar; KV export/reload experiment | 1.12, 2.5 Haresh |
| `internal/cache` | Chain hash and block format; ring, node, client | 1.6, 2.1–2.2 Haresh |
| `internal/router` | Request table, accepted-token log, failure detection, fencing, readers | 1.3, 1.5 John |
| `internal/client` | Client library, reconnect and resume | 1.4 John |
| `internal/worker` | Worker, crash hooks, checkpoints, resume from cache | 1.7, 2.3–2.4 Haresh |
| `internal/cluster` | In-process harness (1.8, Haresh; cache faults 2.6, John) and its failure tests (1.10, 2.9b, Haresh) | both |
| `internal/checker` | P1–P6 over the event log | 1.9, 2.7 John |
| `internal/testkit` | Stand-in worker, model and cache tier | John |
| `internal/systest` | Worker-crash tests (1.10), cache-fault tests (2.8, 2.9), combined-fault stress (2.10) | John |
| `internal/gateway`, `demo/` | HTTP/SSE gateway and the chat demo | 2.11, 2.12, F4 John; GPT-2 mode F1 Haresh |
| `internal/bench` | Load generator and metrics (1.11, Haresh); failover timeline (2.13a, John); cache benchmarks (2.13b, Haresh) | both |
| `cmd/*` | Thin mains: `router`, `worker`, `cachenode`, `gateway`, `loadgen`, `bench`, `cachebench` | per binary |
| `bench/results/`, `bench/plots/` | Benchmark CSVs; the plots and the scripts that draw them (F6) | `john_*` John, `haresh_*` Haresh |
