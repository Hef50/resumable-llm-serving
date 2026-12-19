# Demo: chat about a document, with workers and cache nodes you can kill

A small web page asks questions about one long document. Each answer streams word
by word from a worker. If you kill that worker in the middle of an answer, the router
gives the request to another worker. That worker loads the document and the answer
so far from the cache tier instead of recomputing them, and the answer continues at
the next word.

```
browser --EventSource--> demo/app.py --HTTP/SSE--> gateway --> router --> workers <--> cache nodes
```

- `app.py`: Python 3 standard library only. It serves the page, tokenizes, and
  proxies to the gateway.
- `index.html`: the page (plain JS and CSS, no external files).
- `document.txt`: the shared document. Every prompt is `document ‖ question`, so all
  requests share the same long prefix.

The default model is the mock, so an answer is a fixed series of made-up words
(`beas foon fain ...`), the same every time for the same question. That is what makes
the demo checkable: a repeated or missing word after a crash would show. The same
demo also runs on GPT-2 (below).

## Run

From `src/`, in two terminals:

```
# Terminal 1: build, then start the gateway. It runs the router and 3 cache nodes
# in the same process and starts 3 workers as separate OS processes.
go build -o ../bin/ ./cmd/worker ./cmd/gateway
../bin/gateway -workers 3 -cache 3 -worker-bin ../bin/worker -decode 60ms

# Terminal 2: the demo app (python instead of python3 on Windows).
python3 demo/app.py
```

Open http://127.0.0.1:8000.

Ports: router 7000 (`-router-listen`), gateway 8080 (`-listen`), demo 8000
(`--listen`; `--gateway` if the gateway is somewhere else). `-decode 60ms` makes a
120-word answer take about 7 seconds, which leaves time to click. The default is
30ms. `-cache 3` starts the cache tier; without it the workers recompute everything
(see Limits). Ctrl-C in terminal 1 stops the gateway, the router, the cache nodes and
the workers.

## Run on GPT-2, with the cache tier

Needs a Python with the packages in `sidecar/requirements.txt` (below, `$PY`). From
`src/`:

```
# Terminal 1: 3 GPT-2 workers (each starts its own sidecar) and 3 cache nodes.
../bin/gateway -model gpt2 -workers 3 -cache 3 -worker-bin ../bin/worker -python $PY

# Terminal 2: the app, with GPT-2's tokenizer.
$PY demo/app.py --model gpt2
```

Each worker takes a few seconds to load GPT-2 before it registers. The prompt is
the document (cut to about 700 GPT-2 tokens, at a sentence end), then
`Question: ...` and `Answer:`, and an answer is up to 80 tokens. The first question
stores the document's blocks in the cache. When you kill the serving worker, the new
one loads them from the cache and recomputes only the rest, so the pause is about
2 seconds, and the answer is the same as without the crash. Every answer also stops
for about a second after its first token, and once more after the first token of a
takeover: that is the worker's first checkpoint, which sends the document's blocks
to the cache nodes before it decodes further. GPT-2 small decodes greedily, so its
answers are real English but often repeat themselves.

## Fault-tolerance demo

1. **Ask.** Press Ask with the question that is already in the box ("What happened
   in the winter of the great fog?"). Its answer is 120 words long. Words appear
   one at a time, and the Cluster panel marks one worker as "serving this answer,
   epoch 1". A line under the answer says what that worker took from the cache. For
   the first question it is "nothing in the cache, computed all 701 tokens".
2. **Kill the serving worker mid-answer.** Click Kill on that worker. The gateway
   sends SIGKILL to the worker process. The answer stops. About a second later the
   router declares the worker dead (the panel shows it as dead) and assigns the
   request to another worker under epoch 2.
3. **Watch it continue.** After a pause of about 1 second the answer goes on from
   the next word. A yellow "continued on wN" mark shows the place, and a note below
   the answer gives the word number and the length of the pause. The cache line gets
   a second entry, for example "w2 took over (epoch 2): loaded 736 of 741 tokens
   from the cache in 8 ms, recomputed 5". The line under the answer says "indices 1
   to 120 in order, none repeated or missing"; the page checks every word's index
   and would print ORDER ERROR in red otherwise. Ask the same question again without
   killing anything to see that the words are the same.
4. **Restart the worker.** Click Restart on the dead worker. It comes back as a new
   process with a new incarnation and takes requests again.
5. **Kill a cache node.** Click Kill on one of the three cache nodes and repeat
   steps 1 to 3. The answer still continues after about 1 second, because every
   block is stored on two nodes. Restart brings the node back empty.

The pause in step 3 is almost all detection: the router declares a worker dead when
it has had no heartbeat from it for 1 s (the failure timeout). The new worker then
loads the document and the words already committed from the cache in a few
milliseconds and recomputes only the tokens after the last full 16-token block.
Without `-cache` it recomputes all of them at about 2 ms per token, and the pause is
about 2.4 s. The first word of an answer shows the same difference: about 1.4 s for
the first question, when the document is not in the cache yet, and under 0.1 s for
every question after it.

The same thing without a browser:

```
curl -N 'http://127.0.0.1:8000/chat?req=demo1&q=What+is+the+relay%3F'
curl -s http://127.0.0.1:8000/api/status                  # which worker serves demo1
curl -s -X POST http://127.0.0.1:8000/api/workers/w1/kill
curl -s -X POST http://127.0.0.1:8000/api/workers/w1/restart
```

## How it works

- **Tokens.** The Go side only sees token IDs. `app.py` gets the mock's 512-word
  list from the gateway's `/vocab`. A word in the list is its index; any other word
  is `crc32(word) % 511`. Token 511 is the model's EOS, so it never appears in a
  prompt. The answer's tokens are turned back into words with the same list.
- **Resume after a dropped connection.** Each SSE event's id is the token index.
  When the browser's `EventSource` loses its connection it reconnects by itself and
  sends `Last-Event-ID`. `app.py` passes the header on, and the gateway calls
  `Generate` with `Have` set to it, so the stream continues at the next index (plan
  §2.5). To see it, stop `app.py` in the middle of an answer and start it again:
  the answer continues, and the index check still passes.
- **Failover note.** The page polls `/api/status` every 500 ms. When the request's
  epoch changes, it marks where the answer continued and on which worker.
- **Cache lines.** Under each answer the page shows the time to the first word, and
  for each worker that served it how many tokens it loaded from the cache and how
  many it recomputed. The gateway reads this from the workers' traces. Ask a second
  question to see the document come from the cache; kill the serving worker to see
  what the takeover loaded.

Endpoints of `app.py`:

| Endpoint | What |
|---|---|
| `GET /` | the page |
| `GET /chat?req=<id>&q=<question>` | SSE; each event has `id: <idx>` and `data: {"idx","word","final"}`; a refused request is one `reject` event |
| `GET /api/status` | the gateway's `/status` |
| `GET /api/info` | `{"model": "mock"}` or `{"model": "gpt2"}`: the model the app was started with |
| `POST /api/workers/<id>/kill`, `.../restart` | the gateway's worker endpoints |
| `POST /api/cache/<id>/kill`, `.../restart` | the gateway's cache node endpoints (with `-cache N`); a restarted node is empty |
| `GET /document.txt` | the shared document |

## Limits

- Every answer has exactly 120 tokens: the gateway starts its workers with `-eos -1`,
  so the mock never ends an answer early. Answers depend on the exact document
  text, so editing `document.txt` changes every answer.
- Without `-cache N` the workers have no cache tier: every question and every
  takeover recomputes the whole context.
- The cache nodes run inside the gateway process. The page can kill and restart
  them, but they are not separate OS processes as the workers are.
- One question at a time in the page.
- If the gateway itself is killed with SIGKILL, its worker processes keep running
  and must be stopped by hand (`pkill -x worker`, or `taskkill /f /im worker.exe` on
  Windows). SIGINT and SIGTERM stop them.
