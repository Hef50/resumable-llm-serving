"""GPT-2 sidecar (task 2.5, Haresh): serves GPT-2 to one Go worker.

The Go adapter (internal/model/gpt2) starts it as a child process; nobody runs it by
hand:

    python -u gpt2_server.py --port 0 [--threads 4] [--fake [--fake-payload 1024]]

It listens on 127.0.0.1, prints "PORT <n>" on stdout once the model is loaded, then
serves one connection. It exits when that connection closes or when stdin closes
(the worker that started it died), so a sidecar never outlives its worker.

Protocol. All integers are little-endian. Requests are answered in order.
  request  = u32 len | u8 op | body           (len counts op + body)
  response = u32 len | u8 status | body       (status 0 = ok, 1 = error: body is a UTF-8 message)
  op 1 INFO    body: -                                        -> u32 eos | u32 max_context | model ID (UTF-8, rest)
  op 2 OPEN    body: -                                        -> u32 session
  op 3 LOAD    body: u32 session | u32 n | n x i32 tokens | u32 m | m x (u32 len | payload)   -> -
  op 4 EXTEND  body: u32 session | u32 n | n x i32 tokens     -> i32 greedy next token
  op 5 EXPORT  body: u32 session | u32 block                  -> payload bytes
  op 6 CLOSE   body: u32 session                              -> -
A payload is one 16-token block of KV: raw fp32 [12 layers][K,V][12 heads][16 tokens][64]
= 1,179,648 bytes. The Go side owns block headers and verification; this process only
ever sees raw payloads.

--fake runs a torch-free stand-in with the same protocol (next token and payloads are
hashes of the token prefix), so the Go side can be tested where torch is not installed.
"""
import argparse
import hashlib
import itertools
import os
import socket
import struct
import sys
import threading

B = 16  # block size in tokens (config.B)


class Fake:
    """Deterministic stand-in: the next token and each block's payload are hashes of the
    token prefix, so Load + re-prefill gives exactly what a full prefill gives."""

    def __init__(self, payload):
        self.vocab, self.eos, self.max_context = 50257, 50256, 1024
        self.payload = payload
        self.id = f"gpt2-fake/kv{payload}"

    def open(self):
        """A new session: just its tokens."""
        return {"toks": []}

    def _next(self, toks):
        """The next token after toks: a hash of all of them."""
        d = hashlib.sha256(struct.pack(f"<{len(toks)}i", *toks)).digest()
        return int.from_bytes(d[:8], "little") % (self.vocab - 1)  # never EOS

    def _block(self, toks, i):
        """The payload of block i: a hash of every token up to the block's end."""
        n = (i + 1) * B
        return hashlib.shake_256(struct.pack(f"<{n}i", *toks[:n])).digest(self.payload)

    def load(self, s, toks, payloads):
        """Installs toks after checking each payload against them."""
        for i, p in enumerate(payloads):
            if p != self._block(toks, i):
                raise ValueError(f"payload of block {i} does not match its tokens")
        s["toks"] = list(toks)

    def extend(self, s, toks):
        """Appends toks and returns the next token."""
        s["toks"].extend(toks)
        return self._next(s["toks"])

    def export(self, s, i):
        """The payload of block i of the session's context."""
        return self._block(s["toks"], i)


class GPT2:
    """GPT-2 small on the CPU, fp32, greedy, with the thread count fixed (plan §3 item 7)."""

    def __init__(self, threads):
        import torch
        import transformers
        from transformers import DynamicCache, GPT2LMHeadModel

        torch.set_num_threads(threads)
        self.torch, self.DynamicCache = torch, DynamicCache
        self.model = GPT2LMHeadModel.from_pretrained("gpt2").float().eval()
        cfg = self.model.config
        self.layers, self.heads, self.head_dim = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head
        self.eos, self.max_context = cfg.eos_token_id, cfg.n_positions
        # Everything that changes the numbers goes into the ID, so blocks from another
        # setup never share a chain hash with these.
        self.id = f"gpt2/fp32/threads{threads}/torch{torch.__version__}/transformers{transformers.__version__}"

    def open(self):
        """A new session: its tokens and its KV cache (None until the first forward pass)."""
        return {"toks": [], "cache": None}

    def _layer_kv(self, cache, layer):
        """(keys, values) of one layer, each [1, heads, seq, head_dim], across versions."""
        if hasattr(cache, "layers"):  # transformers >= 4.56
            return cache.layers[layer].keys, cache.layers[layer].values
        if hasattr(cache, "key_cache"):  # DynamicCache before 4.56
            return cache.key_cache[layer], cache.value_cache[layer]
        return cache[layer][0], cache[layer][1]  # legacy tuple of (k, v) pairs

    def _tensor(self, b):
        """One layer's keys (or values) for one block, from its raw bytes."""
        return self.torch.frombuffer(bytearray(b), dtype=self.torch.float32).view(1, self.heads, B, self.head_dim)

    def load(self, s, toks, payloads):
        """Rebuilds the session's KV cache from one payload per block, in block order."""
        per = self.heads * B * self.head_dim * 4  # bytes of one layer's K (or V) in one block
        for i, blob in enumerate(payloads):
            if len(blob) != self.layers * 2 * per:
                raise ValueError(f"payload of block {i} has {len(blob)} bytes, want {self.layers * 2 * per}")
        cache = self.DynamicCache()
        for layer in range(self.layers):
            off = layer * 2 * per
            ks = [self._tensor(blob[off:off + per]) for blob in payloads]
            vs = [self._tensor(blob[off + per:off + 2 * per]) for blob in payloads]
            cache.update(self.torch.cat(ks, dim=2), self.torch.cat(vs, dim=2), layer)
        s["cache"], s["toks"] = cache, list(toks)

    def extend(self, s, toks):
        """One forward pass over toks on top of the session's cache; returns the greedy next token."""
        torch = self.torch
        start = len(s["toks"])  # after a Load, the new tokens sit at positions L, L+1, ...
        with torch.no_grad():
            pos = torch.arange(start, start + len(toks)).unsqueeze(0)
            out = self.model(input_ids=torch.tensor([toks]), past_key_values=s["cache"],
                             position_ids=pos, use_cache=True)
        s["cache"] = out.past_key_values
        s["toks"].extend(toks)
        return int(out.logits[0, -1].argmax())

    def export(self, s, i):
        """Block i's KV as raw bytes: for each layer its keys, then its values."""
        parts = []
        for layer in range(self.layers):
            for t in self._layer_kv(s["cache"], layer):
                parts.append(t[0, :, i * B:(i + 1) * B, :].contiguous().numpy().tobytes())
        return b"".join(parts)


class Reader:
    """A cursor over a request body."""

    def __init__(self, data):
        self.data, self.off = data, 0

    def u32(self):
        (v,) = struct.unpack_from("<I", self.data, self.off)
        self.off += 4
        return v

    def i32s(self, n):
        v = list(struct.unpack_from(f"<{n}i", self.data, self.off))
        self.off += 4 * n
        return v

    def raw(self, n):
        v = bytes(self.data[self.off:self.off + n])
        self.off += n
        return v


def recv_exact(conn, n):
    """Reads exactly n bytes, or returns None if the connection closed first."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def handle(model, sessions, ids, op, r):
    """Runs one request and returns the response body."""
    if op == 1:  # INFO
        return struct.pack("<II", model.eos, model.max_context) + model.id.encode()
    if op == 2:  # OPEN
        sid = next(ids)
        sessions[sid] = model.open()
        return struct.pack("<I", sid)
    sid = r.u32()
    s = sessions[sid]  # an unknown session is a KeyError, which becomes an error response
    if op == 3:  # LOAD
        toks = r.i32s(r.u32())
        payloads = [r.raw(r.u32()) for _ in range(r.u32())]
        if len(toks) != len(payloads) * B:
            raise ValueError(f"{len(toks)} tokens for {len(payloads)} blocks")
        model.load(s, toks, payloads)
        return b""
    if op == 4:  # EXTEND
        return struct.pack("<i", model.extend(s, r.i32s(r.u32())))
    if op == 5:  # EXPORT
        i = r.u32()
        if (i + 1) * B > len(s["toks"]):
            raise ValueError(f"block {i} is not complete: {len(s['toks'])} tokens")
        return model.export(s, i)
    if op == 6:  # CLOSE
        del sessions[sid]
        return b""
    raise ValueError(f"unknown op {op}")


def serve(model, conn):
    """Answers requests on conn one at a time until the worker closes it."""
    sessions, ids = {}, itertools.count(1)
    while True:
        hdr = recv_exact(conn, 4)
        if hdr is None:
            return  # the worker hung up
        req = recv_exact(conn, struct.unpack("<I", hdr)[0])
        if not req:
            return
        try:
            status, body = 0, handle(model, sessions, ids, req[0], Reader(memoryview(req)[1:]))
        except Exception as e:  # report it; one bad request must not kill the sidecar
            status, body = 1, f"{type(e).__name__}: {e}".encode()
        conn.sendall(struct.pack("<IB", 1 + len(body), status) + body)


def exit_when_stdin_closes():
    """Ends the process when the worker that started it is gone."""
    sys.stdin.buffer.read()  # returns at EOF: the worker that started us is gone
    os._exit(0)


def main():
    """Loads the model, prints the port, and serves the worker's one connection."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-payload", type=int, default=1024)
    args = ap.parse_args()

    model = Fake(args.fake_payload) if args.fake else GPT2(args.threads)
    # Start watching stdin only once the model is loaded. On Windows, a thread blocked
    # reading the stdin pipe blocks other operations on that handle, and loading torch
    # and transformers performs some (it hung the real sidecar forever at startup).
    threading.Thread(target=exit_when_stdin_closes, daemon=True).start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"PORT {srv.getsockname()[1]}", flush=True)
    conn, _ = srv.accept()
    srv.close()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    serve(model, conn)


if __name__ == "__main__":
    main()
