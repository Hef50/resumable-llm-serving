#!/usr/bin/env python3
"""The demo: a chat about one long document, on the mock model or GPT-2.

The page talks only to this app, and this app talks to the gateway:

    browser --EventSource--> app.py --HTTP/SSE--> gateway --> router --> workers

Text exists only here. The Go side sees token IDs, so this app tokenizes the
prompt and turns the answer's tokens back into words with the mock model's word
list (the gateway's /vocab). Every prompt is document + question, so all requests
share one long prefix.

The mock model's answer is a deterministic series of made-up words. That is the
point: a repeated or missing word after a worker crash would be visible.

With --model gpt2 (start the gateway with -model gpt2 too) the app tokenizes with
GPT-2's own tokenizer, asks the question as "document, Question:, Answer:", and
sends each answer token as text. That mode needs the transformers package, so run
it with the same Python as the sidecar; the mock mode is standard library only.
"""

import argparse
import http.client
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_TOKENS = 120  # longest answer, in tokens
RETRY_MS = 1000  # how long the browser waits before it reconnects a dropped stream
WORD = re.compile(r"[a-z0-9']+")
NODE_PATH = re.compile(r"^/api/(workers|cache)/([A-Za-z0-9_-]+)/(kill|restart)$")


class Tokenizer:
    """Maps words to token IDs and back, using the mock model's word list.

    The last word of the list is the model's EOS token. It never appears in a
    prompt and decodes to an empty string.
    """

    def __init__(self, words):
        self.words = words
        self.eos = len(words) - 1
        self.index = {w: i for i, w in enumerate(words[: self.eos])}

    def encode(self, text):
        """A word from the list is its index; any other word is hashed below EOS."""
        return [
            self.index.get(w, zlib.crc32(w.encode()) % self.eos)
            for w in WORD.findall(text.lower())
        ]

    def decode(self, tok):
        return "" if tok == self.eos else self.words[tok]

    def prompt(self, doc_tokens, question):
        return doc_tokens + self.encode(question)


class GPT2Tokenizer:
    """GPT-2's own byte-pair tokenizer. Its tokens carry their own spacing, so the
    page shows them as they are (raw) instead of adding a space after each."""

    raw = True
    DOC_TOKENS = 700  # the document's share of GPT-2's 1024-token context
    QUESTION_TOKENS = 60

    def __init__(self):
        from transformers import GPT2TokenizerFast  # only this mode needs it

        self.tok = GPT2TokenizerFast.from_pretrained("gpt2")
        self.eos = self.tok.eos_token_id

    def document(self, text):
        """The document cut to DOC_TOKENS, at the end of a sentence."""
        ids = self.tok(text)["input_ids"]
        if len(ids) > self.DOC_TOKENS:
            cut = self.tok.decode(ids[: self.DOC_TOKENS])
            ids = self.tok(cut[: cut.rfind(".") + 1])["input_ids"]
        return ids

    def prompt(self, doc_tokens, question):
        q = self.tok(" " + question.strip())["input_ids"][: self.QUESTION_TOKENS]
        return doc_tokens + self.tok("\n\nQuestion:")["input_ids"] + q + self.tok("\nAnswer:")["input_ids"]

    def decode(self, tok):
        return "" if tok == self.eos else self.tok.decode([tok])


class App:
    """What every request handler shares."""

    def __init__(self, gateway, model):
        self.gateway = gateway.rstrip("/")
        self.model = model
        url = urllib.parse.urlsplit(self.gateway)
        self.host, self.port = url.hostname, url.port or 80
        self.page = (HERE / "index.html").read_bytes()
        self.document = (HERE / "document.txt").read_text(encoding="utf-8")
        self.max_tokens = 80 if model == "gpt2" else MAX_TOKENS  # GPT-2: ~2.5 s per answer on a laptop
        self._lock = threading.Lock()
        self._tokenizer = None
        self._doc_tokens = None

    def tokens(self):
        """Returns (tokenizer, document tokens).

        The mock's word list is fetched from the gateway on first use, so this app
        can start before the gateway does.
        """
        with self._lock:
            if self._tokenizer is None:
                if self.model == "gpt2":
                    self._tokenizer = GPT2Tokenizer()
                    self._doc_tokens = self._tokenizer.document(self.document)
                else:
                    with urllib.request.urlopen(self.gateway + "/vocab", timeout=5) as resp:
                        self._tokenizer = Tokenizer(json.load(resp))
                    self._doc_tokens = self._tokenizer.encode(self.document)
            return self._tokenizer, self._doc_tokens


class Handler(BaseHTTPRequestHandler):
    app = None  # set in main

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/":
            self.send_body(200, "text/html; charset=utf-8", self.app.page)
        elif url.path == "/document.txt":
            self.send_body(200, "text/plain; charset=utf-8", self.app.document.encode())
        elif url.path == "/chat":
            self.chat(urllib.parse.parse_qs(url.query))
        elif url.path == "/api/status":
            self.proxy("GET", "/status")
        elif url.path == "/api/info":
            self.send_json(200, {"model": self.app.model})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        m = NODE_PATH.match(urllib.parse.urlsplit(self.path).path)
        if m:
            self.proxy("POST", "/%s/%s/%s" % m.groups())
        else:
            self.send_json(404, {"error": "not found"})

    def chat(self, query):
        """Streams one answer as SSE: the gateway's events with tokens as words.

        Each event keeps the gateway's id (the token index). When the browser's
        EventSource reconnects it sends Last-Event-ID, which is passed on, so the
        gateway resumes right after the last word the browser received.
        """
        req = query.get("req", [""])[0]
        question = query.get("q", [""])[0]
        if not req or not question.strip():
            self.send_json(400, {"error": "need req and q"})
            return
        try:
            tokenizer, doc_tokens = self.app.tokens()
        except (OSError, ValueError) as e:
            self.send_json(502, {"error": "cannot load the tokenizer: %s" % e})
            return
        body = json.dumps(
            {"req": req, "max": self.app.max_tokens, "prompt": tokenizer.prompt(doc_tokens, question)}
        )
        headers = {"Content-Type": "application/json"}
        if self.headers.get("Last-Event-ID"):
            headers["Last-Event-ID"] = self.headers["Last-Event-ID"]

        conn = http.client.HTTPConnection(self.app.host, self.app.port, timeout=10)
        try:
            try:
                conn.request("POST", "/generate", body, headers)
                resp = conn.getresponse()
            except OSError as e:
                self.send_json(502, {"error": "gateway: %s" % e})
                return
            if resp.status != 200:  # 204 (nothing left to send) or an error
                self.send_body(resp.status, resp.getheader("Content-Type"), resp.read())
                return
            conn.sock.settimeout(None)  # a stream may pause for as long as a failover takes
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.write("retry: %d\n\n" % RETRY_MS)
            self.relay(resp, tokenizer)
        except (OSError, http.client.HTTPException):
            # The browser or the gateway went away. Closing both sides is enough:
            # the browser reconnects by itself and the generation keeps running.
            pass
        finally:
            conn.close()

    def relay(self, resp, tokenizer):
        """Copies events from the gateway to the browser as they arrive."""
        event = {}
        for raw in resp:  # one line at a time, not buffered to the end
            line = raw.decode().rstrip("\r\n")
            if line:
                field, _, value = line.partition(": ")
                event[field] = value
                continue
            if not event:
                continue
            if event.get("event") == "reject":
                self.write("event: reject\ndata: %s\n\n" % event["data"])
            else:
                tok = json.loads(event["data"])
                data = {"idx": tok["idx"], "word": tokenizer.decode(tok["tok"]), "final": tok["final"],
                        "raw": getattr(tokenizer, "raw", False)}
                self.write("id: %s\ndata: %s\n\n" % (event["id"], json.dumps(data)))
            event = {}

    def write(self, text):
        self.wfile.write(text.encode())
        self.wfile.flush()

    def proxy(self, method, path):
        """Forwards a small JSON request to the gateway and returns its answer."""
        req = urllib.request.Request(self.app.gateway + path, method=method, data=b"" if method == "POST" else None)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.send_body(resp.status, resp.headers.get("Content-Type"), resp.read())
        except urllib.error.HTTPError as e:
            self.send_body(e.code, e.headers.get("Content-Type"), e.read())
        except OSError as e:
            self.send_json(502, {"error": "gateway: %s" % e})

    def send_json(self, code, obj):
        self.send_body(code, "application/json", json.dumps(obj).encode())

    def send_body(self, code, content_type, body):
        self.send_response(code)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if not self.path.startswith("/api/status"):  # the page polls it twice a second
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gateway", default="http://127.0.0.1:8080", help="gateway base URL")
    parser.add_argument("--listen", default="127.0.0.1:8000", help="address to serve the page on")
    parser.add_argument("--model", default="mock", choices=["mock", "gpt2"], help="the workers' model")
    args = parser.parse_args()

    Handler.app = App(args.gateway, args.model)
    if args.model == "gpt2":
        Handler.app.tokens()  # load the tokenizer now, not on the first question
    host, _, port = args.listen.rpartition(":")
    server = ThreadingHTTPServer((host, int(port)), Handler)
    print("demo: http://%s (gateway %s)" % (args.listen, args.gateway), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
