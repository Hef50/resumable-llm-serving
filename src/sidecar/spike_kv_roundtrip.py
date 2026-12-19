"""GPT-2 KV export/reload spike (task 1.12, Haresh). Python only, no Go.

Proves the hard part of task 2.5 before any integration: export GPT-2's KV cache in
16-token blocks as raw bytes, load those bytes into a fresh cache, re-prefill only
the uncached suffix in one batch, and keep decoding. It compares the tokens with an
uninterrupted greedy run (Ref), and prints the per-token costs the mock model should
use and the bytes per block.

    pip install torch transformers        (the CPU build is enough)
    python -I spike_kv_roundtrip.py
"""
import sys
import time

import torch
import transformers
from transformers import DynamicCache, GPT2LMHeadModel, GPT2TokenizerFast

B = 16          # block size in tokens (config.B)
THREADS = 4     # every worker and Ref must use the same thread count (plan §3 item 7)
N = 64          # tokens to generate
CRASH_AT = [1, 7, 16, 33, 50]  # committed tokens at the simulated crash

torch.set_num_threads(THREADS)


def layer_kv(cache, layer):
    """(keys, values) of one layer, each [1, heads, seq, head_dim], across versions."""
    if hasattr(cache, "layers"):        # transformers >= 4.56
        return cache.layers[layer].keys, cache.layers[layer].values
    if hasattr(cache, "key_cache"):     # DynamicCache before 4.56
        return cache.key_cache[layer], cache.value_cache[layer]
    return cache[layer][0], cache[layer][1]  # legacy tuple of (k, v) pairs


def export_block(cache, i, n_layers):
    """Raw fp32 bytes of tokens [i*B, (i+1)*B): [layers][K,V][heads][B][head_dim]."""
    parts = []
    for layer in range(n_layers):
        for t in layer_kv(cache, layer):
            parts.append(t[0, :, i * B:(i + 1) * B, :].contiguous().numpy().tobytes())
    return b"".join(parts)


def load_blocks(blocks, n_layers, heads, head_dim):
    """A fresh cache holding len(blocks)*B tokens, built only through the public
    DynamicCache.update(), which is stable across transformers versions."""
    cache = DynamicCache()
    per = heads * B * head_dim * 4  # bytes of one layer's K (or V) in one block
    for layer in range(n_layers):
        ks, vs = [], []
        for blob in blocks:
            off = layer * 2 * per
            as_t = lambda b: torch.frombuffer(bytearray(b), dtype=torch.float32).view(1, heads, B, head_dim)
            ks.append(as_t(blob[off:off + per]))
            vs.append(as_t(blob[off + per:off + 2 * per]))
        cache.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), layer)
    return cache


@torch.no_grad()
def step(model, ids, cache, start):
    """Run ids at positions start.. in one forward pass. Returns (greedy next, cache)."""
    pos = torch.arange(start, start + len(ids)).unsqueeze(0)
    out = model(input_ids=torch.tensor([ids]), past_key_values=cache, position_ids=pos, use_cache=True)
    return int(out.logits[0, -1].argmax()), out.past_key_values


def decode(model, first, cache, ctx_len, have, eos):
    """Greedy decode from token `first` (already chosen) until N tokens or EOS."""
    out, nxt = list(have) + [first], first
    while len(out) < N and nxt != eos:
        nxt, cache = step(model, [nxt], cache, ctx_len + len(out) - len(have) - 1)
        out.append(nxt)
    return out, cache


def main():
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}")
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").float().eval()  # fp32, inference mode
    cfg = model.config
    n_layers, heads, head_dim, eos = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.eos_token_id

    text = "The cache tier stores immutable blocks of keys and values. " * 40
    long_prompt = tok(text)["input_ids"][:256]
    prompt = long_prompt[:100]

    # Costs for the mock model: batch prefill per token, and one decode step.
    t0 = time.perf_counter()
    nxt, cache = step(model, long_prompt, None, 0)
    prefill_ms = (time.perf_counter() - t0) * 1000 / len(long_prompt)
    t0 = time.perf_counter()
    out, _ = decode(model, nxt, cache, len(long_prompt), [], eos)
    decode_ms = (time.perf_counter() - t0) * 1000 / max(1, len(out) - 1)  # one step per token after the first

    # Ref: prefill the prompt in one batch, then decode one token at a time.
    first, cache = step(model, prompt, None, 0)
    ref, ref_cache = decode(model, first, cache, len(prompt), [], eos)

    block = export_block(ref_cache, 0, n_layers)
    exact = True
    reloaded = load_blocks([block], n_layers, heads, head_dim)
    for layer in range(n_layers):
        for a, b in zip(layer_kv(reloaded, layer), layer_kv(ref_cache, layer)):
            exact &= torch.equal(a[:, :, :B], b[:, :, :B])

    print(f"block: {len(block):,} bytes (expect 1,179,648); bytes round trip exact: {exact}")
    print(f"mock costs: -prefill {prefill_ms:.2f}ms -decode {decode_ms:.2f}ms per token ({THREADS} threads)")
    print(f"Ref ({len(ref)} tokens): {tok.decode(ref)!r}")

    agree = {"cached": 0, "full": 0}
    for c in [c for c in CRASH_AT if c < len(ref)]:
        ctx = prompt + ref[:c]
        L = (len(ctx) - 1) // B * B  # LookupLongest(ctx[:-1]) finds this many tokens
        blocks = [export_block(ref_cache, i, n_layers) for i in range(L // B)]
        # Batch resume from cached blocks: load L tokens, re-prefill ctx[L:] in one pass.
        first, cache = step(model, ctx[L:], load_blocks(blocks, n_layers, heads, head_dim), L)
        cached, _ = decode(model, first, cache, len(ctx), ref[:c], eos)
        # Sprint 1 resume (no cache): re-prefill all of ctx in one pass.
        first, cache = step(model, ctx, None, 0)
        full, _ = decode(model, first, cache, len(ctx), ref[:c], eos)
        agree["cached"] += cached == ref
        agree["full"] += full == ref
        print(f"crash after {c:2d} tokens: loaded {L:3d}, re-prefilled {len(ctx) - L:2d}; "
              f"cached resume {'==' if cached == ref else '!='} Ref, full re-prefill {'==' if full == ref else '!='} Ref")
    n = len([c for c in CRASH_AT if c < len(ref)])
    print(f"agreement with Ref: cached {agree['cached']}/{n}, full re-prefill {agree['full']}/{n}")
    sys.exit(0 if exact and len(block) == n_layers * 2 * heads * B * head_dim * 4 else 1)


if __name__ == "__main__":
    main()
