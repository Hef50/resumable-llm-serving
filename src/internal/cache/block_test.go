// Tests of chain hashing and of the block format and its verification.

package cache

import (
	"bytes"
	"errors"
	"slices"
	"testing"
)

// seq returns n tokens counting up from start.
func seq(start, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(start + i)
	}
	return out
}

func TestChainHashes(t *testing.T) {
	toks := seq(0, 3*B+5) // three full blocks and a partial one
	hs := ChainHashes("m", toks)
	if len(hs) != 3 {
		t.Fatalf("got %d hashes, want 3 (the partial block has none)", len(hs))
	}
	// A block's name covers its whole prefix, so a prefix's hashes are a prefix of
	// the hashes.
	if got := ChainHashes("m", toks[:2*B]); !slices.Equal(got, hs[:2]) {
		t.Fatal("hashes of a prefix differ from the prefix of the hashes")
	}
	// Changing one token in block 1 changes h_1 and every later hash, not h_0.
	changed := slices.Clone(toks)
	changed[B+3]++
	hc := ChainHashes("m", changed)
	if hc[0] != hs[0] || hc[1] == hs[1] || hc[2] == hs[2] {
		t.Fatal("a token change must change its own block and every later block only")
	}
	// The model ID seeds the chain, so different models never share blocks.
	if ChainHashes("other", toks)[0] == hs[0] {
		t.Fatal("different model IDs produced the same hash")
	}
}

// block builds block i of toks for model "m" with a small payload.
func block(toks []int32, i int) (blob []byte, want, parent Hash, payload []byte) {
	hs := ChainHashes("m", toks)
	parent = Root("m")
	if i > 0 {
		parent = hs[i-1]
	}
	payload = []byte("payload of block " + string(rune('0'+i)))
	hdr := Header{Index: uint32(i), Hash: hs[i], Parent: parent, Tokens: [B]int32(toks[i*B : (i+1)*B])}
	return EncodeBlock(hdr, payload), hs[i], parent, payload
}

func TestEncodeVerifyRoundTrip(t *testing.T) {
	toks := seq(100, 2*B)
	for i := 0; i < 2; i++ {
		blob, want, parent, payload := block(toks, i)
		if len(blob) != HeaderSize+len(payload) {
			t.Fatalf("blob is %d bytes, want %d", len(blob), HeaderSize+len(payload))
		}
		got, err := Verify(blob, want, parent, toks[i*B:(i+1)*B])
		if err != nil {
			t.Fatalf("block %d: %v", i, err)
		}
		if !bytes.Equal(got, payload) {
			t.Fatalf("block %d: payload changed in the round trip", i)
		}
		h, _, err := ParseHeader(blob)
		if err != nil || h.Index != uint32(i) || h.Magic != BlockMagic || h.Version != BlockVersion {
			t.Fatalf("block %d: header %+v, err %v", i, h, err)
		}
	}
}

func TestVerifyRejects(t *testing.T) {
	toks := seq(7, 2*B)
	blob, want, parent, _ := block(toks, 1)
	good := toks[B : 2*B]
	other := ChainHashes("m", seq(8, 2*B))[1]

	flip := func(off int) []byte { b := slices.Clone(blob); b[off] ^= 1; return b }
	cases := []struct {
		name         string
		blob         []byte
		want, parent Hash
		toks         []int32
	}{
		{"wrong hash (a name collision)", blob, other, parent, good},
		{"wrong parent", blob, want, other, good},
		{"wrong tokens", blob, want, parent, seq(0, B)},
		{"too few tokens", blob, want, parent, good[:B-1]},
		{"payload bit flip", flip(len(blob) - 1), want, parent, good},
		{"bad magic", flip(0), want, parent, good},
		{"truncated header", blob[:HeaderSize-1], want, parent, good},
		{"truncated payload", blob[:len(blob)-1], want, parent, good},
	}
	for _, c := range cases {
		if _, err := Verify(c.blob, c.want, c.parent, c.toks); !errors.Is(err, ErrBadBlock) {
			t.Errorf("%s: got err %v, want ErrBadBlock", c.name, err)
		}
	}
}
