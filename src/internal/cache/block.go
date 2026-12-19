// Package cache is the KV block tier: chain hashing, block format and verification
// (task 1.6, Haresh), the consistent-hash ring, cache node server and client with a
// sloppy-quorum Put and LookupLongest (tasks 2.1–2.2, Haresh). See plan §2.3.
package cache

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/crc32"

	"p3/internal/config"
)

// B is the block size in tokens.
const B = config.B

// Hash is a SHA-256 chain hash: h0 = H(modelID), h_i = H(h_{i-1} ‖ LE-int32 tokens of
// block i).
type Hash [32]byte

// String is the hash in hex, as the trace and error messages print it.
func (h Hash) String() string { return hex.EncodeToString(h[:]) }

// Root returns h0 = H(modelID). It is the parent hash of block 0, which Verify needs.
func Root(modelID string) Hash { return sha256.Sum256([]byte(modelID)) }

// next returns the hash of one block given its parent's hash.
func next(parent Hash, block []int32) Hash {
	buf := make([]byte, 0, len(parent)+4*len(block))
	buf = append(buf, parent[:]...)
	for _, t := range block {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(t))
	}
	return sha256.Sum256(buf)
}

// ChainHashes returns h_1..h_m for the m = len(toks)/B full blocks of toks. A
// trailing partial block has no hash.
func ChainHashes(modelID string, toks []int32) []Hash {
	out := make([]Hash, len(toks)/B)
	h := Root(modelID)
	for i := range out {
		h = next(h, toks[i*B:(i+1)*B])
		out[i] = h
	}
	return out
}

// Header precedes the payload in every stored blob. Verify checks all of it except
// Index (the chain hash already fixes a block's position), so a name collision (see
// Name) or a corrupted or misplaced block is caught (P3).
type Header struct {
	Magic      uint32
	Version    uint16
	Index      uint32 // block index i (0-based) within the token sequence
	Hash       Hash   // full h_i
	Parent     Hash   // h_{i-1}
	Tokens     [B]int32
	PayloadLen uint32
	PayloadCRC uint32
}

const (
	BlockMagic   uint32 = 0x3142564b // the bytes "KVB1" when written little-endian
	BlockVersion uint16 = 1
	// HeaderSize is the encoded size of Header: magic, version, index, two hashes,
	// B tokens, payload length and payload CRC.
	HeaderSize = 4 + 2 + 4 + 32 + 32 + 4*B + 4 + 4
)

// ErrBadBlock wraps every parse and verification failure, so callers can test for
// it with errors.Is and treat the block as a cache miss.
var ErrBadBlock = errors.New("cache: bad block")

// EncodeBlock serializes hdr ‖ payload (little-endian). PayloadLen and PayloadCRC are
// filled in, and so are Magic and Version when they are zero.
func EncodeBlock(hdr Header, payload []byte) []byte {
	if hdr.Magic == 0 {
		hdr.Magic = BlockMagic
	}
	if hdr.Version == 0 {
		hdr.Version = BlockVersion
	}
	hdr.PayloadLen = uint32(len(payload))
	hdr.PayloadCRC = crc32.ChecksumIEEE(payload)

	le := binary.LittleEndian
	b := make([]byte, 0, HeaderSize+len(payload))
	b = le.AppendUint32(b, hdr.Magic)
	b = le.AppendUint16(b, hdr.Version)
	b = le.AppendUint32(b, hdr.Index)
	b = append(b, hdr.Hash[:]...)
	b = append(b, hdr.Parent[:]...)
	for _, t := range hdr.Tokens {
		b = le.AppendUint32(b, uint32(t))
	}
	b = le.AppendUint32(b, hdr.PayloadLen)
	b = le.AppendUint32(b, hdr.PayloadCRC)
	return append(b, payload...)
}

// ParseHeader decodes the header and checks the parts a blob can check about
// itself: magic, version, payload length and payload CRC. It does not know which
// block the caller wanted; Verify checks that. The cache node uses it to log a
// stored block's tokens. The returned payload aliases blob.
func ParseHeader(blob []byte) (Header, []byte, error) {
	var h Header
	if len(blob) < HeaderSize {
		return h, nil, fmt.Errorf("%w: %d bytes is shorter than the %d-byte header", ErrBadBlock, len(blob), HeaderSize)
	}
	le := binary.LittleEndian
	p := blob // read cursor: each read consumes from the front
	u32 := func() uint32 { v := le.Uint32(p); p = p[4:]; return v }

	h.Magic = u32()
	h.Version = le.Uint16(p)
	p = p[2:]
	h.Index = u32()
	p = p[copy(h.Hash[:], p):]
	p = p[copy(h.Parent[:], p):]
	for i := range h.Tokens {
		h.Tokens[i] = int32(u32())
	}
	h.PayloadLen = u32()
	h.PayloadCRC = u32()
	payload := p // everything after the header

	switch {
	case h.Magic != BlockMagic || h.Version != BlockVersion:
		return h, nil, fmt.Errorf("%w: magic %#x version %d", ErrBadBlock, h.Magic, h.Version)
	case int64(len(payload)) != int64(h.PayloadLen):
		return h, nil, fmt.Errorf("%w: payload is %d bytes, header says %d", ErrBadBlock, len(payload), h.PayloadLen)
	case crc32.ChecksumIEEE(payload) != h.PayloadCRC:
		return h, nil, fmt.Errorf("%w: payload CRC mismatch", ErrBadBlock)
	}
	return h, payload, nil
}

// Verify parses blob and checks magic, version, the full hash, the parent hash, the
// B tokens and the payload CRC. It returns the payload, which aliases blob. toks are
// the B tokens of this block. For block 0, parent is Root(modelID).
func Verify(blob []byte, want, parent Hash, toks []int32) (payload []byte, err error) {
	h, payload, err := ParseHeader(blob)
	if err != nil {
		return nil, err
	}
	switch {
	case h.Hash != want:
		return nil, fmt.Errorf("%w: block hash %.8s…, want %.8s…", ErrBadBlock, h.Hash, want)
	case h.Parent != parent:
		return nil, fmt.Errorf("%w: parent hash %.8s…, want %.8s…", ErrBadBlock, h.Parent, parent)
	case len(toks) != B:
		return nil, fmt.Errorf("%w: caller passed %d tokens, a block has %d", ErrBadBlock, len(toks), B)
	case h.Tokens != [B]int32(toks):
		return nil, fmt.Errorf("%w: header tokens %v, want %v", ErrBadBlock, h.Tokens, toks)
	}
	return payload, nil
}
