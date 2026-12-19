package proto

import (
	"encoding/binary"
	"errors"
	"fmt"
)

// The codec is hand-written and deterministic:
//   - unsigned integers (uint64, RejectCode) are uvarints;
//   - int32 values are zig-zag varints;
//   - bool is one byte (0 or 1);
//   - string, []byte and []int32 are a uvarint count followed by the elements;
//   - []ActiveReq is a uvarint count followed by (string, uvarint) pairs.
//
// Fields are written in struct declaration order. Decode rejects truncated input,
// trailing bytes, non-canonical bools and counts larger than the remaining input.
// A nil slice and an empty one both decode as nil.

var (
	ErrShort    = errors.New("proto: truncated payload")
	ErrTrailing = errors.New("proto: trailing bytes")
	ErrUnknown  = errors.New("proto: unknown message type")
)

// Encode returns the payload for m. The frame type is m.Type().
func Encode(m Message) ([]byte, error) {
	var e enc
	switch m := m.(type) {
	case *Generate:
		e.str(m.ReqID)
		e.str(m.StreamID)
		e.i32s(m.Prompt)
		e.i32(m.MaxTokens)
		e.i32(m.Have)
	case *Deliver:
		e.str(m.ReqID)
		e.str(m.StreamID)
		e.i32(m.Idx)
		e.i32(m.Tok)
		e.bool(m.Final)
	case *ClientAck:
		e.str(m.ReqID)
		e.str(m.StreamID)
		e.i32(m.Idx)
	case *Reject:
		e.str(m.ReqID)
		e.str(m.StreamID)
		e.u64(uint64(m.Code))
		e.str(m.Detail)
	case *Heartbeat:
		e.str(m.WorkerID)
		e.u64(m.Incarnation)
		e.i32(m.Slots)
		e.u64(uint64(len(m.Active)))
		for _, a := range m.Active {
			e.str(a.ReqID)
			e.u64(a.Epoch)
		}
	case *Assign:
		e.str(m.ReqID)
		e.u64(m.Epoch)
		e.i32s(m.Prompt)
		e.i32s(m.Committed)
		e.i32(m.MaxTokens)
	case *Token:
		e.str(m.ReqID)
		e.u64(m.Epoch)
		e.i32(m.Idx)
		e.i32(m.Tok)
		e.bool(m.Final)
	case *Ack:
		e.str(m.ReqID)
		e.u64(m.Epoch)
		e.i32(m.Idx)
	case *Fence:
		e.str(m.ReqID)
		e.u64(m.Epoch)
	case *Checkpointed:
		e.str(m.ReqID)
		e.u64(m.Epoch)
		e.i32(m.NTokens)
	case *Put:
		e.u64(m.RPCID)
		e.str(m.Name)
		e.bytes(m.Blob)
	case *PutResp:
		e.u64(m.RPCID)
		e.bool(m.OK)
	case *Get:
		e.u64(m.RPCID)
		e.str(m.Name)
	case *GetResp:
		e.u64(m.RPCID)
		e.bool(m.Found)
		e.bytes(m.Blob)
	case *Cancel:
		e.str(m.ReqID)
		e.str(m.StreamID)
	default:
		return nil, fmt.Errorf("%w: %T", ErrUnknown, m)
	}
	return e.b, nil
}

// Decode parses a payload of the given type.
func Decode(t MsgType, payload []byte) (Message, error) {
	d := dec{b: payload}
	var m Message
	switch t {
	case TGenerate:
		m = &Generate{ReqID: d.str(), StreamID: d.str(), Prompt: d.i32s(), MaxTokens: d.i32(), Have: d.i32()}
	case TDeliver:
		m = &Deliver{ReqID: d.str(), StreamID: d.str(), Idx: d.i32(), Tok: d.i32(), Final: d.bool()}
	case TClientAck:
		m = &ClientAck{ReqID: d.str(), StreamID: d.str(), Idx: d.i32()}
	case TReject:
		m = &Reject{ReqID: d.str(), StreamID: d.str(), Code: RejectCode(d.u8()), Detail: d.str()}
	case THeartbeat:
		h := &Heartbeat{WorkerID: d.str(), Incarnation: d.u64(), Slots: d.i32()}
		n := d.count(2) // each entry is at least 2 bytes
		for i := 0; i < n && d.err == nil; i++ {
			h.Active = append(h.Active, ActiveReq{ReqID: d.str(), Epoch: d.u64()})
		}
		m = h
	case TAssign:
		m = &Assign{ReqID: d.str(), Epoch: d.u64(), Prompt: d.i32s(), Committed: d.i32s(), MaxTokens: d.i32()}
	case TToken:
		m = &Token{ReqID: d.str(), Epoch: d.u64(), Idx: d.i32(), Tok: d.i32(), Final: d.bool()}
	case TAck:
		m = &Ack{ReqID: d.str(), Epoch: d.u64(), Idx: d.i32()}
	case TFence:
		m = &Fence{ReqID: d.str(), Epoch: d.u64()}
	case TCheckpointed:
		m = &Checkpointed{ReqID: d.str(), Epoch: d.u64(), NTokens: d.i32()}
	case TPut:
		m = &Put{RPCID: d.u64(), Name: d.str(), Blob: d.bytes()}
	case TPutResp:
		m = &PutResp{RPCID: d.u64(), OK: d.bool()}
	case TGet:
		m = &Get{RPCID: d.u64(), Name: d.str()}
	case TGetResp:
		m = &GetResp{RPCID: d.u64(), Found: d.bool(), Blob: d.bytes()}
	case TCancel:
		m = &Cancel{ReqID: d.str(), StreamID: d.str()}
	default:
		return nil, fmt.Errorf("%w: %d", ErrUnknown, t)
	}
	if d.err != nil {
		return nil, fmt.Errorf("decode type %d: %w", t, d.err)
	}
	if len(d.b) != 0 {
		return nil, fmt.Errorf("decode type %d: %w (%d bytes)", t, ErrTrailing, len(d.b))
	}
	return m, nil
}

type enc struct{ b []byte }

func (e *enc) u64(v uint64) { e.b = binary.AppendUvarint(e.b, v) }
func (e *enc) i32(v int32)  { e.b = binary.AppendVarint(e.b, int64(v)) }
func (e *enc) bool(v bool) {
	if v {
		e.b = append(e.b, 1)
	} else {
		e.b = append(e.b, 0)
	}
}
func (e *enc) str(s string) { e.u64(uint64(len(s))); e.b = append(e.b, s...) }
func (e *enc) bytes(p []byte) {
	e.u64(uint64(len(p)))
	e.b = append(e.b, p...)
}
func (e *enc) i32s(v []int32) {
	e.u64(uint64(len(v)))
	for _, x := range v {
		e.i32(x)
	}
}

// dec records the first error. Later reads return zero values, so Decode can
// build a struct in one expression and check d.err once.
type dec struct {
	b   []byte
	err error
}

func (d *dec) fail(err error) {
	if d.err == nil {
		d.err = err
	}
	d.b = nil
}

func (d *dec) u64() uint64 {
	if d.err != nil {
		return 0
	}
	v, n := binary.Uvarint(d.b)
	if n <= 0 {
		d.fail(ErrShort)
		return 0
	}
	var tmp [binary.MaxVarintLen64]byte
	if binary.PutUvarint(tmp[:], v) != n {
		d.fail(errNonCanonical)
		return 0
	}
	d.b = d.b[n:]
	return v
}

var errNonCanonical = errors.New("proto: non-canonical varint")

func (d *dec) u8() uint8 {
	v := d.u64()
	if v > 255 {
		d.fail(errors.New("proto: value out of range"))
		return 0
	}
	return uint8(v)
}

func (d *dec) i32() int32 {
	if d.err != nil {
		return 0
	}
	v, n := binary.Varint(d.b)
	if n <= 0 || v < -1<<31 || v > 1<<31-1 {
		d.fail(ErrShort)
		return 0
	}
	var tmp [binary.MaxVarintLen64]byte
	if binary.PutVarint(tmp[:], v) != n {
		d.fail(errNonCanonical)
		return 0
	}
	d.b = d.b[n:]
	return int32(v)
}

func (d *dec) bool() bool {
	if d.err != nil {
		return false
	}
	if len(d.b) < 1 {
		d.fail(ErrShort)
		return false
	}
	v := d.b[0]
	d.b = d.b[1:]
	if v > 1 {
		d.fail(errors.New("proto: invalid bool"))
		return false
	}
	return v == 1
}

// count reads a length and checks that at least minSize*count bytes remain, so a
// corrupt length cannot trigger a huge allocation.
func (d *dec) count(minSize int) int {
	n := d.u64()
	if d.err != nil {
		return 0
	}
	if n > uint64(len(d.b)/minSize) {
		d.fail(ErrShort)
		return 0
	}
	return int(n)
}

func (d *dec) raw() []byte {
	n := d.count(1)
	if d.err != nil {
		return nil
	}
	p := d.b[:n]
	d.b = d.b[n:]
	return p
}

func (d *dec) str() string { return string(d.raw()) }

func (d *dec) bytes() []byte {
	p := d.raw()
	if len(p) == 0 {
		return nil
	}
	return append([]byte(nil), p...)
}

func (d *dec) i32s() []int32 {
	n := d.count(1)
	if n == 0 {
		return nil
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = d.i32()
	}
	if d.err != nil {
		return nil
	}
	return out
}
