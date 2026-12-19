package proto

import (
	"bytes"
	"math"
	"reflect"
	"testing"
)

func samples() []Message {
	return []Message{
		&Generate{ReqID: "r1", StreamID: "s1", Prompt: []int32{0, 1, -1, math.MaxInt32, math.MinInt32}, MaxTokens: 64, Have: 3},
		&Generate{ReqID: "", StreamID: ""},
		&Deliver{ReqID: "r1", StreamID: "s1", Idx: 7, Tok: 50256, Final: true},
		&ClientAck{ReqID: "r1", StreamID: "s1", Idx: 7},
		&Reject{ReqID: "r1", StreamID: "s1", Code: RejectParamMismatch, Detail: "different prompt"},
		&Heartbeat{WorkerID: "w1", Incarnation: math.MaxUint64, Slots: 4, Active: []ActiveReq{{"r1", 1}, {"r2", 9}}},
		&Heartbeat{WorkerID: "w2", Incarnation: 1},
		&Assign{ReqID: "r1", Epoch: 2, Prompt: []int32{5, 6}, Committed: []int32{7}, MaxTokens: 10},
		&Token{ReqID: "r1", Epoch: 2, Idx: 2, Tok: 8},
		&Ack{ReqID: "r1", Epoch: 2, Idx: 2},
		&Fence{ReqID: "r1", Epoch: math.MaxUint64},
		&Checkpointed{ReqID: "r1", Epoch: 2, NTokens: 32},
		&Put{RPCID: 99, Name: "abcd", Blob: bytes.Repeat([]byte{1, 2, 3}, 1000)},
		&PutResp{RPCID: 99, OK: true},
		&Get{RPCID: 100, Name: "abcd"},
		&GetResp{RPCID: 100, Found: true, Blob: []byte{9}},
		&GetResp{RPCID: 101},
		&Cancel{ReqID: "r1", StreamID: "s1"},
	}
}

func TestRoundTrip(t *testing.T) {
	for _, m := range samples() {
		b, err := Encode(m)
		if err != nil {
			t.Fatalf("%T: %v", m, err)
		}
		got, err := Decode(m.Type(), b)
		if err != nil {
			t.Fatalf("%T: %v", m, err)
		}
		if !reflect.DeepEqual(got, m) {
			t.Fatalf("round trip %T:\n got  %#v\n want %#v", m, got, m)
		}
		b2, _ := Encode(got)
		if !bytes.Equal(b, b2) {
			t.Fatalf("%T: encoding is not deterministic", m)
		}
	}
}

func TestRejectsMalformed(t *testing.T) {
	for _, m := range samples() {
		b, _ := Encode(m)
		for cut := 0; cut < len(b); cut++ {
			if _, err := Decode(m.Type(), b[:cut]); err == nil {
				t.Fatalf("%T truncated to %d bytes decoded without error", m, cut)
			}
		}
		if _, err := Decode(m.Type(), append(append([]byte(nil), b...), 0)); err == nil {
			t.Fatalf("%T with a trailing byte decoded without error", m)
		}
	}
	if _, err := Decode(MsgType(200), nil); err == nil {
		t.Fatal("unknown type decoded")
	}
	if _, err := Encode(nil); err == nil {
		t.Fatal("nil message encoded")
	}
}

func FuzzDecode(f *testing.F) {
	for _, m := range samples() {
		b, _ := Encode(m)
		f.Add(uint8(m.Type()), b)
	}
	f.Fuzz(func(t *testing.T, typ uint8, b []byte) {
		m, err := Decode(MsgType(typ), b)
		if err != nil {
			return
		}
		// Anything that decodes must re-encode to the same bytes (canonical form).
		b2, err := Encode(m)
		if err != nil {
			t.Fatalf("re-encode: %v", err)
		}
		if !bytes.Equal(b, b2) {
			t.Fatalf("non-canonical input accepted: %x -> %x", b, b2)
		}
	})
}
