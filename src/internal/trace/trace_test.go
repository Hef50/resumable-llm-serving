package trace

import (
	"bytes"
	"reflect"
	"testing"
)

func TestJSONLRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	l := NewJSONL(&buf)
	in := []Event{
		{Node: "router", Kind: KCommit, ReqID: "r1", Epoch: 2, Idx: 1, Tok: 0, Final: false},
		{Node: "c1", Kind: KGenerate, ReqID: "r1", Stream: "s1", Tokens: []int32{5, 6}, N: 8},
	}
	for _, e := range in {
		l.Emit(e)
	}
	if err := l.Flush(); err != nil {
		t.Fatal(err)
	}
	out, err := ReadJSONL(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(in) {
		t.Fatalf("got %d events, want %d", len(out), len(in))
	}
	for i := range in {
		out[i].Time = in[i].Time // Emit stamped a time on its copy only
		if !reflect.DeepEqual(out[i], in[i]) {
			t.Errorf("event %d: got %+v, want %+v", i, out[i], in[i])
		}
	}
}

func TestNilLogIsNoop(t *testing.T) {
	var l *Log
	l.Emit(Event{Kind: KCommit})
	if l.Events() != nil || l.Flush() != nil {
		t.Fatal("nil log should discard")
	}
}
