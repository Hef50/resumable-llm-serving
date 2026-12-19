package wire

import (
	"bytes"
	"errors"
	"io"
	"testing"
)

func TestRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	frames := [][]byte{{}, []byte("hello"), bytes.Repeat([]byte{7}, 1<<20)}
	for i, p := range frames {
		if err := WriteFrame(&buf, uint8(i+1), p); err != nil {
			t.Fatal(err)
		}
	}
	for i, want := range frames {
		typ, got, err := ReadFrame(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if typ != uint8(i+1) || !bytes.Equal(got, want) {
			t.Fatalf("frame %d: got type %d len %d", i, typ, len(got))
		}
	}
	if _, _, err := ReadFrame(&buf); err != io.EOF {
		t.Fatalf("clean end: got %v, want io.EOF", err)
	}
}

func TestCorruptionDetected(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteFrame(&buf, 3, []byte("payload")); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	for i := 4; i < len(raw); i++ { // every byte after the length
		c := append([]byte(nil), raw...)
		c[i] ^= 0x40
		if _, _, err := ReadFrame(bytes.NewReader(c)); !errors.Is(err, ErrChecksum) {
			t.Fatalf("flipped byte %d: got %v, want ErrChecksum", i, err)
		}
	}
}

func TestTruncatedAndOversized(t *testing.T) {
	var buf bytes.Buffer
	_ = WriteFrame(&buf, 1, []byte("abcdef"))
	raw := buf.Bytes()
	if _, _, err := ReadFrame(bytes.NewReader(raw[:len(raw)-2])); err != io.ErrUnexpectedEOF {
		t.Fatalf("truncated: got %v", err)
	}
	huge := []byte{0xff, 0xff, 0xff, 0xff}
	if _, _, err := ReadFrame(bytes.NewReader(huge)); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("oversized: got %v", err)
	}
	if err := WriteFrame(io.Discard, 1, make([]byte, MaxFrame)); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("oversized write: got %v", err)
	}
}
