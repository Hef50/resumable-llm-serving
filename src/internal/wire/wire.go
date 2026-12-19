// Package wire frames messages on a byte stream:
//
//	[u32 len][u8 type][payload][u32 crc32]
//
// Integers are big-endian. len counts type+payload. crc32 (IEEE) covers
// type+payload. A frame whose CRC does not match is a hard error, and the caller
// closes the connection.
package wire

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
)

// MaxFrame bounds a frame's size. A GPT-2 block (about 1.2 MB) plus its header must fit.
const MaxFrame = 4 << 20

var (
	ErrChecksum = errors.New("wire: checksum mismatch")
	ErrTooLarge = errors.New("wire: frame too large")
	ErrEmpty    = errors.New("wire: empty frame")
)

// WriteFrame writes one frame with a single Write call.
func WriteFrame(w io.Writer, typ uint8, payload []byte) error {
	n := 1 + len(payload)
	if n > MaxFrame {
		return ErrTooLarge
	}
	buf := make([]byte, 4+n+4)
	binary.BigEndian.PutUint32(buf, uint32(n))
	buf[4] = typ
	copy(buf[5:], payload)
	binary.BigEndian.PutUint32(buf[4+n:], crc32.ChecksumIEEE(buf[4:4+n]))
	_, err := w.Write(buf)
	return err
}

// ReadFrame reads one frame and verifies its CRC. A stream that ends cleanly
// between frames returns io.EOF, and one that ends inside a frame returns
// io.ErrUnexpectedEOF.
func ReadFrame(r io.Reader) (typ uint8, payload []byte, err error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return 0, nil, err
	}
	n := binary.BigEndian.Uint32(hdr[:])
	if n == 0 {
		return 0, nil, ErrEmpty
	}
	if n > MaxFrame {
		return 0, nil, fmt.Errorf("%w: %d bytes", ErrTooLarge, n)
	}
	body := make([]byte, n+4)
	if _, err := io.ReadFull(r, body); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return 0, nil, err
	}
	if crc32.ChecksumIEEE(body[:n]) != binary.BigEndian.Uint32(body[n:]) {
		return 0, nil, ErrChecksum
	}
	return body[0], body[1:n], nil
}
