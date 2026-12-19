// Tests of Ref, the reference output every delivered stream is compared with.

package model

import (
	"reflect"
	"testing"
)

// countModel's next token is (sum of the context) mod 10, and 9 is EOS.
type countModel struct{}
type countSession struct{ sum, n int }

func (countModel) ID() string                           { return "count" }
func (countModel) EOS() int32                           { return 9 }
func (countModel) MaxContext() int                      { return 1 << 20 }
func (countModel) NewSession() (Session, error)         { return &countSession{}, nil }
func (s *countSession) Len() int                        { return s.n }
func (s *countSession) Load([]int32, [][]byte) error    { return ErrUnsupported }
func (s *countSession) ExportBlock(int) ([]byte, error) { return nil, ErrUnsupported }
func (s *countSession) Close() error                    { return nil }
func (s *countSession) Extend(t []int32, _ ExtendMode) (int32, error) {
	for _, x := range t {
		s.sum += int(x)
	}
	s.n += len(t)
	return int32(s.sum % 10), nil
}

func TestRef(t *testing.T) {
	// sums: 1 -> 1, 2 -> 2, 4 -> 4, 8 -> 8, 16 -> 6, 22 -> 2 ...
	got, err := Ref(countModel{}, []int32{1}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int32{1, 2, 4, 8, 6}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	// Stops at EOS inclusive: prompt 4 -> 4, 8, 6, 2, 4, ... never 9; prompt 9 -> 9.
	got, _ = Ref(countModel{}, []int32{9}, 5)
	if want := []int32{9}; !reflect.DeepEqual(got, want) {
		t.Fatalf("EOS: got %v, want %v", got, want)
	}
}
