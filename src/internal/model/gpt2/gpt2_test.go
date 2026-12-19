package gpt2

import (
	"errors"
	"os/exec"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"p3/internal/model"
)

// These tests run the adapter against the sidecar's torch-free --fake mode, so they
// check the process handling and the protocol, not GPT-2 itself.

// SidecarScript is the sidecar, relative to this package's directory. It and
// FindPython are exported for the tests in package gpt2_test.
var SidecarScript = filepath.Join("..", "..", "..", "sidecar", "gpt2_server.py")

// python3 finds a Python 3.10 or newer on PATH, once per test run. It runs each
// candidate: a name on PATH can also be Python 2 or, on Windows, a stub that only
// opens the app store.
var python3 = sync.OnceValue(func() string {
	for _, name := range []string{"python3", "python"} {
		if exec.Command(name, "-c", "import sys; sys.exit(sys.version_info < (3, 10))").Run() == nil {
			return name
		}
	}
	return ""
})

// FindPython returns a Python for the fake sidecar, or skips the test if there is none.
func FindPython(t testing.TB) string {
	t.Helper()
	if python3() == "" {
		t.Skip("no Python 3.10 or newer on PATH")
	}
	return python3()
}

// startFake starts a fake sidecar, or skips the test if Python is unavailable.
func startFake(t testing.TB) *Model {
	t.Helper()
	m, err := New(Config{Python: FindPython(t), Script: SidecarScript, Fake: true, FakePayload: 256})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func seq(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32((i*131 + 7) % 50000)
	}
	return out
}

func TestInfoAndDeterministicRef(t *testing.T) {
	m := startFake(t)
	if m.ID() != "gpt2-fake/kv256" || m.EOS() != 50256 || m.MaxContext() != 1024 {
		t.Fatalf("ID %q, EOS %d, MaxContext %d", m.ID(), m.EOS(), m.MaxContext())
	}
	a, err := model.Ref(m, seq(20), 30)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := model.Ref(startFake(t), seq(20), 30) // another sidecar process
	if len(a) != 30 || !slices.Equal(a, b) {
		t.Fatalf("Ref is not deterministic across sidecars: %v vs %v", a, b)
	}
}

func TestLoadThenReprefillMatchesFullPrefill(t *testing.T) {
	m := startFake(t)
	p := seq(53)
	full, _ := m.NewSession()
	want, err := full.Extend(p, model.Batch)
	if err != nil {
		t.Fatal(err)
	}
	var payloads [][]byte
	for i := range 2 {
		b, err := full.ExportBlock(i)
		if err != nil || len(b) != 256 {
			t.Fatalf("ExportBlock(%d): %d bytes, %v", i, len(b), err)
		}
		payloads = append(payloads, b)
	}
	if _, err := full.ExportBlock(3); err == nil {
		t.Fatal("exported block 3 of a 53-token context")
	}

	resumed, _ := m.NewSession()
	if err := resumed.Load(p[:32], payloads); err != nil {
		t.Fatal(err)
	}
	got, err := resumed.Extend(p[32:], model.Batch)
	if err != nil || got != want || resumed.Len() != full.Len() {
		t.Fatalf("resumed next %d (len %d, %v), want %d (len %d)", got, resumed.Len(), err, want, full.Len())
	}

	wrong, _ := m.NewSession()
	other := slices.Clone(p[:32])
	other[5]++
	if err := wrong.Load(other, payloads); err == nil || wrong.Len() != 0 {
		t.Fatal("Load accepted payloads that belong to other tokens")
	}
	if _, err := wrong.Extend([]int32{1}, model.Batch); err != nil {
		t.Fatalf("a rejected Load must leave the session usable: %v", err)
	}
}

func TestSequentialServesOneTokenOnly(t *testing.T) {
	m := startFake(t)
	s, _ := m.NewSession()
	if _, err := s.Extend(seq(3), model.Sequential); !errors.Is(err, model.ErrUnsupported) {
		t.Fatalf("multi-token Sequential: got %v, want ErrUnsupported", err)
	}
	if _, err := s.Extend(seq(1), model.Sequential); err != nil {
		t.Fatalf("one-token Sequential must be served: %v", err)
	}
	if _, err := s.Extend(seq(1024), model.Batch); err == nil {
		t.Fatal("exceeded the context limit without an error")
	}
}

func TestDeadSidecarFailsEveryCall(t *testing.T) {
	m := startFake(t)
	s, _ := m.NewSession()
	m.cmd.Process.Kill()
	<-m.Done()
	if _, err := s.Extend(seq(4), model.Batch); err == nil {
		t.Fatal("Extend succeeded after the sidecar died")
	}
	if _, err := m.NewSession(); err == nil {
		t.Fatal("NewSession succeeded after the sidecar died")
	}
}
