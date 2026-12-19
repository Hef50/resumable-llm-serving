package bench

import (
	"bytes"
	"context"
	"strings"
	"testing"
	"time"

	"p3/internal/config"
	"p3/internal/model"
	"p3/internal/model/mock"
)

// Small runs of both experiments: they check the wiring and the direction of each
// effect, not the numbers.

func smallLocal(prefill, decode time.Duration) LocalConfig {
	return LocalConfig{
		Workers: 2, CacheNodes: 3, Config: config.ForTests(),
		Model: func(string) model.Model {
			return mock.New(mock.Config{EOSProb: -1, PayloadBytes: 1024, PrefillPerToken: prefill, DecodePerToken: decode})
		},
	}
}

func TestPrefixTTFTCachedPrefixIsLoaded(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	rows, err := PrefixTTFT(ctx, smallLocal(time.Millisecond, time.Millisecond), []int{256}, 16, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 4 {
		t.Fatalf("%d rows, want 2 trials x cold and cached", len(rows))
	}
	for _, r := range rows {
		switch {
		case !r.Cached && r.L != 0:
			t.Fatalf("cold request loaded %d tokens", r.L)
		case r.Cached && r.L != 256:
			t.Fatalf("cached request loaded %d tokens, want the whole 256-token prefix", r.L)
		}
	}
	// 256 prefill tokens at 1 ms cost about 256 ms cold; cached, only the suffix.
	if cold, hot := rows[0].TTFT, rows[1].TTFT; hot >= cold {
		t.Fatalf("cached TTFT %v is not below cold TTFT %v", hot, cold)
	}
	var buf bytes.Buffer
	if err := WritePrefixCSV(&buf, rows); err != nil || strings.Count(buf.String(), "\n") != 5 {
		t.Fatalf("CSV (%v):\n%s", err, buf.String())
	}
}

func TestCheckpointSweepRecoversFromCache(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	// 5 ms per token: the worker is still decoding when the kill at token 40 lands.
	rows, err := CheckpointSweep(ctx, smallLocal(0, 5*time.Millisecond), []int{16, 0}, 32, 96, 40, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	withK, off := rows[0], rows[1]
	if withK.Acks == 0 || withK.L == 0 || withK.Reprefill > 16+16 {
		t.Fatalf("k=16: %+v; want acked checkpoints, a cached resume and re-prefill <= k + B", withK)
	}
	if off.Acks != 0 || off.L != 0 {
		t.Fatalf("k=off: %+v; want no checkpoints and a full recompute", off)
	}
	if off.Reprefill <= withK.Reprefill {
		t.Fatalf("recompute without checkpoints (%d) is not larger than with them (%d)", off.Reprefill, withK.Reprefill)
	}
	var buf bytes.Buffer
	if err := WriteKCSV(&buf, rows); err != nil || strings.Count(buf.String(), "\n") != 3 {
		t.Fatalf("CSV (%v):\n%s", err, buf.String())
	}
}
