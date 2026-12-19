// Command cachenode serves KV blocks. It is a thin wrapper: all logic lives in internal/.
// Task 2.1 (Haresh).
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"p3/internal/cache"
	"p3/internal/trace"
	"p3/internal/transport"
)

func main() {
	id := flag.String("id", "cache0", "cache node name")
	listen := flag.String("listen", "127.0.0.1:7100", "address to serve on")
	capacity := flag.Int64("capacity", 2<<30, "LRU bound on stored bytes (0 = unbounded)")
	traceFile := flag.String("trace", "", "write a JSONL trace to this file")
	flag.Parse()

	var tr *trace.Log // nil discards events
	if *traceFile != "" {
		f, err := os.Create(*traceFile)
		if err != nil {
			fail(err)
		}
		defer f.Close()
		tr = trace.NewJSONL(f)
		defer tr.Flush()
	}

	ln, err := transport.Listen(*listen, transport.Config{Node: *id})
	if err != nil {
		fail(err)
	}
	n, err := cache.NewNode(cache.NodeConfig{ID: *id, CapacityBytes: *capacity}, ln, tr)
	if err != nil {
		fail(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	<-ctx.Done() // run until Ctrl-C or kill
	n.Kill()
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "cachenode:", err)
	os.Exit(1)
}
