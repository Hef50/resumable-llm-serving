// Command router listens for clients and workers. It is a thin wrapper: all logic lives in internal/.
// Task 1.3 (John).
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"p3/internal/config"
	"p3/internal/router"
	"p3/internal/trace"
	"p3/internal/transport"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:7000", "address clients and workers connect to")
	maxContext := flag.Int("max-context", 0, "reject requests whose prompt + max tokens exceed this (0 = no limit)")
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

	ln, err := transport.Listen(*listen, transport.Config{Node: router.NodeName})
	if err != nil {
		fail(err)
	}
	rt, err := router.New(router.Config{Config: config.Default(), MaxContext: *maxContext}, ln, tr)
	if err != nil {
		fail(err)
	}
	fmt.Fprintln(os.Stderr, "router: listening on", ln.Addr())
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	<-ctx.Done() // run until Ctrl-C or kill
	rt.Close()
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "router:", err)
	os.Exit(1)
}
