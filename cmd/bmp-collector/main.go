// Command bmp-collector runs the RFC 7854 BMP TCP collector or offline raw-archive replay.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"bgp-event-intelligence/internal/bmp"
)

func main() {
	listenAddr := flag.String("listen", ":11019", "TCP listen address for BMP connections")
	rawFile := flag.String("raw", "data/raw/frr_bmp/session.bmpraw", "Path to immutable raw BMP frame archive")
	decodedFile := flag.String("decoded", "data/processed/frr_bmp/decoded_bmp.jsonl", "Path to decoded BMP JSONL output")
	statsFile := flag.String("stats", "data/processed/frr_bmp/collector_stats.json", "Path to collector stats JSON")
	replayRaw := flag.String("replay", "", "Offline mode: replay an existing .bmpraw file to -decoded without listening")
	duration := flag.Duration("duration", 0, "Optional auto-stop duration (e.g. 60s); 0 runs until SIGINT/SIGTERM")
	flag.Parse()

	if *replayRaw != "" {
		stats, err := bmp.ReplayRawArchive(*replayRaw, *decodedFile)
		if err != nil {
			log.Fatalf("replay failed: %v", err)
		}
		out, _ := json.MarshalIndent(stats, "", "  ")
		fmt.Println(string(out))
		return
	}

	collector, err := bmp.NewCollector(bmp.CollectorConfig{
		ListenAddr:  *listenAddr,
		RawFile:     *rawFile,
		DecodedFile: *decodedFile,
		StatsFile:   *statsFile,
	})
	if err != nil {
		log.Fatalf("failed to initialize collector: %v", err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if *duration > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, *duration)
		defer cancel()
		log.Printf("BMP collector will auto-stop after %s", (*duration).String())
	}

	if err := collector.Run(ctx); err != nil {
		log.Fatalf("collector error: %v", err)
	}
	log.Printf("BMP collector stopped cleanly at %s", time.Now().UTC().Format(time.RFC3339))
}
