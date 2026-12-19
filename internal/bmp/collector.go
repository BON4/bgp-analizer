package bmp

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

const MaxBMPFrameSize = 16 * 1024 * 1024 // 16 MiB safety bound

// CollectorConfig configures the BMP TCP server and output files.
type CollectorConfig struct {
	ListenAddr  string
	RawFile     string // Immutable raw frame archive (fails if non-empty file already exists)
	DecodedFile string // Decoded JSONL output
	StatsFile   string // Final JSON stats summary
}

// CollectorStats tracks BMP message volume and error counters.
type CollectorStats struct {
	ConnectionsAccepted int64 `json:"connections_accepted"`
	FramesReceived      int64 `json:"frames_received"`
	EventsDecoded       int64 `json:"events_decoded"`
	DecodeErrors        int64 `json:"decode_errors"`
	Announcements       int64 `json:"announcements"`
	Withdrawals         int64 `json:"withdrawals"`
	PeerUpCount         int64 `json:"peer_up_count"`
	PeerDownCount       int64 `json:"peer_down_count"`
	InitiationCount     int64 `json:"initiation_count"`
	EndOfRIBCount       int64 `json:"end_of_rib_count"`
}

// Collector accepts BMP TCP sessions, archives raw frames immutably, and writes decoded JSONL.
type Collector struct {
	cfg       CollectorConfig
	writeMu   sync.Mutex
	rawOut    *os.File
	jsonlOut  *os.File
	stats     CollectorStats
	startedAt time.Time
}

// NewCollector opens output files (refusing to overwrite existing non-empty raw files).
func NewCollector(cfg CollectorConfig) (*Collector, error) {
	if cfg.RawFile != "" {
		if info, err := os.Stat(cfg.RawFile); err == nil && info.Size() > 0 {
			return nil, fmt.Errorf("refusing to overwrite existing non-empty raw BMP file: %s", cfg.RawFile)
		}
		if err := os.MkdirAll(filepath.Dir(cfg.RawFile), 0o755); err != nil {
			return nil, err
		}
	}
	if cfg.DecodedFile != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.DecodedFile), 0o755); err != nil {
			return nil, err
		}
	}

	var rawFile, jsonlFile *os.File
	var err error
	if cfg.RawFile != "" {
		rawFile, err = os.OpenFile(cfg.RawFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return nil, err
		}
	}
	if cfg.DecodedFile != "" {
		jsonlFile, err = os.OpenFile(cfg.DecodedFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			if rawFile != nil {
				_ = rawFile.Close()
			}
			return nil, err
		}
	}

	return &Collector{
		cfg:       cfg,
		rawOut:    rawFile,
		jsonlOut:  jsonlFile,
		startedAt: time.Now().UTC(),
	}, nil
}

// Run starts listening for BMP connections until ctx is cancelled.
func (c *Collector) Run(ctx context.Context) error {
	ln, err := net.Listen("tcp", c.cfg.ListenAddr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", c.cfg.ListenAddr, err)
	}
	log.Printf("BMP collector listening on %s (raw=%s, decoded=%s)", ln.Addr().String(), c.cfg.RawFile, c.cfg.DecodedFile)

	var wg sync.WaitGroup
	go func() {
		<-ctx.Done()
		_ = ln.Close()
	}()

	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				break
			}
			log.Printf("accept error: %v", err)
			continue
		}
		atomic.AddInt64(&c.stats.ConnectionsAccepted, 1)
		wg.Add(1)
		go func(nc net.Conn) {
			defer wg.Done()
			c.handleConn(ctx, nc)
		}(conn)
	}

	wg.Wait()
	return c.Close()
}

func (c *Collector) handleConn(ctx context.Context, conn net.Conn) {
	defer conn.Close()
	routerAddr := conn.RemoteAddr().String()
	if host, _, err := net.SplitHostPort(routerAddr); err == nil {
		routerAddr = host
	}
	log.Printf("BMP session opened from %s", routerAddr)

	go func() {
		<-ctx.Done()
		_ = conn.SetReadDeadline(time.Now())
	}()

	reader := bufio.NewReaderSize(conn, 64*1024)
	var routerName *string

	for {
		frame, err := ReadBMPFrame(reader)
		if err != nil {
			if !errors.Is(err, io.EOF) && ctx.Err() == nil {
				log.Printf("BMP read ended for %s: %v", routerAddr, err)
			}
			return
		}
		recvAt := time.Now().UTC()
		atomic.AddInt64(&c.stats.FramesReceived, 1)

		if err := c.recordRawFrame(recvAt, routerAddr, frame); err != nil {
			log.Printf("raw write error: %v", err)
		}

		events, err := DecodeBMPFrame(frame, routerAddr, routerName, recvAt)
		if err != nil {
			atomic.AddInt64(&c.stats.DecodeErrors, 1)
			log.Printf("BMP decode error from %s: %v", routerAddr, err)
			continue
		}
		for _, ev := range events {
			if ev.EventKind == "initiation" && ev.RouterName != nil && *ev.RouterName != "" {
				n := *ev.RouterName
				routerName = &n
			}
			c.countEvent(ev)
			if err := c.writeDecodedEvent(ev); err != nil {
				log.Printf("jsonl write error: %v", err)
			}
		}
	}
}

// ReadBMPFrame reads a single RFC 7854 BMP message from r.
func ReadBMPFrame(r io.Reader) ([]byte, error) {
	var hdr [BMPCommonHdrLen]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	if hdr[0] != BMPVersion3 {
		return nil, fmt.Errorf("unexpected bmp version %d", hdr[0])
	}
	msgLen := binary.BigEndian.Uint32(hdr[1:5])
	if msgLen < BMPCommonHdrLen || msgLen > MaxBMPFrameSize {
		return nil, fmt.Errorf("invalid bmp message length %d", msgLen)
	}
	frame := make([]byte, msgLen)
	copy(frame[:BMPCommonHdrLen], hdr[:])
	if _, err := io.ReadFull(r, frame[BMPCommonHdrLen:]); err != nil {
		return nil, err
	}
	return frame, nil
}

func (c *Collector) recordRawFrame(recvAt time.Time, routerAddr string, frame []byte) error {
	if c.rawOut == nil {
		return nil
	}
	c.writeMu.Lock()
	defer c.writeMu.Unlock()

	var hdr [12]byte
	binary.BigEndian.PutUint64(hdr[0:8], uint64(recvAt.UnixNano()))
	binary.BigEndian.PutUint32(hdr[8:12], uint32(len(routerAddr)))
	if _, err := c.rawOut.Write(hdr[:]); err != nil {
		return err
	}
	if _, err := c.rawOut.Write([]byte(routerAddr)); err != nil {
		return err
	}
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], uint32(len(frame)))
	if _, err := c.rawOut.Write(lenBuf[:]); err != nil {
		return err
	}
	_, err := c.rawOut.Write(frame)
	return err
}

func (c *Collector) writeDecodedEvent(ev DecodedEvent) error {
	if c.jsonlOut == nil {
		return nil
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	if _, err := c.jsonlOut.Write(b); err != nil {
		return err
	}
	_, err = c.jsonlOut.Write([]byte("\n"))
	return err
}

func (c *Collector) countEvent(ev DecodedEvent) {
	atomic.AddInt64(&c.stats.EventsDecoded, 1)
	switch ev.EventKind {
	case "announcement":
		atomic.AddInt64(&c.stats.Announcements, 1)
	case "withdrawal":
		atomic.AddInt64(&c.stats.Withdrawals, 1)
	case "peer_up":
		atomic.AddInt64(&c.stats.PeerUpCount, 1)
	case "peer_down":
		atomic.AddInt64(&c.stats.PeerDownCount, 1)
	case "initiation":
		atomic.AddInt64(&c.stats.InitiationCount, 1)
	case "end_of_rib":
		atomic.AddInt64(&c.stats.EndOfRIBCount, 1)
	}
}

// ReplayRawArchive deterministically replays an archived raw BMP file into JSONL.
func ReplayRawArchive(rawPath, decodedPath string) (CollectorStats, error) {
	in, err := os.Open(rawPath)
	if err != nil {
		return CollectorStats{}, err
	}
	defer in.Close()

	if err := os.MkdirAll(filepath.Dir(decodedPath), 0o755); err != nil {
		return CollectorStats{}, err
	}
	out, err := os.OpenFile(decodedPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return CollectorStats{}, err
	}
	defer out.Close()

	r := bufio.NewReaderSize(in, 64*1024)
	c := &Collector{jsonlOut: out}
	routerNames := map[string]*string{}

	for {
		var hdr [12]byte
		_, err := io.ReadFull(r, hdr[:])
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return c.stats, err
		}
		unixNano := int64(binary.BigEndian.Uint64(hdr[0:8]))
		addrLen := binary.BigEndian.Uint32(hdr[8:12])
		addrBytes := make([]byte, addrLen)
		if _, err := io.ReadFull(r, addrBytes); err != nil {
			return c.stats, err
		}
		var lenBuf [4]byte
		if _, err := io.ReadFull(r, lenBuf[:]); err != nil {
			return c.stats, err
		}
		frameLen := binary.BigEndian.Uint32(lenBuf[:])
		frame := make([]byte, frameLen)
		if _, err := io.ReadFull(r, frame); err != nil {
			return c.stats, err
		}

		routerAddr := string(addrBytes)
		recvAt := time.Unix(0, unixNano).UTC()
		c.stats.FramesReceived++

		events, decErr := DecodeBMPFrame(frame, routerAddr, routerNames[routerAddr], recvAt)
		if decErr != nil {
			c.stats.DecodeErrors++
			continue
		}
		for _, ev := range events {
			if ev.EventKind == "initiation" && ev.RouterName != nil && *ev.RouterName != "" {
				n := *ev.RouterName
				routerNames[routerAddr] = &n
			}
			c.countEvent(ev)
			if err := c.writeDecodedEvent(ev); err != nil {
				return c.stats, err
			}
		}
	}
	return c.stats, nil
}

// Close flushes and closes output files and writes stats if configured.
func (c *Collector) Close() error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()

	var firstErr error
	if c.rawOut != nil {
		if err := c.rawOut.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		c.rawOut = nil
	}
	if c.jsonlOut != nil {
		if err := c.jsonlOut.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		c.jsonlOut = nil
	}
	if c.cfg.StatsFile != "" {
		if err := os.MkdirAll(filepath.Dir(c.cfg.StatsFile), 0o755); err == nil {
			payload, _ := json.MarshalIndent(c.stats, "", "  ")
			_ = os.WriteFile(c.cfg.StatsFile, append(payload, '\n'), 0o644)
		}
	}
	return firstErr
}
