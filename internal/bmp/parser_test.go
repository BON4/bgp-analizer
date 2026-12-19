package bmp

import (
	"encoding/binary"
	"net/netip"
	"path/filepath"
	"testing"
	"time"
)

func buildBMPFrame(msgType uint8, payload []byte) []byte {
	total := BMPCommonHdrLen + len(payload)
	out := make([]byte, total)
	out[0] = BMPVersion3
	binary.BigEndian.PutUint32(out[1:5], uint32(total))
	out[5] = msgType
	copy(out[BMPCommonHdrLen:], payload)
	return out
}

func buildPerPeerHeader(peerIP string, asn uint32, bgpID string, postPolicy bool, sec, usec uint32) []byte {
	hdr := make([]byte, BMPPerPeerHdrLen)
	hdr[0] = 0 // global instance
	if postPolicy {
		hdr[1] = 0x40
	}
	ip := netip.MustParseAddr(peerIP).As4()
	copy(hdr[22:26], ip[:])
	binary.BigEndian.PutUint32(hdr[26:30], asn)
	id := netip.MustParseAddr(bgpID).As4()
	copy(hdr[30:34], id[:])
	binary.BigEndian.PutUint32(hdr[34:38], sec)
	binary.BigEndian.PutUint32(hdr[38:42], usec)
	return hdr
}

func buildBGPUpdate(withdrawn, pathAttrs, nlri []byte) []byte {
	bodyLen := 2 + len(withdrawn) + 2 + len(pathAttrs) + len(nlri)
	msg := make([]byte, BGPHeaderLen+bodyLen)
	for i := 0; i < 16; i++ {
		msg[i] = 0xff
	}
	binary.BigEndian.PutUint16(msg[16:18], uint16(len(msg)))
	msg[18] = BGPMsgTypeUpdate
	off := BGPHeaderLen
	binary.BigEndian.PutUint16(msg[off:off+2], uint16(len(withdrawn)))
	off += 2
	copy(msg[off:off+len(withdrawn)], withdrawn)
	off += len(withdrawn)
	binary.BigEndian.PutUint16(msg[off:off+2], uint16(len(pathAttrs)))
	off += 2
	copy(msg[off:off+len(pathAttrs)], pathAttrs)
	off += len(pathAttrs)
	copy(msg[off:], nlri)
	return msg
}

func TestDecodeBMPPeerUpAndPeerDown(t *testing.T) {
	recv := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	rname := "r1"

	// Peer Up with matching header timestamp
	pph := buildPerPeerHeader("10.100.12.12", 65002, "10.255.0.2", false, uint32(recv.Unix()), 123456)
	upPayload := append(pph, make([]byte, 20)...)
	upFrame := buildBMPFrame(MsgTypePeerUp, upPayload)

	events, err := DecodeBMPFrame(upFrame, "10.100.0.11", &rname, recv)
	if err != nil {
		t.Fatalf("DecodeBMPFrame peer_up failed: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("expected 1 event, got %d", len(events))
	}
	if events[0].EventKind != "peer_up" || events[0].PeerState == nil || *events[0].PeerState != "up" {
		t.Fatalf("unexpected peer_up event: %+v", events[0])
	}
	if events[0].TimestampSource != "bmp_header_utc" {
		t.Fatalf("expected bmp_header_utc, got %s", events[0].TimestampSource)
	}
	if events[0].PeerASN == nil || *events[0].PeerASN != 65002 {
		t.Fatalf("unexpected peer_asn: %v", events[0].PeerASN)
	}

	// Peer Up with large FRR monotonic clock skew (>60s) must fall back to collector receive UTC
	skewedPPH := buildPerPeerHeader("10.100.12.12", 65002, "10.255.0.2", false, uint32(recv.Add(-3*time.Hour).Unix()), 0)
	skewedFrame := buildBMPFrame(MsgTypePeerUp, append(skewedPPH, make([]byte, 20)...))
	skewEvents, err := DecodeBMPFrame(skewedFrame, "10.100.0.11", &rname, recv)
	if err != nil {
		t.Fatalf("DecodeBMPFrame skewed peer_up failed: %v", err)
	}
	if skewEvents[0].TimestampSource != "collector_receive_utc_skew_fallback" {
		t.Fatalf("expected skew fallback, got %s", skewEvents[0].TimestampSource)
	}
	if skewEvents[0].TimestampUTC != "2026-12-19T12:00:00.000000Z" {
		t.Fatalf("expected collector receive UTC, got %s", skewEvents[0].TimestampUTC)
	}
	if _, ok := skewEvents[0].Attributes["bmp_header_timestamp_utc_skewed"]; !ok {
		t.Fatalf("expected skewed header timestamp preserved in attributes")
	}

	// Peer Down (reason 1 = local BGP Notification, code=6 Cease, subcode=2 Admin Shutdown)
	bgpNotif := make([]byte, BGPHeaderLen+2)
	for i := 0; i < 16; i++ {
		bgpNotif[i] = 0xff
	}
	binary.BigEndian.PutUint16(bgpNotif[16:18], uint16(len(bgpNotif)))
	bgpNotif[18] = BGPMsgTypeNotification
	bgpNotif[19] = 6
	bgpNotif[20] = 2

	downPayload := append(pph, 1)
	downPayload = append(downPayload, bgpNotif...)
	downFrame := buildBMPFrame(MsgTypePeerDown, downPayload)

	events, err = DecodeBMPFrame(downFrame, "10.100.0.11", &rname, recv)
	if err != nil {
		t.Fatalf("DecodeBMPFrame peer_down failed: %v", err)
	}
	ev := events[0]
	if ev.EventKind != "peer_down" || ev.PeerState == nil || *ev.PeerState != "down" {
		t.Fatalf("unexpected peer_down: %+v", ev)
	}
	if ev.PeerDownReason == nil || *ev.PeerDownReason != 1 {
		t.Fatalf("expected reason 1, got %v", ev.PeerDownReason)
	}
	if ev.BGPErrorCode == nil || *ev.BGPErrorCode != 6 || ev.BGPErrorSubcode == nil || *ev.BGPErrorSubcode != 2 {
		t.Fatalf("expected BGP Notification 6/2, got %v/%v", ev.BGPErrorCode, ev.BGPErrorSubcode)
	}
}

func TestDecodeBMPRouteMonitoringAnnouncementAndWithdrawal(t *testing.T) {
	recv := time.Date(2026, 12, 19, 12, 0, 5, 0, time.UTC)
	rname := "r1"
	pph := buildPerPeerHeader("10.100.12.2", 65002, "10.255.0.2", true, 1734609605, 0)

	// Withdrawn: 198.51.100.0/24
	withdrawn := []byte{24, 198, 51, 100}

	// Path Attributes: ORIGIN=IGP, AS_PATH (4-byte: 65002 65004), NEXT_HOP=10.100.12.2, LOCAL_PREF=150, COMM=65002:100
	var attrs []byte
	attrs = append(attrs, 0x40, 1, 1, 0) // ORIGIN IGP
	asPathVal := []byte{2, 2, 0, 0, 0xfd, 0xea, 0, 0, 0xfd, 0xec} // AS_SEQUENCE len=2: 65002, 65004
	attrs = append(attrs, 0x40, 2, byte(len(asPathVal)))
	attrs = append(attrs, asPathVal...)
	attrs = append(attrs, 0x40, 3, 4, 10, 100, 12, 2)             // NEXT_HOP
	attrs = append(attrs, 0x40, 5, 4, 0, 0, 0, 150)               // LOCAL_PREF=150
	attrs = append(attrs, 0xc0, 8, 4, 0xfd, 0xea, 0x00, 0x64)     // COMMUNITY 65002:100

	// NLRI: 203.0.113.0/24
	nlri := []byte{24, 203, 0, 113}

	bgpUpd := buildBGPUpdate(withdrawn, attrs, nlri)
	frame := buildBMPFrame(MsgTypeRouteMonitoring, append(pph, bgpUpd...))

	events, err := DecodeBMPFrame(frame, "10.100.0.11", &rname, recv)
	if err != nil {
		t.Fatalf("DecodeBMPFrame route_monitoring failed: %v", err)
	}
	if len(events) != 2 {
		t.Fatalf("expected 2 events (1 W + 1 A), got %d", len(events))
	}

	wd := events[0]
	if wd.EventKind != "withdrawal" || wd.Prefix == nil || *wd.Prefix != "198.51.100.0/24" {
		t.Fatalf("unexpected withdrawal: %+v", wd)
	}
	if wd.ASPath != nil || wd.NextHop != nil {
		t.Fatalf("withdrawal must have nil ASPath and NextHop, got %+v", wd)
	}

	ann := events[1]
	if ann.EventKind != "announcement" || ann.Prefix == nil || *ann.Prefix != "203.0.113.0/24" {
		t.Fatalf("unexpected announcement: %+v", ann)
	}
	if len(ann.ASPath) != 2 || ann.ASPath[0] != 65002 || ann.ASPath[1] != 65004 {
		t.Fatalf("unexpected ASPath: %v", ann.ASPath)
	}
	if ann.NextHop == nil || *ann.NextHop != "10.100.12.2" {
		t.Fatalf("unexpected NextHop: %v", ann.NextHop)
	}
	if ann.LocalPref == nil || *ann.LocalPref != 150 {
		t.Fatalf("unexpected LocalPref: %v", ann.LocalPref)
	}
	if len(ann.Communities) != 1 || ann.Communities[0] != "65002:100" {
		t.Fatalf("unexpected Communities: %v", ann.Communities)
	}
	if ann.PostPolicy == nil || !*ann.PostPolicy {
		t.Fatalf("expected PostPolicy=true")
	}
}

func TestRawArchiveNoOverwriteAndDeterministicReplay(t *testing.T) {
	dir := t.TempDir()
	rawPath := filepath.Join(dir, "raw.bmpraw")
	decPath := filepath.Join(dir, "decoded.jsonl")
	replayPath := filepath.Join(dir, "replayed.jsonl")

	c, err := NewCollector(CollectorConfig{RawFile: rawPath, DecodedFile: decPath})
	if err != nil {
		t.Fatalf("NewCollector failed: %v", err)
	}
	recv := time.Date(2026, 12, 19, 12, 0, 0, 0, time.UTC)
	pph := buildPerPeerHeader("10.100.12.2", 65002, "10.255.0.2", false, 1734609600, 0)
	frame := buildBMPFrame(MsgTypePeerUp, append(pph, make([]byte, 20)...))

	if err := c.recordRawFrame(recv, "10.100.0.11", frame); err != nil {
		t.Fatalf("recordRawFrame failed: %v", err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	// Attempting to overwrite existing non-empty raw file must fail
	if _, err := NewCollector(CollectorConfig{RawFile: rawPath, DecodedFile: decPath}); err == nil {
		t.Fatalf("expected error when overwriting existing non-empty raw file")
	}

	stats, err := ReplayRawArchive(rawPath, replayPath)
	if err != nil {
		t.Fatalf("ReplayRawArchive failed: %v", err)
	}
	if stats.FramesReceived != 1 || stats.PeerUpCount != 1 {
		t.Fatalf("unexpected replay stats: %+v", stats)
	}
}
