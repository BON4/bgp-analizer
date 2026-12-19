// Package bmp implements a zero-dependency RFC 7854 (BMP) and RFC 4271 (BGP-4 UPDATE)
// binary frame decoder and TCP collector for the FRR/BMP laboratory testbed.
package bmp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net/netip"
	"strings"
	"time"
)

const (
	BMPVersion3      = 3
	BMPCommonHdrLen  = 6
	BMPPerPeerHdrLen = 42
	BGPHeaderLen     = 19

	MsgTypeRouteMonitoring = 0
	MsgTypeStatsReport     = 1
	MsgTypePeerDown        = 2
	MsgTypePeerUp          = 3
	MsgTypeInitiation      = 4
	MsgTypeTermination     = 5
	MsgTypeRouteMirroring  = 6

	BGPMsgTypeOpen         = 1
	BGPMsgTypeUpdate       = 2
	BGPMsgTypeNotification = 3
	BGPMsgTypeKeepalive    = 4
)

// DecodedEvent represents one decoded BMP event emitted by the Go BMP collector.
// Absent optional attributes are nil pointers so JSON serialization emits explicit null/omitted
// values rather than fabricating 0 or false.
type DecodedEvent struct {
	TimestampUTC    string         `json:"timestamp_utc"`
	TimestampSource string         `json:"timestamp_source"` // "bmp_header_utc" or "collector_receive_utc"
	ReceivedAtUTC   string         `json:"received_at_utc"`
	RouterAddress   string         `json:"router_address"`
	RouterName      *string        `json:"router_name"`
	BMPMessageType  string         `json:"bmp_message_type"`
	EventKind       string         `json:"event_kind"` // "announcement", "withdrawal", "peer_up", "peer_down", "end_of_rib", "initiation", "termination", "stats_report", "other"
	PeerType        *uint8         `json:"peer_type"`
	PeerASN         *uint32        `json:"peer_asn"`
	PeerAddress     *string        `json:"peer_address"`
	PeerBGPID       *string        `json:"peer_bgp_id"`
	PeerState       *string        `json:"peer_state"` // "up" or "down" when observed; nil otherwise
	PostPolicy      *bool          `json:"post_policy"`
	Prefix          *string        `json:"prefix"`
	ASPath          []uint32       `json:"as_path"` // nil when absent (e.g., withdrawal/state); empty slice if observed empty
	ASPathRaw       *string        `json:"as_path_raw"`
	HasASSet        bool           `json:"has_as_set"`
	NextHop         *string        `json:"next_hop"`
	LocalPref       *uint32        `json:"local_pref"`
	MED             *uint32        `json:"med"`
	Origin          *string        `json:"origin"`
	Communities     []string       `json:"communities"`
	PeerDownReason  *uint8         `json:"peer_down_reason"`
	BGPErrorCode    *uint8         `json:"bgp_error_code"`
	BGPErrorSubcode *uint8         `json:"bgp_error_subcode"`
	Attributes      map[string]any `json:"attributes,omitempty"`
}

// PerPeerHeader holds parsed RFC 7854 Section 4.2 per-peer metadata.
type PerPeerHeader struct {
	PeerType      uint8
	PeerFlags     uint8
	IsIPv6        bool
	PostPolicy    bool
	Legacy2ByteAS bool
	PeerAddress   string
	PeerASN       uint32
	PeerBGPID     string
	TimestampSec  uint32
	TimestampUsec uint32
}

// DecodeBMPFrame parses a single complete RFC 7854 BMP message into zero or more DecodedEvents.
// A single Route Monitoring BGP UPDATE can contain multiple withdrawn and/or announced prefixes,
// emitting one DecodedEvent per prefix (preserving exact ordering).
func DecodeBMPFrame(frame []byte, routerAddr string, routerName *string, receivedAt time.Time) ([]DecodedEvent, error) {
	if len(frame) < BMPCommonHdrLen {
		return nil, fmt.Errorf("bmp frame too short: %d bytes", len(frame))
	}
	version := frame[0]
	if version != BMPVersion3 {
		return nil, fmt.Errorf("unsupported bmp version: %d", version)
	}
	msgLen := binary.BigEndian.Uint32(frame[1:5])
	if int(msgLen) != len(frame) {
		return nil, fmt.Errorf("bmp length mismatch: header=%d actual=%d", msgLen, len(frame))
	}
	msgType := frame[5]
	payload := frame[BMPCommonHdrLen:]
	recvUTC := receivedAt.UTC()
	recvISO := formatUTC(recvUTC)

	switch msgType {
	case MsgTypeInitiation:
		tlvs := parseInfoTLVs(payload)
		ev := DecodedEvent{
			TimestampUTC:    recvISO,
			TimestampSource: "collector_receive_utc",
			ReceivedAtUTC:   recvISO,
			RouterAddress:   routerAddr,
			RouterName:      routerName,
			BMPMessageType:  "initiation",
			EventKind:       "initiation",
			Attributes:      tlvs,
		}
		if name, ok := tlvs["sys_name"].(string); ok && name != "" {
			n := name
			ev.RouterName = &n
		}
		return []DecodedEvent{ev}, nil

	case MsgTypeTermination:
		tlvs := parseTermTLVs(payload)
		return []DecodedEvent{{
			TimestampUTC:    recvISO,
			TimestampSource: "collector_receive_utc",
			ReceivedAtUTC:   recvISO,
			RouterAddress:   routerAddr,
			RouterName:      routerName,
			BMPMessageType:  "termination",
			EventKind:       "termination",
			Attributes:      tlvs,
		}}, nil

	case MsgTypeStatsReport:
		pph, rest, err := parsePerPeerHeader(payload)
		if err != nil {
			return nil, err
		}
		tsISO, tsSrc, rawHdrTS := resolveTimestamp(pph, recvUTC)
		attrs := map[string]any{}
		if rawHdrTS != nil {
			attrs["bmp_header_timestamp_utc_skewed"] = *rawHdrTS
		}
		if len(rest) >= 4 {
			attrs["stats_count"] = binary.BigEndian.Uint32(rest[0:4])
		}
		return []DecodedEvent{newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "statistics_report", "stats_report", nil, attrs)}, nil

	case MsgTypePeerUp:
		pph, rest, err := parsePerPeerHeader(payload)
		if err != nil {
			return nil, err
		}
		tsISO, tsSrc, rawHdrTS := resolveTimestamp(pph, recvUTC)
		state := "up"
		attrs := map[string]any{}
		if rawHdrTS != nil {
			attrs["bmp_header_timestamp_utc_skewed"] = *rawHdrTS
		}
		if len(rest) >= 20 {
			localAddr := formatPeerAddress(rest[0:16], pph.IsIPv6)
			localPort := binary.BigEndian.Uint16(rest[16:18])
			remotePort := binary.BigEndian.Uint16(rest[18:20])
			attrs["local_address"] = localAddr
			attrs["local_port"] = localPort
			attrs["remote_port"] = remotePort
		}
		return []DecodedEvent{newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "peer_up", "peer_up", &state, attrs)}, nil

	case MsgTypePeerDown:
		pph, rest, err := parsePerPeerHeader(payload)
		if err != nil {
			return nil, err
		}
		if len(rest) < 1 {
			return nil, errors.New("bmp peer_down missing reason byte")
		}
		tsISO, tsSrc, rawHdrTS := resolveTimestamp(pph, recvUTC)
		state := "down"
		reason := rest[0]
		attrs := map[string]any{
			"peer_down_reason_text": peerDownReasonText(reason),
		}
		if rawHdrTS != nil {
			attrs["bmp_header_timestamp_utc_skewed"] = *rawHdrTS
		}
		ev := newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "peer_down", "peer_down", &state, attrs)
		ev.PeerDownReason = &reason
		// Reason 1 or 3 carries a BGP NOTIFICATION PDU (19-byte header + error code + subcode)
		if (reason == 1 || reason == 3) && len(rest) >= 1+BGPHeaderLen+2 {
			bgpPDU := rest[1:]
			if bgpPDU[18] == BGPMsgTypeNotification {
				ec := bgpPDU[19]
				esc := bgpPDU[20]
				ev.BGPErrorCode = &ec
				ev.BGPErrorSubcode = &esc
			}
		}
		return []DecodedEvent{ev}, nil

	case MsgTypeRouteMonitoring:
		pph, bgpMsg, err := parsePerPeerHeader(payload)
		if err != nil {
			return nil, err
		}
		tsISO, tsSrc, rawHdrTS := resolveTimestamp(pph, recvUTC)
		events, err := decodeBGPUpdate(pph, bgpMsg, tsISO, tsSrc, recvISO, routerAddr, routerName)
		if err == nil && rawHdrTS != nil {
			for i := range events {
				if events[i].Attributes == nil {
					events[i].Attributes = map[string]any{}
				}
				events[i].Attributes["bmp_header_timestamp_utc_skewed"] = *rawHdrTS
			}
		}
		return events, err

	case MsgTypeRouteMirroring:
		pph, _, err := parsePerPeerHeader(payload)
		if err != nil {
			return nil, err
		}
		tsISO, tsSrc, rawHdrTS := resolveTimestamp(pph, recvUTC)
		var attrs map[string]any
		if rawHdrTS != nil {
			attrs = map[string]any{"bmp_header_timestamp_utc_skewed": *rawHdrTS}
		}
		return []DecodedEvent{newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "route_mirroring", "other", nil, attrs)}, nil

	default:
		return nil, fmt.Errorf("unknown bmp message type: %d", msgType)
	}
}

func parsePerPeerHeader(data []byte) (PerPeerHeader, []byte, error) {
	if len(data) < BMPPerPeerHdrLen {
		return PerPeerHeader{}, nil, fmt.Errorf("per-peer header too short: %d bytes", len(data))
	}
	flags := data[1]
	isIPv6 := (flags & 0x80) != 0
	postPolicy := (flags & 0x40) != 0
	legacy2Byte := (flags & 0x20) != 0

	peerAddr := formatPeerAddress(data[10:26], isIPv6)
	peerASN := binary.BigEndian.Uint32(data[26:30])
	bgpID := netip.AddrFrom4([4]byte{data[30], data[31], data[32], data[33]}).String()
	tsSec := binary.BigEndian.Uint32(data[34:38])
	tsUsec := binary.BigEndian.Uint32(data[38:42])

	return PerPeerHeader{
		PeerType:      data[0],
		PeerFlags:     flags,
		IsIPv6:        isIPv6,
		PostPolicy:    postPolicy,
		Legacy2ByteAS: legacy2Byte,
		PeerAddress:   peerAddr,
		PeerASN:       peerASN,
		PeerBGPID:     bgpID,
		TimestampSec:  tsSec,
		TimestampUsec: tsUsec,
	}, data[BMPPerPeerHdrLen:], nil
}

func formatPeerAddress(raw16 []byte, isIPv6 bool) string {
	if !isIPv6 {
		return netip.AddrFrom4([4]byte{raw16[12], raw16[13], raw16[14], raw16[15]}).String()
	}
	var b16 [16]byte
	copy(b16[:], raw16[0:16])
	return netip.AddrFrom16(b16).String()
}

const maxBMPHeaderClockSkew = 60 * time.Second

func resolveTimestamp(pph PerPeerHeader, recvUTC time.Time) (string, string, *string) {
	if pph.TimestampSec > 0 {
		t := time.Unix(int64(pph.TimestampSec), int64(pph.TimestampUsec)*1000).UTC()
		skew := recvUTC.Sub(t)
		if skew < 0 {
			skew = -skew
		}
		if skew <= maxBMPHeaderClockSkew {
			return formatUTC(t), "bmp_header_utc", nil
		}
		rawTS := formatUTC(t)
		return formatUTC(recvUTC), "collector_receive_utc_skew_fallback", &rawTS
	}
	return formatUTC(recvUTC), "collector_receive_utc", nil
}

func formatUTC(t time.Time) string {
	return t.UTC().Format("2006-01-02T15:04:05.000000Z")
}

func newPeerEvent(
	pph PerPeerHeader,
	tsISO, tsSrc, recvISO, routerAddr string,
	routerName *string,
	bmpMsgType, eventKind string,
	peerState *string,
	attrs map[string]any,
) DecodedEvent {
	pt := pph.PeerType
	asn := pph.PeerASN
	addr := pph.PeerAddress
	bgpID := pph.PeerBGPID
	pp := pph.PostPolicy
	return DecodedEvent{
		TimestampUTC:    tsISO,
		TimestampSource: tsSrc,
		ReceivedAtUTC:   recvISO,
		RouterAddress:   routerAddr,
		RouterName:      routerName,
		BMPMessageType:  bmpMsgType,
		EventKind:       eventKind,
		PeerType:        &pt,
		PeerASN:         &asn,
		PeerAddress:     &addr,
		PeerBGPID:       &bgpID,
		PeerState:       peerState,
		PostPolicy:      &pp,
		Attributes:      attrs,
	}
}

func decodeBGPUpdate(
	pph PerPeerHeader,
	bgpMsg []byte,
	tsISO, tsSrc, recvISO, routerAddr string,
	routerName *string,
) ([]DecodedEvent, error) {
	if len(bgpMsg) < BGPHeaderLen {
		return nil, fmt.Errorf("bgp message too short: %d bytes", len(bgpMsg))
	}
	// Verify 16-byte marker
	for i := 0; i < 16; i++ {
		if bgpMsg[i] != 0xff {
			return nil, errors.New("invalid bgp marker in bmp route monitoring")
		}
	}
	bgpLen := int(binary.BigEndian.Uint16(bgpMsg[16:18]))
	bgpType := bgpMsg[18]
	if bgpLen > len(bgpMsg) || bgpLen < BGPHeaderLen {
		return nil, fmt.Errorf("invalid bgp length=%d available=%d", bgpLen, len(bgpMsg))
	}
	if bgpType != BGPMsgTypeUpdate {
		return []DecodedEvent{newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "route_monitoring", "other", nil, map[string]any{
			"bgp_msg_type": bgpType,
		})}, nil
	}

	body := bgpMsg[BGPHeaderLen:bgpLen]
	if len(body) < 4 {
		return nil, fmt.Errorf("bgp update body too short: %d bytes", len(body))
	}

	withdrawnLen := int(binary.BigEndian.Uint16(body[0:2]))
	offset := 2
	if offset+withdrawnLen+2 > len(body) {
		return nil, fmt.Errorf("bgp withdrawn routes overflow: len=%d body=%d", withdrawnLen, len(body))
	}
	withdrawnPrefixes, err := decodeIPv4Prefixes(body[offset : offset+withdrawnLen])
	if err != nil {
		return nil, err
	}
	offset += withdrawnLen

	pathAttrLen := int(binary.BigEndian.Uint16(body[offset : offset+2]))
	offset += 2
	if offset+pathAttrLen > len(body) {
		return nil, fmt.Errorf("bgp path attributes overflow: len=%d body=%d", pathAttrLen, len(body))
	}

	parsedAttrs, err := parsePathAttributes(body[offset:offset+pathAttrLen], pph.Legacy2ByteAS)
	if err != nil {
		return nil, err
	}
	offset += pathAttrLen

	nlriPrefixes, err := decodeIPv4Prefixes(body[offset:])
	if err != nil {
		return nil, err
	}

	allWithdrawn := append(withdrawnPrefixes, parsedAttrs.mpUnreachPrefixes...)
	allAnnounced := append(nlriPrefixes, parsedAttrs.mpReachPrefixes...)

	// End-of-RIB marker: empty withdrawals, empty announcements
	if len(allWithdrawn) == 0 && len(allAnnounced) == 0 {
		return []DecodedEvent{newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "route_monitoring", "end_of_rib", nil, map[string]any{
			"end_of_rib": true,
		})}, nil
	}

	events := make([]DecodedEvent, 0, len(allWithdrawn)+len(allAnnounced))

	// Withdrawals (AS_PATH and NEXT_HOP intentionally remain nil!)
	for _, pfx := range allWithdrawn {
		p := pfx
		ev := newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "route_monitoring", "withdrawal", nil, nil)
		ev.Prefix = &p
		events = append(events, ev)
	}

	// Announcements
	nextHop := parsedAttrs.nextHop
	if nextHop == nil && parsedAttrs.mpReachNextHop != nil {
		nextHop = parsedAttrs.mpReachNextHop
	}
	for _, pfx := range allAnnounced {
		p := pfx
		ev := newPeerEvent(pph, tsISO, tsSrc, recvISO, routerAddr, routerName, "route_monitoring", "announcement", nil, nil)
		ev.Prefix = &p
		if parsedAttrs.asPathPresent {
			cp := make([]uint32, len(parsedAttrs.asPath))
			copy(cp, parsedAttrs.asPath)
			ev.ASPath = cp
			ev.ASPathRaw = parsedAttrs.asPathRaw
			ev.HasASSet = parsedAttrs.hasASSet
		}
		ev.NextHop = nextHop
		ev.LocalPref = parsedAttrs.localPref
		ev.MED = parsedAttrs.med
		ev.Origin = parsedAttrs.origin
		if len(parsedAttrs.communities) > 0 {
			cp := make([]string, len(parsedAttrs.communities))
			copy(cp, parsedAttrs.communities)
			ev.Communities = cp
		}
		events = append(events, ev)
	}

	return events, nil
}

type bgpPathAttrs struct {
	origin            *string
	asPathPresent     bool
	asPath            []uint32
	asPathRaw         *string
	hasASSet          bool
	nextHop           *string
	med               *uint32
	localPref         *uint32
	communities       []string
	mpReachNextHop    *string
	mpReachPrefixes   []string
	mpUnreachPrefixes []string
}

func parsePathAttributes(data []byte, legacy2ByteAS bool) (bgpPathAttrs, error) {
	var out bgpPathAttrs
	offset := 0
	for offset < len(data) {
		if offset+2 > len(data) {
			return out, errors.New("truncated bgp path attribute header")
		}
		flags := data[offset]
		code := data[offset+1]
		offset += 2

		var attrLen int
		if (flags & 0x10) != 0 {
			if offset+2 > len(data) {
				return out, errors.New("truncated extended bgp path attribute length")
			}
			attrLen = int(binary.BigEndian.Uint16(data[offset : offset+2]))
			offset += 2
		} else {
			if offset+1 > len(data) {
				return out, errors.New("truncated bgp path attribute length")
			}
			attrLen = int(data[offset])
			offset++
		}
		if offset+attrLen > len(data) {
			return out, fmt.Errorf("bgp path attribute %d overflows buffer", code)
		}
		val := data[offset : offset+attrLen]
		offset += attrLen

		switch code {
		case 1: // ORIGIN
			if len(val) == 1 {
				var o string
				switch val[0] {
				case 0:
					o = "IGP"
				case 1:
					o = "EGP"
				case 2:
					o = "INCOMPLETE"
				default:
					o = fmt.Sprintf("UNKNOWN_%d", val[0])
				}
				out.origin = &o
			}
		case 2: // AS_PATH
			asns, rawStr, hasSet := parseASPathAttr(val, legacy2ByteAS)
			out.asPathPresent = true
			out.asPath = asns
			out.asPathRaw = &rawStr
			out.hasASSet = hasSet
		case 3: // NEXT_HOP
			if len(val) == 4 {
				nh := netip.AddrFrom4([4]byte{val[0], val[1], val[2], val[3]}).String()
				out.nextHop = &nh
			}
		case 4: // MULTI_EXIT_DISC
			if len(val) == 4 {
				m := binary.BigEndian.Uint32(val)
				out.med = &m
			}
		case 5: // LOCAL_PREF
			if len(val) == 4 {
				lp := binary.BigEndian.Uint32(val)
				out.localPref = &lp
			}
		case 8: // COMMUNITIES
			for i := 0; i+4 <= len(val); i += 4 {
				hi := binary.BigEndian.Uint16(val[i : i+2])
				lo := binary.BigEndian.Uint16(val[i+2 : i+4])
				out.communities = append(out.communities, fmt.Sprintf("%d:%d", hi, lo))
			}
		case 14: // MP_REACH_NLRI
			nh, pfxs := parseMPReach(val)
			if nh != nil {
				out.mpReachNextHop = nh
			}
			out.mpReachPrefixes = append(out.mpReachPrefixes, pfxs...)
		case 15: // MP_UNREACH_NLRI
			pfxs := parseMPUnreach(val)
			out.mpUnreachPrefixes = append(out.mpUnreachPrefixes, pfxs...)
		}
	}
	return out, nil
}

func parseASPathAttr(val []byte, legacy2ByteAS bool) ([]uint32, string, bool) {
	asnSize := 4
	if legacy2ByteAS {
		asnSize = 2
	}
	asns := make([]uint32, 0)
	tokens := make([]string, 0)
	hasSet := false

	i := 0
	for i+2 <= len(val) {
		segType := val[i]
		segLen := int(val[i+1])
		i += 2
		if i+segLen*asnSize > len(val) {
			break
		}
		segASNs := make([]uint32, 0, segLen)
		for k := 0; k < segLen; k++ {
			var asn uint32
			if asnSize == 4 {
				asn = binary.BigEndian.Uint32(val[i : i+4])
			} else {
				asn = uint32(binary.BigEndian.Uint16(val[i : i+2]))
			}
			i += asnSize
			segASNs = append(segASNs, asn)
			asns = append(asns, asn)
		}
		if segType == 1 { // AS_SET
			hasSet = true
			parts := make([]string, len(segASNs))
			for idx, a := range segASNs {
				parts[idx] = fmt.Sprintf("%d", a)
			}
			tokens = append(tokens, "{"+strings.Join(parts, ",")+"}")
		} else {
			for _, a := range segASNs {
				tokens = append(tokens, fmt.Sprintf("%d", a))
			}
		}
	}
	return asns, strings.Join(tokens, " "), hasSet
}

func decodeIPv4Prefixes(data []byte) ([]string, error) {
	var prefixes []string
	i := 0
	for i < len(data) {
		prefixBits := int(data[i])
		i++
		if prefixBits > 32 {
			return nil, fmt.Errorf("invalid IPv4 prefix length: %d", prefixBits)
		}
		numBytes := (prefixBits + 7) / 8
		if i+numBytes > len(data) {
			return nil, errors.New("truncated IPv4 prefix")
		}
		var raw [4]byte
		copy(raw[:], data[i:i+numBytes])
		i += numBytes
		addr := netip.AddrFrom4(raw)
		pfx := netip.PrefixFrom(addr, prefixBits).Masked()
		prefixes = append(prefixes, pfx.String())
	}
	return prefixes, nil
}

func decodeIPv6Prefixes(data []byte) ([]string, error) {
	var prefixes []string
	i := 0
	for i < len(data) {
		prefixBits := int(data[i])
		i++
		if prefixBits > 128 {
			return nil, fmt.Errorf("invalid IPv6 prefix length: %d", prefixBits)
		}
		numBytes := (prefixBits + 7) / 8
		if i+numBytes > len(data) {
			return nil, errors.New("truncated IPv6 prefix")
		}
		var raw [16]byte
		copy(raw[:], data[i:i+numBytes])
		i += numBytes
		addr := netip.AddrFrom16(raw)
		pfx := netip.PrefixFrom(addr, prefixBits).Masked()
		prefixes = append(prefixes, pfx.String())
	}
	return prefixes, nil
}

func parseMPReach(val []byte) (*string, []string) {
	if len(val) < 5 {
		return nil, nil
	}
	afi := binary.BigEndian.Uint16(val[0:2])
	nhLen := int(val[3])
	offset := 4
	if offset+nhLen+1 > len(val) {
		return nil, nil
	}
	var nh *string
	if afi == 1 && nhLen >= 4 {
		s := netip.AddrFrom4([4]byte{val[offset], val[offset+1], val[offset+2], val[offset+3]}).String()
		nh = &s
	} else if afi == 2 && nhLen >= 16 {
		var b16 [16]byte
		copy(b16[:], val[offset:offset+16])
		s := netip.AddrFrom16(b16).String()
		nh = &s
	}
	offset += nhLen + 1 // skip reserved byte
	nlri := val[offset:]
	var pfxs []string
	if afi == 1 {
		pfxs, _ = decodeIPv4Prefixes(nlri)
	} else if afi == 2 {
		pfxs, _ = decodeIPv6Prefixes(nlri)
	}
	return nh, pfxs
}

func parseMPUnreach(val []byte) []string {
	if len(val) < 3 {
		return nil
	}
	afi := binary.BigEndian.Uint16(val[0:2])
	data := val[3:]
	if afi == 1 {
		pfxs, _ := decodeIPv4Prefixes(data)
		return pfxs
	}
	if afi == 2 {
		pfxs, _ := decodeIPv6Prefixes(data)
		return pfxs
	}
	return nil
}

func parseInfoTLVs(data []byte) map[string]any {
	attrs := map[string]any{}
	i := 0
	for i+4 <= len(data) {
		t := binary.BigEndian.Uint16(data[i : i+2])
		l := int(binary.BigEndian.Uint16(data[i+2 : i+4]))
		i += 4
		if i+l > len(data) {
			break
		}
		v := string(data[i : i+l])
		i += l
		switch t {
		case 0:
			attrs["string_info"] = v
		case 1:
			attrs["sys_descr"] = v
		case 2:
			attrs["sys_name"] = v
		default:
			attrs[fmt.Sprintf("tlv_%d", t)] = v
		}
	}
	return attrs
}

func parseTermTLVs(data []byte) map[string]any {
	attrs := map[string]any{}
	i := 0
	for i+4 <= len(data) {
		t := binary.BigEndian.Uint16(data[i : i+2])
		l := int(binary.BigEndian.Uint16(data[i+2 : i+4]))
		i += 4
		if i+l > len(data) {
			break
		}
		v := data[i : i+l]
		i += l
		if t == 0 {
			attrs["string_reason"] = string(v)
		} else if t == 1 && len(v) == 2 {
			attrs["reason_code"] = binary.BigEndian.Uint16(v)
		}
	}
	return attrs
}

func peerDownReasonText(code uint8) string {
	switch code {
	case 1:
		return "local_system_closed_bgp_notification"
	case 2:
		return "local_system_closed_fsm_event"
	case 3:
		return "remote_system_closed_bgp_notification"
	case 4:
		return "remote_system_closed_no_notification"
	case 5:
		return "info_no_longer_sent"
	case 6:
		return "local_system_closed_tlv"
	default:
		return fmt.Sprintf("unknown_reason_%d", code)
	}
}
