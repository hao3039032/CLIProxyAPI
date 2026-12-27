package helps

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/MoeForge/moego/base64"
	"github.com/MoeForge/moego/ojson"
	"github.com/klauspost/compress/zstd"
	log "github.com/sirupsen/logrus"
)

const (
	// CodexResponsesChainCacheTTL bounds how long a completed response stays
	// eligible for previous_response_id reconstruction in process memory.
	// Access refreshes the entry so active conversations survive long tool
	// loops. OpenAI-style chaining loses its cached-prefix benefit after ~30
	// minutes idle (clients such as the agent's ResponsesChainBreakMiddleware
	// break the chain at exactly 1800s), so retention past that window buys
	// nothing; the extra buffer avoids boundary races with client-side
	// break thresholds.
	CodexResponsesChainCacheTTL = 35 * time.Minute

	// CodexResponsesChainDiskTTL bounds on-disk snapshot retention; it only
	// needs to outlive deploys and restarts (minutes) plus the memory TTL,
	// so a couple of hours is ample while cutting sensitive transcript
	// retention to a minimum.
	CodexResponsesChainDiskTTL = 2 * time.Hour

	// CodexResponsesChainCacheMaxEntries bounds the number of in-memory
	// snapshots; the global byte budget is the primary memory limiter.
	CodexResponsesChainCacheMaxEntries = 1024

	// CodexResponsesChainHotMaxBytes is the strict hot-tier admission cap,
	// measured on the compressed record. Larger snapshots are written to disk
	// only and are decompressed on every lookup instead of being promoted.
	CodexResponsesChainHotMaxBytes = 512 << 10 // 512KiB

	// CodexResponsesChainCacheMaxBytesPerEntry skips oversized conversations
	// instead of trying to store a single huge transcript. Must exceed the
	// largest accepted request: gateways in front of this proxy allow ~100MB
	// single requests, and image-heavy transcripts embed multi-MB base64
	// blocks per turn (observed ~10MB turn-1, ceiling ~100MB). It is measured
	// on the raw JSON items before compression.
	CodexResponsesChainCacheMaxBytesPerEntry = 128 << 20 // 128MB

	// CodexResponsesChainCacheMaxTotalBytes bounds the in-memory hot cache in
	// compressed bytes. The on-disk store is the authoritative tier; memory
	// only accelerates lookups.
	CodexResponsesChainCacheMaxTotalBytes = 128 << 20 // 128MB

	// CodexResponsesChainDiskMaxTotalBytes bounds total on-disk snapshot
	// bytes; the throttled sweep deletes the oldest files beyond it.
	CodexResponsesChainDiskMaxTotalBytes = 8 << 30 // 8GB

	// codexResponsesChainPurgeInterval throttles the O(n) expiry purge and
	// disk sweep; expired entries are still rejected on lookup, so this only
	// delays memory and disk reclaim.
	codexResponsesChainPurgeInterval = 6 * time.Minute

	// codexResponsesChainCacheDir is the on-disk snapshot store, relative to
	// the process working directory. Deployments that want snapshots to
	// survive container recreation should volume-mount it.
	codexResponsesChainCacheDir = "responses-chain-cache"

	// codexResponsesChainDiskExt is the compressed snapshot file extension;
	// codexResponsesChainDiskLegacyExt covers files written before the zstd
	// switch and is still readable and swept.
	codexResponsesChainDiskExt       = ".json.zst"
	codexResponsesChainDiskLegacyExt = ".json.gz"

	// codexResponsesChainTempPattern names the temp files of in-progress
	// snapshot writes; the resp id is not known when a streamed turn starts.
	codexResponsesChainTempPattern = "snapshot.*.tmp"
)

// codexResponsesChainNow is injectable so TTL behaviour is testable without
// sleeping. It is swapped without synchronization: chain tests must not use
// t.Parallel() while overriding it (and parallel tests in this package must
// not exercise the chain cache).
var codexResponsesChainNow = time.Now

// codexResponsesChainDir is injectable for tests.
var codexResponsesChainDir = codexResponsesChainCacheDir

// SetCodexResponsesChainDirForTest redirects the on-disk snapshot store to dir
// and returns a func restoring the previous directory. It is for tests only
// (e.g. a package TestMain keeping snapshots out of the source tree) and is
// not safe for concurrent use with the chain cache or other callers.
func SetCodexResponsesChainDirForTest(dir string) (restore func()) {
	original := codexResponsesChainDir
	codexResponsesChainDir = dir
	return func() { codexResponsesChainDir = original }
}

var codexResponsesChainLastSweep time.Time

// codexResponsesChainEncoderPoolSize bounds the pooled zstd encoders; the
// pool is a non-blocking channel so a steady set survives GC (unlike
// sync.Pool) and no request ever waits for an encoder.
const codexResponsesChainEncoderPoolSize = 4

var (
	codexResponsesChainZstdDecoder *zstd.Decoder
	// codexResponsesChainEncoders reuses a few encoders across snapshot writes.
	codexResponsesChainEncoders = make(chan *zstd.Encoder, codexResponsesChainEncoderPoolSize)
)

func init() {
	if decoder, errDecoder := zstd.NewReader(nil); errDecoder == nil {
		codexResponsesChainZstdDecoder = decoder
	}
}

// codexResponsesChainAcquireEncoder takes a pooled encoder or creates one.
func codexResponsesChainAcquireEncoder() (*zstd.Encoder, error) {
	select {
	case encoder := <-codexResponsesChainEncoders:
		return encoder, nil
	default:
		return zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedFastest), zstd.WithEncoderConcurrency(1), zstd.WithWindowSize(128<<10), zstd.WithLowerEncoderMem(true))
	}
}

// codexResponsesChainReleaseEncoder parks an encoder; a full pool drops it.
func codexResponsesChainReleaseEncoder(encoder *zstd.Encoder) {
	encoder.Reset(nil)
	select {
	case codexResponsesChainEncoders <- encoder:
	default:
	}
}

// codexResponsesChainEntry is a hot-tier snapshot: the compressed record in
// the on-disk format, so the hot tier never retains a request or response
// buffer and its budget is accounted in compressed bytes.
type codexResponsesChainEntry struct {
	data     []byte
	bytes    int
	lastSeen time.Time
}

var (
	codexResponsesChainMu         sync.Mutex
	codexResponsesChainEntries    = make(map[string]*codexResponsesChainEntry)
	codexResponsesChainTotalBytes int
)

// codexResponsesChainDiskRecord is the decoded snapshot. The decoded frames
// hold {"input":[...],"output":[...],"recorded_at":N} with the items embedded
// as raw JSON; files written by earlier builds hold base64 strings per item
// and are still decoded. Input and Output are views into the decoded payload.
type codexResponsesChainDiskRecord struct {
	Input      [][]byte
	Output     [][]byte
	RecordedAt int64
}

// codexResponsesChainItems is a JSON array of snapshot items as zero-copy
// views of the buffer they were parsed from; rawBytes is their total size.
type codexResponsesChainItems struct {
	views    [][]byte
	rawBytes int
}

// codexResponsesChainItemsOf returns the items of the array at path in body
// as views of body, and whether body has such an array.
func codexResponsesChainItemsOf(body []byte, path string) (codexResponsesChainItems, bool) {
	result := ojson.GetBytesNoCopy(body, path)
	if !result.Exists() || !result.IsArray() {
		return codexResponsesChainItems{}, false
	}
	parsed := result.Array()
	items := codexResponsesChainItems{views: make([][]byte, 0, len(parsed))}
	for _, item := range parsed {
		view := codexResponsesChainItemView(body, item)
		if len(view) == 0 {
			continue
		}
		items.views = append(items.views, view)
		items.rawBytes += len(view)
	}
	return items, true
}

// codexResponsesChainItemView returns item.Raw as a view of body (Result.Index
// is the item offset in body), or a copy when the offset does not line up.
func codexResponsesChainItemView(body []byte, item ojson.Result) []byte {
	if item.Index > 0 && item.Index+len(item.Raw) <= len(body) {
		view := body[item.Index : item.Index+len(item.Raw)]
		if string(view) == item.Raw {
			return view
		}
	}
	return []byte(item.Raw)
}

// codexResponsesChainRecordable reports whether a snapshot made of the input
// (item count and raw bytes) and the output items is kept at all.
func codexResponsesChainRecordable(inputItems, inputRawBytes int, output codexResponsesChainItems) bool {
	if inputItems == 0 && len(output.views) == 0 {
		return false
	}
	if rawBytes := inputRawBytes + output.rawBytes; rawBytes > CodexResponsesChainCacheMaxBytesPerEntry {
		log.Infof("codex responses chain: skip recording entry with rawBytes=%d over per-entry cap %d", rawBytes, CodexResponsesChainCacheMaxBytesPerEntry)
		return false
	}
	return true
}

// RecordCodexResponsesChainSnapshot stores the conversation snapshot of a
// completed Codex response so a later incremental request referencing it via
// previous_response_id can be rebuilt into a full stateless transcript.
// upstreamBody is the request body the upstream accepted; completedData is the
// native response.completed payload carrying response.id and response.output.
// Both are read through zero-copy views and neither is retained.
// A non-empty replacesRespID (the snapshot consumed while repairing this
// request) is folded away in memory; its disk file is removed only once the
// successor is durably recorded, so a failed disk write never orphans the
// parent's last persistent copy.
func RecordCodexResponsesChainSnapshot(upstreamBody, completedData []byte, replacesRespID ...string) {
	var parent string
	if len(replacesRespID) != 0 {
		parent = replacesRespID[0]
	}
	PrepareCodexResponsesChainSnapshotInput(upstreamBody, parent).Complete(completedData)
}

// CodexResponsesChainPending is the input half of a streamed turn's snapshot.
// It is prepared once the upstream accepted the request so the request body
// can be released before the response is consumed, and finished with the
// output once the response completes. Exactly one of Complete or Abort must
// run; both are no-ops on nil and idempotent.
type CodexResponsesChainPending struct {
	writer         *codexResponsesChainSnapshotWriter
	replacesRespID string
}

// PrepareCodexResponsesChainSnapshotInput compresses the input items of the
// final upstream body into a temp snapshot file and the hot-tier collector.
// The body is read through zero-copy views and not retained. It returns nil
// when the body has no input array or it exceeds the per-entry cap.
func PrepareCodexResponsesChainSnapshotInput(upstreamBody []byte, replacesRespID string) *CodexResponsesChainPending {
	input, okInput := codexResponsesChainItemsOf(upstreamBody, "input")
	if !okInput || input.rawBytes > CodexResponsesChainCacheMaxBytesPerEntry {
		return nil
	}
	writer := startCodexResponsesChainSnapshotWriter(input)
	if writer == nil {
		return nil
	}
	return &CodexResponsesChainPending{writer: writer, replacesRespID: strings.Clone(strings.TrimSpace(replacesRespID))}
}

// PrepareCodexResponsesChainSnapshotInputDoc compresses the finalized input
// array of doc into a temp snapshot file and the hot-tier collector. The doc
// is streamed so no serialized copy of the request body is materialized. It
// returns nil when doc has no input array or the input exceeds the per-entry
// cap.
func PrepareCodexResponsesChainSnapshotInputDoc(doc *ojson.Doc, replacesRespID string) *CodexResponsesChainPending {
	if doc == nil || doc.Len() == 0 {
		return nil
	}
	var writer *codexResponsesChainSnapshotWriter
	var tooLarge bool
	errScan := withDocScanner(doc, func(s *docJSONScanner) error {
		first, errFirst := s.skipSpace()
		if errFirst != nil || first != '{' {
			return errFirst
		}
		return s.scanObjectEntries(func(key string, truncated bool, valFirst byte) (bool, error) {
			if truncated || key != "input" {
				return false, s.skipValue(valFirst)
			}
			if valFirst != '[' {
				return true, nil
			}
			w, errInput := newCodexResponsesChainSnapshotWriterFromInput(s, valFirst)
			if errInput != nil {
				if errors.Is(errInput, errCodexResponsesChainInputTooLarge) {
					tooLarge = true
					return true, nil
				}
				return true, errInput
			}
			writer = w
			return true, nil
		})
	})
	if errScan != nil {
		if writer != nil {
			writer.abort()
		}
		if !errors.Is(errScan, errCodexResponsesChainInputTooLarge) && !errors.Is(errScan, errDocScanInvalid) {
			log.Warnf("codex responses chain: snapshot input scan failed: %v", errScan)
		}
		return nil
	}
	if writer == nil || tooLarge {
		return nil
	}
	return &CodexResponsesChainPending{writer: writer, replacesRespID: strings.Clone(strings.TrimSpace(replacesRespID))}
}

// Complete records the finished turn from the native response.completed
// payload (response.id and response.output); the payload is consumed
// synchronously and not retained.
func (p *CodexResponsesChainPending) Complete(completedData []byte) {
	if p == nil || p.writer == nil {
		return
	}
	writer := p.writer
	p.writer = nil
	respID := strings.Clone(strings.TrimSpace(ojson.GetBytesNoCopy(completedData, "response.id").String()))
	output, okOutput := codexResponsesChainItemsOf(completedData, "response.output")
	if respID == "" || !okOutput || !codexResponsesChainRecordable(writer.inputItems, writer.rawBytes, output) {
		writer.abort()
		return
	}
	parent := p.replacesRespID
	if parent == respID {
		parent = ""
	}
	finishCodexResponsesChainSnapshot(writer, respID, output, parent)
}

// Abort discards the pending snapshot of a turn that failed, was cancelled or
// never completed, removing its temp file.
func (p *CodexResponsesChainPending) Abort() {
	if p != nil && p.writer != nil {
		p.writer.abort()
		p.writer = nil
	}
}

// The writer holds only compressed bytes and bookkeeping between frames.
type codexResponsesChainSnapshotWriter struct {
	file            *os.File
	path            string
	hot             []byte
	diskErr         error
	inputItems      int
	outputItems     int
	rawBytes        int
	compressedBytes int
}

// startCodexResponsesChainSnapshotWriter writes the input part. A temp file is
// used when the disk accepts one; otherwise the snapshot still compresses
// into memory so a small record survives the disk failure.
func startCodexResponsesChainSnapshotWriter(input codexResponsesChainItems) *codexResponsesChainSnapshotWriter {
	writer := &codexResponsesChainSnapshotWriter{}
	writer.file, writer.diskErr = createCodexResponsesChainTempFile()
	if writer.file != nil {
		writer.path = writer.file.Name()
	}
	if errInput := writer.writeInput(input); errInput != nil {
		writer.abort()
		log.Warnf("codex responses chain: snapshot input dropped: %v", errInput)
		return nil
	}
	return writer
}

var errCodexResponsesChainInputTooLarge = errors.New("codex responses chain input exceeds cap")

func newCodexResponsesChainSnapshotWriter() *codexResponsesChainSnapshotWriter {
	writer := &codexResponsesChainSnapshotWriter{}
	writer.file, writer.diskErr = createCodexResponsesChainTempFile()
	if writer.file != nil {
		writer.path = writer.file.Name()
	}
	return writer
}

// newCodexResponsesChainSnapshotWriterFromInput streams the input array from
// the JSON scanner into the first compressed frame without materializing the
// request body or its items.
func newCodexResponsesChainSnapshotWriterFromInput(s *docJSONScanner, valFirst byte) (*codexResponsesChainSnapshotWriter, error) {
	writer := newCodexResponsesChainSnapshotWriter()
	if errInput := writer.writeInputStreaming(s, valFirst); errInput != nil {
		writer.abort()
		return nil, errInput
	}
	return writer, nil
}

func (w *codexResponsesChainSnapshotWriter) writeInputStreaming(s *docJSONScanner, valFirst byte) error {
	encoder, errEncoder := codexResponsesChainAcquireEncoder()
	if errEncoder != nil {
		return errEncoder
	}
	encoder.Reset(w)
	dst := bufio.NewWriterSize(encoder, 32<<10)
	var writeErr error
	var inputItems int
	var rawBytes int64
	if _, writeErr = dst.WriteString(`{"input":[`); writeErr == nil {
		elemFirst, errSpace := s.skipSpace()
		if errSpace != nil {
			writeErr = errSpace
		} else if elemFirst != ']' {
			for {
				if inputItems > 0 {
					if errComma := dst.WriteByte(','); errComma != nil {
						writeErr = errComma
						break
					}
				}
				n, errCopy := s.copyValue(elemFirst, dst)
				if errCopy != nil {
					writeErr = errCopy
					break
				}
				if n > 0 {
					inputItems++
					rawBytes += n
					if rawBytes > CodexResponsesChainCacheMaxBytesPerEntry {
						writeErr = errCodexResponsesChainInputTooLarge
						break
					}
				}
				sep, errSpace := s.skipSpace()
				if errSpace != nil {
					writeErr = errSpace
					break
				}
				if sep == ']' {
					break
				}
				if sep != ',' {
					writeErr = errDocScanInvalid
					break
				}
				elemFirst, errSpace = s.skipSpace()
				if errSpace != nil {
					writeErr = errSpace
					break
				}
			}
		}
	}
	if writeErr == nil {
		writeErr = dst.WriteByte(']')
	}
	if writeErr == nil {
		writeErr = dst.Flush()
	}
	errClose := encoder.Close()
	codexResponsesChainReleaseEncoder(encoder)
	if writeErr != nil {
		return writeErr
	}
	if errClose != nil {
		return errClose
	}
	w.inputItems = inputItems
	w.rawBytes = int(rawBytes)
	return nil
}

// finishCodexResponsesChainSnapshot appends the output part, seals the record
// and publishes it to both tiers.
func finishCodexResponsesChainSnapshot(writer *codexResponsesChainSnapshotWriter, respID string, output codexResponsesChainItems, foldedParent string) {
	now := codexResponsesChainNow()
	if errOutput := writer.writeOutput(output, now.Unix()); errOutput != nil {
		writer.abort()
		log.Warnf("codex responses chain: snapshot resp=%s dropped: %v", respID, errOutput)
		return
	}
	compressed, diskWriteOK := writer.seal(respID)
	inMemory := storeCodexResponsesChainSnapshot(respID, compressed, diskWriteOK, foldedParent, now)
	if !diskWriteOK && inMemory {
		log.Warnf("codex responses chain: snapshot resp=%s kept in memory only: %v", respID, writer.diskErr)
	}
	if inMemory || diskWriteOK {
		log.Infof("codex responses chain: recorded snapshot resp=%s inputItems=%d outputItems=%d rawBytes=%d compressedBytes=%d memory=%t disk=%t folds=%s", respID, writer.inputItems, writer.outputItems, writer.rawBytes, writer.compressedBytes, inMemory, diskWriteOK, foldedParent)
		return
	}
	log.Warnf("codex responses chain: snapshot resp=%s not persisted: compressedBytes=%d over hot cap %d and disk write failed: %v", respID, writer.compressedBytes, CodexResponsesChainHotMaxBytes, writer.diskErr)
}

// Each part is an independent zstd frame, so a long stream never pins an
// encoder. The decoded frames concatenate to the original JSON record.
func (w *codexResponsesChainSnapshotWriter) writeInput(items codexResponsesChainItems) error {
	w.inputItems = len(items.views)
	w.rawBytes = items.rawBytes
	return w.writeFrame(`{"input":[`, items.views, `]`)
}

func (w *codexResponsesChainSnapshotWriter) writeOutput(items codexResponsesChainItems, recordedAt int64) error {
	w.outputItems = len(items.views)
	w.rawBytes += items.rawBytes
	return w.writeFrame(`,"output":[`, items.views, `],"recorded_at":`+strconv.FormatInt(recordedAt, 10)+`}`)
}

func (w *codexResponsesChainSnapshotWriter) writeFrame(prefix string, items [][]byte, suffix string) error {
	encoder, err := codexResponsesChainAcquireEncoder()
	if err != nil {
		return err
	}
	encoder.Reset(w)
	err = codexResponsesChainWriteItems(encoder, prefix, items, suffix)
	errClose := encoder.Close()
	codexResponsesChainReleaseEncoder(encoder)
	if err != nil {
		return err
	}
	return errClose
}

func codexResponsesChainWriteItems(dst io.Writer, prefix string, items [][]byte, suffix string) error {
	if _, errWrite := io.WriteString(dst, prefix); errWrite != nil {
		return errWrite
	}
	for i, item := range items {
		if i > 0 {
			if _, errWrite := io.WriteString(dst, ","); errWrite != nil {
				return errWrite
			}
		}
		if _, errWrite := dst.Write(item); errWrite != nil {
			return errWrite
		}
	}
	_, errWrite := io.WriteString(dst, suffix)
	return errWrite
}

// Write receives compressed bytes. Disk failure must not interrupt encoding
// since the entire record may still fit in memory. Grow the hot copy only as
// needed: a long-running text stream should not reserve the full 512 KiB.
func (w *codexResponsesChainSnapshotWriter) Write(p []byte) (int, error) {
	if w.file != nil {
		if _, errWrite := w.file.Write(p); errWrite != nil {
			w.diskErr = errWrite
			w.abort()
		}
	}
	w.compressedBytes += len(p)
	if w.compressedBytes > CodexResponsesChainHotMaxBytes {
		w.hot = nil
		return len(p), nil
	}
	if w.compressedBytes > cap(w.hot) {
		size := min(CodexResponsesChainHotMaxBytes, max(w.compressedBytes, 2*cap(w.hot)))
		w.hot = append(make([]byte, 0, size), w.hot...)
	}
	w.hot = append(w.hot, p...)
	return len(p), nil
}

// Publish only after both frames and the file close have succeeded.
func (w *codexResponsesChainSnapshotWriter) seal(respID string) ([]byte, bool) {
	if w.file == nil {
		return w.hot, false
	}
	defer codexResponsesChainUntrackTemp(w.path)
	w.diskErr = w.file.Close()
	w.file = nil
	if w.diskErr == nil {
		if !codexResponsesChainSafeFileName(respID) {
			w.diskErr = errors.New("unsafe snapshot file name")
		} else {
			w.diskErr = os.Rename(w.path, filepath.Join(codexResponsesChainDir, respID+codexResponsesChainDiskExt))
		}
	}
	if w.diskErr != nil {
		_ = os.Remove(w.path)
	}
	return w.hot, w.diskErr == nil
}

func (w *codexResponsesChainSnapshotWriter) abort() {
	if w.file != nil {
		_ = w.file.Close()
		_ = os.Remove(w.path)
		w.file = nil
		codexResponsesChainUntrackTemp(w.path)
	}
}

// codexResponsesChainActiveTemps holds the temp files of in-flight snapshot
// writers: a long stream keeps its input frame on disk until the response
// completes, and the disk sweep must not reap that file. Temp files left by a
// crash are not tracked and are therefore reclaimed.
var (
	codexResponsesChainTempMu      sync.Mutex
	codexResponsesChainActiveTemps = make(map[string]struct{})
)

func createCodexResponsesChainTempFile() (*os.File, error) {
	if errMkdir := os.MkdirAll(codexResponsesChainDir, 0o700); errMkdir != nil {
		return nil, errMkdir
	}
	// Unique temp name: concurrent writers must not share a .tmp path or they
	// interleave bytes before the rename. CreateTemp creates the file with
	// 0o600 permissions.
	file, errTemp := os.CreateTemp(codexResponsesChainDir, codexResponsesChainTempPattern)
	if errTemp != nil {
		return nil, errTemp
	}
	codexResponsesChainTempMu.Lock()
	codexResponsesChainActiveTemps[file.Name()] = struct{}{}
	codexResponsesChainTempMu.Unlock()
	return file, nil
}

func codexResponsesChainUntrackTemp(path string) {
	if path == "" {
		return
	}
	codexResponsesChainTempMu.Lock()
	delete(codexResponsesChainActiveTemps, path)
	codexResponsesChainTempMu.Unlock()
}

// RepairCodexResponsesChainInput rebuilds the full conversation input for an
// incremental Responses request that relies on server-side state through
// previous_response_id. The Codex HTTP upstream is stateless (requests are
// forwarded with store:false), so the cached snapshot of the referenced
// response is replayed in front of the new items, giving the upstream the
// exact shape a full-history client would send. Bodies without a string
// previous_response_id, cache misses, and inputs that already replay the
// cached items are returned unchanged. The previous_response_id field itself
// is left in place for the caller to remove.
func RepairCodexResponsesChainInput(body []byte) []byte {
	updated, _, _ := RepairCodexResponsesChainInputWithResult(body)
	return updated
}

// RepairCodexResponsesChainInputWithResult behaves like
// RepairCodexResponsesChainInput and additionally returns the resp id whose
// snapshot was consumed to rebuild the input (so the caller can fold it away
// once this turn's response completes) and the resp id of a missing snapshot: the request relies on previous_response_id chaining
// but neither cache tier holds that id. The Codex upstream is stateless, so
// forwarding such a request can only fail with an orphaned-tool-call
// rejection; callers that can surface an error to the client should return a
// previous_response_not_found response instead of forwarding.
func RepairCodexResponsesChainInputWithResult(body []byte) (updated []byte, parentRespID, missingRespID string) {
	if len(body) == 0 {
		return body, "", ""
	}
	doc := ojson.NewDoc(body)
	parentRespID, missingRespID = RepairCodexResponsesChainInputDoc(doc)
	if parentRespID == "" {
		return body, "", missingRespID
	}
	return doc.Bytes(), parentRespID, ""
}

// RepairCodexResponsesChainInputDoc is the *ojson.Doc form of
// RepairCodexResponsesChainInputWithResult: it rebuilds the input in place on
// the caller's doc so executors keep a single doc across mutation stages and
// serialize only once at the final exit. It returns the resp id whose snapshot
// was consumed (empty when the doc was left unchanged) and the resp id of a
// missing snapshot. Both ids are owned copies: the no-copy result aliases the
// doc, and streaming callers keep the parent id after the request body is gone.
func RepairCodexResponsesChainInputDoc(doc *ojson.Doc) (parentRespID, missingRespID string) {
	if doc == nil {
		return "", ""
	}
	previous := doc.Get("previous_response_id")
	if previous.Type != ojson.String {
		return "", ""
	}
	// The id may become a promoted cache key or outlive this request in a stream.
	respID := strings.Clone(strings.TrimSpace(previous.String()))
	if respID == "" {
		return "", ""
	}
	record, ok := lookupCodexResponsesChainEntry(respID)
	if !ok {
		log.Infof("codex responses chain: cache miss for previous_response_id=%s", respID)
		return "", respID
	}
	input := doc.Get("input")
	if !input.Exists() || !input.IsArray() {
		return "", ""
	}
	items := input.Array()
	if codexResponsesChainInputAlreadyReplayed(record.Output, items) {
		return "", ""
	}
	rebuilt := make([][]byte, 0, len(record.Input)+len(record.Output)+len(items))
	rebuilt = append(rebuilt, record.Input...)
	rebuilt = append(rebuilt, record.Output...)
	for _, item := range items {
		if len(item.Raw) == 0 {
			continue
		}
		rebuilt = append(rebuilt, []byte(item.Raw))
	}
	// Clients that echo output items back (e.g. reasoning items preserved
	// across store:false turns) re-send items already present in the cached
	// transcript; keep only the first occurrence of each id.
	rebuilt = dedupeCodexResponsesChainItemsByID(rebuilt)
	if errSet := doc.SetRawBytes("input", codexResponsesChainJoinItems(rebuilt)); errSet != nil {
		return "", ""
	}
	log.Infof("codex responses chain: rebuilt input for previous_response_id=%s cachedInput=%d cachedOutput=%d newItems=%d rebuilt=%d", respID, len(record.Input), len(record.Output), len(items), len(rebuilt))
	return respID, ""
}

// NewCodexResponsesChainMissingStatusErr builds the client-facing error for a
// previous_response_id whose snapshot is in neither the memory nor the disk
// tier (the missingRespID reported by RepairCodexResponsesChainInputWithResult):
// an actionable 400 with error.code=previous_response_not_found and
// error.param=previous_response_id, letting chaining clients (e.g. LangChain
// agents) detect the stale id and retry with the full conversation history.
func NewCodexResponsesChainMissingStatusErr(missingRespID string) (int, []byte) {
	doc := ojson.NewDocString(`{"error":{}}`)
	_ = doc.Set("error.code", "previous_response_not_found")
	_ = doc.Set("error.type", "invalid_request_error")
	_ = doc.Set("error.param", "previous_response_id")
	_ = doc.Set("error.message", "No cached response found for previous_response_id '"+missingRespID+"'. This proxy forwards statelessly; after cache expiry or a restart the stored continuation is gone. Resend the full conversation input without previous_response_id to continue.")
	return 400, doc.Bytes()
}

// ClearCodexResponsesChainCache resets all in-memory and on-disk snapshots.
func ClearCodexResponsesChainCache() {
	codexResponsesChainMu.Lock()
	codexResponsesChainEntries = make(map[string]*codexResponsesChainEntry)
	codexResponsesChainTotalBytes = 0
	codexResponsesChainLastSweep = time.Time{}
	codexResponsesChainMu.Unlock()
	if entries, errList := os.ReadDir(codexResponsesChainDir); errList == nil {
		for _, entry := range entries {
			name := entry.Name()
			if strings.HasSuffix(name, codexResponsesChainDiskExt) || strings.HasSuffix(name, codexResponsesChainDiskLegacyExt) || strings.HasSuffix(name, ".tmp") {
				_ = os.Remove(filepath.Join(codexResponsesChainDir, name))
			}
		}
	}
}

// lookupCodexResponsesChainEntry returns the snapshot for respID from the hot
// tier, decoding its compressed record, or from the disk store, promoting a
// record that fits the hot admission cap.
func lookupCodexResponsesChainEntry(respID string) (codexResponsesChainDiskRecord, bool) {
	now := codexResponsesChainNow()
	codexResponsesChainMu.Lock()
	entry, ok := codexResponsesChainEntries[respID]
	if ok && now.Sub(entry.lastSeen) <= CodexResponsesChainCacheTTL {
		entry.lastSeen = now
		compressed := entry.data
		codexResponsesChainMu.Unlock()
		if record, okDecode := decodeCodexResponsesChainSnapshot(compressed); okDecode {
			return record, true
		}
		// Never expected: drop the unreadable record in favour of the disk copy.
		log.Warnf("codex responses chain: dropping unreadable hot snapshot resp=%s", respID)
		codexResponsesChainMu.Lock()
		if current, okCurrent := codexResponsesChainEntries[respID]; okCurrent && current == entry {
			codexResponsesChainTotalBytes -= entry.bytes
			delete(codexResponsesChainEntries, respID)
		}
		codexResponsesChainMu.Unlock()
	} else {
		if ok {
			codexResponsesChainTotalBytes -= entry.bytes
			delete(codexResponsesChainEntries, respID)
		}
		codexResponsesChainMu.Unlock()
	}

	// Memory miss: fall back to the on-disk store and promote it.
	record, compressed, ok := readCodexResponsesChainDisk(respID, now)
	if !ok {
		return codexResponsesChainDiskRecord{}, false
	}
	log.Infof("codex responses chain: disk hit for previous_response_id=%s", respID)
	if len(compressed) <= CodexResponsesChainHotMaxBytes {
		codexResponsesChainMu.Lock()
		// A newer hot entry may have been published during the disk read.
		if codexResponsesChainEntries[respID] == nil {
			putCodexResponsesChainHotLocked(respID, compressed, now)
			evictCodexResponsesChainLocked()
		}
		codexResponsesChainMu.Unlock()
	}
	return record, true
}

// storeCodexResponsesChainSnapshot publishes a finished record: the hot tier
// when its compressed bytes were retained, the fold of the replaced parent
// and the eviction pass. It reports whether the record ended up in memory.
// The parent's memory copy is folded only once the successor exists in some
// tier, and its disk copy only once the successor is on disk, so a successor
// that was persisted nowhere never orphans the chain.
func storeCodexResponsesChainSnapshot(respID string, compressed []byte, diskWriteOK bool, foldedParent string, now time.Time) bool {
	codexResponsesChainMu.Lock()
	defer codexResponsesChainMu.Unlock()
	sweepCodexResponsesChainLocked(now)
	putCodexResponsesChainHotLocked(respID, compressed, now)
	evictCodexResponsesChainLocked()
	_, inMemory := codexResponsesChainEntries[respID]
	if foldedParent != "" {
		if inMemory || diskWriteOK {
			if parent, ok := codexResponsesChainEntries[foldedParent]; ok {
				codexResponsesChainTotalBytes -= parent.bytes
				delete(codexResponsesChainEntries, foldedParent)
			}
		}
		if diskWriteOK {
			deleteCodexResponsesChainDisk(foldedParent)
		}
	}
	return inMemory
}

// putCodexResponsesChainHotLocked replaces any previous record of respID with
// the compressed record when it fits the strict admission cap, and with
// nothing otherwise, so a stale smaller record never outlives a larger
// successor. Callers hold codexResponsesChainMu.
func putCodexResponsesChainHotLocked(respID string, compressed []byte, now time.Time) {
	if existing, ok := codexResponsesChainEntries[respID]; ok {
		codexResponsesChainTotalBytes -= existing.bytes
		delete(codexResponsesChainEntries, respID)
	}
	if len(compressed) == 0 || len(compressed) > CodexResponsesChainHotMaxBytes {
		return
	}
	// Account for retained capacity, including spare space after growth.
	codexResponsesChainEntries[respID] = &codexResponsesChainEntry{data: compressed, bytes: cap(compressed), lastSeen: now}
	codexResponsesChainTotalBytes += cap(compressed)
}

func codexResponsesChainJoinItems(items [][]byte) []byte {
	var buf bytes.Buffer
	buf.WriteByte('[')
	for i, item := range items {
		if i > 0 {
			buf.WriteByte(',')
		}
		buf.Write(item)
	}
	buf.WriteByte(']')
	return buf.Bytes()
}

// codexResponsesChainSafeFileName reports whether a resp id is safe to use as
// a cache file name stem.
func codexResponsesChainSafeFileName(respID string) bool {
	if len(respID) == 0 || len(respID) > 128 {
		return false
	}
	for _, r := range respID {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-', r == '.':
		default:
			return false
		}
	}
	return !strings.Contains(respID, "..")
}

// codexResponsesChainDecompress accepts both zstd and gzip payloads so files
// written before the zstd switch remain readable until their TTL expires.
// A zstd payload may hold several concatenated frames (a streamed turn writes
// its input and output as two frames); DecodeAll handles them all.
func codexResponsesChainDecompress(raw []byte) ([]byte, bool) {
	if len(raw) >= 4 && raw[0] == 0x28 && raw[1] == 0xB5 && raw[2] == 0x2F && raw[3] == 0xFD {
		if codexResponsesChainZstdDecoder == nil {
			return nil, false
		}
		decoded, errDecode := codexResponsesChainZstdDecoder.DecodeAll(raw, nil)
		if errDecode != nil {
			return nil, false
		}
		return decoded, true
	}
	gzipReader, errGzip := gzip.NewReader(bytes.NewReader(raw))
	if errGzip != nil {
		return nil, false
	}
	decoded, errAll := io.ReadAll(gzipReader)
	_ = gzipReader.Close()
	if errAll != nil {
		return nil, false
	}
	return decoded, true
}

// decodeCodexResponsesChainSnapshot decodes a compressed record (hot-tier data
// or the bytes of a snapshot file).
func decodeCodexResponsesChainSnapshot(compressed []byte) (codexResponsesChainDiskRecord, bool) {
	payload, okDecompress := codexResponsesChainDecompress(compressed)
	if !okDecompress {
		return codexResponsesChainDiskRecord{}, false
	}
	return decodeCodexResponsesChainDiskRecord(payload)
}

// readCodexResponsesChainDisk reads the snapshot file of respID and returns
// its record together with the file bytes (the compressed record a disk hit
// promotes into the hot tier). Unreadable, empty and expired files are removed.
func readCodexResponsesChainDisk(respID string, now time.Time) (codexResponsesChainDiskRecord, []byte, bool) {
	if !codexResponsesChainSafeFileName(respID) {
		return codexResponsesChainDiskRecord{}, nil, false
	}
	path := filepath.Join(codexResponsesChainDir, respID+codexResponsesChainDiskExt)
	if _, errStat := os.Stat(path); errStat != nil {
		path = filepath.Join(codexResponsesChainDir, respID+codexResponsesChainDiskLegacyExt)
	}
	remove := func() { _ = os.Remove(path) }
	raw, errRead := os.ReadFile(path)
	if errRead != nil {
		return codexResponsesChainDiskRecord{}, nil, false
	}
	record, okDecode := decodeCodexResponsesChainSnapshot(raw)
	if !okDecode {
		remove()
		return codexResponsesChainDiskRecord{}, nil, false
	}
	if len(record.Input) == 0 && len(record.Output) == 0 {
		remove()
		return codexResponsesChainDiskRecord{}, nil, false
	}
	if now.Sub(time.Unix(record.RecordedAt, 0)) > CodexResponsesChainDiskTTL {
		remove()
		return codexResponsesChainDiskRecord{}, nil, false
	}
	return record, raw, true
}

// decodeCodexResponsesChainDiskRecord decodes the JSON record; the items are
// returned as views of payload.
func decodeCodexResponsesChainDiskRecord(payload []byte) (codexResponsesChainDiskRecord, bool) {
	if !ojson.ValidBytes(payload) {
		return codexResponsesChainDiskRecord{}, false
	}
	input, okInput := decodeCodexResponsesChainDiskItems(payload, ojson.GetBytesNoCopy(payload, "input"))
	output, okOutput := decodeCodexResponsesChainDiskItems(payload, ojson.GetBytesNoCopy(payload, "output"))
	if !okInput || !okOutput {
		return codexResponsesChainDiskRecord{}, false
	}
	return codexResponsesChainDiskRecord{
		Input:      input,
		Output:     output,
		RecordedAt: ojson.GetBytesNoCopy(payload, "recorded_at").Int(),
	}, true
}

func decodeCodexResponsesChainDiskItems(payload []byte, result ojson.Result) ([][]byte, bool) {
	if !result.Exists() || result.Type == ojson.Null {
		return nil, true
	}
	if !result.IsArray() {
		return nil, false
	}
	items := result.Array()
	out := make([][]byte, 0, len(items))
	for _, item := range items {
		if item.Type == ojson.String {
			// Legacy record: encoding/json stored each []byte item as base64.
			decoded, errDecode := base64.StdEncoding.DecodeString(item.String())
			if errDecode != nil || !ojson.ValidBytes(decoded) {
				return nil, false
			}
			out = append(out, decoded)
			continue
		}
		if view := codexResponsesChainItemView(payload, item); len(view) > 0 {
			out = append(out, view)
		}
	}
	return out, true
}

func deleteCodexResponsesChainDisk(respID string) {
	if !codexResponsesChainSafeFileName(respID) {
		return
	}
	_ = os.Remove(filepath.Join(codexResponsesChainDir, respID+codexResponsesChainDiskExt))
	_ = os.Remove(filepath.Join(codexResponsesChainDir, respID+codexResponsesChainDiskLegacyExt))
}

// sweepCodexResponsesChainLocked removes expired memory entries and, at a
// throttled cadence, sweeps expired and over-budget disk files.
func sweepCodexResponsesChainLocked(now time.Time) {
	for respID, entry := range codexResponsesChainEntries {
		if entry == nil {
			delete(codexResponsesChainEntries, respID)
			continue
		}
		if now.Sub(entry.lastSeen) > CodexResponsesChainCacheTTL {
			codexResponsesChainTotalBytes -= entry.bytes
			delete(codexResponsesChainEntries, respID)
		}
	}
	if now.Sub(codexResponsesChainLastSweep) < codexResponsesChainPurgeInterval {
		return
	}
	codexResponsesChainLastSweep = now
	codexResponsesChainMu.Unlock()
	sweepCodexResponsesChainDisk(now)
	codexResponsesChainMu.Lock()
}

func sweepCodexResponsesChainDisk(now time.Time) {
	entries, errList := os.ReadDir(codexResponsesChainDir)
	if errList != nil {
		return
	}
	codexResponsesChainTempMu.Lock()
	activeTemps := make(map[string]struct{}, len(codexResponsesChainActiveTemps))
	for path := range codexResponsesChainActiveTemps {
		activeTemps[path] = struct{}{}
	}
	codexResponsesChainTempMu.Unlock()
	type diskCandidate struct {
		name    string
		modTime time.Time
		size    int64
	}
	candidates := make([]diskCandidate, 0, len(entries))
	var totalBytes int64
	for _, entry := range entries {
		name := entry.Name()
		if strings.HasSuffix(name, ".tmp") {
			// Temp file of a snapshot write. An in-flight writer (tracked as
			// active, however long its stream runs) keeps it; a stale one is an
			// orphan left by a crashed write and is reaped.
			if _, isActive := activeTemps[filepath.Join(codexResponsesChainDir, name)]; isActive {
				continue
			}
			if info, errInfo := entry.Info(); errInfo == nil && now.Sub(info.ModTime()) > codexResponsesChainPurgeInterval {
				_ = os.Remove(filepath.Join(codexResponsesChainDir, name))
			}
			continue
		}
		if !strings.HasSuffix(name, codexResponsesChainDiskExt) && !strings.HasSuffix(name, codexResponsesChainDiskLegacyExt) {
			continue
		}
		info, errInfo := entry.Info()
		if errInfo != nil {
			continue
		}
		if now.Sub(info.ModTime()) > CodexResponsesChainDiskTTL {
			_ = os.Remove(filepath.Join(codexResponsesChainDir, name))
			continue
		}
		totalBytes += info.Size()
		candidates = append(candidates, diskCandidate{name: name, modTime: info.ModTime(), size: info.Size()})
	}
	if totalBytes <= CodexResponsesChainDiskMaxTotalBytes {
		return
	}
	// Over budget: drop oldest files first until back under the cap.
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].modTime.Before(candidates[j].modTime) })
	for _, candidate := range candidates {
		if totalBytes <= CodexResponsesChainDiskMaxTotalBytes {
			break
		}
		_ = os.Remove(filepath.Join(codexResponsesChainDir, candidate.name))
		totalBytes -= candidate.size
	}
}

// dedupeCodexResponsesChainItemsByID keeps only the first occurrence of each
// item carrying an id; items without an id are always kept.
func dedupeCodexResponsesChainItemsByID(items [][]byte) [][]byte {
	seen := make(map[string]struct{})
	deduped := make([][]byte, 0, len(items))
	for _, item := range items {
		itemID := strings.TrimSpace(ojson.GetBytes(item, "id").String())
		if itemID != "" {
			if _, ok := seen[itemID]; ok {
				continue
			}
			seen[itemID] = struct{}{}
		}
		deduped = append(deduped, item)
	}
	return deduped
}

// codexResponsesChainInputAlreadyReplayed reports whether the request input
// already contains the cached output items, meaning the client replayed the
// full history itself and reconstruction would duplicate the transcript.
// Tool calls are matched by call_id; message items are matched by id.
// Reasoning items are excluded: clients echo them back alongside incremental
// input to preserve reasoning across store:false turns, and that alone must
// not be mistaken for a full replay.
func codexResponsesChainInputAlreadyReplayed(outputItems [][]byte, items []ojson.Result) bool {
	if len(outputItems) == 0 {
		return false
	}
	cachedCallIDs := make(map[string]struct{})
	cachedItemIDs := make(map[string]struct{})
	for _, raw := range outputItems {
		itemType := strings.TrimSpace(ojson.GetBytes(raw, "type").String())
		if itemType == "function_call" || itemType == "custom_tool_call" {
			if callID := strings.TrimSpace(ojson.GetBytes(raw, "call_id").String()); callID != "" {
				cachedCallIDs[callID] = struct{}{}
			}
			continue
		}
		if itemType == "reasoning" {
			continue
		}
		if itemID := strings.TrimSpace(ojson.GetBytes(raw, "id").String()); itemID != "" {
			cachedItemIDs[itemID] = struct{}{}
		}
	}
	if len(cachedCallIDs) == 0 && len(cachedItemIDs) == 0 {
		return false
	}
	for _, item := range items {
		itemType := strings.TrimSpace(item.Get("type").String())
		if itemType == "function_call" || itemType == "custom_tool_call" {
			if _, ok := cachedCallIDs[strings.TrimSpace(item.Get("call_id").String())]; ok {
				return true
			}
		}
		if itemID := strings.TrimSpace(item.Get("id").String()); itemID != "" {
			if _, ok := cachedItemIDs[itemID]; ok {
				return true
			}
		}
	}
	return false
}

// evictOldestCodexResponsesChainLocked removes exactly the single
// least-recently-used entry and reports whether one was removed. Evicting
// one at a time keeps large image-heavy snapshots from wiping the whole cache
// when the global budget is exceeded. Only the in-memory copy is dropped;
// the authoritative disk file stays until its own TTL or sweep.
func evictOldestCodexResponsesChainLocked() bool {
	oldestID := ""
	var oldestSeen time.Time
	found := false
	for respID, entry := range codexResponsesChainEntries {
		if entry == nil {
			delete(codexResponsesChainEntries, respID)
			return true
		}
		if !found || entry.lastSeen.Before(oldestSeen) {
			oldestID = respID
			oldestSeen = entry.lastSeen
			found = true
		}
	}
	if !found {
		return false
	}
	codexResponsesChainTotalBytes -= codexResponsesChainEntries[oldestID].bytes
	delete(codexResponsesChainEntries, oldestID)
	return true
}

// evictCodexResponsesChainLocked drops least-recently-used entries until the
// entry count and the compressed-byte budget are met. Callers hold
// codexResponsesChainMu.
func evictCodexResponsesChainLocked() {
	for len(codexResponsesChainEntries) > CodexResponsesChainCacheMaxEntries || codexResponsesChainTotalBytes > CodexResponsesChainCacheMaxTotalBytes {
		if !evictOldestCodexResponsesChainLocked() {
			return
		}
	}
}
