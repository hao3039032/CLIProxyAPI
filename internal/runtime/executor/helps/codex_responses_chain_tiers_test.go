package helps

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/MoeForge/moego/base64"
	"github.com/MoeForge/moego/ojson"
	"github.com/klauspost/compress/zstd"
)

// codexResponsesChainHighEntropyBody builds a request whose input barely
// compresses, so its snapshot exceeds the hot admission cap while staying far
// below the per-entry raw cap.
func codexResponsesChainHighEntropyBody(t *testing.T, rawBytes int) []byte {
	t.Helper()
	random := rand.New(rand.NewSource(7))
	raw := make([]byte, rawBytes)
	if _, errRead := random.Read(raw); errRead != nil {
		t.Fatalf("random bytes: %v", errRead)
	}
	var body strings.Builder
	body.WriteString(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"`)
	body.WriteString(base64.StdEncoding.EncodeToString(raw))
	body.WriteString(`"}]}]}`)
	return []byte(body.String())
}

func codexResponsesChainCompletedFor(respID string) []byte {
	return []byte(fmt.Sprintf(`{"type":"response.completed","response":{"id":%q,"output":[{"type":"function_call","id":"fc_%s","call_id":"call_%s","name":"get_weather","arguments":"{}"}]}}`, respID, respID, respID))
}

func codexResponsesChainIncrementalFor(respID string) []byte {
	return []byte(fmt.Sprintf(`{"model":"gpt-5.4","previous_response_id":%q,"input":[{"type":"function_call_output","call_id":"call_%s","output":"sunny"}]}`, respID, respID))
}

// codexResponsesChainDirEntries lists the snapshot directory by suffix.
func codexResponsesChainDirEntries(t *testing.T, dir, suffix string) []string {
	t.Helper()
	entries, errList := os.ReadDir(dir)
	if errList != nil {
		t.Fatalf("list snapshot dir: %v", errList)
	}
	var names []string
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), suffix) {
			names = append(names, entry.Name())
		}
	}
	return names
}

func codexResponsesChainHotEntry(respID string) (*codexResponsesChainEntry, bool) {
	codexResponsesChainMu.Lock()
	defer codexResponsesChainMu.Unlock()
	entry, ok := codexResponsesChainEntries[respID]
	return entry, ok
}

func assertCodexResponsesChainRepairs(t *testing.T, respID string, wantItems int) []ojson.Result {
	t.Helper()
	body := codexResponsesChainIncrementalFor(respID)
	updated := RepairCodexResponsesChainInput(body)
	items := ojson.GetBytes(updated, "input").Array()
	if len(items) != wantItems {
		t.Fatalf("input items = %d, want %d for %s: %s", len(items), wantItems, respID, updated)
	}
	return items
}

// A small snapshot lives in the hot tier as compressed bytes only, serves
// lookups without its disk file, and is gone once memory is wiped.
func TestCodexResponsesChainHotTierHoldsCompressedRecord(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	bigText := strings.Repeat("compressible storyboard workflow notes. ", 20_000)
	upstreamBody := []byte(`{"model":"gpt-5.4","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"` + bigText + `"}]}]}`)
	RecordCodexResponsesChainSnapshot(upstreamBody, []byte(codexResponsesChainCompleted))

	entry, ok := codexResponsesChainHotEntry("resp_1")
	if !ok {
		t.Fatalf("small snapshot missing from the hot tier")
	}
	if len(entry.data) >= len(upstreamBody)/4 {
		t.Fatalf("hot record = %d bytes, want compressed well below raw %d", len(entry.data), len(upstreamBody))
	}
	codexResponsesChainMu.Lock()
	total := codexResponsesChainTotalBytes
	codexResponsesChainMu.Unlock()
	if total != cap(entry.data) || total > CodexResponsesChainHotMaxBytes {
		t.Fatalf("hot tier accounts %d bytes, capacity=%d", total, cap(entry.data))
	}

	// The hot tier serves the rebuild on its own.
	if errRemove := os.Remove(filepath.Join(dir, "resp_1"+codexResponsesChainDiskExt)); errRemove != nil {
		t.Fatalf("remove disk copy: %v", errRemove)
	}
	items := assertCodexResponsesChainRepairs(t, "resp_1", 3)
	if got := items[1].Get("call_id").String(); got != "call_1" {
		t.Fatalf("items[1].call_id = %q, want call_1 from the hot record", got)
	}
	wipeCodexResponsesChainMemoryForTest()
	body := codexResponsesChainIncrementalFor("resp_1")
	if updated := RepairCodexResponsesChainInput(body); !bytes.Equal(updated, body) {
		t.Fatalf("expected a miss once memory and disk are both empty, got %s", updated)
	}
}

// A snapshot that barely compresses is written to disk only: it is never
// admitted to the hot tier, not even after a disk hit serves a lookup.
func TestCodexResponsesChainHighEntropySnapshotStaysDiskOnly(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	upstreamBody := codexResponsesChainHighEntropyBody(t, 1<<20)
	PrepareCodexResponsesChainSnapshotInputDoc(ojson.NewDoc(upstreamBody), "").Complete(codexResponsesChainCompletedFor("resp_big"))

	if entry, ok := codexResponsesChainHotEntry("resp_big"); ok {
		t.Fatalf("high-entropy snapshot admitted to the hot tier with %d bytes", len(entry.data))
	}
	codexResponsesChainMu.Lock()
	total := codexResponsesChainTotalBytes
	codexResponsesChainMu.Unlock()
	if total != 0 {
		t.Fatalf("hot tier accounts %d bytes, want 0", total)
	}
	info, errStat := os.Stat(filepath.Join(dir, "resp_big"+codexResponsesChainDiskExt))
	if errStat != nil {
		t.Fatalf("high-entropy snapshot missing on disk: %v", errStat)
	}
	if info.Size() <= CodexResponsesChainHotMaxBytes {
		t.Fatalf("compressed file = %d bytes, want above the hot cap %d for the test to be meaningful", info.Size(), CodexResponsesChainHotMaxBytes)
	}

	items := assertCodexResponsesChainRepairs(t, "resp_big", 3)
	if got := items[0].Get("content.0.text").String(); got != ojson.GetBytesNoCopy(upstreamBody, "input.0.content.0.text").String() {
		t.Fatal("recovered text differs from the high-entropy input")
	}
	if entry, ok := codexResponsesChainHotEntry("resp_big"); ok {
		t.Fatalf("disk hit promoted a %d byte record over the hot cap", len(entry.data))
	}
}

func TestCodexResponsesChainDocInputLimit(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	// The opening '[' is already consumed. Only raw items count toward the cap.
	const input = ` true , {"x": [0,"a"]} , -42 ]`
	const size = len(`true{"x": [0,"a"]}-42`)
	writer, err := newCodexResponsesChainSnapshotWriterFromInput(newDocJSONScanner(strings.NewReader(input)), int64(size))
	if err != nil {
		t.Fatalf("input exactly at cap: %v", err)
	}
	writer.abort()
	if writer.rawBytes != size || writer.inputItems != 3 {
		t.Fatalf("got %d raw bytes and %d items, want %d and 3", writer.rawBytes, writer.inputItems, size)
	}

	large := strings.Repeat("1", 8*docScannerBufSize)
	for _, tc := range []struct {
		name, input   string
		limit         int64
		wantEarlyStop bool
	}{
		{"one byte over", input, int64(size - 1), false},
		{"exhausted before next item", `true,0]`, 4, false},
		{"string", `"` + large + `"]`, 100, true},
		{"nested string", `true,{"x":["` + large + `"]}]`, 100, true},
		{"container", `[` + strings.Repeat("0,", 4*docScannerBufSize) + `0]]`, 100, true},
		{"number", large + `]`, 100, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := strings.NewReader(tc.input)
			w, errInput := newCodexResponsesChainSnapshotWriterFromInput(newDocJSONScanner(r), tc.limit)
			if w != nil {
				w.abort()
				t.Fatal("oversized input produced a snapshot")
			}
			if !errors.Is(errInput, errDocScanValueTooLarge) {
				t.Fatalf("expected input limit error, got %v", errInput)
			}
			if tc.wantEarlyStop && r.Len() == 0 {
				t.Fatal("consumed the entire oversized item before stopping")
			}
			if files := codexResponsesChainDirEntries(t, dir, ".tmp"); len(files) != 0 {
				t.Fatalf("temporary files left after abort: %v", files)
			}
		})
	}
}

func TestCodexResponsesChainSnapshotInputDocParity(t *testing.T) {
	resetCodexResponsesChainForTest(t)
	doc := ojson.NewDocString(`{"model":"old","input":[{"text":"old"},true,null,-1.25e2]}`)
	// Split an escaped quote and then a closing quote at scanner buffer boundaries.
	if err := doc.Set("input.0.text", strings.Repeat("a", docScannerBufSize-1)+`"`+strings.Repeat("b", docScannerBufSize-2)+`\`); err != nil {
		t.Fatal(err)
	}
	if err := doc.Set("model", "new"); err != nil {
		t.Fatal(err)
	}
	got := PrepareCodexResponsesChainSnapshotInputDoc(doc, "")
	defer got.Abort()
	want := PrepareCodexResponsesChainSnapshotInput(doc.Bytes(), "")
	defer want.Abort()
	if got == nil || want == nil {
		t.Fatal("expected both paths to prepare a snapshot")
	}
	if got.writer.rawBytes != want.writer.rawBytes || got.writer.inputItems != want.writer.inputItems {
		t.Fatalf("Doc snapshot counts (%d, %d), want (%d, %d)", got.writer.rawBytes, got.writer.inputItems, want.writer.rawBytes, want.writer.inputItems)
	}
	decode := func(p *CodexResponsesChainPending) []byte {
		t.Helper()
		frame, err := codexResponsesChainZstdDecoder.DecodeAll(p.writer.hot, nil)
		if err != nil {
			t.Fatal(err)
		}
		return frame
	}
	if !bytes.Equal(decode(got), decode(want)) {
		t.Fatal("Doc input frame differs from the finalized byte snapshot")
	}
}

// The streamed-turn snapshot keeps its temp file across sweeps while the
// stream is in flight, records input:[] turns whose output is non-empty, and
// leaves nothing behind on Abort or an invalid completion; a temp file left by
// a crash is not tracked and gets reclaimed.
func TestCodexResponsesChainStreamPendingLifecycle(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	now := codexResponsesChainNow()
	backdate := func(path string) {
		stale := now.Add(-codexResponsesChainPurgeInterval - time.Minute)
		if errTouch := os.Chtimes(path, stale, stale); errTouch != nil {
			t.Fatalf("chtimes %s: %v", path, errTouch)
		}
	}

	// An empty input array is a valid turn: the output alone anchors the chain.
	pending := PrepareCodexResponsesChainSnapshotInput([]byte(`{"model":"gpt-5.4","input":[]}`), "")
	if pending == nil {
		t.Fatalf("Prepare returned nil for input:[]")
	}
	tmpFiles := codexResponsesChainDirEntries(t, dir, ".tmp")
	if len(tmpFiles) != 1 {
		t.Fatalf("temp files = %v, want exactly one for the in-flight stream", tmpFiles)
	}
	tmpPath := filepath.Join(dir, tmpFiles[0])
	backdate(tmpPath)
	sweepCodexResponsesChainDisk(now)
	if _, errStat := os.Stat(tmpPath); errStat != nil {
		t.Fatalf("sweep reaped the temp file of an in-flight stream: %v", errStat)
	}
	pending.Complete([]byte(codexResponsesChainCompleted))
	if tmpFiles = codexResponsesChainDirEntries(t, dir, ".tmp"); len(tmpFiles) != 0 {
		t.Fatalf("temp files left after completion: %v", tmpFiles)
	}
	if _, errStat := os.Stat(filepath.Join(dir, "resp_1"+codexResponsesChainDiskExt)); errStat != nil {
		t.Fatalf("completed stream snapshot missing on disk: %v", errStat)
	}
	if _, ok := codexResponsesChainHotEntry("resp_1"); !ok {
		t.Fatalf("completed stream snapshot missing from the hot tier")
	}
	assertCodexResponsesChainRepairs(t, "resp_1", 2)

	// A completion without an output array records nothing and cleans up.
	pending = PrepareCodexResponsesChainSnapshotInput([]byte(codexResponsesChainUpstreamBody), "")
	pending.Complete([]byte(`{"type":"response.completed","response":{"id":"resp_bad","output":null}}`))
	if _, ok := codexResponsesChainHotEntry("resp_bad"); ok {
		t.Fatalf("completion without output array was recorded")
	}
	if _, errStat := os.Stat(filepath.Join(dir, "resp_bad"+codexResponsesChainDiskExt)); !os.IsNotExist(errStat) {
		t.Fatalf("completion without output array left a disk file: %v", errStat)
	}

	// An aborted turn (failure, incomplete, cancellation) leaves no snapshot.
	pending = PrepareCodexResponsesChainSnapshotInput([]byte(codexResponsesChainUpstreamBody), "")
	pending.Abort()
	pending.Abort()
	if tmpFiles = codexResponsesChainDirEntries(t, dir, ".tmp"); len(tmpFiles) != 0 {
		t.Fatalf("temp files left after abort: %v", tmpFiles)
	}
	if _, errStat := os.Stat(filepath.Join(dir, "resp_1"+codexResponsesChainDiskExt)); errStat != nil {
		t.Fatalf("abort removed the earlier snapshot: %v", errStat)
	}

	// A temp file left by a crash is untracked and reclaimed by the sweep.
	crashTmp := filepath.Join(dir, "snapshot_crash.tmp")
	if errWrite := os.WriteFile(crashTmp, []byte("partial"), 0o600); errWrite != nil {
		t.Fatalf("write crash leftover: %v", errWrite)
	}
	backdate(crashTmp)
	sweepCodexResponsesChainDisk(now)
	if _, errStat := os.Stat(crashTmp); !os.IsNotExist(errStat) {
		t.Fatalf("crash leftover not reclaimed, stat err = %v", errStat)
	}
}

// codexResponsesChainBreakDisk points the snapshot store at a path that cannot
// be created, the shape of a full or read-only disk.
func codexResponsesChainBreakDisk(t *testing.T, dir string) {
	t.Helper()
	blocker := filepath.Join(dir, "blocker")
	if errWrite := os.WriteFile(blocker, []byte("not a directory"), 0o600); errWrite != nil {
		t.Fatalf("create blocker: %v", errWrite)
	}
	codexResponsesChainDir = filepath.Join(blocker, "cache")
}

// When the disk cannot take the snapshot, a small record still lands in the
// hot tier and serves the chain.
func TestCodexResponsesChainDiskFailureKeepsSmallSnapshotInMemory(t *testing.T) {
	resetCodexResponsesChainForTest(t)
	codexResponsesChainBreakDisk(t, codexResponsesChainDir)

	RecordCodexResponsesChainSnapshot([]byte(codexResponsesChainUpstreamBody), []byte(codexResponsesChainCompleted))
	if _, ok := codexResponsesChainHotEntry("resp_1"); !ok {
		t.Fatalf("small snapshot lost when the disk write failed")
	}
	assertCodexResponsesChainRepairs(t, "resp_1", 3)
}

// A successor too large for the hot tier that also fails to reach disk is
// persisted nowhere: it must not fold its parent away, or the chain would be
// lost for good.
func TestCodexResponsesChainUnpersistedSuccessorKeepsParent(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	RecordCodexResponsesChainSnapshot([]byte(codexResponsesChainUpstreamBody), []byte(codexResponsesChainCompleted))
	parentPath := filepath.Join(dir, "resp_1"+codexResponsesChainDiskExt)
	codexResponsesChainBreakDisk(t, dir)

	RecordCodexResponsesChainSnapshot(codexResponsesChainHighEntropyBody(t, 1<<20), codexResponsesChainCompletedFor("resp_child"), "resp_1")

	if _, ok := codexResponsesChainHotEntry("resp_child"); ok {
		t.Fatalf("oversized successor admitted to the hot tier")
	}
	if _, ok := codexResponsesChainHotEntry("resp_1"); !ok {
		t.Fatalf("parent folded away although its successor was persisted nowhere")
	}
	assertCodexResponsesChainRepairs(t, "resp_1", 3)
	codexResponsesChainDir = dir
	if _, errStat := os.Stat(parentPath); errStat != nil {
		t.Fatalf("parent disk copy removed by an unpersisted successor: %v", errStat)
	}
}

// Re-recording a resp id with a record too large for the hot tier drops the
// earlier hot record instead of leaving a stale one to serve lookups.
func TestCodexResponsesChainLargeRerecordDropsStaleHotRecord(t *testing.T) {
	resetCodexResponsesChainForTest(t)
	RecordCodexResponsesChainSnapshot([]byte(codexResponsesChainUpstreamBody), []byte(codexResponsesChainCompleted))
	if _, ok := codexResponsesChainHotEntry("resp_1"); !ok {
		t.Fatalf("small snapshot missing from the hot tier before re-record")
	}

	upstreamBody := codexResponsesChainHighEntropyBody(t, 1<<20)
	RecordCodexResponsesChainSnapshot(upstreamBody, []byte(codexResponsesChainCompleted))

	if entry, ok := codexResponsesChainHotEntry("resp_1"); ok {
		t.Fatalf("stale hot record survived a larger re-record: %d bytes", len(entry.data))
	}
	items := assertCodexResponsesChainRepairs(t, "resp_1", 3)
	if got := items[0].Get("content.0.text").String(); got != ojson.GetBytesNoCopy(upstreamBody, "input.0.content.0.text").String() {
		t.Fatal("recovered text differs from the high-entropy input")
	}
}

// Snapshot files written as one zstd frame by earlier builds stay readable
// next to the multi-frame records written now.
func TestCodexResponsesChainReadsSingleFrameZstdFile(t *testing.T) {
	dir := resetCodexResponsesChainForTest(t)
	payload := []byte(fmt.Sprintf(`{"input":[%s],"output":[%s],"recorded_at":%d}`,
		ojson.GetBytes([]byte(codexResponsesChainUpstreamBody), "input.0").Raw,
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{}"}`,
		codexResponsesChainNow().Unix()))
	encoder, errNew := zstd.NewWriter(nil)
	if errNew != nil {
		t.Fatalf("zstd writer: %v", errNew)
	}
	if errWrite := os.WriteFile(filepath.Join(dir, "resp_single"+codexResponsesChainDiskExt), encoder.EncodeAll(payload, nil), 0o600); errWrite != nil {
		t.Fatalf("write single-frame file: %v", errWrite)
	}
	assertCodexResponsesChainRepairs(t, "resp_single", 3)
}
