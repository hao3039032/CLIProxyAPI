package executor

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"os"
	"runtime"
	"strings"
	"testing"
	"weak"

	"github.com/MoeForge/moego/ojson"
	"github.com/router-for-me/CLIProxyAPI/v8/internal/config"
	"github.com/router-for-me/CLIProxyAPI/v8/internal/runtime/executor/helps"
	cliproxyexecutor "github.com/router-for-me/CLIProxyAPI/v8/sdk/cliproxy/executor"
	sdktranslator "github.com/router-for-me/CLIProxyAPI/v8/sdk/translator"
)

// Keep the strong references to both request buffers out of the test frame.
func startCodexChainLifetimeStream(t *testing.T, ctx context.Context, buffered bool, terminal string) (*cliproxyexecutor.StreamResult, weak.Pointer[byte], wireBodyProbe) {
	t.Helper()
	var wire wireBodyProbe
	ctx = context.WithValue(ctx, "cliproxy.roundtripper", roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if _, err := io.Copy(&wire, r.Body); err != nil {
			return nil, err
		}
		if err := r.Body.Close(); err != nil {
			return nil, err
		}
		// More deltas than the bootstrap channel can hold: the producer cannot
		// consume the terminal event before the lifetime checks below.
		const delta = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n"
		return codexAllocationTransport{stream: strings.Repeat(delta, 8) + terminal}.RoundTrip(r)
	}))
	doc := ojson.NewDoc(makeCodexNormalizedLargeImagePayload(1 << 20))
	if err := doc.Set("previous_response_id", "resp_1"); err != nil {
		t.Fatal(err)
	}
	payload := doc.Bytes()
	original := weak.Make(&payload[0])
	cfg := &config.Config{}
	cfg.Codex.StreamBootstrapBuffering = buffered
	result, err := NewCodexExecutor(cfg).ExecuteStream(ctx, newCodexSignatureTestAuth("https://example.invalid"),
		cliproxyexecutor.Request{Model: "gpt-5.4", Payload: payload},
		cliproxyexecutor.Options{SourceFormat: sdktranslator.FormatOpenAIResponse, OriginalRequest: payload, Stream: true})
	if err != nil {
		t.Fatal(err)
	}
	return result, original, wire
}

func TestCodexResponsesStreamChainTurnReleasesRequestBuffers(t *testing.T) {
	for _, tc := range []struct {
		name             string
		buffered, cancel bool
	}{{"complete", false, false}, {"cancel", false, true}, {"buffered_cancel", true, true}} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			defer helps.SetCodexResponsesChainDirForTest(dir)()
			helps.ClearCodexResponsesChainCache()
			defer helps.ClearCodexResponsesChainCache()
			helps.RecordCodexResponsesChainSnapshot([]byte(codexChainTurn1Request), []byte(strings.TrimPrefix(codexChainTurn1Completed, "data: ")))
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			terminal := codexChainTurn2Completed + "\n\n"
			if tc.cancel {
				terminal = ""
			}
			result, original, wire := startCodexChainLifetimeStream(t, ctx, tc.buffered, terminal)
			first := <-result.Chunks
			if !bytes.Contains(first.Payload, []byte("response.output_text.delta")) || wire.size < 1<<20 {
				t.Fatalf("first chunk=%s err=%v wire bytes=%d", first.Payload, first.Err, wire.size)
			}
			runtime.GC()
			runtime.GC()
			if original.Value() != nil || wire.Value() != nil {
				t.Error("chained request buffers still reachable after first delta")
			}
			if tc.cancel {
				cancel()
			}
			for chunk := range result.Chunks {
				if chunk.Err != nil && !tc.cancel {
					t.Fatal(chunk.Err)
				}
			}
			files, err := os.ReadDir(dir)
			want := "resp_2.json.zst"
			if tc.cancel {
				want = "resp_1.json.zst"
			}
			if err != nil || len(files) != 1 || files[0].Name() != want {
				t.Fatalf("snapshot files=%v err=%v, want only %s", files, err, want)
			}
		})
	}
}
