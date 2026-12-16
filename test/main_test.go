//go:build !darwin

package test

import (
	"fmt"
	"os"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/internal/runtime/executor/helps"
)

// TestMain redirects the Codex responses chain snapshot store to a temporary
// directory so integration tests that complete Codex responses do not write
// responses-chain-cache/ into the source tree. On darwin the SIWC power test
// file owns TestMain and performs the same redirect.
func TestMain(m *testing.M) {
	cleanup, errRedirect := helps.RedirectCodexResponsesChainDirForTest("test-responses-chain-cache-")
	if errRedirect != nil {
		fmt.Fprintf(os.Stderr, "%v\n", errRedirect)
		os.Exit(1)
	}
	code := m.Run()
	cleanup()
	os.Exit(code)
}
