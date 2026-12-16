package executor

import (
	"context"
	"fmt"
	"os"
	"testing"

	codexauth "github.com/router-for-me/CLIProxyAPI/v8/internal/auth/codex"
	"github.com/router-for-me/CLIProxyAPI/v8/internal/runtime/executor/helps"
)

func TestMain(m *testing.M) {
	codexauth.ReadSIWCSystemState = func(context.Context) ([]byte, error) {
		return []byte("Current System Capabilities are: CPU Graphics Audio Network\nCurrent Power State: 4\n"), nil
	}
	// Keep responses-chain-cache/ snapshots out of the source tree, as the
	// non-darwin TestMain in main_test.go does.
	cleanup, errRedirect := helps.RedirectCodexResponsesChainDirForTest("executor-responses-chain-cache-")
	if errRedirect != nil {
		fmt.Fprintf(os.Stderr, "%v\n", errRedirect)
		os.Exit(1)
	}
	code := m.Run()
	cleanup()
	os.Exit(code)
}
