package helps

import (
	"fmt"
	"os"

	log "github.com/sirupsen/logrus"
)

// RedirectCodexResponsesChainDirForTest points the on-disk Codex responses
// chain snapshot store at a fresh temporary directory (pattern is passed to
// os.MkdirTemp) and returns a cleanup func that restores the previous
// directory and removes the temporary one. It exists for package TestMain
// hooks that keep snapshots out of the source tree: call it before m.Run()
// and the returned cleanup after the run. Like SetCodexResponsesChainDirForTest
// it is not safe for concurrent use with the chain cache or other callers.
// A failure to remove the temporary directory is logged, not returned. On
// error the returned cleanup is nil.
func RedirectCodexResponsesChainDirForTest(pattern string) (func(), error) {
	dir, errTemp := os.MkdirTemp("", pattern)
	if errTemp != nil {
		return nil, fmt.Errorf("create responses chain cache temp dir: %w", errTemp)
	}
	restore := SetCodexResponsesChainDirForTest(dir)
	return func() {
		restore()
		if errRemove := os.RemoveAll(dir); errRemove != nil {
			log.Errorf("codex responses chain: remove test cache dir %s: %v", dir, errRemove)
		}
	}, nil
}
