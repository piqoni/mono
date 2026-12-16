// Package airgap enforces offline-only behavior before MLX native libraries initialize.
//
// Because "mono/internal/airgap" sorts before "mono/internal/mlxengine" in cmd/mono's
// import graph, this package's init() runs before github.com/tmc/mlx-go/internal/mlxc
// loads native libraries.
package airgap

import (
	"os"
	"path/filepath"
	"runtime"
)

func init() {
	// Never phone home to download native libraries unless the user explicitly sets MLX_NO_DOWNLOAD=0.
	if _, set := os.LookupEnv("MLX_NO_DOWNLOAD"); !set {
		_ = os.Setenv("MLX_NO_DOWNLOAD", "1")
	}
	// Never invoke background source builds unless explicitly requested.
	if _, set := os.LookupEnv("MLXGO_AUTO_BUILD"); !set {
		_ = os.Setenv("MLXGO_AUTO_BUILD", "0")
	}

	// If MLX_LIB_PATH is not set, auto-discover pre-staged offline MLX libraries
	// adjacent to the mono binary (<exe-dir>/libs) or under ~/.mono/libs.
	if os.Getenv("MLX_LIB_PATH") == "" {
		if dir := findPrestagedLibsDir(); dir != "" {
			_ = os.Setenv("MLX_LIB_PATH", dir)
		}
	}
}

func findPrestagedLibsDir() string {
	libFile := "libmlxc.dylib"
	if runtime.GOOS == "linux" {
		libFile = "libmlxc.so"
	}

	var candidates []string
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(exeDir, "libs"),
			exeDir,
		)
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		candidates = append(candidates, filepath.Join(home, ".mono", "libs"))
	}

	for _, dir := range candidates {
		if _, err := os.Stat(filepath.Join(dir, libFile)); err == nil {
			return dir
		}
	}
	return ""
}
