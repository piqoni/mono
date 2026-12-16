// Package airgap enforces offline-only defaults for air-gapped execution.
package airgap

import "os"

func init() {
	// Disable any optional Ollama telemetry/update/remote flags if ever referenced.
	if _, set := os.LookupEnv("OLLAMA_NOHISTORY"); !set {
		_ = os.Setenv("OLLAMA_NOHISTORY", "1")
	}
}
