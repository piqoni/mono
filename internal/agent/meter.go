package agent

import (
	"fmt"
	"strings"
	"time"

	"mono/internal/api"
	"mono/internal/transcript"
)

// Meter tracks session turns, token usage, context size, and elapsed time.
type Meter struct {
	StartTime       time.Time
	ContextWindow   int
	Turns           int
	LastPrompt      int
	LastCompletion  int
	TotalPrompt     int
	TotalCompletion int
	HasExactUsage   bool
}

// NewMeter creates a fresh meter starting now.
func NewMeter(contextWindow int) *Meter {
	return &Meter{
		StartTime:     time.Now(),
		ContextWindow: contextWindow,
	}
}

// RecordTurn updates counters after an LLM completion turn.
func (m *Meter) RecordTurn(usage *api.Usage) {
	m.Turns++
	if usage == nil {
		return
	}
	if usage.PromptTokens > 0 || usage.CompletionTokens > 0 || usage.TotalTokens > 0 {
		m.HasExactUsage = true
		m.LastPrompt = usage.PromptTokens
		m.LastCompletion = usage.CompletionTokens
		m.TotalPrompt += usage.PromptTokens
		m.TotalCompletion += usage.CompletionTokens
	}
}

// Format returns the single-line [meter: ...] summary appended to tool results and UI.
func (m *Meter) Format(msgs []api.Message) string {
	elapsed := formatDuration(time.Since(m.StartTime))

	var ctxTokens int
	approx := ""
	if m.HasExactUsage && (m.LastPrompt+m.LastCompletion) > 0 {
		ctxTokens = m.LastPrompt + m.LastCompletion
	} else {
		ctxTokens = transcript.EstimateTokens(msgs)
		approx = "~"
	}

	var parts []string
	parts = append(parts, fmt.Sprintf("turn %d", m.Turns))

	if m.ContextWindow > 0 {
		pct := float64(ctxTokens) * 100.0 / float64(m.ContextWindow)
		parts = append(parts, fmt.Sprintf("ctx %s%s/%s (%.0f%%)", approx, formatTokens(ctxTokens), formatTokens(m.ContextWindow), pct))
	} else {
		parts = append(parts, fmt.Sprintf("ctx %s%s tok", approx, formatTokens(ctxTokens)))
	}

	if m.HasExactUsage {
		total := m.TotalPrompt + m.TotalCompletion
		parts = append(parts, fmt.Sprintf("total %s tok", formatTokens(total)))
	}
	parts = append(parts, fmt.Sprintf("msgs %d", len(msgs)))
	parts = append(parts, "elapsed "+elapsed)

	return "[meter: " + strings.Join(parts, " | ") + "]"
}

func formatTokens(n int) string {
	if n >= 1_000_000 {
		return fmt.Sprintf("%.2fM", float64(n)/1_000_000.0)
	}
	if n >= 1_000 {
		return fmt.Sprintf("%.1fk", float64(n)/1_000.0)
	}
	return fmt.Sprintf("%d", n)
}

func formatDuration(d time.Duration) string {
	d = d.Round(time.Second)
	if d < time.Minute {
		return fmt.Sprintf("%ds", int(d.Seconds()))
	}
	m := int(d / time.Minute)
	s := int((d % time.Minute) / time.Second)
	if m < 60 {
		return fmt.Sprintf("%dm%02ds", m, s)
	}
	h := m / 60
	m = m % 60
	return fmt.Sprintf("%dh%02dm", h, m)
}
