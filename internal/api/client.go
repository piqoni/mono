package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"time"
)

// Client talks strictly to the configured local/internal OpenAI-compatible endpoint.
type Client struct {
	endpoint   string
	apiKey     string
	httpClient *http.Client
}

// NewClient creates an API client with no overall request timeout (local models
// can stream for minutes), using context cancellation for interrupts.
func NewClient(endpoint, apiKey string) *Client {
	transport := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ResponseHeaderTimeout: 0, // Local models may take time before first token on large prompts.
		IdleConnTimeout:       90 * time.Second,
	}
	return &Client{
		endpoint:   normalizeChatCompletionsURL(endpoint),
		apiKey:     apiKey,
		httpClient: &http.Client{Transport: transport},
	}
}

// EndpointURL returns the resolved POST URL for chat completions.
func (c *Client) EndpointURL() string {
	return c.endpoint
}

// SetHTTPClient replaces the underlying http.Client (useful for tests or custom transports).
func (c *Client) SetHTTPClient(hc *http.Client) {
	if hc != nil {
		c.httpClient = hc
	}
}

func normalizeChatCompletionsURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if u == "" {
		return "http://localhost:11434/v1/chat/completions"
	}
	if strings.HasSuffix(u, "/chat/completions") {
		return u
	}
	if strings.HasSuffix(u, "/v1") {
		return u + "/chat/completions"
	}
	return u + "/v1/chat/completions"
}

// NormalizeReasoningEffort maps common aliases (e.g. "off", "false") to
// OpenAI-compatible reasoning_effort values while preserving model-specific tiers like "xhigh".
func NormalizeReasoningEffort(effort string) string {
	e := strings.TrimSpace(strings.ToLower(effort))
	switch e {
	case "":
		return ""
	case "off", "false", "disabled", "0":
		return "none"
	default:
		return e
	}
}

// ChatCompletion executes a streaming chat completion request and returns the assembled response.
func (c *Client) ChatCompletion(ctx context.Context, req ChatRequest, cb StreamCallbacks) (*ChatResponse, error) {
	payload := map[string]any{
		"model":    req.Model,
		"messages": req.Messages,
		"stream":   true,
		"stream_options": map[string]any{
			"include_usage": true,
		},
	}
	if len(req.Tools) > 0 {
		payload["tools"] = req.Tools
	}
	if effort := NormalizeReasoningEffort(req.ReasoningEffort); effort != "" {
		payload["reasoning_effort"] = effort
	}
	if req.MaxTokens > 0 {
		payload["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	for k, v := range req.ExtraBody {
		payload[k] = v
	}

	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshal chat request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return nil, fmt.Errorf("create http request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("request %s: %w", c.endpoint, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		msg := strings.TrimSpace(string(errBody))
		if msg == "" {
			msg = resp.Status
		}
		return nil, fmt.Errorf("API error (%d): %s", resp.StatusCode, msg)
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "application/json") && !strings.Contains(ct, "text/event-stream") {
		return parseNonStreamingResponse(resp.Body, cb)
	}
	return parseStreamingResponse(resp.Body, cb)
}

type sseChunk struct {
	Choices []sseChoice `json:"choices"`
	Usage   *Usage      `json:"usage"`
	Error   *apiErrBody `json:"error"`
}

type apiErrBody struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

type sseChoice struct {
	Index        int          `json:"index"`
	Delta        sseDelta     `json:"delta"`
	Message      *sseDelta    `json:"message"`
	FinishReason *string      `json:"finish_reason"`
}

type sseDelta struct {
	Role             string           `json:"role"`
	Content          string           `json:"content"`
	Reasoning        string           `json:"reasoning"`
	ReasoningContent string           `json:"reasoning_content"`
	Thinking         string           `json:"thinking"`
	ToolCalls        []sseToolCallRef `json:"tool_calls"`
}

type sseToolCallRef struct {
	Index    *int            `json:"index"`
	ID       string          `json:"id"`
	Type     string          `json:"type"`
	Function sseFunctionPart `json:"function"`
}

type sseFunctionPart struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type nonStreamResp struct {
	Choices []struct {
		Message      sseDelta `json:"message"`
		FinishReason string   `json:"finish_reason"`
	} `json:"choices"`
	Usage *Usage      `json:"usage"`
	Error *apiErrBody `json:"error"`
}

func parseNonStreamingResponse(r io.Reader, cb StreamCallbacks) (*ChatResponse, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read response: %w", err)
	}
	var parsed nonStreamResp
	if err := json.Unmarshal(data, &parsed); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}
	if parsed.Error != nil && parsed.Error.Message != "" {
		return nil, fmt.Errorf("API error: %s", parsed.Error.Message)
	}
	if len(parsed.Choices) == 0 {
		return nil, fmt.Errorf("API returned empty choices")
	}

	ch := parsed.Choices[0]
	var thinkingBuf, contentBuf strings.Builder
	emitThinking := func(s string) {
		if s == "" {
			return
		}
		thinkingBuf.WriteString(s)
		if cb.OnThinking != nil {
			cb.OnThinking(s)
		}
	}
	emitContent := func(s string) {
		if s == "" {
			return
		}
		contentBuf.WriteString(s)
		if cb.OnContent != nil {
			cb.OnContent(s)
		}
	}

	if rText := pickReasoning(ch.Message); rText != "" {
		emitThinking(rText)
	}
	splitter := newThinkSplitter(emitThinking, emitContent)
	splitter.Write(ch.Message.Content)
	splitter.Flush()

	toolCalls := assembleToolCallsFromSlice(ch.Message.ToolCalls)
	return &ChatResponse{
		Message: Message{
			Role:      "assistant",
			Content:   contentBuf.String(),
			ToolCalls: toolCalls,
		},
		Thinking:     thinkingBuf.String(),
		FinishReason: ch.FinishReason,
		Usage:        parsed.Usage,
	}, nil
}

func parseStreamingResponse(r io.Reader, cb StreamCallbacks) (*ChatResponse, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var (
		thinkingBuf  strings.Builder
		contentBuf   strings.Builder
		finishReason string
		usage        *Usage
		toolCallsMap = make(map[int]*ToolCall)
		nextSynthIdx int
	)

	emitThinking := func(s string) {
		if s == "" {
			return
		}
		thinkingBuf.WriteString(s)
		if cb.OnThinking != nil {
			cb.OnThinking(s)
		}
	}
	emitContent := func(s string) {
		if s == "" {
			return
		}
		contentBuf.WriteString(s)
		if cb.OnContent != nil {
			cb.OnContent(s)
		}
	}
	splitter := newThinkSplitter(emitThinking, emitContent)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, ":") {
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil, fmt.Errorf("decode stream chunk: %w (raw: %s)", err, truncateStr(data, 200))
		}
		if chunk.Error != nil && chunk.Error.Message != "" {
			return nil, fmt.Errorf("API stream error: %s", chunk.Error.Message)
		}
		if chunk.Usage != nil && (chunk.Usage.PromptTokens > 0 || chunk.Usage.CompletionTokens > 0 || chunk.Usage.TotalTokens > 0) {
			u := *chunk.Usage
			usage = &u
		}
		if len(chunk.Choices) == 0 {
			continue
		}

		choice := chunk.Choices[0]
		if choice.FinishReason != nil && *choice.FinishReason != "" {
			finishReason = *choice.FinishReason
		}

		delta := choice.Delta
		if choice.Message != nil && delta.Content == "" && len(delta.ToolCalls) == 0 && pickReasoning(delta) == "" {
			delta = *choice.Message
		}

		if rText := pickReasoning(delta); rText != "" {
			emitThinking(rText)
		}
		if delta.Content != "" {
			splitter.Write(delta.Content)
		}

		for _, tc := range delta.ToolCalls {
			idx := nextSynthIdx
			if tc.Index != nil {
				idx = *tc.Index
			} else if len(toolCallsMap) > 0 && tc.ID == "" && tc.Function.Name == "" {
				// Continuation chunk without explicit index appends to latest tool call.
				idx = nextSynthIdx - 1
			} else {
				nextSynthIdx++
			}
			existing, ok := toolCallsMap[idx]
			if !ok {
				existing = &ToolCall{Type: "function"}
				toolCallsMap[idx] = existing
				if idx >= nextSynthIdx {
					nextSynthIdx = idx + 1
				}
			}
			if tc.ID != "" {
				existing.ID = tc.ID
			}
			if tc.Type != "" {
				existing.Type = tc.Type
			}
			if tc.Function.Name != "" {
				existing.Function.Name += tc.Function.Name
			}
			if tc.Function.Arguments != "" {
				existing.Function.Arguments += tc.Function.Arguments
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read stream: %w", err)
	}
	splitter.Flush()

	toolCalls := finalizeToolCalls(toolCallsMap)
	return &ChatResponse{
		Message: Message{
			Role:      "assistant",
			Content:   contentBuf.String(),
			ToolCalls: toolCalls,
		},
		Thinking:     thinkingBuf.String(),
		FinishReason: finishReason,
		Usage:        usage,
	}, nil
}

func pickReasoning(d sseDelta) string {
	if d.Reasoning != "" {
		return d.Reasoning
	}
	if d.ReasoningContent != "" {
		return d.ReasoningContent
	}
	return d.Thinking
}

func assembleToolCallsFromSlice(refs []sseToolCallRef) []ToolCall {
	if len(refs) == 0 {
		return nil
	}
	m := make(map[int]*ToolCall, len(refs))
	for i, tc := range refs {
		idx := i
		if tc.Index != nil {
			idx = *tc.Index
		}
		typ := tc.Type
		if typ == "" {
			typ = "function"
		}
		m[idx] = &ToolCall{
			ID:   tc.ID,
			Type: typ,
			Function: FunctionCall{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			},
		}
	}
	return finalizeToolCalls(m)
}

func finalizeToolCalls(m map[int]*ToolCall) []ToolCall {
	if len(m) == 0 {
		return nil
	}
	indices := make([]int, 0, len(m))
	for idx := range m {
		indices = append(indices, idx)
	}
	sort.Ints(indices)
	out := make([]ToolCall, 0, len(indices))
	for i, idx := range indices {
		tc := *m[idx]
		if tc.Type == "" {
			tc.Type = "function"
		}
		if tc.ID == "" {
			tc.ID = fmt.Sprintf("call_%d", i+1)
		}
		out = append(out, tc)
	}
	return out
}

// thinkSplitter incrementally splits inline <think>...</think> blocks out of content
// streams for servers that do not populate separate reasoning/reasoning_content fields.
type thinkSplitter struct {
	inThink    bool
	buf        string
	onThinking func(string)
	onContent  func(string)
}

const (
	openThinkTag  = "<think>"
	closeThinkTag = "</think>"
)

func newThinkSplitter(onThinking, onContent func(string)) *thinkSplitter {
	return &thinkSplitter{onThinking: onThinking, onContent: onContent}
}

func (s *thinkSplitter) Write(chunk string) {
	s.buf += chunk
	for len(s.buf) > 0 {
		if !s.inThink {
			if idx := strings.Index(s.buf, openThinkTag); idx >= 0 {
				if idx > 0 {
					s.onContent(s.buf[:idx])
				}
				s.buf = s.buf[idx+len(openThinkTag):]
				s.inThink = true
				continue
			}
			keep := trailingPartialMatch(s.buf, openThinkTag)
			emitLen := len(s.buf) - keep
			if emitLen > 0 {
				s.onContent(s.buf[:emitLen])
				s.buf = s.buf[emitLen:]
			}
			return
		}

		if idx := strings.Index(s.buf, closeThinkTag); idx >= 0 {
			if idx > 0 {
				s.onThinking(s.buf[:idx])
			}
			s.buf = s.buf[idx+len(closeThinkTag):]
			s.inThink = false
			continue
		}
		keep := trailingPartialMatch(s.buf, closeThinkTag)
		emitLen := len(s.buf) - keep
		if emitLen > 0 {
			s.onThinking(s.buf[:emitLen])
			s.buf = s.buf[emitLen:]
		}
		return
	}
}

func (s *thinkSplitter) Flush() {
	if s.buf == "" {
		return
	}
	if s.inThink {
		s.onThinking(s.buf)
	} else {
		s.onContent(s.buf)
	}
	s.buf = ""
}

func trailingPartialMatch(str, tag string) int {
	maxCheck := len(tag) - 1
	if len(str) < maxCheck {
		maxCheck = len(str)
	}
	for n := maxCheck; n > 0; n-- {
		if strings.HasSuffix(str, tag[:n]) {
			return n
		}
	}
	return 0
}

func truncateStr(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
