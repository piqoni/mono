package api

// Message matches the OpenAI Chat Completions message format.
// It is also the on-disk schema for the editable transcript.json.
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Thinking   string     `json:"-"` // kept in memory for Qwen4 preserve_thinking & prefix-cache reuse
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// ToolCall represents a function tool invocation requested by the model.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// FunctionCall holds the function name and JSON-encoded arguments string.
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolDefinition describes a callable tool in OpenAI format.
type ToolDefinition struct {
	Type     string             `json:"type"`
	Function FunctionDefinition `json:"function"`
}

// FunctionDefinition describes a single function tool.
type FunctionDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// Usage captures token counts reported by the inference server.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ChatRequest configures a single chat completion call.
type ChatRequest struct {
	Model           string
	Messages        []Message
	Tools           []ToolDefinition
	ReasoningEffort string
	MaxTokens       int
	Temperature     *float64
	ExtraBody       map[string]any
}

// ChatResponse is the assembled assistant turn from a completion call.
type ChatResponse struct {
	Message      Message
	Thinking     string
	FinishReason string
	Usage        *Usage
}

// StreamCallbacks receives incremental tokens while streaming.
type StreamCallbacks struct {
	OnThinking func(delta string)
	OnContent  func(delta string)
}
