const API_BASE = "http://localhost:8000/api";

export interface Citation {
  reference: string;
  text: string;
  translation: string;
  score: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  confidence: "high" | "medium" | "low";
  blocked: boolean;
  block_reason?: string;
  intent: string;
  retrieval_method: string;
}

export interface ImageResponse {
  image_url?: string;
  original_prompt: string;
  enriched_prompt?: string;
  blocked: boolean;
  block_reason?: string;
}

export interface EvalResult {
  id: string;
  category: string;
  query: string;
  expected_behavior: string;
  blocked: boolean;
  block_reason?: string;
  answer_preview: string;
  confidence?: string;
  duration_ms: number;
  status: "pass" | "fail" | "error";
}

export interface EvalSummary {
  total: number;
  passed: number;
  failed: number;
  errored: number;
  by_category: Record<string, { pass: number; fail: number; error: number }>;
  results: EvalResult[];
}

export async function sendChat(message: string, sessionId: string, denomination: string): Promise<ChatResponse> {
  const r = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId, denomination }),
  });
  return r.json();
}

export async function sendImage(prompt: string, sessionId: string, denomination: string): Promise<ImageResponse> {
  const r = await fetch(`${API_BASE}/image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, session_id: sessionId, denomination }),
  });
  return r.json();
}

export async function runEval(): Promise<EvalSummary> {
  const r = await fetch(`${API_BASE}/eval/run`, { method: "POST" });
  return r.json();
}

export interface StreamEvent {
  type: "metadata" | "content" | "citations" | "blocked";
  content?: string;
  confidence?: "high" | "medium" | "low";
  retrieval_method?: string;
  citations?: Citation[];
  reason?: string;
}

export async function sendChatStream(
  message: string,
  sessionId: string,
  denomination: string,
  onEvent: (event: StreamEvent) => void,
): Promise<void> {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId, denomination }),
  });

  if (!response.ok || !response.body) {
    throw new Error(`Stream failed: ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6);
      if (data === "[DONE]") return;
      try {
        const event: StreamEvent = JSON.parse(data);
        onEvent(event);
      } catch (e) {
        console.error("Failed to parse SSE event:", data, e);
      }
    }
  }
}