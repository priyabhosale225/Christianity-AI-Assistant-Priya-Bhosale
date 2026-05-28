"use client";

import { useState, useRef, useEffect } from "react";
import { Send, Image as ImageIcon, Loader2 } from "lucide-react";
import { sendImage, sendChatStream } from "@/lib/api";
import Message, { MessageData } from "./Message";
import DenominationSelector from "./DenominationSelector";

export default function Chat() {
  const [messages, setMessages] = useState<MessageData[]>([]);
  const [input, setInput] = useState("");
  const [denomination, setDenomination] = useState("non-denominational");
  const [imageMode, setImageMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [sessionId] = useState(() => `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  async function handleSend() {
    if (!input.trim() || loading) return;
    const userMsg: MessageData = { role: "user", content: input };
    setMessages((m) => [...m, userMsg]);
    const query = input;
    setInput("");
    setLoading(true);
    setStreaming(false);

    try {
      if (imageMode) {
        const r = await sendImage(query, sessionId, denomination);
        const reply: MessageData = {
          role: "assistant",
          content: r.blocked
            ? `I can't generate that image. Reason: ${r.block_reason}`
            : `Here's a Christian-themed image based on your request:`,
          imageUrl: r.image_url,
          enrichedPrompt: r.enriched_prompt,
          blocked: r.blocked,
        };
        setMessages((m) => [...m, reply]);
      } else {
        const placeholder: MessageData = {
          role: "assistant",
          content: "",
          citations: [],
        };
        setMessages((m) => [...m, placeholder]);

        await sendChatStream(query, sessionId, denomination, (event) => {
          if (event.type === "content") setStreaming(true);

          // IMMUTABLE update - create new objects instead of mutating
          setMessages((prevMessages) => {
            return prevMessages.map((m, idx) => {
              // Only update the last message if it's an assistant message
              if (idx !== prevMessages.length - 1 || m.role !== "assistant") return m;

              if (event.type === "metadata") {
                return { ...m, confidence: event.confidence, retrievalMethod: event.retrieval_method };
              }
              if (event.type === "content") {
                return { ...m, content: m.content + (event.content || "") };
              }
              if (event.type === "citations") {
                return { ...m, citations: event.citations || [] };
              }
              if (event.type === "blocked") {
                return { ...m, content: event.content || "", blocked: true };
              }
              return m;
            });
          });
        });
      }
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", content: "Sorry, something went wrong, Please try again." }]);
    } finally {
      setLoading(false);
      setStreaming(false);
    }
  }

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto">
      <header className="border-b border-stone-200 bg-white px-6 py-4 flex items-center justify-between">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="font-serif text-2xl text-ink">
              <span className="mr-2">🤖</span>
              Christianity AI Assistant
            </h1>
            <a href="/eval" className="text-xs text-stone-500 hover:text-accent underline">Eval Dashboard →</a>
          </div>
          <p className="text-xs text-stone-500">📖 Real verses · ✓ Verified citations · ⛪ Tradition-aware</p>
        </div>
        <DenominationSelector value={denomination} onChange={setDenomination} />
      </header>

      <div className="flex-1 overflow-y-auto px-6 py-6">
        {messages.length === 0 && (
          <div className="text-center text-stone-400 mt-20 font-serif">
            <p className="text-lg italic">&quot;Thy word is a lamp unto my feet, and a light unto my path.&quot;</p>
            <p className="text-xs mt-1 not-italic">— Psalm 119:105</p>
            <p className="text-sm mt-8">Ask a question about Christianity, scripture, or request a Christian-themed image.</p>
          </div>
        )}
        {messages.map((m, i) => <Message key={i} msg={m} />)}
        {loading && !streaming && (
          <div className="flex items-center gap-2 text-stone-500 text-sm">
            <Loader2 size={16} className="animate-spin" />
            <span>{imageMode ? "Generating image..." : "Searching scripture..."}</span>
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="border-t border-stone-200 bg-white p-4">
        <div className="flex items-center gap-2 mb-2">
          <button
            onClick={() => setImageMode(!imageMode)}
            className={`flex items-center gap-1 text-xs px-3 py-1 rounded-full transition ${
              imageMode ? "bg-accent text-white" : "bg-stone-100 text-stone-700 hover:bg-stone-200"
            }`}
          >
            <ImageIcon size={12} />
            {imageMode ? "Image mode" : "Text mode"}
          </button>
        </div>
        <div className="flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleSend()}
            placeholder={imageMode ? "Describe the image..." : "Ask anything about Christianity..."}
            className="flex-1 border border-stone-300 rounded-full px-5 py-3 focus:outline-none focus:ring-2 focus:ring-accent"
            disabled={loading}
          />
          <button
            onClick={handleSend}
            disabled={loading || !input.trim()}
            className="bg-accent text-white rounded-full p-3 hover:bg-opacity-90 disabled:opacity-50 transition"
          >
            <Send size={20} />
          </button>
        </div>
      </div>
    </div>
  );
}