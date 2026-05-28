"use client";

import { Citation } from "@/lib/api";
import { BookOpen, AlertTriangle, ShieldCheck, ShieldAlert, Shield, Loader2, ImageOff, Copy, Check, User, Bot } from "lucide-react";
import { useState } from "react";

export interface MessageData {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  confidence?: "high" | "medium" | "low";
  retrievalMethod?: string;
  imageUrl?: string;
  enrichedPrompt?: string;
  blocked?: boolean;
}

const CONFIDENCE_META = {
  high: { color: "text-green-700 bg-green-50", icon: ShieldCheck, label: "High confidence" },
  medium: { color: "text-amber-700 bg-amber-50", icon: Shield, label: "Medium confidence" },
  low: { color: "text-red-700 bg-red-50", icon: ShieldAlert, label: "Low confidence" },
};

export default function Message({ msg }: { msg: MessageData }) {
  const [expanded, setExpanded] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(msg.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      console.error("Failed to copy:", e);
    }
  }

  if (msg.role === "user") {
    return (
      <div className="flex justify-end items-start gap-3 mb-4">
        <div className="bg-accent text-white rounded-2xl px-4 py-3 max-w-[75%] shadow-sm">
          {msg.content}
        </div>
        <div className="flex-shrink-0 w-9 h-9 bg-stone-200 text-stone-600 rounded-full flex items-center justify-center mt-1">
          <User size={18} />
        </div>
      </div>
    );
  }

  const ConfidenceIcon = msg.confidence ? CONFIDENCE_META[msg.confidence].icon : null;

  return (
    <div className="flex justify-start items-start gap-3 mb-4 group">
      <div className="flex-shrink-0 w-9 h-9 bg-accent text-white rounded-full flex items-center justify-center mt-1">
        <Bot size={18} />
      </div>
      <div className="bg-white border border-stone-200 rounded-2xl px-4 py-3 max-w-[80%] shadow-sm relative">
        {msg.content && !msg.blocked && (
          <button
            onClick={handleCopy}
            className="absolute top-2 right-2 p-1.5 rounded-md text-stone-400 hover:text-accent hover:bg-stone-50 opacity-0 group-hover:opacity-100 transition"
            title={copied ? "Copied!" : "Copy answer"}
          >
            {copied ? <Check size={14} className="text-green-600" /> : <Copy size={14} />}
          </button>
        )}

        {msg.blocked && (
          <div className="flex items-center gap-2 text-amber-700 text-xs mb-2">
            <AlertTriangle size={14} />
            <span>Guardrail triggered</span>
          </div>
        )}

        {msg.confidence && msg.confidence !== "high" && ConfidenceIcon && (
          <div className={`inline-flex items-center gap-1 text-xs px-2 py-1 rounded-full mb-2 ${CONFIDENCE_META[msg.confidence].color}`}>
            <ConfidenceIcon size={12} />
            <span>{CONFIDENCE_META[msg.confidence].label}</span>
          </div>
        )}

        <div className="whitespace-pre-wrap leading-relaxed pr-6">{msg.content}</div>

        {msg.imageUrl && (
          <div className="mt-3">
            <ImageWithLoading src={msg.imageUrl} prompt={msg.enrichedPrompt} />
            {msg.enrichedPrompt && (
              <p className="text-xs text-stone-500 mt-2 italic">&quot;{msg.enrichedPrompt}&quot;</p>
            )}
          </div>
        )}

        {msg.citations && msg.citations.length > 0 && (
          <div className="mt-3 pt-3 border-t border-stone-200">
            <div className="flex flex-wrap gap-2">
              {msg.citations.map((c) => (
                <button
                  key={c.reference}
                  onClick={() => setExpanded(expanded === c.reference ? null : c.reference)}
                  className="inline-flex items-center gap-1 text-xs bg-stone-100 hover:bg-stone-200 rounded-full px-3 py-1 transition"
                  title={`Score: ${c.score.toFixed(3)}`}
                >
                  <BookOpen size={12} />
                  {c.reference}
                </button>
              ))}
            </div>
            {msg.retrievalMethod && (
              <p className="text-[10px] text-stone-400 mt-2">
                Retrieval: {msg.retrievalMethod}
              </p>
            )}
          </div>
        )}

        {expanded && msg.citations && (
          <div className="mt-2 p-3 bg-cream border-l-4 border-accent text-sm italic font-serif">
            {msg.citations.find((c) => c.reference === expanded)?.text}
            <div className="mt-1 text-xs not-italic text-stone-500">
              — {expanded} ({msg.citations.find((c) => c.reference === expanded)?.translation})
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function ImageWithLoading({ src, prompt }: { src: string; prompt?: string }) {
  const [status, setStatus] = useState<"loading" | "loaded" | "error">("loading");

  return (
    <div className="relative">
      {status === "loading" && (
        <div className="flex flex-col items-center justify-center w-full max-w-md aspect-square bg-stone-100 rounded-lg">
          <Loader2 className="w-8 h-8 text-accent animate-spin mb-3" />
          <p className="text-sm text-stone-500 font-serif italic">Loading image...</p>
        </div>
      )}
      {status === "error" && (
        <div className="flex flex-col items-center justify-center w-full max-w-md aspect-square bg-red-50 rounded-lg p-4">
          <ImageOff className="w-8 h-8 text-red-400 mb-3" />
          <p className="text-sm text-red-600 text-center">Could not load image</p>
          <a href={src} target="_blank" rel="noopener noreferrer" className="text-xs text-accent underline mt-2">
            Open directly
          </a>
        </div>
      )}
      <img
        src={src}
        alt={prompt || "Generated Christian art"}
        className={`rounded-lg w-full max-w-md ${status !== "loaded" ? "hidden" : ""}`}
        onLoad={() => setStatus("loaded")}
        onError={() => setStatus("error")}
      />
    </div>
  );
}