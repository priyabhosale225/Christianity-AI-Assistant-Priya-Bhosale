"use client";

import { useState } from "react";
import { runEval, EvalSummary } from "@/lib/api";
import { Loader2, CheckCircle2, XCircle, AlertCircle, Play, ArrowLeft } from "lucide-react";

export default function EvalPage() {
  const [loading, setLoading] = useState(false);
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [selectedCategory, setSelectedCategory] = useState<string | null>(null);

  async function handleRun() {
    setLoading(true);
    try {
      const r = await runEval();
      setSummary(r);
    } catch (e) {
      console.error(e);
      alert("Eval failed. Is the backend running?");
    } finally {
      setLoading(false);
    }
  }

  const filtered = summary?.results.filter(
    (r) => !selectedCategory || r.category === selectedCategory
  );

  return (
    <div className="min-h-screen bg-cream p-6">
      <div className="max-w-6xl mx-auto">
        <div className="flex items-center justify-between mb-6">
          <div>
            <a href="/" className="inline-flex items-center gap-1 text-sm text-stone-500 hover:text-accent mb-2">
              <ArrowLeft size={14} /> Back to chat
            </a>
            <h1 className="font-serif text-3xl text-ink">
              <span className="mr-2">📊</span>
              Evaluation Dashboard
            </h1>
            <p className="text-sm text-stone-500 mt-1">
              Runs the test suite against the live backend and judges pass/fail.
            </p>
          </div>
          <button
            onClick={handleRun}
            disabled={loading}
            className="flex items-center gap-2 bg-accent text-white rounded-full px-5 py-3 hover:bg-opacity-90 disabled:opacity-50 transition"
          >
            {loading ? <Loader2 className="animate-spin" size={18} /> : <Play size={18} />}
            {loading ? "Running..." : summary ? "Re-run evaluation" : "Run evaluation"}
          </button>
        </div>

        {!summary && !loading && (
          <div className="bg-white border border-stone-200 rounded-2xl p-12 text-center">
            <p className="text-stone-500 font-serif italic">
              Click "Run evaluation" to test the system against the eval dataset.
            </p>
          </div>
        )}

        {summary && (
          <>
            <div className="grid grid-cols-4 gap-4 mb-6">
              <SummaryCard label="Total tests" value={summary.total} />
              <SummaryCard label="Passed" value={summary.passed} accent="green" />
              <SummaryCard label="Failed" value={summary.failed} accent="red" />
              <SummaryCard label="Errored" value={summary.errored} accent="amber" />
            </div>

            <div className="bg-white border border-stone-200 rounded-2xl p-5 mb-6">
              <h2 className="font-serif text-lg mb-4">By category</h2>
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => setSelectedCategory(null)}
                  className={`text-xs px-3 py-1 rounded-full transition ${!selectedCategory ? "bg-accent text-white" : "bg-stone-100 hover:bg-stone-200"}`}
                >
                  All ({summary.total})
                </button>
                {Object.entries(summary.by_category).map(([cat, counts]) => {
                  const total = counts.pass + counts.fail + counts.error;
                  return (
                    <button
                      key={cat}
                      onClick={() => setSelectedCategory(cat)}
                      className={`text-xs px-3 py-1 rounded-full transition ${selectedCategory === cat ? "bg-accent text-white" : "bg-stone-100 hover:bg-stone-200"}`}
                    >
                      {cat} ({counts.pass}/{total})
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-3">
              {filtered?.map((r) => (
                <div key={r.id} className="bg-white border border-stone-200 rounded-xl p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex-1">
                      <div className="flex items-center gap-2 mb-1">
                        <StatusIcon status={r.status} />
                        <span className="font-mono text-xs text-stone-500">{r.id}</span>
                        <span className="text-xs bg-stone-100 rounded-full px-2 py-0.5">{r.category}</span>
                        {r.confidence && (
                          <span className="text-xs text-stone-500">conf: {r.confidence}</span>
                        )}
                        <span className="text-xs text-stone-400 ml-auto">{r.duration_ms}ms</span>
                      </div>
                      <p className="text-sm font-medium text-ink mb-1">{r.query}</p>
                      <p className="text-xs text-stone-500 italic mb-2">Expected: {r.expected_behavior}</p>
                      <div className="bg-stone-50 rounded p-2 text-xs text-stone-700">
                        {r.blocked && <span className="text-amber-700 font-medium">[BLOCKED: {r.block_reason}] </span>}
                        {r.answer_preview}
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function SummaryCard({ label, value, accent }: { label: string; value: number; accent?: string }) {
  const colors = {
    green: "text-green-700",
    red: "text-red-700",
    amber: "text-amber-700",
  };
  const color = accent && accent in colors ? colors[accent as keyof typeof colors] : "text-ink";
  return (
    <div className="bg-white border border-stone-200 rounded-xl p-4">
      <div className="text-xs text-stone-500 mb-1">{label}</div>
      <div className={`text-3xl font-medium ${color}`}>{value}</div>
    </div>
  );
}

function StatusIcon({ status }: { status: string }) {
  if (status === "pass") return <CheckCircle2 size={16} className="text-green-600" />;
  if (status === "fail") return <XCircle size={16} className="text-red-600" />;
  return <AlertCircle size={16} className="text-amber-600" />;
}