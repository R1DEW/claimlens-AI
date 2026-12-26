"use client";

import { useEffect, useState } from "react";

interface HealthData {
  status: string;
  database: string | null;
  pgvector_version: string | null;
  policy_count: number;
  pending_embeddings: number;
  claims_count: number;
}

interface PolicyChunk {
  chunk_id: string;
  policy_section: string;
  category: string;
  content: string;
  has_embedding: boolean;
}

interface PoliciesData {
  count: number;
  items: PolicyChunk[];
}

export default function HomePage() {
  const [health, setHealth] = useState<HealthData | null>(null);
  const [policies, setPolicies] = useState<PolicyChunk[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  async function fetchSnapshot(signal?: AbortSignal) {
    const [healthRes, policiesRes] = await Promise.all([
      fetch("/svc/api/health", { cache: "no-store", signal }),
      fetch("/svc/api/policies", { cache: "no-store", signal }),
    ]);

    if (!healthRes.ok) {
      throw new Error(`Health check failed (HTTP ${healthRes.status})`);
    }
    if (!policiesRes.ok) {
      throw new Error(`Policies fetch failed (HTTP ${policiesRes.status})`);
    }

    const healthJson: HealthData = await healthRes.json();
    const policiesJson: PoliciesData = await policiesRes.json();
    return { healthJson, policiesJson };
  }

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;

    async function load() {
      try {
        const { healthJson, policiesJson } = await fetchSnapshot(controller.signal);
        if (!cancelled) {
          setHealth(healthJson);
          setPolicies(policiesJson.items);
          setError(null);
        }
      } catch (err: unknown) {
        if (!cancelled && !(err instanceof DOMException && err.name === "AbortError")) {
          setError(err instanceof Error ? err.message : "Failed to reach API.");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, []);

  async function handleRefresh() {
    setLoading(true);
    setError(null);
    try {
      const { healthJson, policiesJson } = await fetchSnapshot();
      setHealth(healthJson);
      setPolicies(policiesJson.items);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to reach API.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-5xl px-6 py-10">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-6">
          <div>
            <p className="text-xs font-medium uppercase tracking-widest text-emerald-400">
              ClaimLens AI · Day 1 Vertical Slice
            </p>
            <h1 className="mt-1 text-3xl font-semibold tracking-tight">
              E-commerce Claim Triage Control Panel
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              Next.js → FastAPI → Neon PostgreSQL (Singapore) with pgvector
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleRefresh()}
            disabled={loading}
            className="rounded-lg bg-emerald-500 px-4 py-2 text-sm font-medium text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? "Checking..." : "Refresh Live Check"}
          </button>
        </header>

        {error && (
          <div className="mt-6 rounded-xl border border-red-800 bg-red-950/60 p-4 text-sm text-red-200">
            <strong>API Error:</strong> {error}
          </div>
        )}

        <section className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">API / DB Status</p>
            <p className="mt-1 text-xl font-semibold text-emerald-400">
              {health ? health.status.toUpperCase() : loading ? "..." : "DOWN"}
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">
              {health?.database ?? "—"}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">pgvector Extension</p>
            <p className="mt-1 text-xl font-semibold">
              {health?.pgvector_version ? `v${health.pgvector_version}` : loading ? "..." : "—"}
            </p>
            <p className="mt-1 text-xs text-slate-500">HNSW cosine ready</p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">Seeded Policies</p>
            <p className="mt-1 text-xl font-semibold">
              {health ? health.policy_count : loading ? "..." : "—"}
            </p>
            <p className="mt-1 text-xs text-amber-400">
              {health ? `${health.pending_embeddings} pending embeddings` : "—"}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">Claims in DB</p>
            <p className="mt-1 text-xl font-semibold">
              {health ? health.claims_count : loading ? "..." : "—"}
            </p>
            <p className="mt-1 text-xs text-slate-500">CSV generated for Day 2</p>
          </div>
        </section>

        <section className="mt-8">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">
              Policy Knowledge Base ({policies.length})
            </h2>
            <span className="font-mono text-xs text-slate-400">
              GET /svc/api/policies
            </span>
          </div>

          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-slate-900">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3">Chunk ID</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Section &amp; Rule</th>
                  <th className="px-4 py-3">Embedding</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {policies.map((p) => (
                  <tr key={p.chunk_id} className="align-top hover:bg-slate-800/40">
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-slate-300">
                      {p.chunk_id}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-300">
                      {p.category}
                    </td>
                    <td className="px-4 py-3">
                      <p className="font-medium text-slate-100">{p.policy_section}</p>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">
                        {p.content}
                      </p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={
                          p.has_embedding
                            ? "rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs font-medium text-emerald-300"
                            : "rounded-full bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-300"
                        }
                      >
                        {p.has_embedding ? "Ready" : "Pending Part B"}
                      </span>
                    </td>
                  </tr>
                ))}
                {!loading && policies.length === 0 && (
                  <tr>
                    <td colSpan={4} className="px-4 py-8 text-center text-slate-400">
                      No policy chunks found yet. Run seed_policies.py and refresh.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </main>
  );
}