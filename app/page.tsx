"use client";

import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";

interface HealthData {
  status: string;
  database: string | null;
  pgvector_version: string | null;
  policy_count: number;
  pending_embeddings: number;
  claims_count: number;
  scored_claims_count?: number;
  overrides_count?: number;
  embed_model?: string | null;
}

interface ReliabilityBin {
  bin: string;
  count: number;
  mean_pred: number;
  observed_rate: number;
}

interface ModelMeta {
  model_name: string;
  onnx_size_kb: number;
  onnx_parity_max_abs_diff: number;
  categories: string[];
  claim_reasons: string[];
  row_counts: { total: number; holdout_split: number };
  holdout_metrics: {
    roc_auc: number;
    pr_auc: number;
    brier_score: number;
    ece: number;
    reliability_bins: ReliabilityBin[];
  };
}

interface ScoreResponse {
  risk_score: number;
  risk_band: "LOW" | "MEDIUM" | "HIGH";
  threshold: number;
  recommended_action: "MANUAL_REVIEW" | "AUTO_APPROVE";
}

interface ClaimItem {
  claim_id: string;
  order_id: string;
  customer_id: string;
  category: string;
  claim_reason: string;
  claim_amount_inr: number;
  days_since_delivery: number;
  prior_claims_count: number;
  risk_score: number | null;
  decision: string;
  ground_truth_label: string | null;
  override_count: number;
  duplicate_group_size: number;
}

interface ClaimsSummary {
  total_claims: number;
  scored_claims: number;
  avg_risk_score: number | null;
  duplicate_rows: number;
  duplicate_groups: number;
  total_overrides: number;
}

interface OverrideItem {
  override_id: number;
  claim_id: string;
  original_decision: string;
  override_decision: string;
  reason_code: string;
  reviewer_note: string | null;
  created_at: string;
}

interface PolicyChunk {
  chunk_id: string;
  policy_section: string;
  category: string;
  content: string;
  has_embedding: boolean;
}

interface PolicySearchItem {
  chunk_id: string;
  policy_section: string;
  category: string;
  content: string;
  score: number;
}

interface PolicySearchData {
  query: string;
  model: string;
  count: number;
  items: PolicySearchItem[];
}

interface ThresholdStats {
  t: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  reviewCount: number;
  autoCount: number;
  totalCost: number;
  approveAllCost: number;
  reviewAllCost: number;
  savingsVsApproveAll: number;
  precision: number;
  recall: number;
}

const SAMPLE_QUERIES = [
  "water-damaged earbuds after 10 days",
  "broken screen arrived in damaged box",
  "return without original packaging",
];

const OVERRIDE_DECISIONS = ["AUTO_APPROVE", "MANUAL_REVIEW", "REJECT"];
const OVERRIDE_REASONS = [
  "VERIFIED_EVIDENCE",
  "DUPLICATE_PHOTO",
  "SUSPECTED_FRAUD",
  "POLICY_EXCEPTION",
  "FALSE_POSITIVE",
  "HIGH_VALUE_CHECK",
  "OTHER",
];

const INR_FORMAT = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});

function formatInr(amount: number): string {
  return INR_FORMAT.format(Math.round(amount));
}

function compactInr(amount: number): string {
  const abs = Math.abs(amount);
  const sign = amount < 0 ? "-" : "";
  if (abs >= 100000) return `${sign}\u20b9${(abs / 100000).toFixed(1)}L`;
  if (abs >= 1000) return `${sign}\u20b9${Math.round(abs / 1000)}k`;
  return `${sign}\u20b9${Math.round(abs)}`;
}

function bandClass(band: string): string {
  if (band === "HIGH") return "bg-red-500/15 text-red-300";
  if (band === "MEDIUM") return "bg-amber-500/15 text-amber-300";
  return "bg-emerald-500/15 text-emerald-300";
}

function decisionClass(dec: string): string {
  if (dec === "REJECTED" || dec === "REJECT") return "bg-red-500/15 text-red-300";
  if (dec === "APPROVED" || dec === "APPROVE" || dec === "AUTO_APPROVE") {
    return "bg-emerald-500/15 text-emerald-300";
  }
  if (dec === "MANUAL_REVIEW" || dec === "ESCALATED") {
    return "bg-amber-500/15 text-amber-300";
  }
  return "bg-slate-800 text-slate-300";
}

function evaluateThreshold(
  items: ClaimItem[],
  t: number,
  reviewCost: number,
  lossRatio: number
): ThresholdStats {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  let fnAmount = 0;
  let totalFraudAmount = 0;

  for (const c of items) {
    if (c.risk_score === null) continue;
    const flagged = c.risk_score >= t;
    const fraud = c.ground_truth_label === "FRAUDULENT";
    if (fraud) totalFraudAmount += c.claim_amount_inr;
    if (flagged && fraud) tp += 1;
    else if (flagged && !fraud) fp += 1;
    else if (!flagged && fraud) {
      fn += 1;
      fnAmount += c.claim_amount_inr;
    } else tn += 1;
  }

  const reviewCount = tp + fp;
  const autoCount = fn + tn;
  const totalScored = reviewCount + autoCount;
  const totalCost = reviewCount * reviewCost + fnAmount * lossRatio;
  const approveAllCost = totalFraudAmount * lossRatio;
  const reviewAllCost = totalScored * reviewCost;

  return {
    t,
    tp,
    fp,
    fn,
    tn,
    reviewCount,
    autoCount,
    totalCost,
    approveAllCost,
    reviewAllCost,
    savingsVsApproveAll: approveAllCost - totalCost,
    precision: reviewCount > 0 ? tp / reviewCount : 0,
    recall: tp + fn > 0 ? tp / (tp + fn) : 0,
  };
}

export default function HomePage() {
  const [health, setHealth] = useState<HealthData | null>(null);
  const [modelMeta, setModelMeta] = useState<ModelMeta | null>(null);
  const [allClaims, setAllClaims] = useState<ClaimItem[]>([]);
  const [claimsSummary, setClaimsSummary] = useState<ClaimsSummary | null>(null);
  const [overrides, setOverrides] = useState<OverrideItem[]>([]);
  const [policies, setPolicies] = useState<PolicyChunk[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Threshold & cost simulator
  const [threshold, setThreshold] = useState(0.5);
  const [reviewCostInput, setReviewCostInput] = useState("350");
  const [lossPctInput, setLossPctInput] = useState("100");

  // Live ONNX scorer
  const [scoreAmount, setScoreAmount] = useState("18500");
  const [scoreDays, setScoreDays] = useState("9");
  const [scorePrior, setScorePrior] = useState("2");
  const [scoreCategory, setScoreCategory] = useState("Electronics");
  const [scoreReason, setScoreReason] = useState("EMPTY_BOX");
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);
  const [scoreResult, setScoreResult] = useState<ScoreResponse | null>(null);

  // Queue filters
  const [queueSearch, setQueueSearch] = useState("");
  const [queueCategory, setQueueCategory] = useState("");
  const [queueDecision, setQueueDecision] = useState("");
  const [queueSort, setQueueSort] = useState<"risk_desc" | "risk_asc" | "amount_desc">("risk_desc");
  const [duplicatesOnly, setDuplicatesOnly] = useState(false);
  const [queueLimit, setQueueLimit] = useState(20);

  // Override panel
  const [editingClaim, setEditingClaim] = useState<ClaimItem | null>(null);
  const [ovDecision, setOvDecision] = useState("AUTO_APPROVE");
  const [ovReason, setOvReason] = useState("VERIFIED_EVIDENCE");
  const [ovNote, setOvNote] = useState("");
  const [ovSaving, setOvSaving] = useState(false);
  const [ovError, setOvError] = useState<string | null>(null);

  // Semantic policy search
  const [query, setQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<PolicySearchData | null>(null);

  const loadSnapshot = useCallback(async (signal?: AbortSignal) => {
    const [healthRes, policiesRes, modelRes, claimsRes, ovRes] = await Promise.all([
      fetch("/svc/api/health", { cache: "no-store", signal }),
      fetch("/svc/api/policies", { cache: "no-store", signal }),
      fetch("/svc/api/model/info", { cache: "no-store", signal }),
      fetch("/svc/api/claims?limit=400&sort=risk_desc", { cache: "no-store", signal }),
      fetch("/svc/api/overrides?limit=15", { cache: "no-store", signal }),
    ]);

    if (!healthRes.ok) throw new Error(`Health check failed (HTTP ${healthRes.status})`);
    if (!policiesRes.ok) throw new Error(`Policies fetch failed (HTTP ${policiesRes.status})`);
    if (!modelRes.ok) throw new Error(`Model info failed (HTTP ${modelRes.status})`);
    if (!claimsRes.ok) throw new Error(`Claims fetch failed (HTTP ${claimsRes.status})`);
    if (!ovRes.ok) throw new Error(`Overrides fetch failed (HTTP ${ovRes.status})`);

    const [h, p, m, c, o] = await Promise.all([
      healthRes.json(),
      policiesRes.json(),
      modelRes.json(),
      claimsRes.json(),
      ovRes.json(),
    ]);

    setHealth(h);
    setPolicies(p.items);
    setModelMeta(m);
    setAllClaims(c.items);
    setClaimsSummary(c.summary);
    setOverrides(o.items);
    setError(null);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadSnapshot(controller.signal)
      .catch((err: unknown) => {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          setError(err instanceof Error ? err.message : "Failed to reach API.");
        }
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, [loadSnapshot]);

  async function handleRefresh() {
    setLoading(true);
    setError(null);
    try {
      await loadSnapshot();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to reach API.");
    } finally {
      setLoading(false);
    }
  }

  const reviewCost = useMemo(() => {
    const v = Number(reviewCostInput);
    return Number.isFinite(v) && v >= 0 ? v : 0;
  }, [reviewCostInput]);

  const lossRatio = useMemo(() => {
    const v = Number(lossPctInput);
    return Number.isFinite(v) && v >= 0 ? Math.min(v, 200) / 100 : 1;
  }, [lossPctInput]);

  const currentStats = useMemo(
    () => evaluateThreshold(allClaims, threshold, reviewCost, lossRatio),
    [allClaims, threshold, reviewCost, lossRatio]
  );

  const costCurve = useMemo(() => {
    if (allClaims.length === 0) return null;
    const pts: ThresholdStats[] = [];
    for (let i = 5; i <= 95; i += 1) {
      pts.push(evaluateThreshold(allClaims, i / 100, reviewCost, lossRatio));
    }
    let best = pts[0];
    let maxCost = pts[0].totalCost;
    let minCost = pts[0].totalCost;
    for (const p of pts) {
      if (p.totalCost < best.totalCost) best = p;
      if (p.totalCost > maxCost) maxCost = p.totalCost;
      if (p.totalCost < minCost) minCost = p.totalCost;
    }
    const span = Math.max(1, maxCost - minCost);
    const toX = (t: number) => 56 + ((t - 0.05) / 0.9) * 524;
    const toY = (cost: number) => 130 - ((cost - minCost) / span) * 106;
    const polyline = pts.map((p) => `${toX(p.t).toFixed(1)},${toY(p.totalCost).toFixed(1)}`).join(" ");
    return { pts, best, minCost, maxCost, toX, toY, polyline };
  }, [allClaims, reviewCost, lossRatio]);

  const categories = useMemo(
    () => Array.from(new Set(policies.map((p) => p.category))).sort(),
    [policies]
  );

  const claimCategories = useMemo(
    () =>
      modelMeta && modelMeta.categories.length > 0
        ? modelMeta.categories
        : ["Beauty", "Electronics", "Fashion", "Footwear", "Home & Kitchen"],
    [modelMeta]
  );

  const claimReasons = useMemo(
    () =>
      modelMeta && modelMeta.claim_reasons.length > 0
        ? modelMeta.claim_reasons
        : [
            "DAMAGED_ON_ARRIVAL",
            "DEFECTIVE_PRODUCT",
            "EMPTY_BOX",
            "MISSING_ACCESSORY",
            "SIZE_FIT_ISSUE",
            "WRONG_ITEM",
          ],
    [modelMeta]
  );

  const filteredClaims = useMemo(() => {
    const q = queueSearch.trim().toLowerCase();
    const list = allClaims.filter((c) => {
      if (queueCategory && c.category !== queueCategory) return false;
      if (queueDecision && c.decision !== queueDecision) return false;
      if (duplicatesOnly && c.duplicate_group_size <= 1) return false;
      if (
        q &&
        !c.claim_id.toLowerCase().includes(q) &&
        !c.order_id.toLowerCase().includes(q) &&
        !c.customer_id.toLowerCase().includes(q) &&
        !c.claim_reason.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });

    list.sort((a, b) => {
      if (queueSort === "risk_asc") {
        return (a.risk_score ?? 9) - (b.risk_score ?? 9) || a.claim_id.localeCompare(b.claim_id);
      }
      if (queueSort === "amount_desc") {
        return b.claim_amount_inr - a.claim_amount_inr || a.claim_id.localeCompare(b.claim_id);
      }
      return (b.risk_score ?? -1) - (a.risk_score ?? -1) || a.claim_id.localeCompare(b.claim_id);
    });
    return list;
  }, [allClaims, queueSearch, queueCategory, queueDecision, duplicatesOnly, queueSort]);

  const visibleClaims = useMemo(
    () => filteredClaims.slice(0, queueLimit),
    [filteredClaims, queueLimit]
  );

  async function handleScoreSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const amountNum = Number(scoreAmount);
    const daysNum = Number(scoreDays);
    const priorNum = Number(scorePrior);

    if (!Number.isFinite(amountNum) || amountNum <= 0) {
      setScoreError("Enter a valid claim amount greater than 0.");
      return;
    }
    if (!Number.isInteger(daysNum) || daysNum < 0 || !Number.isInteger(priorNum) || priorNum < 0) {
      setScoreError("Days and prior claims must be whole numbers (0 or higher).");
      return;
    }

    setScoring(true);
    setScoreError(null);
    try {
      const res = await fetch("/svc/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          claim_amount_inr: amountNum,
          days_since_delivery: daysNum,
          prior_claims_count: priorNum,
          category: scoreCategory,
          claim_reason: scoreReason,
          threshold,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Scoring failed (HTTP ${res.status})`);
      }
      setScoreResult(await res.json());
    } catch (err: unknown) {
      setScoreResult(null);
      setScoreError(err instanceof Error ? err.message : "ONNX scoring failed.");
    } finally {
      setScoring(false);
    }
  }

  function openOverride(claim: ClaimItem) {
    setEditingClaim(claim);
    setOvDecision(claim.decision === "AUTO_APPROVE" ? "REJECT" : "AUTO_APPROVE");
    setOvReason(claim.duplicate_group_size > 1 ? "DUPLICATE_PHOTO" : "VERIFIED_EVIDENCE");
    setOvNote("");
    setOvError(null);
  }

  async function handleOverrideSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!editingClaim) return;
    setOvSaving(true);
    setOvError(null);
    try {
      const res = await fetch(`/svc/api/claims/${encodeURIComponent(editingClaim.claim_id)}/override`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          override_decision: ovDecision,
          reason_code: ovReason,
          reviewer_note: ovNote.trim() || null,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Override failed (HTTP ${res.status})`);
      }
      setEditingClaim(null);
      await loadSnapshot();
    } catch (err: unknown) {
      setOvError(err instanceof Error ? err.message : "Failed to save override.");
    } finally {
      setOvSaving(false);
    }
  }

  async function runSearch(rawQuery: string, category: string) {
    const cleaned = rawQuery.trim();
    if (cleaned.length < 2) {
      setSearchError("Enter at least 2 characters to search policies.");
      return;
    }
    setSearching(true);
    setSearchError(null);
    try {
      const params = new URLSearchParams({ q: cleaned, limit: "3" });
      if (category) params.set("category", category);
      const res = await fetch(`/svc/api/policies/search?${params.toString()}`, { cache: "no-store" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Search failed (HTTP ${res.status})`);
      }
      setSearchResult(await res.json());
    } catch (err: unknown) {
      setSearchResult(null);
      setSearchError(err instanceof Error ? err.message : "Semantic search failed.");
    } finally {
      setSearching(false);
    }
  }

  const allEmbedded =
    health !== null && health.pending_embeddings === 0 && health.policy_count > 0;

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-6">
          <div>
            <p className="text-xs font-medium uppercase tracking-widest text-emerald-400">
              ClaimLens AI &middot; E-commerce Fraud Triage
            </p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight sm:text-3xl">
              Claim Triage Control Panel
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              Next.js &rarr; FastAPI &rarr; ONNX Runtime + Neon PostgreSQL (pgvector) &amp; Gemini embeddings
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleRefresh()}
            disabled={loading}
            className="rounded-lg bg-emerald-500 px-4 py-2 text-sm font-medium text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
          >
            {loading ? "Refreshing..." : "Refresh Live Check"}
          </button>
        </header>

        {error && (
          <div className="mt-6 rounded-xl border border-red-800 bg-red-950/60 p-4 text-sm text-red-200">
            <strong>API Error:</strong> {error}
          </div>
        )}

        {/* KPI Cards */}
        <section className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">API / DB Status</p>
            <p className={`mt-1 text-xl font-semibold ${health ? "text-emerald-400" : "text-slate-300"}`}>
              {health ? health.status.toUpperCase() : loading ? "..." : "DOWN"}
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">{health?.database ?? "\u2014"}</p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">pgvector Extension</p>
            <p className="mt-1 text-xl font-semibold">
              {health?.pgvector_version ? `v${health.pgvector_version}` : loading ? "..." : "\u2014"}
            </p>
            <p className="mt-1 text-xs text-slate-500">HNSW cosine ready</p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">Policy Knowledge Base</p>
            <p className="mt-1 text-xl font-semibold">
              {health ? health.policy_count : loading ? "..." : "\u2014"}
            </p>
            <p className={`mt-1 text-xs ${allEmbedded ? "text-emerald-400" : "text-amber-400"}`}>
              {health
                ? allEmbedded
                  ? "All embeddings ready"
                  : `${health.pending_embeddings} pending embeddings`
                : "\u2014"}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <p className="text-xs text-slate-400">Claims (Synthetic Demo)</p>
            <p className="mt-1 text-xl font-semibold">
              {health ? health.claims_count : loading ? "..." : "\u2014"}
            </p>
            <p className="mt-1 text-xs text-emerald-400">
              {health ? (
                <>
                  {health.scored_claims_count ?? 0} scored
                  {claimsSummary ? (
                    <>
                      {" \u00b7 "}
                      {claimsSummary.duplicate_rows} dup-hash
                      {" \u00b7 "}
                      {claimsSummary.total_overrides} overrides
                    </>
                  ) : null}
                </>
              ) : (
                "\u2014"
              )}
            </p>
          </div>
        </section>

        {/* Interactive INR Cost-Threshold Simulator */}
        <section className="mt-8 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-lg font-semibold">Interactive INR Cost-Threshold Simulator</h2>
                <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300">
                  Synthetic ground-truth demo
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                Tune the fraud decision cutoff and business cost assumptions to compare manual review spend vs missed-fraud loss across all {allClaims.length} scored claims.
              </p>
            </div>
            {costCurve && (
              <button
                type="button"
                onClick={() => setThreshold(costCurve.best.t)}
                className="rounded-lg border border-amber-500/50 bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-300 transition hover:bg-amber-500/20"
              >
                Snap to Optimal ({costCurve.best.t.toFixed(2)})
              </button>
            )}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Risk Threshold</span>
                <span className="font-mono text-sm font-semibold text-emerald-400">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2.5 w-full accent-emerald-500"
              />
              <div className="mt-1 flex justify-between font-mono text-[11px] text-slate-500">
                <span>0.05 (strict)</span>
                <span>0.50</span>
                <span>0.95 (lenient)</span>
              </div>
            </div>

            <label className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5 text-xs text-slate-400">
              Manual Review Cost (&#8377; / claim)
              <input
                type="number"
                min={0}
                step={50}
                value={reviewCostInput}
                onChange={(e) => setReviewCostInput(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
            </label>

            <label className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5 text-xs text-slate-400">
              Missed-Fraud Loss (% of claim &#8377; value)
              <input
                type="number"
                min={0}
                max={200}
                step={5}
                value={lossPctInput}
                onChange={(e) => setLossPctInput(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
            </label>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-xs text-slate-400">Manual Review</p>
              <p className="mt-1 font-mono text-lg font-semibold text-amber-300">
                {currentStats.reviewCount}
              </p>
              <p className="text-[11px] text-slate-500">
                TP {currentStats.tp} &middot; FP {currentStats.fp} &middot; Prec{" "}
                {(currentStats.precision * 100).toFixed(0)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-xs text-slate-400">Auto-Approve</p>
              <p className="mt-1 font-mono text-lg font-semibold text-emerald-300">
                {currentStats.autoCount}
              </p>
              <p className="text-[11px] text-slate-500">
                TN {currentStats.tn} &middot; FN {currentStats.fn} &middot; Recall{" "}
                {(currentStats.recall * 100).toFixed(0)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-xs text-slate-400">Estimated Total Cost</p>
              <p className="mt-1 font-mono text-lg font-semibold text-slate-100">
                {formatInr(currentStats.totalCost)}
              </p>
              <p className="text-[11px] text-slate-500">
                Review-all: {compactInr(currentStats.reviewAllCost)}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-xs text-slate-400">Savings vs Approve-All</p>
              <p
                className={`mt-1 font-mono text-lg font-semibold ${
                  currentStats.savingsVsApproveAll >= 0 ? "text-emerald-400" : "text-red-400"
                }`}
              >
                {formatInr(currentStats.savingsVsApproveAll)}
              </p>
              <p className="text-[11px] text-slate-500">
                Approve-all: {compactInr(currentStats.approveAllCost)}
              </p>
            </div>
          </div>

          {costCurve && (
            <div className="mt-4 overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                <span>Estimated Total Cost Curve (0.05 to 0.95)</span>
                <span className="flex items-center gap-3">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-emerald-400" /> Current ({threshold.toFixed(2)})
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-amber-400" /> Optimal ({costCurve.best.t.toFixed(2)})
                  </span>
                </span>
              </div>
              <svg viewBox="0 0 600 154" className="h-36 w-full min-w-[420px]">
                <line x1="56" y1="24" x2="580" y2="24" stroke="#1e293b" strokeWidth="1" />
                <line x1="56" y1="130" x2="580" y2="130" stroke="#334155" strokeWidth="1" />
                <text x="50" y="28" textAnchor="end" fontSize="10" fill="#94a3b8">
                  {compactInr(costCurve.maxCost)}
                </text>
                <text x="50" y="133" textAnchor="end" fontSize="10" fill="#94a3b8">
                  {compactInr(costCurve.minCost)}
                </text>
                <text x="56" y="146" textAnchor="middle" fontSize="10" fill="#64748b">0.05</text>
                <text x="318" y="146" textAnchor="middle" fontSize="10" fill="#64748b">0.50</text>
                <text x="580" y="146" textAnchor="middle" fontSize="10" fill="#64748b">0.95</text>
                <polyline
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth="2.2"
                  points={costCurve.polyline}
                />
                <line
                  x1={costCurve.toX(threshold)}
                  y1="18"
                  x2={costCurve.toX(threshold)}
                  y2="130"
                  stroke="#34d399"
                  strokeWidth="1.5"
                  strokeDasharray="4 3"
                />
                <circle
                  cx={costCurve.toX(costCurve.best.t)}
                  cy={costCurve.toY(costCurve.best.totalCost)}
                  r="5"
                  fill="#fbbf24"
                />
                <circle
                  cx={costCurve.toX(threshold)}
                  cy={costCurve.toY(currentStats.totalCost)}
                  r="5"
                  fill="#34d399"
                />
              </svg>
            </div>
          )}
        </section>

        {/* ONNX Model Metrics, Calibration Plot & Live Scorer */}
        <section className="mt-8 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold">ONNX Risk Model, Calibration &amp; Live Scorer</h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Calibrated fraud probability served by ONNX Runtime without scikit-learn in production.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-400">POST /svc/api/score</span>
          </div>

          {modelMeta && (
            <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:col-span-2">
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">Selected Model</p>
                  <p className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                    {modelMeta.model_name}
                  </p>
                  <p className="text-xs text-slate-500">{modelMeta.onnx_size_kb} KB ONNX</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">Holdout ROC-AUC</p>
                  <p className="mt-1 font-mono text-sm font-semibold">
                    {modelMeta.holdout_metrics.roc_auc.toFixed(4)}
                  </p>
                  <p className="text-xs text-slate-500">n={modelMeta.row_counts.holdout_split}</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">Holdout PR-AUC</p>
                  <p className="mt-1 font-mono text-sm font-semibold">
                    {modelMeta.holdout_metrics.pr_auc.toFixed(4)}
                  </p>
                  <p className="text-xs text-slate-500">Positive class</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">Brier Score</p>
                  <p className="mt-1 font-mono text-sm font-semibold">
                    {modelMeta.holdout_metrics.brier_score.toFixed(4)}
                  </p>
                  <p className="text-xs text-slate-500">Lower is better</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">Holdout ECE</p>
                  <p className="mt-1 font-mono text-sm font-semibold">
                    {modelMeta.holdout_metrics.ece.toFixed(4)}
                  </p>
                  <p className="text-xs text-slate-500">Calibration gap</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="text-xs text-slate-400">ONNX Parity Diff</p>
                  <p className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                    {modelMeta.onnx_parity_max_abs_diff.toFixed(6)}
                  </p>
                  <p className="text-xs text-slate-500">vs sklearn</p>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                <p className="text-xs font-medium text-slate-300">Holdout Calibration Curve (n=100)</p>
                <p className="text-[11px] text-slate-500">
                  Dot size shows bin count; dashed line is ideal calibration.
                </p>
                <svg viewBox="0 0 280 155" className="mt-1 h-32 w-full">
                  <line x1="36" y1="12" x2="262" y2="12" stroke="#1e293b" strokeWidth="1" />
                  <line x1="36" y1="130" x2="262" y2="130" stroke="#334155" strokeWidth="1" />
                  <line x1="36" y1="12" x2="36" y2="130" stroke="#334155" strokeWidth="1" />
                  <line x1="36" y1="130" x2="262" y2="12" stroke="#64748b" strokeWidth="1" strokeDasharray="4 3" />
                  <text x="30" y="16" textAnchor="end" fontSize="9" fill="#94a3b8">100%</text>
                  <text x="30" y="132" textAnchor="end" fontSize="9" fill="#94a3b8">0%</text>
                  <text x="36" y="144" textAnchor="middle" fontSize="9" fill="#64748b">0%</text>
                  <text x="149" y="144" textAnchor="middle" fontSize="9" fill="#64748b">50% pred</text>
                  <text x="262" y="144" textAnchor="end" fontSize="9" fill="#64748b">100%</text>
                  <polyline
                    fill="none"
                    stroke="#34d399"
                    strokeWidth="2"
                    points={modelMeta.holdout_metrics.reliability_bins
                      .map((b) => {
                        const x = 36 + b.mean_pred * 226;
                        const y = 130 - b.observed_rate * 118;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(" ")}
                  />
                  {modelMeta.holdout_metrics.reliability_bins.map((b) => {
                    const x = 36 + b.mean_pred * 226;
                    const y = 130 - b.observed_rate * 118;
                    const r = Math.max(3.5, Math.min(8, Math.sqrt(b.count) * 1.15));
                    return (
                      <circle key={b.bin} cx={x} cy={y} r={r} fill="#34d399" fillOpacity="0.9">
                        <title>
                          Bin {b.bin} (n={b.count}): predicted {(b.mean_pred * 100).toFixed(1)}%, observed{" "}
                          {(b.observed_rate * 100).toFixed(1)}%
                        </title>
                      </circle>
                    );
                  })}
                </svg>
              </div>
            </div>
          )}

          <form onSubmit={(e) => void handleScoreSubmit(e)} className="mt-5 space-y-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Amount (INR)
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={scoreAmount}
                  onChange={(e) => setScoreAmount(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
                />
              </label>

              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Days Since Delivery
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={scoreDays}
                  onChange={(e) => setScoreDays(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
                />
              </label>

              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Prior Claims
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={scorePrior}
                  onChange={(e) => setScorePrior(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
                />
              </label>

              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Category
                <select
                  value={scoreCategory}
                  onChange={(e) => setScoreCategory(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
                >
                  {claimCategories.map((cat) => (
                    <option key={cat} value={cat}>{cat}</option>
                  ))}
                </select>
              </label>

              <label className="flex flex-col gap-1 text-xs text-slate-400">
                Claim Reason
                <select
                  value={scoreReason}
                  onChange={(e) => setScoreReason(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
                >
                  {claimReasons.map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-xs text-slate-500">
                Evaluates live against current slider cutoff:{" "}
                <span className="font-mono text-emerald-400">{threshold.toFixed(2)}</span>
              </p>
              <button
                type="submit"
                disabled={scoring}
                className="min-w-[150px] rounded-lg bg-emerald-500 px-5 py-2 text-sm font-medium text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
              >
                {scoring ? "Scoring..." : "Score Claim"}
              </button>
            </div>
          </form>

          {scoreError && (
            <div className="mt-4 rounded-lg border border-red-800 bg-red-950/60 p-3 text-xs text-red-200">
              <strong>Score Error:</strong> {scoreError}
            </div>
          )}

          {scoreResult && (
            <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="text-xs text-slate-400">Predicted Fraud Probability</p>
                  <p className="mt-0.5 font-mono text-2xl font-semibold">
                    {(scoreResult.risk_score * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className={`rounded-full px-3 py-1 text-xs font-medium ${bandClass(scoreResult.risk_band)}`}>
                    {scoreResult.risk_band} RISK
                  </span>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 font-mono text-xs text-slate-200">
                    {scoreResult.recommended_action} @ {scoreResult.threshold.toFixed(2)}
                  </span>
                </div>
              </div>
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all ${
                    scoreResult.risk_band === "HIGH"
                      ? "bg-red-400"
                      : scoreResult.risk_band === "MEDIUM"
                      ? "bg-amber-400"
                      : "bg-emerald-400"
                  }`}
                  style={{ width: `${Math.min(100, scoreResult.risk_score * 100)}%` }}
                />
              </div>
            </div>
          )}
        </section>

        {/* Interactive Claims Triage Queue */}
        <section className="mt-8">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold">
                Claims Triage Queue ({visibleClaims.length} of {filteredClaims.length} matching)
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Filter by reused image hash, category, decision, or ID. Stored scores are in-sample synthetic demo values; overrides persist in Neon Postgres.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-400">GET /svc/api/claims?limit=400</span>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-2 rounded-xl border border-slate-800 bg-slate-900 p-3 sm:grid-cols-2 lg:grid-cols-6">
            <input
              type="text"
              value={queueSearch}
              onChange={(e) => setQueueSearch(e.target.value)}
              placeholder="Search ID, order, reason..."
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <select
              value={queueCategory}
              onChange={(e) => setQueueCategory(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value="">All categories</option>
              {claimCategories.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <select
              value={queueDecision}
              onChange={(e) => setQueueDecision(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value="">All decisions</option>
              <option value="PENDING">PENDING</option>
              <option value="MANUAL_REVIEW">MANUAL_REVIEW</option>
              <option value="AUTO_APPROVE">AUTO_APPROVE</option>
              <option value="REJECT">REJECT</option>
            </select>
            <select
              value={queueSort}
              onChange={(e) => setQueueSort(e.target.value as "risk_desc" | "risk_asc" | "amount_desc")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value="risk_desc">Sort: Highest risk</option>
              <option value="risk_asc">Sort: Lowest risk</option>
              <option value="amount_desc">Sort: Highest INR</option>
            </select>
            <select
              value={queueLimit}
              onChange={(e) => setQueueLimit(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value={20}>Show: 20 rows</option>
              <option value={50}>Show: 50 rows</option>
              <option value={100}>Show: 100 rows</option>
              <option value={400}>Show: All (400)</option>
            </select>
            <button
              type="button"
              onClick={() => setDuplicatesOnly((v) => !v)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                duplicatesOnly
                  ? "border-amber-500 bg-amber-500/20 text-amber-200"
                  : "border-slate-700 bg-slate-950 text-slate-300 hover:border-amber-500/60"
              }`}
            >
              {duplicatesOnly ? "Showing Dup-Hash Only" : "Dup-Hash Filter"}
            </button>
          </div>

          {editingClaim && (
            <form
              onSubmit={(e) => void handleOverrideSubmit(e)}
              className="mt-3 rounded-xl border border-emerald-700/60 bg-slate-900 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-medium text-emerald-300">
                  Override {editingClaim.claim_id} ({editingClaim.category} &middot;{" "}
                  {formatInr(editingClaim.claim_amount_inr)} &middot; current DB: {editingClaim.decision})
                </p>
                <button
                  type="button"
                  onClick={() => setEditingClaim(null)}
                  className="text-xs text-slate-400 hover:text-slate-200"
                >
                  Cancel
                </button>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-4">
                <select
                  value={ovDecision}
                  onChange={(e) => setOvDecision(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
                >
                  {OVERRIDE_DECISIONS.map((d) => (
                    <option key={d} value={d}>{d}</option>
                  ))}
                </select>
                <select
                  value={ovReason}
                  onChange={(e) => setOvReason(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
                >
                  {OVERRIDE_REASONS.map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
                <input
                  type="text"
                  value={ovNote}
                  onChange={(e) => setOvNote(e.target.value)}
                  placeholder="Optional reviewer note..."
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder-slate-500"
                />
                <button
                  type="submit"
                  disabled={ovSaving}
                  className="rounded-lg bg-emerald-500 px-4 py-2 text-xs font-medium text-slate-950 hover:bg-emerald-400 disabled:opacity-60"
                >
                  {ovSaving ? "Saving..." : "Save Override"}
                </button>
              </div>
              {ovError && (
                <p className="mt-2 text-xs text-red-300">Error: {ovError}</p>
              )}
            </form>
          )}

          <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-900">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-3">Claim</th>
                  <th className="px-3 py-3">Category &amp; Reason</th>
                  <th className="px-3 py-3 text-right">Amount</th>
                  <th className="px-3 py-3 text-center">D / P</th>
                  <th className="px-3 py-3">Risk</th>
                  <th className="px-3 py-3">At {threshold.toFixed(2)}</th>
                  <th className="px-3 py-3">Photo</th>
                  <th className="px-3 py-3">DB Status</th>
                  <th className="px-3 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {visibleClaims.map((c) => {
                  const pct = c.risk_score !== null ? c.risk_score * 100 : null;
                  const band =
                    c.risk_score === null
                      ? "LOW"
                      : c.risk_score >= 0.7
                      ? "HIGH"
                      : c.risk_score >= 0.35
                      ? "MEDIUM"
                      : "LOW";
                  const flagged = c.risk_score !== null && c.risk_score >= threshold;
                  return (
                    <tr key={c.claim_id} className="hover:bg-slate-800/40">
                      <td className="whitespace-nowrap px-3 py-2.5 font-mono text-xs text-slate-200">
                        {c.claim_id}
                      </td>
                      <td className="px-3 py-2.5">
                        <p className="text-xs font-medium text-slate-100">{c.category}</p>
                        <p className="font-mono text-[11px] text-slate-400">{c.claim_reason}</p>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-right font-mono text-xs">
                        {formatInr(c.claim_amount_inr)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-center font-mono text-xs text-slate-400">
                        {c.days_since_delivery}d / {c.prior_claims_count}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        {pct !== null ? (
                          <span className={`rounded-full px-2 py-0.5 font-mono text-xs font-medium ${bandClass(band)}`}>
                            {pct.toFixed(1)}%
                          </span>
                        ) : (
                          "\u2014"
                        )}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            flagged ? "bg-amber-500/15 text-amber-300" : "bg-emerald-500/15 text-emerald-300"
                          }`}
                        >
                          {flagged ? "REVIEW" : "APPROVE"}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        {c.duplicate_group_size > 1 ? (
                          <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                            {c.duplicate_group_size}x hash
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-500">Unique</span>
                        )}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${decisionClass(c.decision)}`}>
                          {c.decision}
                        </span>
                        {c.override_count > 0 && (
                          <span className="ml-1 font-mono text-[10px] text-emerald-400">
                            ({c.override_count})
                          </span>
                        )}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-right">
                        <button
                          type="button"
                          onClick={() => openOverride(c)}
                          className="rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-200 transition hover:border-emerald-500 hover:text-emerald-300"
                        >
                          Override
                        </button>
                      </td>
                    </tr>
                  );
                })}
                {!loading && visibleClaims.length === 0 && (
                  <tr>
                    <td colSpan={9} className="px-4 py-8 text-center text-xs text-slate-400">
                      No claims match your current filters.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {/* Human Override Audit Log */}
          <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold">
                Human Override Audit Log ({overrides.length})
              </h3>
              <span className="font-mono text-xs text-slate-500">GET /svc/api/overrides</span>
            </div>
            {overrides.length === 0 ? (
              <p className="mt-2 text-xs text-slate-400">
                No manual overrides logged yet. Click <strong>Override</strong> on any claim row above to persist a decision in Neon.
              </p>
            ) : (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="py-2 pr-3">Claim</th>
                      <th className="py-2 pr-3">Transition</th>
                      <th className="py-2 pr-3">Reason</th>
                      <th className="py-2 pr-3">Note</th>
                      <th className="py-2 text-right">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {overrides.map((ov) => (
                      <tr key={ov.override_id}>
                        <td className="whitespace-nowrap py-2 pr-3 font-mono text-slate-200">{ov.claim_id}</td>
                        <td className="whitespace-nowrap py-2 pr-3 font-mono text-slate-300">
                          {ov.original_decision} &rarr; <span className="text-emerald-300">{ov.override_decision}</span>
                        </td>
                        <td className="whitespace-nowrap py-2 pr-3 text-amber-300">{ov.reason_code}</td>
                        <td className="py-2 pr-3 text-slate-400">{ov.reviewer_note ?? "\u2014"}</td>
                        <td className="whitespace-nowrap py-2 text-right font-mono text-slate-500">
                          {new Date(ov.created_at).toLocaleString("en-IN")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        {/* Semantic Policy Search */}
        <section className="mt-8 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold">Semantic Policy Search</h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Search return and damage rules by meaning using pgvector cosine similarity
                {health?.embed_model ? ` (${health.embed_model})` : ""}.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-400">GET /svc/api/policies/search</span>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void runSearch(query, selectedCategory);
            }}
            className="mt-4 flex flex-col gap-3 sm:flex-row"
          >
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. water-damaged earbuds after 10 days"
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none sm:w-44"
            >
              <option value="">All categories</option>
              {categories.map((cat) => (
                <option key={cat} value={cat}>{cat}</option>
              ))}
            </select>
            <div className="flex gap-2">
              <button
                type="submit"
                disabled={searching}
                className="flex-1 rounded-lg bg-emerald-500 px-4 py-2.5 text-sm font-medium text-slate-950 hover:bg-emerald-400 disabled:opacity-60 sm:flex-none"
              >
                {searching ? "Searching..." : "Search"}
              </button>
              {(query || searchResult || searchError || selectedCategory) && (
                <button
                  type="button"
                  onClick={() => {
                    setQuery("");
                    setSelectedCategory("");
                    setSearchError(null);
                    setSearchResult(null);
                  }}
                  className="rounded-lg border border-slate-700 px-3 py-2.5 text-sm text-slate-300 hover:bg-slate-800"
                >
                  Clear
                </button>
              )}
            </div>
          </form>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-500">Try:</span>
            {SAMPLE_QUERIES.map((sample) => (
              <button
                key={sample}
                type="button"
                disabled={searching}
                onClick={() => {
                  setQuery(sample);
                  void runSearch(sample, selectedCategory);
                }}
                className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300 hover:border-emerald-500/60 hover:text-emerald-300 disabled:opacity-50"
              >
                {sample}
              </button>
            ))}
          </div>

          {searchError && (
            <div className="mt-4 rounded-lg border border-red-800 bg-red-950/60 p-3 text-xs text-red-200">
              <strong>Search Error:</strong> {searchError}
            </div>
          )}

          {searchResult && (
            <div className="mt-4 space-y-3">
              {searchResult.items.map((item) => (
                <div key={item.chunk_id} className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs text-slate-400">{item.chunk_id}</span>
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                        {item.category}
                      </span>
                      <span className="text-sm font-medium">{item.policy_section}</span>
                    </div>
                    <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-xs font-medium text-emerald-300">
                      {(item.score * 100).toFixed(1)}% match
                    </span>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">{item.content}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Policy Knowledge Base */}
        <section className="mt-8">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">Policy Knowledge Base ({policies.length})</h2>
            <span className="font-mono text-xs text-slate-400">GET /svc/api/policies</span>
          </div>
          <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-900">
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
                    <td className="whitespace-nowrap px-4 py-3 text-slate-300">{p.category}</td>
                    <td className="px-4 py-3">
                      <p className="font-medium text-slate-100">{p.policy_section}</p>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">{p.content}</p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={
                          p.has_embedding
                            ? "rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs font-medium text-emerald-300"
                            : "rounded-full bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-300"
                        }
                      >
                        {p.has_embedding ? "Ready" : "Pending"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <footer className="mt-10 border-t border-slate-800 pt-5 text-center text-xs text-slate-500">
          ClaimLens AI &middot; Built with Next.js, FastAPI, ONNX Runtime, Neon pgvector &amp; Gemini embeddings &middot; Demo uses synthetic claims data.
        </footer>
      </div>
    </main>
  );
}