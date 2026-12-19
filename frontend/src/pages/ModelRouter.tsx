import { useCallback, useEffect, useState } from 'react'
import { SimBadge } from '../components/Badges'
import { IconCpu, IconRefresh } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatMs, formatNumber, formatPercent } from '../lib/format'
import type { ClassifierMetrics, RouterInfo, RouterStats, RoutingDecision } from '../lib/types'

const COMPLEXITY_TONE: Record<string, string> = {
  simple: 'bg-mint',
  moderate: 'bg-accent',
  complex: 'bg-amber',
}

function Distribution({ data, tone }: { data: Record<string, number>; tone: Record<string, string> }) {
  const rows = Object.entries(data)
  const total = rows.reduce((sum, [, value]) => sum + value, 0)
  if (total === 0) {
    return <div className="text-xs text-slate-600">No routing decisions recorded yet.</div>
  }
  return (
    <div className="space-y-2">
      {rows.map(([label, count]) => (
        <div key={label}>
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono text-slate-300">{label}</span>
            <span className="text-slate-500">
              {count} · {formatPercent(count / total, 0)}
            </span>
          </div>
          <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink-800">
            <div
              className={`h-full rounded-full ${tone[label] ?? 'bg-slate-500'}`}
              style={{ width: `${Math.max(3, (count / total) * 100)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  )
}

function MetricsTable({ metrics }: { metrics: ClassifierMetrics | null }) {
  if (!metrics) {
    return <div className="text-xs text-slate-600">No classifier metrics available.</div>
  }
  const labels = ['simple', 'moderate', 'complex']
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="table-head">
            <th className="py-1.5 pr-3">Class</th>
            <th className="py-1.5 pr-3">Precision</th>
            <th className="py-1.5 pr-3">Recall</th>
            <th className="py-1.5 pr-3">F1</th>
            <th className="py-1.5">Support</th>
          </tr>
        </thead>
        <tbody>
          {labels.map((label) => {
            const row = metrics.per_class[label]
            if (!row) return null
            return (
              <tr key={label} className="border-t border-line/60">
                <td className="py-1.5 pr-3 font-mono text-slate-300">{label}</td>
                <td className="py-1.5 pr-3 text-slate-400">{row.precision.toFixed(3)}</td>
                <td className="py-1.5 pr-3 text-slate-400">{row.recall.toFixed(3)}</td>
                <td className="py-1.5 pr-3 text-slate-400">{row.f1.toFixed(3)}</td>
                <td className="py-1.5 text-slate-500">{row.support}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function ConfusionMatrix({ metrics }: { metrics: ClassifierMetrics | null }) {
  if (!metrics?.confusion_matrix) return null
  const labels = ['simple', 'moderate', 'complex']
  const flat = metrics.confusion_matrix.flat()
  const max = Math.max(...flat, 1)
  return (
    <div>
      <div className="mb-2 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
        Confusion matrix (rows: rubric label, columns: prediction)
      </div>
      <div className="grid grid-cols-4 gap-1 text-[11px]">
        <div />
        {labels.map((label) => (
          <div key={label} className="text-center font-mono text-slate-500">
            {label.slice(0, 3)}
          </div>
        ))}
        {metrics.confusion_matrix.map((row, rowIndex) => (
          <div key={labels[rowIndex]} className="contents">
            <div className="font-mono text-slate-500">{labels[rowIndex].slice(0, 3)}</div>
            {row.map((value, columnIndex) => (
              <div
                key={`${rowIndex}-${columnIndex}`}
                className="rounded border border-line/60 py-1.5 text-center font-mono text-slate-200"
                style={{ backgroundColor: `rgba(56, 189, 248, ${0.08 + (value / max) * 0.5})` }}
              >
                {value}
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}

export function ModelRouter() {
  const [info, setInfo] = useState<RouterInfo | null>(null)
  const [stats, setStats] = useState<RouterStats | null>(null)
  const [decision, setDecision] = useState<RoutingDecision | null>(null)
  const [query, setQuery] = useState(
    'Explain how a transformer KV cache grows with context length, compute the size for 24 layers with 2 KV heads of width 64 at 8192 tokens in fp16, and say when the cache dominates.',
  )
  const [maxTokens, setMaxTokens] = useState(128)
  const [priority, setPriority] = useState<'interactive' | 'normal' | 'batch'>('normal')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [refreshing, setRefreshing] = useState(false)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const [infoBody, statsBody] = await Promise.all([api.routerInfo(), api.routerStats()])
      setInfo(infoBody)
      setStats(statsBody)
      setError(null)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(load, 8000)
    return () => window.clearInterval(timer)
  }, [load])

  const decide = useCallback(async () => {
    setBusy(true)
    try {
      const body = await api.routerDecide({
        messages: [{ role: 'user', content: query }],
        max_tokens: maxTokens,
        priority,
      })
      setDecision(body)
      setError(null)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setBusy(false)
    }
  }, [query, maxTokens, priority])

  const totalDecisions = stats ? Object.values(stats.complexity).reduce((sum, value) => sum + value, 0) : 0
  const classifier = info?.classifier
  const predictor = info?.latency_predictor

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="badge-muted font-mono">{info?.policy ?? 'complexity-tier-v1'}</span>
          {classifier?.mode && (
            <span className="badge-muted">
              classifier: {classifier.mode} · {classifier.model ?? 'n/a'}
            </span>
          )}
          {predictor?.mode && (
            <span className="badge-muted">
              latency: {predictor.mode} · {predictor.model ?? 'n/a'}
            </span>
          )}
        </div>
        <button className="btn" onClick={load} disabled={refreshing}>
          {refreshing ? <Spinner /> : <IconRefresh className="h-4 w-4" />}
          Refresh
        </button>
      </div>

      {error && <div className="card border-rose/40 p-3 text-sm text-rose">{error}</div>}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Classifier accuracy"
          value={classifier?.metrics ? formatPercent(classifier.metrics.accuracy) : '—'}
          hint="held-out test split, against rubric labels"
          icon={<IconCpu className="h-4 w-4" />}
        />
        <StatCard
          label="Macro F1"
          value={classifier?.metrics ? classifier.metrics.macro_f1.toFixed(3) : '—'}
          hint={`${classifier?.metrics?.n ?? 0} test rows`}
        />
        <StatCard
          label="Hand-labelled check"
          value={
            stats?.classifier_hand_labelled?.accuracy != null
              ? formatPercent(stats.classifier_hand_labelled.accuracy)
              : '—'
          }
          hint={`${stats?.classifier_hand_labelled?.n ?? 0} prompts labelled without the rubric`}
        />
        <StatCard
          label="Predictor error (MAE)"
          value={predictor?.metrics ? formatMs(predictor.metrics.mae) : '—'}
          hint={
            predictor?.training_rows
              ? `${predictor.training_rows} measured requests on this machine`
              : 'no measured artifact'
          }
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="card">
          <header className="card-header">
            <h2 className="card-title">Ask the router</h2>
            <span className="text-xs text-slate-500">no tokens are spent</span>
          </header>
          <div className="space-y-3 p-4">
            <textarea
              className="input h-24 resize-none font-mono text-xs"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
            <div className="flex flex-wrap items-end gap-3">
              <label className="text-xs text-slate-500">
                Max tokens
                <input
                  type="number"
                  className="input mt-1 w-24"
                  min={1}
                  max={4096}
                  value={maxTokens}
                  onChange={(event) => setMaxTokens(Number(event.target.value))}
                />
              </label>
              <label className="text-xs text-slate-500">
                Priority
                <select
                  className="input mt-1 w-36"
                  value={priority}
                  onChange={(event) => setPriority(event.target.value as typeof priority)}
                >
                  <option value="interactive">interactive</option>
                  <option value="normal">normal</option>
                  <option value="batch">batch</option>
                </select>
              </label>
              <button className="btn btn-primary" onClick={decide} disabled={busy || !query.trim()}>
                {busy ? <Spinner /> : <IconCpu className="h-4 w-4" />}
                Route it
              </button>
            </div>

            {decision && (
              <div className="space-y-3 border-t border-line pt-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="badge-muted font-mono">complexity: {decision.complexity.label}</span>
                  <span className="badge-muted">
                    confidence {formatPercent(decision.complexity.confidence, 1)}
                  </span>
                  <span className="badge-muted font-mono">mode: {decision.mode}</span>
                  {decision.complexity.mode === 'heuristic' && <span className="badge-sim">heuristic fallback</span>}
                </div>
                <div className="grid gap-2 text-xs sm:grid-cols-2">
                  <div>
                    <div className="text-slate-500">Chosen model</div>
                    <div className="mt-1 flex items-center gap-2 font-mono text-slate-200">
                      {decision.chosen.model}
                      <SimBadge simulated={decision.chosen.simulated} small />
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Tier vs target</div>
                    <div className="mt-1 font-mono text-slate-200">
                      {decision.chosen.tier} / {decision.target_tier}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Predicted latency</div>
                    <div className="mt-1 font-mono text-slate-200">
                      {formatMs(decision.latency.total_ms)}{' '}
                      <span className="text-slate-500">({decision.latency.basis})</span>
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">KV cache estimate</div>
                    <div className="mt-1 font-mono text-slate-200">
                      {decision.chosen.kv_cache_mb.toFixed(2)} MB{' '}
                      <span className="text-slate-500">
                        ({decision.chosen.architecture.source})
                      </span>
                    </div>
                  </div>
                </div>
                <div>
                  <div className="mb-1 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
                    Why
                  </div>
                  <ul className="space-y-1 text-xs text-slate-400">
                    {decision.explanation.map((line) => (
                      <li key={line} className="flex gap-2">
                        <span className="text-slate-600">·</span>
                        <span>{line}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                {decision.alternatives.length > 0 && (
                  <div>
                    <div className="mb-1 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
                      Also considered
                    </div>
                    <ul className="space-y-1 text-xs text-slate-400">
                      {decision.alternatives.map((plan) => (
                        <li key={`${plan.provider}-${plan.model}`} className="flex items-center justify-between gap-2">
                          <span className="font-mono">{plan.model}</span>
                          <span className="text-slate-500">
                            tier {plan.tier} · {formatMs(plan.estimated_total_ms)} · score{' '}
                            {plan.score.toFixed(2)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <header className="card-header">
            <h2 className="card-title">Routing distribution</h2>
            <span className="text-xs text-slate-500">{formatNumber(totalDecisions)} decisions</span>
          </header>
          <div className="space-y-4 p-4">
            <Distribution data={stats?.complexity ?? {}} tone={COMPLEXITY_TONE} />
            <div>
              <div className="mb-2 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
                Models served
              </div>
              {stats && stats.models.length > 0 ? (
                <ul className="space-y-1 text-xs">
                  {stats.models.map((row) => (
                    <li key={row.model} className="flex items-center justify-between gap-2">
                      <span className="font-mono text-slate-300">{row.model}</span>
                      <span className="text-slate-500">{row.requests}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="text-xs text-slate-600">Nothing routed yet.</div>
              )}
            </div>
            <div>
              <div className="mb-2 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
                Admission outcomes
              </div>
              {stats && Object.keys(stats.admission).length > 0 ? (
                <ul className="space-y-1 text-xs">
                  {Object.entries(stats.admission).map(([key, value]) => (
                    <li key={key} className="flex items-center justify-between gap-2">
                      <span className="font-mono text-slate-300">{key}</span>
                      <span className="text-slate-500">{value}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="text-xs text-slate-600">Nothing admitted yet.</div>
              )}
            </div>
          </div>
        </section>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="card">
          <header className="card-header">
            <h2 className="card-title">Classifier metrics</h2>
            <span className="text-xs text-slate-500">labels: synthetic rubric</span>
          </header>
          <div className="space-y-4 p-4">
            <MetricsTable metrics={classifier?.metrics ?? null} />
            <ConfusionMatrix metrics={classifier?.metrics ?? null} />
            <p className="text-[11px] leading-relaxed text-slate-500">
              {stats?.classifier_hand_labelled?.caveat ??
                'Labels come from a documented rubric, so accuracy measures reproduction of that rubric.'}
            </p>
          </div>
        </section>

        <section className="card">
          <header className="card-header">
            <h2 className="card-title">Recent decisions</h2>
            <span className="text-xs text-slate-500">
              {stats ? formatNumber(stats.recent.length) : 0} shown
            </span>
          </header>
          <div className="overflow-x-auto p-4">
            {stats && stats.recent.length > 0 ? (
              <table className="w-full text-xs">
                <thead>
                  <tr className="table-head">
                    <th className="py-1.5 pr-3">Request</th>
                    <th className="py-1.5 pr-3">Complexity</th>
                    <th className="py-1.5 pr-3">Model</th>
                    <th className="py-1.5 pr-3">Latency</th>
                    <th className="py-1.5">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.recent.map((row) => (
                    <tr key={row.request_id} className="border-t border-line/60">
                      <td className="py-1.5 pr-3 font-mono text-slate-500">{row.request_id.slice(0, 10)}</td>
                      <td className="py-1.5 pr-3">
                        <span className="font-mono text-slate-300">{row.complexity}</span>
                        <span className="ml-1 text-slate-600">
                          {row.confidence ? formatPercent(row.confidence, 0) : ''}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-400">{row.model}</td>
                      <td className="py-1.5 pr-3 text-slate-400">{formatMs(row.latency_ms)}</td>
                      <td className="py-1.5 text-slate-500">{row.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="text-xs text-slate-600">
                Send a request through the Playground and its routing decision appears here.
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
