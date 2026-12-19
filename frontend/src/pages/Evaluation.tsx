import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { IconRefresh, IconShield } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatDateTime } from '../lib/format'
import type { EvaluationOverview, EvaluationResult, EvaluationRun } from '../lib/types'

const TOOLTIP_STYLE = {
  background: '#0f1217',
  border: '1px solid #1e242e',
  borderRadius: 8,
  fontSize: 11,
  color: '#e2e8f0',
}

const CATEGORY_COLORS: Record<string, string> = {
  factual: '#38bdf8',
  reasoning: '#a78bfa',
  coding: '#34d399',
  math: '#fbbf24',
  json: '#f472b6',
  grounded: '#22d3ee',
}

function pct(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return `${(value * 100).toFixed(1)}%`
}

function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return `${Math.round(value).toLocaleString()} ms`
}

function mb(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return `${Math.round(value)} MB`
}

function bytes(value: number | null | undefined): string {
  if (!value) return '—'
  return `${(value / 1_000_000).toFixed(0)} MB`
}

export function Evaluation() {
  const [overview, setOverview] = useState<EvaluationOverview | null>(null)
  const [run, setRun] = useState<EvaluationRun | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [category, setCategory] = useState<string>('all')
  const [onlyFailures, setOnlyFailures] = useState(true)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await api.evaluationOverview()
      setOverview(data)
      const first = data.runs[0]
      if (first && !selected) setSelected(first.id)
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : 'Could not load evaluation runs')
    } finally {
      setLoading(false)
    }
  }, [selected])

  useEffect(() => {
    void load()
  }, [load])

  useEffect(() => {
    if (!selected) return
    let active = true
    void (async () => {
      try {
        const detail = await api.evaluationRun(selected)
        if (active) setRun(detail)
      } catch {
        if (active) setRun(null)
      }
    })()
    return () => {
      active = false
    }
  }, [selected])

  const comparison = useMemo(() => run?.summary?.comparison ?? [], [run])
  const categories = useMemo(() => run?.summary?.categories ?? [], [run])

  const accuracyByCategory = useMemo(() => {
    if (!run) return []
    return categories.map((name) => {
      const row: Record<string, string | number> = { category: name }
      for (const config of comparison) {
        const items = run.results.filter(
          (item) => item.config_key === config.config_key && item.category === name,
        )
        const correct = items.filter((item) => item.correct).length
        row[config.config_key] = items.length ? (correct / items.length) * 100 : 0
      }
      return row
    })
  }, [run, categories, comparison])

  const tradeoff = useMemo(
    () =>
      comparison
        .filter((row) => row.accuracy !== null && row.latency_p50_ms !== null)
        .map((row) => ({
          x: row.latency_p50_ms ?? 0,
          y: (row.accuracy ?? 0) * 100,
          z: row.peak_rss_mb ?? 100,
          name: row.quantization ?? row.config_key,
        })),
    [comparison],
  )

  const visibleResults: EvaluationResult[] = useMemo(() => {
    if (!run) return []
    return run.results.filter((result) => {
      if (category !== 'all' && result.category !== category) return false
      if (onlyFailures && result.correct) return false
      return true
    })
  }, [run, category, onlyFailures])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <IconShield className="h-4 w-4 text-mint" />
          {run ? (
            <span>
              {run.label} · {run.result_count} scored answers · dataset{' '}
              <code className="text-slate-300">{run.dataset_digest?.slice(0, 12)}</code> ·{' '}
              {formatDateTime(run.created_at)}
            </span>
          ) : (
            <span>No evaluation stored yet. Run <code>python -m eval.run --publish</code>.</span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <select
            value={selected ?? ''}
            onChange={(event) => setSelected(event.target.value || null)}
            className="rounded-lg border border-line bg-ink-900 px-3 py-1.5 text-xs text-slate-300"
          >
            {(overview?.runs ?? []).map((item) => (
              <option key={item.id} value={item.id}>
                {item.label} · {formatDateTime(item.created_at)}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => void load()}
            className="flex items-center gap-2 rounded-lg border border-line bg-ink-900 px-3 py-1.5 text-xs text-slate-300 hover:border-mint/40 hover:text-mint"
          >
            <IconRefresh className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose/30 bg-rose/10 px-4 py-3 text-sm text-rose">
          {error}
        </div>
      )}

      {loading && !run && (
        <div className="flex items-center gap-3 text-sm text-slate-400">
          <Spinner /> Loading evaluation results…
        </div>
      )}

      {run && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {comparison.map((row) => (
              <StatCard
                key={row.config_key}
                label={`${row.quantization ?? row.config_key} accuracy`}
                value={pct(row.accuracy)}
                hint={`${row.correct ?? 0}/${row.items ?? 0} items · ${ms(row.latency_p50_ms)} median`}
                tone={(row.accuracy ?? 1) < 0.5 ? 'sim' : 'default'}
              />
            ))}
            {comparison.length === 0 && (
              <StatCard label="Configurations" value="0" hint="This run stored no comparison rows" />
            )}
          </div>

          <div className="grid gap-4 xl:grid-cols-2">
            <section className="rounded-xl border border-line bg-ink-900/60 p-5">
              <h3 className="mb-1 text-sm font-medium text-slate-200">Accuracy by category</h3>
              <p className="mb-4 text-xs text-slate-500">
                Each bar is the share of that category's items whose rule-based checks all passed.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={accuracyByCategory} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
                    <CartesianGrid stroke="#1e242e" strokeDasharray="3 3" />
                    <XAxis dataKey="category" tick={{ fill: '#64748b', fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#64748b', fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    {comparison.map((config, index) => (
                      <Bar
                        key={config.config_key}
                        dataKey={config.config_key}
                        name={config.quantization ?? config.config_key}
                        radius={[3, 3, 0, 0]}
                        fill={Object.values(CATEGORY_COLORS)[index % Object.values(CATEGORY_COLORS).length]}
                      />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="rounded-xl border border-line bg-ink-900/60 p-5">
              <h3 className="mb-1 text-sm font-medium text-slate-200">Quality against latency</h3>
              <p className="mb-4 text-xs text-slate-500">
                Median latency (x) against accuracy (y); bubble size is peak resident memory. Up and
                to the left is better.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 12, bottom: 4, left: -18 }}>
                    <CartesianGrid stroke="#1e242e" strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="x"
                      name="median latency"
                      unit=" ms"
                      tick={{ fill: '#64748b', fontSize: 11 }}
                    />
                    <YAxis
                      type="number"
                      dataKey="y"
                      name="accuracy"
                      domain={[0, 100]}
                      unit="%"
                      tick={{ fill: '#64748b', fontSize: 11 }}
                    />
                    <ZAxis type="number" dataKey="z" range={[80, 400]} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Scatter data={tradeoff} fill="#34d399">
                      {tradeoff.map((entry) => (
                        <Cell key={entry.name} fill="#34d399" />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="rounded-xl border border-line bg-ink-900/60 p-5">
            <h3 className="mb-3 text-sm font-medium text-slate-200">Configuration comparison</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-500">
                  <tr>
                    <th className="pb-2 pr-4 font-medium">Configuration</th>
                    <th className="pb-2 pr-4 font-medium">Accuracy</th>
                    <th className="pb-2 pr-4 font-medium">Similarity</th>
                    <th className="pb-2 pr-4 font-medium">Latency p50</th>
                    <th className="pb-2 pr-4 font-medium">TTFT p50</th>
                    <th className="pb-2 pr-4 font-medium">Tokens/s</th>
                    <th className="pb-2 pr-4 font-medium">Peak RSS</th>
                    <th className="pb-2 pr-4 font-medium">File</th>
                    <th className="pb-2 font-medium">s / correct answer</th>
                  </tr>
                </thead>
                <tbody className="text-slate-300">
                  {comparison.map((row) => (
                    <tr key={row.config_key} className="border-t border-line/60">
                      <td className="py-2 pr-4 font-medium text-slate-200">{row.config_key}</td>
                      <td className="py-2 pr-4">{pct(row.accuracy)}</td>
                      <td className="py-2 pr-4">
                        {row.mean_semantic_similarity === null
                          ? '—'
                          : row.mean_semantic_similarity.toFixed(3)}
                      </td>
                      <td className="py-2 pr-4">{ms(row.latency_p50_ms)}</td>
                      <td className="py-2 pr-4">{ms(row.ttft_p50_ms)}</td>
                      <td className="py-2 pr-4">
                        {row.tokens_per_second_mean === null
                          ? '—'
                          : row.tokens_per_second_mean.toFixed(2)}
                      </td>
                      <td className="py-2 pr-4">{mb(row.peak_rss_mb)}</td>
                      <td className="py-2 pr-4">{bytes(row.model_size_bytes)}</td>
                      <td className="py-2">
                        {row.seconds_per_correct_answer === null
                          ? '—'
                          : `${row.seconds_per_correct_answer.toFixed(2)} s`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 rounded-lg border border-amber/30 bg-amber/5 px-3 py-2 text-xs text-amber/90">
              Semantic similarity is reported, never used as a verdict. Two answers can be 0.97
              similar and disagree about a number; correctness comes from the per-item checks.
            </p>
          </section>

          {run.findings.length > 0 && (
            <section className="rounded-xl border border-line bg-ink-900/60 p-5">
              <h3 className="mb-2 text-sm font-medium text-slate-200">What this run shows</h3>
              <ul className="space-y-1.5 text-xs text-slate-400">
                {run.findings.map((line) => (
                  <li key={line} className="flex gap-2">
                    <span className="text-mint">·</span>
                    {line}
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section className="rounded-xl border border-line bg-ink-900/60 p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-sm font-medium text-slate-200">
                Answers ({visibleResults.length} of {run.results.length})
              </h3>
              <div className="flex items-center gap-3 text-xs text-slate-400">
                <select
                  value={category}
                  onChange={(event) => setCategory(event.target.value)}
                  className="rounded-lg border border-line bg-ink-900 px-2 py-1 text-xs"
                >
                  <option value="all">All categories</option>
                  {categories.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
                <label className="flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={onlyFailures}
                    onChange={(event) => setOnlyFailures(event.target.checked)}
                  />
                  Failures only
                </label>
              </div>
            </div>
            <div className="max-h-96 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-ink-900 text-slate-500">
                  <tr>
                    <th className="pb-2 pr-3 font-medium">Item</th>
                    <th className="pb-2 pr-3 font-medium">Config</th>
                    <th className="pb-2 pr-3 font-medium">Answer</th>
                    <th className="pb-2 pr-3 font-medium">Expected</th>
                    <th className="pb-2 pr-3 font-medium">Why it failed</th>
                    <th className="pb-2 font-medium">Latency</th>
                  </tr>
                </thead>
                <tbody className="text-slate-300">
                  {visibleResults.map((result) => (
                    <tr key={result.id} className="border-t border-line/60 align-top">
                      <td className="py-2 pr-3 whitespace-nowrap">
                        <span className="text-slate-400">{result.item_id}</span>
                        <span className="ml-1 text-[10px] text-slate-500">{result.category}</span>
                      </td>
                      <td className="py-2 pr-3 whitespace-nowrap text-slate-400">
                        {result.config_key}
                      </td>
                      <td className="max-w-[22rem] py-2 pr-3">
                        <span className={result.correct ? 'text-slate-400' : 'text-rose/90'}>
                          {(result.answer ?? '—').slice(0, 180)}
                        </span>
                      </td>
                      <td className="max-w-[12rem] py-2 pr-3 text-slate-500">
                        {(result.expected ?? '—').slice(0, 90)}
                      </td>
                      <td className="max-w-[16rem] py-2 pr-3 text-slate-500">
                        {result.checks
                          .filter((check) => !check.passed)
                          .map((check) => `${check.name}: ${check.detail ?? 'failed'}`)
                          .join('; ') || '—'}
                      </td>
                      <td className="py-2 whitespace-nowrap text-slate-500">
                        {ms(result.latency_ms)}
                      </td>
                    </tr>
                  ))}
                  {visibleResults.length === 0 && (
                    <tr>
                      <td colSpan={6} className="py-4 text-center text-slate-500">
                        Nothing matches this filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-xl border border-line bg-ink-900/60 p-5">
            <h3 className="mb-2 text-sm font-medium text-slate-200">How this run was configured</h3>
            <pre className="max-h-64 overflow-auto rounded-lg bg-ink-950 p-3 text-[11px] leading-relaxed text-slate-400">
              {JSON.stringify({ config: run.config, environment: run.environment }, null, 2)}
            </pre>
            {run.notes && <p className="mt-3 text-xs text-slate-500">{run.notes}</p>}
          </section>
        </>
      )}
    </div>
  )
}
