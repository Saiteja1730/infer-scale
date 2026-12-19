import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { IconCpu, IconRefresh } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatDateTime } from '../lib/format'
import type { LabExperiment, LabInternals, LabOverview, LabTrial } from '../lib/types'

const TOOLTIP_STYLE = {
  background: '#0f1217',
  border: '1px solid #1e242e',
  borderRadius: 8,
  fontSize: 11,
  color: '#e2e8f0',
}

const STATUS_STYLE: Record<string, string> = {
  measured: 'border-mint/40 bg-mint/10 text-mint',
  estimated: 'border-amber/40 bg-amber/10 text-amber',
  unavailable: 'border-amber/40 bg-amber/10 text-amber',
  not_supported: 'border-rose/40 bg-rose/10 text-rose',
  not_implemented: 'border-slate-600/40 bg-slate-600/10 text-slate-400',
  implemented: 'border-mint/40 bg-mint/10 text-mint',
  delegated: 'border-sky/40 bg-sky/10 text-sky',
  documented: 'border-slate-600/40 bg-slate-600/10 text-slate-400',
}

const STATUS_LABEL: Record<string, string> = {
  measured: 'measured',
  estimated: 'estimated',
  unavailable: 'not measured',
  not_supported: 'not supported here',
  not_implemented: 'not implemented',
  implemented: 'implemented',
  delegated: 'delegated',
  documented: 'documented',
}

interface MetricSpec {
  key: string
  label: string
  unit?: string
  digits?: number
}

/** The columns each experiment's trial table shows. A metric that was never
 *  measured is absent from the API payload, so it renders as a dash here. */
const METRICS: Record<string, MetricSpec[]> = {
  quantization: [
    { key: 'file_bytes', label: 'file', unit: 'MB', digits: 0 },
    { key: 'rss_peak_mb', label: 'peak RSS', unit: 'MB', digits: 0 },
    { key: 'ttft_ms_p50', label: 'TTFT p50', unit: 'ms', digits: 0 },
    { key: 'tpot_ms_p50', label: 'TPOT p50', unit: 'ms', digits: 1 },
    { key: 'output_tokens_per_second', label: 'tok/s', digits: 2 },
    { key: 'perplexity', label: 'perplexity', digits: 3 },
    { key: 'quality_accuracy', label: 'accuracy', unit: '%', digits: 0 },
  ],
  prefix_cache: [
    { key: 'ttft_ms_p50', label: 'TTFT p50', unit: 'ms', digits: 0 },
    { key: 'ttft_ms_p95', label: 'TTFT p95', unit: 'ms', digits: 0 },
    { key: 'prompt_ms_p50', label: 'prefill p50', unit: 'ms', digits: 0 },
    { key: 'cache_reused_tokens_mean', label: 'prefix tokens reused', digits: 0 },
    { key: 'output_tokens_per_second', label: 'tok/s', digits: 2 },
  ],
  kv_cache_quantization: [
    { key: 'kv_cache_theoretical_mb', label: 'KV (theory)', unit: 'MB', digits: 0 },
    { key: 'rss_idle_mb', label: 'RSS', unit: 'MB', digits: 0 },
    { key: 'rss_delta_vs_f16_mb', label: 'RSS vs f16', unit: 'MB', digits: 1 },
    { key: 'ttft_ms_p50', label: 'TTFT p50', unit: 'ms', digits: 0 },
    { key: 'tpot_ms_p50', label: 'TPOT p50', unit: 'ms', digits: 1 },
    { key: 'output_tokens_per_second', label: 'tok/s', digits: 2 },
  ],
  speculative_decoding: [
    { key: 'ttft_ms_p50', label: 'TTFT p50', unit: 'ms', digits: 0 },
    { key: 'tpot_ms_p50', label: 'TPOT p50', unit: 'ms', digits: 1 },
    { key: 'output_tokens_per_second', label: 'tok/s', digits: 2 },
    { key: 'speedup_vs_target_only', label: 'vs target', unit: 'x', digits: 2 },
    { key: 'acceptance_rate', label: 'acceptance', unit: '%', digits: 0 },
    { key: 'draft_tokens', label: 'drafted', digits: 0 },
  ],
  continuous_batching: [
    { key: 'slots', label: 'slots', digits: 0 },
    { key: 'wall_ms', label: 'wall', unit: 'ms', digits: 0 },
    { key: 'ttft_ms_p50', label: 'TTFT p50', unit: 'ms', digits: 0 },
    { key: 'ttft_ms_p95', label: 'TTFT p95', unit: 'ms', digits: 0 },
    { key: 'aggregate_tokens_per_second', label: 'tok/s', digits: 2 },
  ],
  chunked_prefill: [
    { key: 'long_prompt_tokens', label: 'prompt tokens', digits: 0 },
    { key: 'long_prompt_ttft_ms', label: 'TTFT long', unit: 'ms', digits: 0 },
    { key: 'long_prompt_prefill_tokens_per_second', label: 'prefill tok/s', digits: 1 },
    { key: 'short_ttft_ms_p95', label: 'short TTFT p95', unit: 'ms', digits: 0 },
  ],
  context_preemption: [
    { key: 'status_code', label: 'HTTP', digits: 0 },
    { key: 'prompt_tokens', label: 'prompt tokens', digits: 0 },
    { key: 'tokens_before_cancel', label: 'tokens before cancel', digits: 0 },
    { key: 'followup_ttft_ms', label: 'next TTFT', unit: 'ms', digits: 0 },
  ],
}

const CHARTS: Record<string, { key: string; label: string; unit: string }[]> = {
  quantization: [
    { key: 'file_bytes', label: 'file size (MB)', unit: ' MB' },
    { key: 'output_tokens_per_second', label: 'output tokens/s', unit: ' tok/s' },
    { key: 'perplexity', label: 'perplexity (lower is better)', unit: '' },
  ],
  prefix_cache: [{ key: 'ttft_ms_p50', label: 'time to first token, p50', unit: ' ms' }],
  kv_cache_quantization: [{ key: 'rss_idle_mb', label: 'resident memory', unit: ' MB' }],
  speculative_decoding: [{ key: 'output_tokens_per_second', label: 'output tokens/s', unit: ' tok/s' }],
  continuous_batching: [{ key: 'wall_ms', label: 'wall clock for four requests', unit: ' ms' }],
  chunked_prefill: [{ key: 'long_prompt_ttft_ms', label: 'TTFT for the long prompt', unit: ' ms' }],
}

function metricValue(trial: LabTrial, spec: MetricSpec): string {
  const raw = trial.metrics[spec.key]
  if (raw === null || raw === undefined) return '—'
  if (typeof raw === 'boolean') return raw ? 'yes' : 'no'
  if (typeof raw === 'string') return raw
  let value = raw as number
  if (spec.key === 'file_bytes') value = value / (1024 * 1024)
  if (spec.key === 'quality_accuracy' || spec.key === 'acceptance_rate') value = value * 100
  const digits = spec.digits ?? 0
  return `${value.toFixed(digits)}${spec.unit ? ` ${spec.unit}` : ''}`
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] uppercase tracking-wide ${
        STATUS_STYLE[status] ?? 'border-line text-slate-400'
      }`}
    >
      {STATUS_LABEL[status] ?? status}
    </span>
  )
}

function TrialTable({ experiment, trials }: { experiment: string; trials: LabTrial[] }) {
  const specs = METRICS[experiment] ?? []
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="table-head">
            <th className="py-1.5 pr-3 text-left">Variant</th>
            <th className="py-1.5 pr-3 text-left">Status</th>
            {specs.map((spec) => (
              <th key={spec.key} className="py-1.5 pr-3 text-right">
                {spec.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {trials.map((trial) => (
            <tr key={trial.id} className="border-t border-line/60 align-top">
              <td className="py-1.5 pr-3 text-slate-200">{trial.name}</td>
              <td className="py-1.5 pr-3">
                <StatusBadge status={trial.status} />
              </td>
              {trial.status === 'measured' ? (
                specs.map((spec) => (
                  <td key={spec.key} className="py-1.5 pr-3 text-right font-mono text-slate-300">
                    {metricValue(trial, spec)}
                  </td>
                ))
              ) : (
                <td colSpan={Math.max(specs.length, 1)} className="py-1.5 text-amber">
                  {trial.status_reason ?? 'no reason recorded'}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ChartCard({
  title,
  hint,
  series,
  trials,
}: {
  title: string
  hint: string
  series: { key: string; label: string; unit: string }
  trials: LabTrial[]
}) {
  const data = trials
    .filter((trial) => trial.status === 'measured')
    .map((trial) => {
      const raw = trial.metrics[series.key]
      let value = typeof raw === 'number' ? raw : null
      if (value !== null && series.key === 'file_bytes') value = value / (1024 * 1024)
      return { name: trial.name, value }
    })
    .filter((row) => row.value !== null)
  return (
    <div className="card">
      <div className="card-header">
        <span className="card-title">{title}</span>
        <span className="text-[11px] text-slate-600">{hint}</span>
      </div>
      <div className="px-3 py-4">
        {data.length === 0 ? (
          <div className="flex h-[180px] items-center justify-center text-xs text-slate-600">
            No measured value for this metric.
          </div>
        ) : (
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={data} margin={{ top: 4, right: 12, bottom: 4, left: -18 }}>
              <CartesianGrid stroke="#1a1f27" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: '#64748b', fontSize: 10 }} tickLine={false} axisLine={{ stroke: '#1e242e' }} />
              <YAxis tick={{ fill: '#64748b', fontSize: 10 }} tickLine={false} axisLine={false} width={56} unit={series.unit} />
              <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(value) => [`${String(value)}${series.unit}`, series.label]} />
              <Bar dataKey="value" radius={[3, 3, 0, 0]}>
                {data.map((_, index) => (
                  <Cell key={index} fill={index === 0 ? '#34d399' : '#38bdf8'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  )
}

export function Laboratory() {
  const [overview, setOverview] = useState<LabOverview | null>(null)
  const [internals, setInternals] = useState<LabInternals | null>(null)
  const [selected, setSelected] = useState<string>('')
  const [experiment, setExperiment] = useState<LabExperiment | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const [body, catalogue] = await Promise.all([api.labOverview(), api.labInternals()])
      setOverview(body)
      setInternals(catalogue)
      setSelected((current) => {
        if (current) return current
        // Land on the quantization comparison: it is the headline result.
        const preferred = body.experiments.find((row) => row.experiment === 'quantization')
        return preferred?.id ?? body.experiments[0]?.id ?? ''
      })
      setError(null)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setRefreshing(false)
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  useEffect(() => {
    if (!selected) {
      setExperiment(null)
      return
    }
    let active = true
    api
      .labExperiment(selected)
      .then((body) => {
        if (active) setExperiment(body)
      })
      .catch((err) => {
        if (active) setError((err as ApiError).message)
      })
    return () => {
      active = false
    }
  }, [selected])

  const totals = useMemo(() => {
    const experiments = overview?.experiments ?? []
    const measured = experiments.reduce((sum, row) => sum + row.measured_count, 0)
    const unavailable = experiments.reduce((sum, row) => sum + row.unavailable_count, 0)
    return { experiments: experiments.length, measured, unavailable }
  }, [overview])

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Spinner />
      </div>
    )
  }

  const trials = experiment?.trials ?? []
  const charts = experiment ? CHARTS[experiment.experiment] ?? [] : []

  return (
    <div className="space-y-4">
      {error && (
        <div className="card border-rose/40 p-3 text-xs text-rose">Could not load the laboratory: {error}</div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <select
            className="input max-w-[380px] text-xs"
            value={selected}
            onChange={(event) => setSelected(event.target.value)}
            aria-label="experiment"
          >
            {(overview?.experiments ?? []).map((row) => (
              <option key={row.id} value={row.id}>
                {row.title} · {row.measured_count}/{row.trial_count} measured
              </option>
            ))}
            {overview?.experiments.length === 0 && <option value="">no experiments stored yet</option>}
          </select>
          <button className="btn-ghost" onClick={() => void load()} disabled={refreshing}>
            {refreshing ? <Spinner /> : <IconRefresh className="h-3.5 w-3.5" />}
            Refresh
          </button>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-600">
          <IconCpu className="h-3.5 w-3.5" />
          stored measurements only · a variant that could not run says so
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Experiments stored" value={String(totals.experiments)} hint="quantization and optimization runs" />
        <StatCard label="Measured trials" value={String(totals.measured)} hint="variants with a real number" />
        <StatCard label="Not measurable here" value={String(totals.unavailable)} hint="no GPU, or not implemented" />
        <StatCard
          label="Mechanisms catalogued"
          value={String(internals?.mechanisms.length ?? 0)}
          hint="implemented, delegated or documented"
        />
      </div>

      {experiment && (
        <div className="card p-4">
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
            <div className="card-title">{experiment.title}</div>
            <div className="flex items-center gap-2 text-[11px] text-slate-500">
              <StatusBadge status={experiment.status === 'completed' ? 'measured' : 'unavailable'} />
              {experiment.backend}
              {experiment.started_at && <span>· {formatDateTime(experiment.started_at)}</span>}
            </div>
          </div>
          {experiment.question && <p className="mb-3 text-xs text-slate-400">{experiment.question}</p>}
          <div className="mb-4">
            <TrialTable experiment={experiment.experiment} trials={trials} />
          </div>
          {charts.length > 0 && (
            <div className="grid gap-3 xl:grid-cols-3">
              {charts.map((series) => (
                <ChartCard
                  key={series.key}
                  title={series.label}
                  hint="measured"
                  series={series}
                  trials={trials}
                />
              ))}
            </div>
          )}
          {experiment.findings.length > 0 && (
            <div className="mt-4">
              <div className="mb-1 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
                What the numbers say
              </div>
              <ul className="list-disc space-y-1 pl-5 text-xs text-slate-300">
                {experiment.findings.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </div>
          )}
          {experiment.notes && <p className="mt-3 text-[11px] text-slate-500">{experiment.notes}</p>}
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <span className="card-title">Inference internals: what this build does</span>
          <span className="text-[11px] text-slate-600">
            {internals?.counts.delegated ?? 0} delegated · {internals?.counts.implemented ?? 0} implemented ·{' '}
            {internals?.counts.documented ?? 0} documented · {internals?.counts.not_supported ?? 0} not supported here
          </span>
        </div>
        <div className="divide-y divide-line/60">
          {(internals?.mechanisms ?? []).map((mechanism) => (
            <div key={mechanism.key} className="px-4 py-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-slate-200">{mechanism.name}</span>
                <StatusBadge status={mechanism.status} />
                <span className="font-mono text-[10px] text-slate-600">{mechanism.evidence}</span>
              </div>
              <p className="mt-1 text-[11px] text-slate-400">{mechanism.summary}</p>
              <p className="mt-1 text-[11px] text-slate-500">
                <span className="text-slate-400">InferScale: </span>
                {mechanism.inferscale}
              </p>
            </div>
          ))}
        </div>
      </div>

      <div className="card p-4 text-[11px] text-slate-500">
        Measured on one vCPU with no GPU, llama.cpp on CPU, Qwen2.5-0.5B-Instruct. The model, the harness and the
        browser share that core, so these are end-to-end numbers for this machine. Anything the backend cannot do
        here is listed with its reason rather than a zero.
      </div>
    </div>
  )
}
