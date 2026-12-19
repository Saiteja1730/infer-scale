import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { IconLayers, IconRefresh, IconTrash } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatDateTime, formatMs, formatPercent } from '../lib/format'
import type { BenchmarkMeasurement, BenchmarkOverview, BenchmarkRun } from '../lib/types'

const TOOLTIP_STYLE = {
  background: '#0f1217',
  border: '1px solid #1e242e',
  borderRadius: 8,
  fontSize: 11,
  color: '#e2e8f0',
}

const COLORS = {
  off: '#38bdf8',
  on: '#34d399',
  p50: '#38bdf8',
  p95: '#fbbf24',
  p99: '#fb7185',
}

interface Point {
  concurrency: number
  off_rps?: number
  on_rps?: number
  off_tps?: number
  on_tps?: number
  off_p50?: number
  off_p95?: number
  off_p99?: number
  on_p95?: number
  off_ttft?: number
  on_ttft?: number
  off_queue?: number
  on_queue?: number
}

function measured(run: BenchmarkRun | null): BenchmarkMeasurement[] {
  return (run?.measurements ?? []).filter((row) => !row.skipped)
}

function buildPoints(off: BenchmarkRun | null, on: BenchmarkRun | null): Point[] {
  const points = new Map<number, Point>()
  const ensure = (concurrency: number) => {
    const existing = points.get(concurrency)
    if (existing) return existing
    const created: Point = { concurrency }
    points.set(concurrency, created)
    return created
  }
  for (const row of measured(off)) {
    const point = ensure(row.concurrency)
    point.off_rps = row.rps ?? undefined
    point.off_tps = row.tokens_per_second ?? undefined
    point.off_p50 = row.e2e_p50_ms ?? undefined
    point.off_p95 = row.e2e_p95_ms ?? undefined
    point.off_p99 = row.e2e_p99_ms ?? undefined
    point.off_ttft = row.ttft_p95_ms ?? undefined
    point.off_queue = row.queue_wait_p95_ms ?? undefined
  }
  for (const row of measured(on)) {
    const point = ensure(row.concurrency)
    point.on_rps = row.rps ?? undefined
    point.on_tps = row.tokens_per_second ?? undefined
    point.on_p95 = row.e2e_p95_ms ?? undefined
    point.on_ttft = row.ttft_p95_ms ?? undefined
    point.on_queue = row.queue_wait_p95_ms ?? undefined
  }
  return [...points.values()].sort((a, b) => a.concurrency - b.concurrency)
}

function ChartCard({
  title,
  hint,
  children,
  empty,
}: {
  title: string
  hint: string
  children: React.ReactNode
  empty?: boolean
}) {
  return (
    <div className="card">
      <div className="card-header">
        <span className="card-title">{title}</span>
        <span className="text-[11px] text-slate-600">{hint}</span>
      </div>
      <div className="px-3 py-4">
        {empty ? (
          <div className="flex h-[220px] items-center justify-center text-xs text-slate-600">
            No measured levels to plot yet.
          </div>
        ) : (
          children
        )}
      </div>
    </div>
  )
}

function Axis({ unit, log = false, categorical = false }: { unit?: string; log?: boolean; categorical?: boolean }) {
  return (
    <>
      <CartesianGrid stroke="#1a1f27" vertical={false} />
      <XAxis
        dataKey="concurrency"
        type={categorical ? 'category' : 'number'}
        tick={{ fill: '#64748b', fontSize: 10 }}
        tickLine={false}
        axisLine={{ stroke: '#1e242e' }}
      />
      <YAxis
        tick={{ fill: '#64748b', fontSize: 10 }}
        tickLine={false}
        axisLine={false}
        width={62}
        unit={unit}
        scale={log ? 'log' : 'auto'}
        domain={log ? [10, 'auto'] : ['auto', 'auto']}
        allowDataOverflow={false}
      />
      <Tooltip contentStyle={TOOLTIP_STYLE} labelFormatter={(value) => `concurrency ${String(value)}`} />
    </>
  )
}

function RunTable({ run, label }: { run: BenchmarkRun | null; label: string }) {
  if (!run) return <div className="text-xs text-slate-600">No {label} run stored yet.</div>
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="table-head">
            <th className="py-1.5 pr-3 text-left">Conc.</th>
            <th className="py-1.5 pr-3 text-right">Req</th>
            <th className="py-1.5 pr-3 text-right">Err</th>
            <th className="py-1.5 pr-3 text-right">RPS</th>
            <th className="py-1.5 pr-3 text-right">tok/s</th>
            <th className="py-1.5 pr-3 text-right">TTFT p95</th>
            <th className="py-1.5 pr-3 text-right">TPOT p50</th>
            <th className="py-1.5 pr-3 text-right">p50</th>
            <th className="py-1.5 pr-3 text-right">p95</th>
            <th className="py-1.5 pr-3 text-right">p99</th>
            <th className="py-1.5 pr-3 text-right">queue p95</th>
            <th className="py-1.5 pr-3 text-right">hit rate</th>
            <th className="py-1.5 pr-3 text-right">RSS</th>
            <th className="py-1.5 text-right">active</th>
          </tr>
        </thead>
        <tbody>
          {run.measurements.map((row) => (
            <tr key={row.id} className="border-t border-line/60">
              <td className="py-1.5 pr-3 font-mono text-slate-300">{row.concurrency}</td>
              {row.skipped ? (
                <td colSpan={13} className="py-1.5 text-amber">
                  not measured: {row.skip_reason ?? 'no reason recorded'}
                </td>
              ) : (
                <>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{row.requests}</td>
                  <td className={`py-1.5 pr-3 text-right ${row.errors ? 'text-rose' : 'text-slate-500'}`}>
                    {row.errors}
                  </td>
                  <td className="py-1.5 pr-3 text-right text-slate-300">{row.rps?.toFixed(2) ?? '—'}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">
                    {row.tokens_per_second?.toFixed(1) ?? '—'}
                  </td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatMs(row.ttft_p95_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatMs(row.tpot_p50_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatMs(row.e2e_p50_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-300">{formatMs(row.e2e_p95_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatMs(row.e2e_p99_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatMs(row.queue_wait_p95_ms)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">{formatPercent(row.hit_rate)}</td>
                  <td className="py-1.5 pr-3 text-right text-slate-400">
                    {row.memory_rss_peak_mb ? `${Math.round(row.memory_rss_peak_mb)} MB` : '—'}
                  </td>
                  <td className="py-1.5 text-right text-slate-400">
                    {row.active_max}
                    <span className="text-slate-600"> / {row.submitted_max}</span>
                  </td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function KeyValues({ title, data }: { title: string; data: Record<string, unknown> }) {
  const rows = Object.entries(data).filter(
    ([, value]) => value !== null && value !== undefined && typeof value !== 'object',
  )
  return (
    <div>
      <div className="mb-2 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">{title}</div>
      <dl className="grid grid-cols-1 gap-x-4 gap-y-1 sm:grid-cols-2">
        {rows.map(([key, value]) => (
          <div key={key} className="flex items-baseline justify-between gap-3 border-b border-line/40 py-1">
            <dt className="font-mono text-[11px] text-slate-500">{key}</dt>
            <dd className="truncate text-[11px] text-slate-300">{String(value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

export function Benchmarks() {
  const [overview, setOverview] = useState<BenchmarkOverview | null>(null)
  const [offRun, setOffRun] = useState<BenchmarkRun | null>(null)
  const [onRun, setOnRun] = useState<BenchmarkRun | null>(null)
  const [offId, setOffId] = useState<string>('')
  const [onId, setOnId] = useState<string>('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const body = await api.benchmarkOverview()
      setOverview(body)
      setOffId((current) => current || body.latest_by_scenario['cache_off'] || '')
      setOnId((current) => current || body.latest_by_scenario['cache_on'] || '')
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
    if (!offId) {
      setOffRun(null)
      return
    }
    let active = true
    api
      .benchmarkRun(offId)
      .then((run) => {
        if (active) setOffRun(run)
      })
      .catch((err) => {
        if (active) setError((err as ApiError).message)
      })
    return () => {
      active = false
    }
  }, [offId])

  useEffect(() => {
    if (!onId) {
      setOnRun(null)
      return
    }
    let active = true
    api
      .benchmarkRun(onId)
      .then((run) => {
        if (active) setOnRun(run)
      })
      .catch((err) => {
        if (active) setError((err as ApiError).message)
      })
    return () => {
      active = false
    }
  }, [onId])

  const points = useMemo(() => buildPoints(offRun, onRun), [offRun, onRun])
  const peakOff = useMemo(
    () => Math.max(0, ...measured(offRun).map((row) => row.rps ?? 0)),
    [offRun],
  )
  const peakOn = useMemo(() => Math.max(0, ...measured(onRun).map((row) => row.rps ?? 0)), [onRun])
  const hitRateOn = useMemo(() => {
    const rows = measured(onRun)
    const hits = rows.reduce((sum, row) => sum + row.cache_hits, 0)
    const lookups = rows.reduce(
      (sum, row) => sum + row.cache_hits + row.cache_misses + row.cache_bypasses,
      0,
    )
    return lookups ? hits / lookups : null
  }, [onRun])

  const runsFor = (scenario: string) =>
    (overview?.runs ?? []).filter((run) => run.scenario === scenario)

  const environment = (offRun ?? onRun)?.environment as
    | {
        hardware?: { cpu?: { model?: string; logical_cores?: number }; memory_total_mb?: number; gpu?: string | null }
        model?: { id?: string; provider?: string; quantization?: string; file?: { bytes?: number; sha256?: string } }
        software?: { python?: string; packages?: Record<string, string | null>; git_commit?: string | null }
      }
    | undefined
  const config = (offRun ?? onRun)?.config as
    | {
        load?: Record<string, unknown>
        safety?: Record<string, unknown>
        gateway_env?: Record<string, string>
      }
    | undefined
  const schedulerLimits = (offRun ?? onRun)?.environment as
    | { gateway?: { scheduler?: { limits?: Record<string, number> }; cache?: Record<string, unknown> } }
    | undefined

  const deleteRun = async (runId: string) => {
    try {
      await api.deleteBenchmarkRun(runId)
      if (runId === offId) setOffId('')
      if (runId === onId) setOnId('')
      await load()
    } catch (err) {
      setError((err as ApiError).message)
    }
  }

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Spinner />
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {error && (
        <div className="card border-rose/40 p-3 text-xs text-rose">Could not load benchmark runs: {error}</div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            className="input max-w-[260px] text-xs"
            value={offId}
            onChange={(event) => setOffId(event.target.value)}
            aria-label="cache off run"
          >
            <option value="">cache off: none</option>
            {runsFor('cache_off').map((run) => (
              <option key={run.id} value={run.id}>
                {run.label} · {formatDateTime(run.started_at)} · {run.harness}
              </option>
            ))}
          </select>
          <select
            className="input max-w-[260px] text-xs"
            value={onId}
            onChange={(event) => setOnId(event.target.value)}
            aria-label="cache on run"
          >
            <option value="">cache on: none</option>
            {runsFor('cache_on').map((run) => (
              <option key={run.id} value={run.id}>
                {run.label} · {formatDateTime(run.started_at)} · {run.harness}
              </option>
            ))}
          </select>
          <button className="btn-ghost" onClick={() => void load()} disabled={refreshing}>
            {refreshing ? <Spinner /> : <IconRefresh className="h-3.5 w-3.5" />}
            Refresh
          </button>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-600">
          <IconLayers className="h-3.5 w-3.5" />
          stored measurements only · nothing on this page is simulated
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Peak RPS · cache off"
          value={peakOff ? peakOff.toFixed(2) : '—'}
          hint="successful requests per second"
        />
        <StatCard
          label="Peak RPS · cache on"
          value={peakOn ? peakOn.toFixed(2) : '—'}
          hint="same prompts, served from cache"
        />
        <StatCard label="Cache hit rate" value={formatPercent(hitRateOn)} hint="cache-on run, all levels" />
        <StatCard
          label="Levels measured"
          value={`${measured(offRun).length} / ${measured(onRun).length}`}
          hint="cache off / cache on"
        />
      </div>

      <div className="grid gap-3 xl:grid-cols-2">
        <ChartCard title="Throughput vs submitted concurrency" hint="requests per second" empty={points.length === 0}>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={points} margin={{ top: 4, right: 12, bottom: 12, left: -14 }}>
              <Axis unit=" rps" />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="off_rps" name="cache off" stroke={COLORS.off} strokeWidth={2} dot={{ r: 2 }} connectNulls />
              <Line type="monotone" dataKey="on_rps" name="cache on" stroke={COLORS.on} strokeWidth={2} dot={{ r: 2 }} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="Generated tokens per second" hint="measured output tokens ÷ wall clock" empty={points.length === 0}>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={points} margin={{ top: 4, right: 12, bottom: 12, left: -14 }}>
              <Axis unit=" tok/s" />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="off_tps" name="cache off" stroke={COLORS.off} strokeWidth={2} dot={{ r: 2 }} connectNulls />
              <Line type="monotone" dataKey="on_tps" name="cache on" stroke={COLORS.on} strokeWidth={2} dot={{ r: 2 }} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="End-to-end latency · cache off" hint="p50 / p95 / p99 of completed requests" empty={points.length === 0}>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={points} margin={{ top: 4, right: 12, bottom: 4, left: -14 }}>
              <Axis unit=" ms" log />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="off_p50" name="p50" stroke={COLORS.p50} strokeWidth={1.6} dot={false} connectNulls />
              <Line type="monotone" dataKey="off_p95" name="p95" stroke={COLORS.p95} strokeWidth={1.6} dot={false} connectNulls />
              <Line type="monotone" dataKey="off_p99" name="p99" stroke={COLORS.p99} strokeWidth={1.6} dot={false} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="Queue wait and TTFT · p95" hint="time waiting for a slot, and time to first token" empty={points.length === 0}>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={points} margin={{ top: 4, right: 12, bottom: 4, left: -14 }}>
              <Axis unit=" ms" />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="off_queue" name="queue wait (off)" stroke={COLORS.p95} strokeWidth={1.6} dot={false} connectNulls />
              <Line type="monotone" dataKey="off_ttft" name="TTFT (off)" stroke={COLORS.p50} strokeWidth={1.6} dot={false} connectNulls />
              <Line type="monotone" dataKey="on_queue" name="queue wait (on)" stroke={COLORS.on} strokeWidth={1.6} dot={false} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>

      <ChartCard title="Cache off versus cache on" hint="requests per second at each concurrency" empty={points.length === 0}>
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={points} margin={{ top: 4, right: 12, bottom: 4, left: -14 }}>
            <Axis unit=" rps" categorical log />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="off_rps" name="cache off" fill={COLORS.off} radius={[3, 3, 0, 0]} />
            <Bar dataKey="on_rps" name="cache on" fill={COLORS.on} radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <div className="card">
        <div className="card-header">
          <span className="card-title">Cache off · every measured level</span>
          {offRun && (
            <button className="btn-ghost" onClick={() => void deleteRun(offRun.id)} title="delete this run">
              <IconTrash className="h-3.5 w-3.5" /> Delete
            </button>
          )}
        </div>
        <div className="px-4 pb-4">
          <RunTable run={offRun} label="cache off" />
          <div className="mt-2 text-[11px] text-slate-600">
            active / submitted is the gateway's own active-slot count against the concurrency the harness
            submitted. A gap between them is queueing, not missing data.
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <span className="card-title">Cache on · every measured level</span>
          {onRun && (
            <button className="btn-ghost" onClick={() => void deleteRun(onRun.id)} title="delete this run">
              <IconTrash className="h-3.5 w-3.5" /> Delete
            </button>
          )}
        </div>
        <div className="px-4 pb-4">
          <RunTable run={onRun} label="cache on" />
        </div>
      </div>

      <div className="grid gap-3 xl:grid-cols-2">
        <div className="card p-4">
          <div className="mb-3 card-title">Run configuration</div>
          <div className="space-y-4">
            <KeyValues
              title="hardware"
              data={{
                cpu: environment?.hardware?.cpu?.model,
                cores: environment?.hardware?.cpu?.logical_cores,
                memory_mb: environment?.hardware?.memory_total_mb,
                gpu: environment?.hardware?.gpu ?? 'none',
              }}
            />
            <KeyValues
              title="model and provider"
              data={{
                model: environment?.model?.id,
                provider: environment?.model?.provider,
                quantization: environment?.model?.quantization,
                weights_mb: environment?.model?.file?.bytes
                  ? Math.round((environment.model.file.bytes ?? 0) / (1024 * 1024))
                  : undefined,
                sha256: environment?.model?.file?.sha256?.slice(0, 16),
              }}
            />
            <KeyValues
              title="software"
              data={{
                python: environment?.software?.python,
                git_commit: environment?.software?.git_commit?.slice(0, 12),
                llama_cpp: environment?.software?.packages?.['llama-cpp-python'],
                fastapi: environment?.software?.packages?.fastapi,
                locust: environment?.software?.packages?.locust,
              }}
            />
          </div>
        </div>

        <div className="card p-4">
          <div className="mb-3 card-title">Scheduler, cache and load</div>
          <div className="space-y-4">
            <KeyValues
              title="scheduler limits (reported by the gateway)"
              data={{
                max_concurrency: schedulerLimits?.gateway?.scheduler?.limits?.max_concurrency,
                max_queue: schedulerLimits?.gateway?.scheduler?.limits?.max_queue,
                queue_timeout_s: schedulerLimits?.gateway?.scheduler?.limits?.queue_timeout_seconds,
                per_user: schedulerLimits?.gateway?.scheduler?.limits?.max_concurrent_per_user,
              }}
            />
            <KeyValues
              title="gateway environment"
              data={{
                CACHE_ENABLED: config?.gateway_env?.CACHE_ENABLED,
                SEMANTIC_CACHE_THRESHOLD: config?.gateway_env?.SEMANTIC_CACHE_THRESHOLD,
                RATE_LIMIT_ENABLED: config?.gateway_env?.RATE_LIMIT_ENABLED,
                LLAMACPP_THREADS: config?.gateway_env?.LLAMACPP_THREADS,
                SCHEDULER_MAX_CONCURRENCY: config?.gateway_env?.SCHEDULER_MAX_CONCURRENCY,
              }}
            />
            <KeyValues
              title="load profile"
              data={{
                levels: (config?.load?.levels as number[] | undefined)?.join(', '),
                max_tokens: config?.load?.max_tokens as number | undefined,
                temperature: config?.load?.temperature as number | undefined,
                warmup_requests: config?.load?.warmup_requests as number | undefined,
                request_timeout_s: config?.safety?.request_timeout_seconds as number | undefined,
              }}
            />
          </div>
        </div>
      </div>

      <div className="card p-4 text-[11px] text-slate-500">
        Measured on one vCPU with no GPU. The load generator, the gateway and the model share that core, so
        these are end-to-end numbers for this machine, not a statement about server hardware. A level the
        harness could not run is listed with its reason instead of a row of zeroes.
      </div>
    </div>
  )
}
