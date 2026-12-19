import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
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
import { SimBadge, StatusBadge, StatusDot } from '../components/Badges'
import { IconActivity, IconBolt, IconGauge, IconRefresh, IconTerminal } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatMs, formatNumber, formatPercent, parseTimestamp, relativeTime } from '../lib/format'
import type { Metrics, ProviderInfo, RequestRow } from '../lib/types'

const TOOLTIP_STYLE = {
  background: '#0b0d11',
  border: '1px solid #1e242e',
  borderRadius: 8,
  fontSize: 12,
  color: '#e2e8f0',
}

export function Overview() {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [providers, setProviders] = useState<ProviderInfo[]>([])
  const [requests, setRequests] = useState<RequestRow[]>([])
  const [requestTotal, setRequestTotal] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const [metricsBody, providerBody, requestBody] = await Promise.all([
        api.metrics(),
        api.providers(),
        api.requests(15),
      ])
      setMetrics(metricsBody)
      setProviders(providerBody)
      setRequests(requestBody.items)
      setRequestTotal(requestBody.total)
      setLastUpdated(new Date())
      setError(null)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(load, 5000)
    return () => window.clearInterval(timer)
  }, [load])

  const chartData = useMemo(
    () =>
      [...requests]
        .reverse()
        .slice(-15)
        .map((row) => ({
          label: parseTimestamp(row.created_at).toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
          latency: row.latency_ms ? Math.round(row.latency_ms) : 0,
          simulated: row.simulated,
        })),
    [requests],
  )

  const usageByProvider = useMemo(() => {
    if (!metrics) return []
    const grouped = new Map<string, { count: number; simulated: boolean }>()
    for (const entry of metrics.by_provider) {
      const current = grouped.get(entry.provider) ?? { count: 0, simulated: entry.simulated }
      current.count += entry.count
      current.simulated = current.simulated || entry.simulated
      grouped.set(entry.provider, current)
    }
    const total = [...grouped.values()].reduce((sum, value) => sum + value.count, 0) || 1
    return [...grouped.entries()]
      .map(([provider, value]) => ({
        provider,
        count: value.count,
        simulated: value.simulated,
        share: value.count / total,
      }))
      .sort((a, b) => b.count - a.count)
  }, [metrics])

  const simulatedShare =
    metrics && metrics.requests_total > 0 ? metrics.requests_simulated / metrics.requests_total : 0

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-mint pulse-dot" /> Auto-refresh every 5s
          </span>
          {lastUpdated && <span className="text-slate-600">· updated {lastUpdated.toLocaleTimeString()}</span>}
        </div>
        <button className="btn btn-ghost px-2.5 py-1.5 text-xs" onClick={() => void load()} disabled={refreshing}>
          {refreshing ? <Spinner /> : <IconRefresh className="h-3.5 w-3.5" />}
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-rose/30 bg-rose/10 px-4 py-3 text-sm text-rose">
          {error}
        </div>
      )}

      {metrics && metrics.requests_simulated > 0 && (
        <div className="flex items-start gap-3 rounded-lg border border-amber/30 bg-amber/[0.07] px-4 py-3">
          <SimBadge simulated />
          <p className="text-xs leading-relaxed text-amber/90">
            {formatNumber(metrics.requests_simulated)} of {formatNumber(metrics.requests_total)}{' '}
            responses in this process ({formatPercent(simulatedShare)}) came from the simulation
            provider. No language model ran for those; they are marked in every table and response.
          </p>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total requests"
          value={formatNumber(metrics?.requests_total)}
          hint={
            metrics
              ? `${formatNumber(metrics.requests_completed)} completed · ${formatNumber(metrics.requests_failed)} failed · ${formatNumber(metrics.requests_cancelled)} cancelled`
              : 'Waiting for the gateway'
          }
          icon={<IconActivity className="h-4 w-4" />}
        />
        <StatCard
          label="Active now"
          value={formatNumber(metrics?.active_requests)}
          hint={metrics?.scheduler.note ?? 'In-flight streams in this process'}
          icon={<IconBolt className="h-4 w-4" />}
        />
        <StatCard
          label="Latency p50 / p95"
          value={
            <span className="text-xl">
              {formatMs(metrics?.p50_latency_ms)}
              <span className="mx-1 text-slate-600">/</span>
              {formatMs(metrics?.p95_latency_ms)}
            </span>
          }
          hint={
            metrics?.avg_ttft_ms
              ? `Time to first token avg ${formatMs(metrics.avg_ttft_ms)}`
              : 'No streamed requests yet'
          }
          icon={<IconGauge className="h-4 w-4" />}
        />
        <StatCard
          label="Tokens / second"
          value={formatNumber(metrics?.tokens_per_second, 1)}
          hint={`${formatNumber(metrics?.tokens_completion_total)} completion tokens generated`}
          icon={<IconTerminal className="h-4 w-4" />}
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.6fr_1fr]">
        <div className="card">
          <div className="card-header">
            <span className="card-title">End-to-end latency, recent requests</span>
            <span className="text-[11px] text-slate-600">measured per request</span>
          </div>
          <div className="px-3 py-4">
            {chartData.length === 0 ? (
              <div className="flex h-[220px] items-center justify-center text-xs text-slate-600">
                No requests yet. Send one from the{' '}
                <Link to="/playground" className="ml-1 text-accent hover:underline">
                  AI Playground
                </Link>
                .
              </div>
            ) : (
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={chartData} margin={{ top: 4, right: 8, bottom: 0, left: -18 }}>
                  <CartesianGrid stroke="#1a1f27" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: '#64748b', fontSize: 10 }}
                    tickLine={false}
                    axisLine={{ stroke: '#1e242e' }}
                    interval="preserveStartEnd"
                  />
                  <YAxis
                    tick={{ fill: '#64748b', fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                    unit=" ms"
                    width={58}
                  />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    cursor={{ fill: 'rgba(56,189,248,0.06)' }}
                    formatter={(value) => [`${String(value)} ms`, 'latency']}
                  />
                  <Bar dataKey="latency" radius={[3, 3, 0, 0]}>
                    {chartData.map((entry, index) => (
                      <Cell key={index} fill={entry.simulated ? '#fbbf24' : '#38bdf8'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <span className="card-title">Providers</span>
            <span className="text-[11px] text-slate-600">live health check</span>
          </div>
          <div className="divide-y divide-line">
            {providers.length === 0 && (
              <div className="px-5 py-6 text-xs text-slate-600">No providers reported.</div>
            )}
            {providers.map((provider) => (
              <div key={provider.name} className="px-5 py-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <StatusDot status={provider.health.status} />
                    <span className="text-sm text-slate-200">{provider.label}</span>
                    {provider.simulated && <SimBadge simulated />}
                  </div>
                  <span className="font-mono text-[11px] text-slate-500">
                    {provider.health.latency_ms !== null ? formatMs(provider.health.latency_ms) : '—'}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                  {provider.health.detail ?? provider.health.status}
                </p>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {provider.models.slice(0, 3).map((model) => (
                    <span
                      key={model.id}
                      className="rounded border border-line bg-white/[0.02] px-1.5 py-0.5 font-mono text-[10px] text-slate-500"
                    >
                      {model.id}
                    </span>
                  ))}
                  {provider.models.length > 3 && (
                    <span className="text-[10px] text-slate-600">
                      +{provider.models.length - 3} more
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.6fr_1fr]">
        <div className="card overflow-hidden">
          <div className="card-header">
            <span className="card-title">Recent requests</span>
            <span className="text-[11px] text-slate-600">
              {formatNumber(requestTotal)} yours · {formatNumber(metrics?.requests_total)} total
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px]">
              <thead>
                <tr className="border-b border-line">
                  <th className="table-head px-5 py-2">Request</th>
                  <th className="table-head px-3 py-2">Provider / model</th>
                  <th className="table-head px-3 py-2">Status</th>
                  <th className="table-head px-3 py-2 text-right">Tokens</th>
                  <th className="table-head px-3 py-2 text-right">TTFT</th>
                  <th className="table-head px-5 py-2 text-right">Latency</th>
                </tr>
              </thead>
              <tbody>
                {requests.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-5 py-8 text-center text-xs text-slate-600">
                      Nothing yet. Every request the gateway handles appears here.
                    </td>
                  </tr>
                )}
                {requests.map((row) => (
                  <tr key={row.id} className="border-b border-line/60 last:border-0 hover:bg-white/[0.015]">
                    <td className="px-5 py-2.5">
                      <div className="font-mono text-[11px] text-slate-400">{row.id.slice(0, 18)}</div>
                      <div className="text-[10px] text-slate-600">{relativeTime(row.created_at)}</div>
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-1.5 text-xs text-slate-300">
                        {row.provider}
                        <SimBadge simulated={row.simulated} small />
                      </div>
                      <div className="font-mono text-[10px] text-slate-600">{row.model}</div>
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={row.status} />
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-[11px] text-slate-400">
                      {row.prompt_tokens} / {row.completion_tokens}
                      {row.usage_estimated && <span className="ml-1 text-[9px] text-slate-600">est</span>}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-[11px] text-slate-400">
                      {formatMs(row.ttft_ms)}
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono text-[11px] text-slate-400">
                      {formatMs(row.latency_ms)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="space-y-4">
          <div className="card">
            <div className="card-header">
              <span className="card-title">Traffic by provider</span>
            </div>
            <div className="space-y-3 px-5 py-4">
              {usageByProvider.length === 0 && (
                <div className="text-xs text-slate-600">No traffic recorded yet.</div>
              )}
              {usageByProvider.map((entry) => (
                <div key={entry.provider}>
                  <div className="flex items-center justify-between text-xs">
                    <span className="flex items-center gap-1.5 text-slate-300">
                      {entry.provider}
                      <SimBadge simulated={entry.simulated} small />
                    </span>
                    <span className="font-mono text-slate-500">{entry.count}</span>
                  </div>
                  <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink-800">
                    <div
                      className={`h-full rounded-full ${entry.simulated ? 'bg-amber/70' : 'bg-accent/80'}`}
                      style={{ width: `${Math.max(4, entry.share * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <span className="card-title">Cache</span>
              <Link to="/cache" className="text-[11px] text-accent hover:text-sky-300">
                details →
              </Link>
            </div>
            <div className="space-y-2 px-5 py-4 text-xs text-slate-500">
              <div className="flex items-center justify-between">
                <span>Exact cache hits</span>
                <span className="font-mono text-slate-300">
                  {formatNumber(metrics?.cache.exact_hits ?? 0)}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Semantic cache hits</span>
                <span className="font-mono text-slate-300">
                  {formatNumber(metrics?.cache.semantic_hits ?? 0)}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Misses</span>
                <span className="font-mono text-slate-300">
                  {formatNumber(metrics?.cache.misses ?? 0)}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Hit rate</span>
                <span className="font-mono text-slate-300">
                  {formatPercent(metrics?.cache.hit_rate ?? 0)}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Bypassed by guards</span>
                <span className="font-mono text-slate-300">
                  {formatNumber(metrics?.cache.bypasses ?? 0)}
                </span>
              </div>
              <p className="pt-1 text-[11px] leading-relaxed text-slate-600">
                Hits are answers served without a provider. Counters live in{' '}
                {metrics?.cache.backend ?? 'the cache store'} and survive a restart.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
