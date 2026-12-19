import { useCallback, useEffect, useMemo, useState } from 'react'
import { SimBadge } from '../components/Badges'
import { IconDatabase, IconRefresh, IconTrash } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatMs, formatNumber, formatPercent } from '../lib/format'
import type { CacheEntryRow, CacheStats } from '../lib/types'

function epochTime(seconds: number): string {
  return new Date(seconds * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

function duration(seconds: number): string {
  if (seconds >= 3600) return `${(seconds / 3600).toFixed(1)}h`
  if (seconds >= 60) return `${Math.round(seconds / 60)}m`
  return `${Math.round(seconds)}s`
}

function ReasonBars({ title, data, tone }: { title: string; data: Record<string, number>; tone: string }) {
  const rows = Object.entries(data).sort((a, b) => b[1] - a[1])
  const max = rows.reduce((top, [, value]) => Math.max(top, value), 0) || 1
  return (
    <div>
      <div className="mb-2 text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">
        {title}
      </div>
      {rows.length === 0 ? (
        <div className="text-xs text-slate-600">Nothing recorded yet.</div>
      ) : (
        <div className="space-y-2">
          {rows.map(([reason, count]) => (
            <div key={reason}>
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-300">{reason}</span>
                <span className="text-slate-500">{count}</span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink-800">
                <div className={`h-full rounded-full ${tone}`} style={{ width: `${Math.max(4, (count / max) * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export function CacheAnalytics() {
  const [stats, setStats] = useState<CacheStats | null>(null)
  const [entries, setEntries] = useState<CacheEntryRow[]>([])
  const [entryTotal, setEntryTotal] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [keyInput, setKeyInput] = useState('')
  const [confirmFlush, setConfirmFlush] = useState(false)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const [statsBody, entryBody] = await Promise.all([api.cacheStats(), api.cacheEntries(50)])
      setStats(statsBody)
      setEntries(entryBody.items)
      setEntryTotal(entryBody.total)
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

  const invalidate = useCallback(
    async (body: { scope: 'all' | 'key' | 'conversation'; key?: string; conversation_id?: string }, label: string) => {
      setBusy(true)
      setNotice(null)
      try {
        const result = await api.invalidateCache(body)
        setNotice(
          `${label}: removed ${result.exact_deleted} exact ${result.exact_deleted === 1 ? 'entry' : 'entries'} and ${result.semantic_deleted} semantic ${result.semantic_deleted === 1 ? 'point' : 'points'}.`,
        )
        setConfirmFlush(false)
        setKeyInput('')
        await load()
      } catch (err) {
        setError((err as ApiError).message)
      } finally {
        setBusy(false)
      }
    },
    [load],
  )

  const config = stats?.status
  const savedSeconds = useMemo(() => (stats ? stats.latency_saved_ms / 1000 : 0), [stats])

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-mint pulse-dot" /> Auto-refresh every 5s
          </span>
          <span className="text-slate-600">
            · counters are shared through {stats?.backend ?? 'the cache store'}
          </span>
        </div>
        <button className="btn btn-ghost px-2.5 py-1.5 text-xs" onClick={() => void load()} disabled={refreshing}>
          {refreshing ? <Spinner /> : <IconRefresh className="h-3.5 w-3.5" />}
          Refresh
        </button>
      </div>

      {error && (
        <div className="card border-rose/40 bg-rose/5 px-4 py-3 text-sm text-rose">{error}</div>
      )}
      {notice && (
        <div className="card border-mint/40 bg-mint/5 px-4 py-3 text-sm text-mint">{notice}</div>
      )}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <StatCard
          label="Exact hits"
          value={formatNumber(stats?.exact_hits ?? 0)}
          hint="Identical request, Redis key match"
        />
        <StatCard
          label="Semantic hits"
          value={formatNumber(stats?.semantic_hits ?? 0)}
          hint={
            stats?.avg_semantic_similarity != null
              ? `mean similarity ${stats.avg_semantic_similarity.toFixed(3)}`
              : 'validated vector neighbours'
          }
        />
        <StatCard label="Misses" value={formatNumber(stats?.misses ?? 0)} hint="looked up, then generated" />
        <StatCard
          label="Hit rate"
          value={formatPercent(stats?.hit_rate ?? 0)}
          hint={`${formatNumber(stats?.lookups ?? 0)} cache lookups`}
        />
        <StatCard
          label="Bypasses"
          value={formatNumber(stats?.bypasses ?? 0)}
          hint={`${formatPercent(stats?.coverage ?? 0)} of traffic was cacheable`}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="card">
          <div className="card-header">
            <span className="card-title">Backends</span>
            <span className="badge badge-live">{config?.enabled ? 'active' : 'off'}</span>
          </div>
          <div className="space-y-3 px-5 py-4 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Exact cache</span>
              <span className="font-mono text-slate-200">{config?.exact.backend ?? '—'}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Exact TTL</span>
              <span className="font-mono text-slate-400">{duration(config?.exact.ttl_seconds ?? 0)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Your entries</span>
              <span className="font-mono text-slate-400">{formatNumber(entryTotal)}</span>
            </div>
            <div className="flex items-center justify-between border-t border-line pt-3">
              <span className="text-slate-500">Semantic cache</span>
              <span className="font-mono text-slate-200">{config?.semantic.backend ?? '—'}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Similarity threshold</span>
              <span className="font-mono text-slate-400">{config?.semantic.threshold ?? '—'}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Semantic TTL</span>
              <span className="font-mono text-slate-400">{duration(config?.semantic.ttl_seconds ?? 0)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Vector points</span>
              <span className="font-mono text-slate-400">{formatNumber(config?.semantic.points ?? 0)}</span>
            </div>
            <div className="flex items-center justify-between border-t border-line pt-3">
              <span className="text-slate-500">Embedder</span>
              <span className="flex items-center gap-1.5 font-mono text-slate-300">
                {config?.embedder.model ?? '—'}
                {config?.embedder.is_fallback && <span className="badge badge-sim">fallback</span>}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Dimensions</span>
              <span className="font-mono text-slate-400">{config?.embedder.dim ?? '—'}</span>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <span className="card-title">Guards</span>
            <span className="badge badge-muted">{formatNumber(stats?.bypasses ?? 0)} kept out</span>
          </div>
          <div className="space-y-4 px-5 py-4">
            <ReasonBars
              title="Bypassed the cache"
              data={stats?.bypass_reasons ?? {}}
              tone="bg-amber/70"
            />
            <div className="border-t border-line pt-3">
              <ReasonBars
                title="Semantic candidates refused"
                data={stats?.guard_rejection_reasons ?? {}}
                tone="bg-rose/60"
              />
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <span className="card-title">Saved by reuse</span>
            <span className="badge badge-muted">{formatNumber(stats?.hits ?? 0)} hits</span>
          </div>
          <div className="space-y-3 px-5 py-4 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Generation time saved</span>
              <span className="font-mono text-slate-200">{formatMs(savedSeconds * 1000)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Average lookup</span>
              <span className="font-mono text-slate-400">{formatMs(stats?.avg_lookup_ms ?? null)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Entries written</span>
              <span className="font-mono text-slate-400">
                {formatNumber(stats?.stores.exact ?? 0)} exact · {formatNumber(stats?.stores.semantic ?? 0)} semantic
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Invalidations</span>
              <span className="font-mono text-slate-400">
                {formatNumber(stats?.invalidations ?? 0)} · {formatNumber(stats?.entries_invalidated ?? 0)} entries
              </span>
            </div>
            <p className="pt-1 text-[11px] leading-relaxed text-slate-600">
              Time saved is measured: each cached answer stores the latency of the request that
              produced it, minus the cache lookup that served it. It is not an estimate.
            </p>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <span className="card-title">Invalidation</span>
          <span className="text-[11px] text-slate-600">only your own entries</span>
        </div>
        <div className="grid gap-4 px-5 py-4 md:grid-cols-2">
          <div>
            <label className="label" htmlFor="cache-key">
              Invalidate one key
            </label>
            <div className="flex gap-2">
              <input
                id="cache-key"
                className="input font-mono text-xs"
                placeholder="cache key digest"
                value={keyInput}
                onChange={(event) => setKeyInput(event.target.value.trim())}
              />
              <button
                className="btn px-3"
                disabled={busy || keyInput.length === 0}
                onClick={() => void invalidate({ scope: 'key', key: keyInput }, 'Key invalidated')}
              >
                <IconTrash className="h-3.5 w-3.5" />
                Remove
              </button>
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-slate-600">
              Removing a key drops it from both caches, so the next matching request goes to a
              provider again.
            </p>
          </div>
          <div>
            <span className="label">Invalidate everything</span>
            {confirmFlush ? (
              <div className="flex items-center gap-2">
                <button
                  className="btn btn-danger px-3"
                  disabled={busy}
                  onClick={() => void invalidate({ scope: 'all' }, 'Cache flushed')}
                >
                  Yes, remove all my entries
                </button>
                <button className="btn btn-ghost px-3" onClick={() => setConfirmFlush(false)}>
                  Cancel
                </button>
              </div>
            ) : (
              <button className="btn px-3" onClick={() => setConfirmFlush(true)} disabled={busy}>
                <IconDatabase className="h-3.5 w-3.5" />
                Flush my cache
              </button>
            )}
            <p className="mt-2 text-[11px] leading-relaxed text-slate-600">
              Clears every exact entry and semantic point in your scope. Other users are untouched.
            </p>
          </div>
        </div>
      </div>

      <div className="card overflow-hidden">
        <div className="card-header">
          <span className="card-title">Cached entries</span>
          <span className="text-[11px] text-slate-600">
            {formatNumber(entryTotal)} stored · newest first
          </span>
        </div>
        {entries.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-slate-600">
            No entries yet. Send the same question twice in the Playground and it will appear here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line text-slate-500">
                  <th className="table-head px-5 py-2">Query</th>
                  <th className="table-head px-3 py-2">Kind</th>
                  <th className="table-head px-3 py-2">Provider</th>
                  <th className="table-head px-3 py-2">Hits</th>
                  <th className="table-head px-3 py-2">TTL left</th>
                  <th className="table-head px-3 py-2">Stored</th>
                  <th className="table-head px-3 py-2" />
                </tr>
              </thead>
              <tbody>
                {entries.map((entry) => (
                  <tr key={entry.key} className="border-b border-line/60 last:border-0">
                    <td className="max-w-[26rem] px-5 py-2.5">
                      <div className="truncate text-slate-200" title={entry.query}>
                        {entry.query}
                      </div>
                      <div className="mt-0.5 flex items-center gap-1.5 text-[10px] text-slate-600">
                        <span className="font-mono">{entry.key.slice(0, 12)}</span>
                        {entry.turn_depth > 0 && <span>· turn {entry.turn_depth + 1}</span>}
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
                      <span className={`badge ${entry.kind === 'semantic' ? 'badge-live' : 'badge-muted'}`}>
                        {entry.kind}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-slate-400">
                      <span className="flex items-center gap-1.5">
                        {entry.provider}
                        <SimBadge simulated={entry.simulated} small />
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-400">{entry.hits}</td>
                    <td className="px-3 py-2.5 font-mono text-slate-500">
                      {duration(entry.ttl_remaining_seconds)}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-500">
                      {epochTime(entry.created_at)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <button
                        className="btn btn-ghost px-2 py-1 text-[11px]"
                        disabled={busy}
                        onClick={() => void invalidate({ scope: 'key', key: entry.key }, 'Key invalidated')}
                      >
                        Invalidate
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card px-5 py-4 text-[11px] leading-relaxed text-slate-600">
        <span className="text-slate-400">How these numbers are counted.</span> A lookup is a
        request the cache was allowed to see; a hit is a lookup answered without a provider. A
        bypass is a request the guards kept out entirely — sensitive, time-sensitive, oversized,
        or documents and multi-turn history that only allow exact reuse. Hit rate is hits divided
        by lookups, so a guard-heavy workload cannot look like a broken cache.
      </div>
    </div>
  )
}
