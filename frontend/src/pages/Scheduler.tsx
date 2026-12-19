import { useCallback, useEffect, useState } from 'react'
import { IconGauge, IconRefresh, IconStop } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { StatCard } from '../components/StatCard'
import { ApiError, api } from '../lib/api'
import { formatMs, formatNumber, formatPercent } from '../lib/format'
import type { SchedulerSnapshot } from '../lib/types'

function Counter({ label, value, tone = 'text-slate-200' }: { label: string; value: string; tone?: string }) {
  return (
    <div className="flex items-center justify-between gap-3 border-t border-line/60 py-1.5 text-xs">
      <span className="text-slate-500">{label}</span>
      <span className={`font-mono ${tone}`}>{value}</span>
    </div>
  )
}

export function Scheduler() {
  const [snapshot, setSnapshot] = useState<SchedulerSnapshot | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const load = useCallback(async () => {
    setRefreshing(true)
    try {
      const body = await api.scheduler()
      setSnapshot(body)
      setError(null)
    } catch (err) {
      setError((err as ApiError).message)
    } finally {
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(load, 2500)
    return () => window.clearInterval(timer)
  }, [load])

  const cancel = useCallback(
    async (requestId: string) => {
      setBusy(requestId)
      setNotice(null)
      try {
        const result = await api.cancel(requestId)
        setNotice(`${requestId.slice(0, 12)}: ${result.status}`)
        await load()
      } catch (err) {
        setNotice((err as ApiError).message)
      } finally {
        setBusy(null)
      }
    },
    [load],
  )

  const limits = snapshot?.limits
  const counters = snapshot?.counters ?? {}
  const active = snapshot?.active ?? []
  const queue = snapshot?.queue ?? []
  const tokenUse = limits ? (snapshot?.tokens_in_window ?? 0) / limits.token_budget_per_window : 0

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="badge-muted font-mono">
            {snapshot?.enabled ? 'scheduler enabled' : 'scheduler disabled'}
          </span>
          {limits && (
            <span className="badge-muted">
              concurrency {limits.max_concurrency} · queue {limits.max_queue} · timeout{' '}
              {limits.queue_timeout_seconds}s
            </span>
          )}
          <span className="text-slate-600">refreshes every 2.5s</span>
        </div>
        <button className="btn" onClick={load} disabled={refreshing}>
          {refreshing ? <Spinner /> : <IconRefresh className="h-4 w-4" />}
          Refresh
        </button>
      </div>

      {error && <div className="card border-rose/40 p-3 text-sm text-rose">{error}</div>}
      {notice && <div className="card p-3 text-xs text-slate-400">{notice}</div>}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Active slots"
          value={
            limits ? `${snapshot?.active_count ?? 0} / ${limits.max_concurrency}` : String(snapshot?.active_count ?? 0)
          }
          hint="requests holding an inference slot"
          icon={<IconGauge className="h-4 w-4" />}
        />
        <StatCard
          label="Queue depth"
          value={limits ? `${snapshot?.queue_depth ?? 0} / ${limits.max_queue}` : String(snapshot?.queue_depth ?? 0)}
          hint="bounded: a full queue refuses rather than grows"
        />
        <StatCard
          label="Tokens this window"
          value={formatNumber(snapshot?.tokens_in_window ?? 0)}
          hint={
            limits
              ? `${formatPercent(tokenUse, 0)} of ${formatNumber(limits.token_budget_per_window)} per ${limits.token_budget_window_seconds}s`
              : 'budget unavailable'
          }
        />
        <StatCard
          label="Average queue wait"
          value={formatMs(snapshot?.average_queue_wait_ms ?? 0)}
          hint={`max ${formatMs(counters.queue_wait_ms_max ?? 0)} measured here`}
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <section className="card xl:col-span-2">
          <header className="card-header">
            <h2 className="card-title">Running now</h2>
            <span className="text-xs text-slate-500">{active.length} active</span>
          </header>
          <div className="overflow-x-auto p-4">
            {active.length === 0 ? (
              <div className="text-xs text-slate-600">
                Nothing is running. Send a request from the Playground to watch a slot fill.
              </div>
            ) : (
              <table className="w-full text-xs">
                <thead>
                  <tr className="table-head">
                    <th className="py-1.5 pr-3">Request</th>
                    <th className="py-1.5 pr-3">Model</th>
                    <th className="py-1.5 pr-3">Priority</th>
                    <th className="py-1.5 pr-3">Running</th>
                    <th className="py-1.5 pr-3">KV</th>
                    <th className="py-1.5 pr-3">Queued</th>
                    <th className="py-1.5" />
                  </tr>
                </thead>
                <tbody>
                  {active.map((slot) => (
                    <tr key={slot.request_id} className="border-t border-line/60">
                      <td className="py-1.5 pr-3 font-mono text-slate-400">{slot.request_id.slice(0, 12)}</td>
                      <td className="py-1.5 pr-3 font-mono text-slate-300">{slot.model}</td>
                      <td className="py-1.5 pr-3 text-slate-400">{slot.priority}</td>
                      <td className="py-1.5 pr-3 text-slate-400">{formatMs(slot.running_ms)}</td>
                      <td className="py-1.5 pr-3 text-slate-400">{slot.kv_cache_mb.toFixed(1)} MB</td>
                      <td className="py-1.5 pr-3 text-slate-500">{formatMs(slot.queued_ms)}</td>
                      <td className="py-1.5 text-right">
                        {slot.cancelling ? (
                          <span className="badge-sim">cancelling</span>
                        ) : (
                          <button
                            className="btn px-2 py-1 text-xs"
                            onClick={() => cancel(slot.request_id)}
                            disabled={busy === slot.request_id}
                          >
                            <IconStop className="h-3.5 w-3.5" />
                            Stop
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>

        <section className="card">
          <header className="card-header">
            <h2 className="card-title">Admission counters</h2>
          </header>
          <div className="p-4">
            <Counter label="admitted" value={formatNumber(counters.admitted ?? 0)} />
            <Counter label="completed" value={formatNumber(counters.completed ?? 0)} />
            <Counter label="queued" value={formatNumber(counters.queued ?? 0)} />
            <Counter
              label="rejected (backpressure)"
              value={formatNumber(counters.rejected ?? 0)}
              tone={(counters.rejected ?? 0) > 0 ? 'text-rose' : 'text-slate-200'}
            />
            <Counter
              label="expired in queue"
              value={formatNumber(counters.expired ?? 0)}
              tone={(counters.expired ?? 0) > 0 ? 'text-amber' : 'text-slate-200'}
            />
            <Counter label="cancelled" value={formatNumber(counters.cancelled ?? 0)} />
            <Counter label="routed elsewhere" value={formatNumber(counters.routed_elsewhere ?? 0)} />
            <Counter label="queue wait total" value={formatMs(counters.queue_wait_ms_total ?? 0)} />
            {limits && (
              <div className="mt-3 space-y-1 border-t border-line/60 pt-3 text-[11px] text-slate-500">
                <div>KV budget per request: {(limits.max_kv_bytes / (1024 * 1024)).toFixed(0)} MB</div>
                <div>Max concurrent per caller: {limits.max_concurrent_per_user}</div>
                <div>Theoretical KV estimates, not measured memory.</div>
              </div>
            )}
          </div>
        </section>
      </div>

      <section className="card">
        <header className="card-header">
          <h2 className="card-title">Waiting queue</h2>
          <span className="text-xs text-slate-500">
            {queue.length} waiting · priority with aging, fair across callers
          </span>
        </header>
        <div className="overflow-x-auto p-4">
          {queue.length === 0 ? (
            <div className="text-xs text-slate-600">The queue is empty.</div>
          ) : (
            <table className="w-full text-xs">
              <thead>
                <tr className="table-head">
                  <th className="py-1.5 pr-3">#</th>
                  <th className="py-1.5 pr-3">Request</th>
                  <th className="py-1.5 pr-3">Priority</th>
                  <th className="py-1.5 pr-3">Model</th>
                  <th className="py-1.5 pr-3">Waited</th>
                  <th className="py-1.5 pr-3">Expires in</th>
                  <th className="py-1.5 pr-3">Est. duration</th>
                  <th className="py-1.5" />
                </tr>
              </thead>
              <tbody>
                {queue.map((slot) => (
                  <tr key={slot.request_id} className="border-t border-line/60">
                    <td className="py-1.5 pr-3 font-mono text-slate-500">{slot.position}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-400">{slot.request_id.slice(0, 12)}</td>
                    <td className="py-1.5 pr-3 text-slate-400">{slot.priority}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-300">{slot.model}</td>
                    <td className="py-1.5 pr-3 text-slate-400">{formatMs(slot.waited_ms)}</td>
                    <td className="py-1.5 pr-3 text-slate-400">{formatMs(slot.expires_in_ms)}</td>
                    <td className="py-1.5 pr-3 text-slate-500">{formatMs(slot.estimated_total_ms)}</td>
                    <td className="py-1.5 text-right">
                      <button
                        className="btn px-2 py-1 text-xs"
                        onClick={() => cancel(slot.request_id)}
                        disabled={busy === slot.request_id}
                      >
                        <IconStop className="h-3.5 w-3.5" />
                        Remove
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  )
}
