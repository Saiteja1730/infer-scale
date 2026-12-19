import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useAuth } from '../lib/auth'
import {
  IconActivity,
  IconCpu,
  IconDatabase,
  IconExternal,
  IconGauge,
  IconLayers,
  IconLogout,
  IconShield,
  IconTerminal,
} from './Icons'
import { StatusDot } from './Badges'

const NAV = [
  { to: '/', label: 'Overview', icon: IconActivity, end: true },
  { to: '/playground', label: 'AI Playground', icon: IconTerminal, end: false },
  { to: '/cache', label: 'Cache Analytics', icon: IconDatabase, end: false },
  { to: '/router', label: 'Model Router', icon: IconCpu, end: false },
  { to: '/scheduler', label: 'Request Scheduler', icon: IconGauge, end: false },
  { to: '/benchmarks', label: 'Benchmark Lab', icon: IconLayers, end: false },
  { to: '/laboratory', label: 'Laboratory', icon: IconCpu, end: false },
  { to: '/evaluation', label: 'Evaluation', icon: IconShield, end: false },
]

const UPCOMING: { label: string; phase: string; icon: typeof IconShield }[] = []

const TITLES: Record<string, { title: string; subtitle: string }> = {
  '/': { title: 'Overview', subtitle: 'Gateway health, throughput and recent requests' },
  '/playground': {
    title: 'AI Playground',
    subtitle: 'Stream from a local model and inspect exactly what the gateway did',
  },
  '/cache': {
    title: 'Cache Analytics',
    subtitle: 'Exact and semantic cache hits, the guards that refused reuse, and invalidation',
  },
  '/router': {
    title: 'Model Router',
    subtitle: 'Query complexity, the routing decision and why it was made',
  },
  '/scheduler': {
    title: 'Request Scheduler',
    subtitle: 'Inference slots, the waiting queue and the admission policy',
  },
  '/benchmarks': {
    title: 'Benchmark Laboratory',
    subtitle: 'Real concurrency sweeps: throughput, latency, queueing and the cache, measured',
  },
  '/laboratory': {
    title: 'Quantization and Optimization Laboratory',
    subtitle: 'What each precision and each inference optimization actually did on this machine',
  },
  '/evaluation': {
    title: 'Response Quality Evaluation',
    subtitle: 'Rule-scored answers across configurations, against latency and memory',
  },
}

function GatewayStatus() {
  const [status, setStatus] = useState<'checking' | 'online' | 'degraded' | 'offline'>('checking')

  useEffect(() => {
    let active = true
    const check = async () => {
      try {
        const response = await fetch('/ready')
        const body = (await response.json()) as { status?: string }
        if (!active) return
        if (response.ok) setStatus(body.status === 'ready' ? 'online' : 'degraded')
        else setStatus('degraded')
      } catch {
        if (active) setStatus('offline')
      }
    }
    void check()
    const timer = window.setInterval(check, 30000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const label =
    status === 'online'
      ? 'Gateway online'
      : status === 'degraded'
        ? 'Gateway degraded'
        : status === 'offline'
          ? 'Gateway unreachable'
          : 'Checking gateway'
  const dot = status === 'online' ? 'healthy' : status === 'degraded' ? 'degraded' : 'unavailable'

  return (
    <span className="flex items-center gap-2 rounded-full border border-line bg-ink-900 px-3 py-1 text-xs text-slate-400">
      <StatusDot status={dot} />
      {label}
    </span>
  )
}

export function Layout() {
  const { user, signOut } = useAuth()
  const location = useLocation()
  const meta = TITLES[location.pathname] ?? { title: 'InferScale', subtitle: '' }

  return (
    <div className="flex h-screen overflow-hidden">
      <aside className="flex w-60 shrink-0 flex-col border-r border-line bg-ink-900/60">
        <div className="flex items-center gap-2.5 px-4 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-mint font-mono text-sm font-bold text-ink-950">
            IS
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-slate-100">InferScale</div>
            <div className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              Inference gateway
            </div>
          </div>
        </div>

        <nav className="mt-2 space-y-0.5 px-2">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => `nav-item ${isActive ? 'nav-item-active' : ''}`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="mt-6 px-4 text-[10px] font-medium uppercase tracking-[0.14em] text-slate-600">
          Planned
        </div>
        <div className="mt-1 space-y-0.5 px-2">
          {UPCOMING.map(({ label, phase, icon: Icon }) => (
            <div
              key={label}
              className="flex cursor-default items-center gap-2.5 rounded-lg px-3 py-1.5 text-sm text-slate-600"
              title={`${label} arrives in ${phase}`}
            >
              <Icon className="h-4 w-4" />
              <span className="flex-1">{label}</span>
              <span className="rounded border border-line px-1 py-0.5 text-[9px] uppercase tracking-wide text-slate-600">
                {phase}
              </span>
            </div>
          ))}
        </div>

        <div className="mt-auto space-y-3 border-t border-line p-4">
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2 text-xs text-slate-400 hover:text-slate-200"
          >
            <IconExternal className="h-3.5 w-3.5" /> API documentation
          </a>
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span>Phase 5 · quantization lab</span>
          </div>
          <div className="flex items-center justify-between gap-2 rounded-lg border border-line bg-ink-850 px-2.5 py-2">
            <div className="min-w-0">
              <div className="truncate text-xs text-slate-300">{user?.email}</div>
              <div className="text-[10px] uppercase tracking-wide text-slate-600">
                {user?.role ?? 'user'}
              </div>
            </div>
            <button onClick={signOut} className="btn-ghost rounded-md p-1.5" title="Sign out">
              <IconLogout className="h-4 w-4" />
            </button>
          </div>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between gap-4 border-b border-line bg-ink-950/70 px-6 py-3.5 backdrop-blur">
          <div>
            <h1 className="text-[15px] font-semibold tracking-tight text-slate-100">{meta.title}</h1>
            <p className="text-xs text-slate-500">{meta.subtitle}</p>
          </div>
          <div className="flex items-center gap-3">
            <GatewayStatus />
          </div>
        </header>
        <main className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
