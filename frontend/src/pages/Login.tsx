import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { IconBolt, IconCpu, IconShield, IconTerminal } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { ApiError } from '../lib/api'
import { useAuth } from '../lib/auth'

const FEATURES = [
  {
    icon: IconCpu,
    title: 'Local inference, no API key',
    body: 'Runs a quantized open-weight model on CPU through Ollama or llama.cpp. Simulation mode is labelled, never disguised.',
  },
  {
    icon: IconTerminal,
    title: 'Streaming you can cancel',
    body: 'Server-Sent Events with a real cancellation path: the provider stops generating, not just the browser.',
  },
  {
    icon: IconShield,
    title: 'Measured, not invented',
    body: 'Token counts, time to first token and latency come from the request itself. No benchmark numbers are fabricated.',
  },
]

export function Login() {
  const { user, signIn, signUp } = useAuth()
  const navigate = useNavigate()
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [fullName, setFullName] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (user) navigate('/', { replace: true })
  }, [user, navigate])

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      if (mode === 'login') await signIn(email, password)
      else await signUp(email, password, fullName)
      navigate('/', { replace: true })
    } catch (err) {
      const apiError = err as ApiError
      const details = Array.isArray(apiError.details)
        ? (apiError.details as Array<{ field: string; message: string }>)
        : []
      setError(`${apiError.message}${details.length ? ` (${details[0].message})` : ''}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid min-h-screen lg:grid-cols-[1.1fr_1fr]">
      <div className="hidden flex-col justify-between border-r border-line bg-ink-900/40 p-10 lg:flex">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-mint font-mono text-sm font-bold text-ink-950">
            IS
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-slate-100">InferScale</div>
            <div className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              LLM inference gateway
            </div>
          </div>
        </div>

        <div className="max-w-lg">
          <h2 className="text-3xl font-semibold leading-tight tracking-tight text-slate-100">
            One gateway in front of every model you serve.
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            InferScale routes a request to a provider, streams the answer, and records what
            actually happened: tokens, time to first token, latency, and whether a real model ran.
          </p>
          <div className="mt-8 space-y-5">
            {FEATURES.map(({ icon: Icon, title, body }) => (
              <div key={title} className="flex gap-3">
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line bg-ink-850 text-accent">
                  <Icon className="h-4 w-4" />
                </div>
                <div>
                  <div className="text-sm font-medium text-slate-200">{title}</div>
                  <div className="mt-0.5 text-xs leading-relaxed text-slate-500">{body}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-600">
          <IconBolt className="h-3.5 w-3.5" />
          Phase 1 of the InferScale build: gateway, providers, streaming, dashboard.
        </div>
      </div>

      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="mb-6 lg:hidden">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-mint font-mono text-xs font-bold text-ink-950">
                IS
              </div>
              <span className="text-sm font-semibold text-slate-100">InferScale</span>
            </div>
          </div>

          <div className="card p-6">
            <div className="mb-5 flex rounded-lg border border-line bg-ink-850 p-1">
              {(['login', 'register'] as const).map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => {
                    setMode(option)
                    setError(null)
                  }}
                  className={`flex-1 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    mode === option
                      ? 'bg-ink-700 text-slate-100'
                      : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  {option === 'login' ? 'Sign in' : 'Create account'}
                </button>
              ))}
            </div>

            <h1 className="text-lg font-semibold tracking-tight text-slate-100">
              {mode === 'login' ? 'Welcome back' : 'Create your account'}
            </h1>
            <p className="mt-1 text-xs text-slate-500">
              {mode === 'login'
                ? 'Use the credentials you registered on this gateway.'
                : 'Accounts are stored in the gateway database. No email is sent.'}
            </p>

            <form onSubmit={submit} className="mt-5 space-y-4">
              {mode === 'register' && (
                <div>
                  <label className="label" htmlFor="fullName">
                    Name
                  </label>
                  <input
                    id="fullName"
                    className="input"
                    value={fullName}
                    onChange={(event) => setFullName(event.target.value)}
                    placeholder="Your name"
                    autoComplete="name"
                  />
                </div>
              )}
              <div>
                <label className="label" htmlFor="email">
                  Email
                </label>
                <input
                  id="email"
                  type="email"
                  required
                  className="input"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="you@example.com"
                  autoComplete="email"
                />
              </div>
              <div>
                <label className="label" htmlFor="password">
                  Password
                </label>
                <input
                  id="password"
                  type="password"
                  required
                  minLength={mode === 'register' ? 8 : 1}
                  className="input"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder={mode === 'register' ? 'At least 8 characters' : '••••••••'}
                  autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
                />
              </div>

              {error && (
                <div className="rounded-lg border border-rose/30 bg-rose/10 px-3 py-2 text-xs text-rose">
                  {error}
                </div>
              )}

              <button type="submit" className="btn btn-primary w-full" disabled={busy}>
                {busy && <Spinner className="border-ink-950/40 border-t-transparent" />}
                {mode === 'login' ? 'Sign in' : 'Create account'}
              </button>
            </form>
          </div>

          <p className="mt-4 text-center text-[11px] leading-relaxed text-slate-600">
            The gateway never ships a default password. Register the first account here.
          </p>
        </div>
      </div>
    </div>
  )
}
