import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { SimBadge, StatusDot } from '../components/Badges'
import { IconPlus, IconSend, IconStop } from '../components/Icons'
import { Spinner } from '../components/Spinner'
import { ApiError, api, streamChat } from '../lib/api'
import { formatMs, formatNumber } from '../lib/format'
import type { ChatMessage, ModelInfo, ProviderInfo, ResponseMeta, StreamMeta } from '../lib/types'

interface ChatEntry {
  id: string
  role: 'user' | 'assistant'
  content: string
  meta?: ResponseMeta
  error?: string
  pending?: boolean
}

const emptyMeta = (): ResponseMeta => ({
  requestId: '',
  provider: '',
  providerLabel: '',
  model: '',
  simulated: false,
  fallbackFrom: null,
  conversationId: null,
  ttftMs: null,
  latencyMs: null,
  tokensPerSecond: null,
  usage: null,
  finishReason: null,
  cancelled: false,
  cache: null,
})

export function Playground() {
  const [providers, setProviders] = useState<ProviderInfo[]>([])
  const [models, setModels] = useState<ModelInfo[]>([])
  const [entries, setEntries] = useState<ChatEntry[]>([])
  const [input, setInput] = useState('')
  const [provider, setProvider] = useState('auto')
  const [model, setModel] = useState('')
  const [temperature, setTemperature] = useState(0.7)
  const [topP, setTopP] = useState(0.95)
  const [maxTokens, setMaxTokens] = useState(256)
  const [systemPrompt, setSystemPrompt] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [requestId, setRequestId] = useState<string | null>(null)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [banner, setBanner] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState(false)

  const controllerRef = useRef<AbortController | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    Promise.all([api.providers(), api.models()])
      .then(([providerList, modelList]) => {
        setProviders(providerList)
        setModels(modelList)
      })
      .catch((err: ApiError) => setBanner(err.message))
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [entries])

  const selectedProvider = providers.find((item) => item.name === provider)
  const modelOptions = useMemo(
    () => (provider === 'auto' ? models : models.filter((item) => item.provider === provider)),
    [models, provider],
  )

  const patchEntry = useCallback((id: string, patch: Partial<ChatEntry>) => {
    setEntries((prev) => prev.map((entry) => (entry.id === id ? { ...entry, ...patch } : entry)))
  }, [])

  const resetConversation = () => {
    if (streaming) return
    setEntries([])
    setConversationId(null)
    setBanner(null)
  }

  const send = async () => {
    const text = input.trim()
    if (!text || streaming) return

    const history: ChatMessage[] = entries
      .filter((entry) => !entry.error && entry.content.trim().length > 0)
      .slice(-20)
      .map((entry) => ({ role: entry.role, content: entry.content }))
    history.push({ role: 'user', content: text })

    const assistantId = crypto.randomUUID()
    const userEntry: ChatEntry = { id: crypto.randomUUID(), role: 'user', content: text }
    const assistantEntry: ChatEntry = {
      id: assistantId,
      role: 'assistant',
      content: '',
      pending: true,
      meta: emptyMeta(),
    }
    setEntries((prev) => [...prev, userEntry, assistantEntry])
    setInput('')
    setBanner(null)
    setStreaming(true)

    const controller = new AbortController()
    controllerRef.current = controller
    const meta = emptyMeta()
    let content = ''
    let resolvedConversation = conversationId

    try {
      await streamChat(
        {
          messages: history,
          provider: provider === 'auto' ? undefined : provider,
          model: model || undefined,
          temperature,
          top_p: topP,
          max_tokens: maxTokens,
          conversation_id: conversationId,
          system_prompt: systemPrompt.trim() || undefined,
        },
        {
          onOpen: (id) => {
            meta.requestId = id
            setRequestId(id)
            patchEntry(assistantId, { meta: { ...meta } })
          },
          onMeta: (incoming: StreamMeta) => {
            meta.requestId = incoming.request_id
            meta.provider = incoming.provider
            meta.providerLabel = incoming.provider_label
            meta.model = incoming.model
            meta.simulated = incoming.simulated
            meta.fallbackFrom = incoming.fallback_from
            meta.conversationId = incoming.conversation_id
            meta.cache = incoming.cache ?? null
            resolvedConversation = incoming.conversation_id ?? resolvedConversation
            patchEntry(assistantId, { meta: { ...meta } })
          },
          onDelta: (delta) => {
            content += delta
            patchEntry(assistantId, { content, pending: true })
          },
          onUsage: (usage) => {
            meta.usage = usage.usage
            meta.latencyMs = usage.latency_ms
            meta.ttftMs = usage.ttft_ms
            meta.tokensPerSecond = usage.tokens_per_second
            patchEntry(assistantId, { meta: { ...meta } })
          },
          onDone: (done) => {
            meta.finishReason = done.finish_reason
            meta.conversationId = done.conversation_id ?? resolvedConversation
            patchEntry(assistantId, { meta: { ...meta }, pending: false })
          },
          onCancelled: (cancelled) => {
            meta.cancelled = true
            meta.finishReason = 'cancelled'
            meta.usage = cancelled.usage
            meta.latencyMs = cancelled.latency_ms
            meta.ttftMs = cancelled.ttft_ms
            meta.tokensPerSecond = cancelled.tokens_per_second
            content = cancelled.content || content
            patchEntry(assistantId, { content, meta: { ...meta }, pending: false })
          },
          onError: (error) => {
            patchEntry(assistantId, {
              pending: false,
              error: `${error.message}${error.code ? ` (${error.code})` : ''}`,
              meta: { ...meta },
            })
          },
        },
        controller.signal,
      )
    } catch (error) {
      const apiError = error as ApiError
      if (apiError.name !== 'AbortError') {
        patchEntry(assistantId, {
          pending: false,
          error: apiError.message || 'The stream failed before any content arrived.',
          meta: { ...meta },
        })
      }
    } finally {
      setStreaming(false)
      setRequestId(null)
      setCancelling(false)
      controllerRef.current = null
      if (resolvedConversation) setConversationId(resolvedConversation)
      patchEntry(assistantId, { pending: false })
    }
  }

  const cancel = async () => {
    if (!requestId || cancelling) return
    setCancelling(true)
    try {
      await api.cancel(requestId)
    } catch (error) {
      setBanner((error as ApiError).message)
      controllerRef.current?.abort()
    }
  }

  const lastAssistant = [...entries].reverse().find((entry) => entry.role === 'assistant')

  return (
    <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1fr_320px]">
      <div className="card flex min-h-0 flex-col">
        <div className="card-header">
          <div className="flex items-center gap-2">
            <span className="card-title">Chat</span>
            {conversationId && (
              <span className="font-mono text-[10px] text-slate-600">
                {conversationId.slice(0, 16)}
              </span>
            )}
          </div>
          <button
            className="btn btn-ghost px-2 py-1 text-xs"
            onClick={resetConversation}
            disabled={streaming}
          >
            <IconPlus className="h-3.5 w-3.5" /> New conversation
          </button>
        </div>

        {(banner || (selectedProvider?.simulated && entries.length === 0)) && (
          <div className="border-b border-line bg-amber/[0.05] px-5 py-2 text-[11px] text-amber/90">
            {banner ??
              'Simulation mode selected: responses are templated and labelled, no model runs.'}
          </div>
        )}

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-5">
          {entries.length === 0 && (
            <div className="mx-auto mt-10 max-w-md text-center">
              <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-ink-850 text-accent">
                <IconSend className="h-4 w-4" />
              </div>
              <h2 className="mt-3 text-sm font-medium text-slate-200">
                Send a prompt to the gateway
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                The response streams token by token. Every answer shows which provider ran, whether
                it was simulated, and the measured latency and token counts.
              </p>
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                {[
                  'Explain KV cache in two sentences.',
                  'Write a Python function that reverses a linked list.',
                  'What is the difference between prefill and decoding?',
                ].map((example) => (
                  <button
                    key={example}
                    className="rounded-full border border-line bg-ink-850 px-3 py-1.5 text-[11px] text-slate-400 hover:border-ink-600 hover:text-slate-200"
                    onClick={() => setInput(example)}
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
          )}

          {entries.map((entry) => (
            <div
              key={entry.id}
              className={`fade-up flex ${entry.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`flex max-w-[85%] flex-col gap-1.5 ${
                  entry.role === 'user' ? 'items-end' : 'items-start'
                }`}
              >
                <div
                  className={`whitespace-pre-wrap rounded-xl px-4 py-2.5 text-sm leading-relaxed ${
                    entry.role === 'user'
                      ? 'border border-accent/20 bg-accent/10 text-slate-100'
                      : 'border border-line bg-ink-850 text-slate-200'
                  }`}
                >
                  {entry.content ||
                    (entry.pending ? <span className="text-slate-500">Thinking…</span> : '')}
                  {entry.pending && entry.content && (
                    <span className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-accent align-middle" />
                  )}
                </div>

                {entry.error && (
                  <div className="rounded-lg border border-rose/30 bg-rose/10 px-3 py-2 text-[11px] text-rose">
                    {entry.error}
                  </div>
                )}

                {entry.role === 'assistant' && entry.meta?.provider && (
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-1 text-[10px] text-slate-500">
                    <span className="flex items-center gap-1 text-slate-400">
                      <StatusDot status={entry.meta.cancelled ? 'degraded' : 'healthy'} />
                      {entry.meta.provider} · <span className="font-mono">{entry.meta.model}</span>
                    </span>
                    <SimBadge simulated={entry.meta.simulated} small />
                    {entry.meta.cache?.hit && (
                      <span
                        className="badge badge-live"
                        title={
                          entry.meta.cache.kind === 'semantic'
                            ? `Semantic cache hit at similarity ${entry.meta.cache.similarity?.toFixed(3)}`
                            : 'Exact cache hit: identical request already answered'
                        }
                      >
                        {entry.meta.cache.kind === 'semantic'
                          ? `semantic ${(entry.meta.cache.similarity ?? 0).toFixed(3)}`
                          : 'cache hit'}
                      </span>
                    )}
                    {entry.meta.cache && !entry.meta.cache.hit && entry.meta.cache.bypass_reason && (
                      <span
                        className="badge badge-muted"
                        title="The reuse guards kept this request out of the cache"
                      >
                        no cache · {entry.meta.cache.bypass_reason}
                      </span>
                    )}
                    {entry.meta.fallbackFrom && (
                      <span className="text-amber/80">fallback from {entry.meta.fallbackFrom}</span>
                    )}
                    <span>TTFT {formatMs(entry.meta.ttftMs)}</span>
                    <span>total {formatMs(entry.meta.latencyMs)}</span>
                    {entry.meta.usage && (
                      <span>
                        {entry.meta.usage.prompt_tokens} in / {entry.meta.usage.completion_tokens}{' '}
                        out{entry.meta.usage.estimated ? ' (est.)' : ''}
                      </span>
                    )}
                    {entry.meta.tokensPerSecond !== null && (
                      <span>{formatNumber(entry.meta.tokensPerSecond, 1)} tok/s</span>
                    )}
                    {entry.meta.cancelled && <span className="text-rose">cancelled</span>}
                    {entry.meta.requestId && (
                      <span className="font-mono text-slate-600">
                        {entry.meta.requestId.slice(0, 16)}
                      </span>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="border-t border-line p-3">
          <div className="rounded-xl border border-line bg-ink-850 p-2 focus-within:border-accent/40">
            <textarea
              className="max-h-40 min-h-[52px] w-full resize-none bg-transparent px-2 py-1.5 text-sm text-slate-100 placeholder:text-slate-600 focus:outline-none"
              placeholder="Ask the model anything…  (Enter to send, Shift+Enter for a new line)"
              value={input}
              rows={2}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  void send()
                }
              }}
              disabled={streaming}
            />
            <div className="flex items-center justify-between px-1 pb-0.5">
              <span className="text-[10px] text-slate-600">
                {provider === 'auto' ? 'Automatic provider selection' : provider}
                {model ? ` · ${model}` : ''} · max {maxTokens} tokens
              </span>
              <div className="flex items-center gap-2">
                {streaming ? (
                  <button
                    className="btn btn-danger px-3 py-1.5 text-xs"
                    onClick={() => void cancel()}
                    disabled={cancelling}
                  >
                    {cancelling ? (
                      <Spinner className="border-rose/40 border-t-transparent" />
                    ) : (
                      <IconStop className="h-3.5 w-3.5" />
                    )}
                    Cancel
                  </button>
                ) : (
                  <button
                    className="btn btn-primary px-3 py-1.5 text-xs"
                    onClick={() => void send()}
                    disabled={!input.trim()}
                  >
                    <IconSend className="h-3.5 w-3.5" /> Send
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="min-h-0 space-y-4 overflow-y-auto">
        <div className="card">
          <div className="card-header">
            <span className="card-title">Routing</span>
          </div>
          <div className="space-y-3 px-4 py-4">
            <div>
              <label className="label" htmlFor="provider">
                Provider
              </label>
              <select
                id="provider"
                className="input"
                value={provider}
                onChange={(event) => {
                  setProvider(event.target.value)
                  setModel('')
                }}
              >
                <option value="auto">Auto (first healthy in chain)</option>
                {providers.map((item) => (
                  <option key={item.name} value={item.name}>
                    {item.label} · {item.health.status}
                    {item.simulated ? ' (simulation)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="label" htmlFor="model">
                Model
              </label>
              <select
                id="model"
                className="input"
                value={model}
                onChange={(event) => setModel(event.target.value)}
              >
                <option value="">Provider default</option>
                {modelOptions.map((item) => (
                  <option key={`${item.provider}:${item.id}`} value={item.id}>
                    {item.id}
                  </option>
                ))}
              </select>
              {modelOptions.length === 0 && (
                <p className="mt-1 text-[10px] text-slate-600">
                  No models reported. Start Ollama or point LLAMACPP_MODEL_PATH at a GGUF file.
                </p>
              )}
            </div>

            <div className="flex items-center justify-between rounded-lg border border-line bg-ink-850 px-2.5 py-2">
              <span className="flex items-center gap-1.5 text-[11px] text-slate-400">
                {selectedProvider ? (
                  <>
                    <StatusDot status={selectedProvider.health.status} />
                    {selectedProvider.health.status}
                  </>
                ) : (
                  <>
                    <span className="h-2 w-2 rounded-full bg-accent/70" />
                    first healthy provider
                  </>
                )}
              </span>
              {selectedProvider?.simulated && <SimBadge simulated />}
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <span className="card-title">Generation</span>
          </div>
          <div className="space-y-4 px-4 py-4">
            <div>
              <div className="flex items-center justify-between">
                <label className="label mb-0" htmlFor="temperature">
                  Temperature
                </label>
                <span className="font-mono text-[11px] text-slate-400">
                  {temperature.toFixed(2)}
                </span>
              </div>
              <input
                id="temperature"
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                onChange={(event) => setTemperature(Number(event.target.value))}
                className="mt-2 w-full accent-sky-400"
              />
            </div>
            <div>
              <div className="flex items-center justify-between">
                <label className="label mb-0" htmlFor="topP">
                  Top-p
                </label>
                <span className="font-mono text-[11px] text-slate-400">{topP.toFixed(2)}</span>
              </div>
              <input
                id="topP"
                type="range"
                min={0.05}
                max={1}
                step={0.05}
                value={topP}
                onChange={(event) => setTopP(Number(event.target.value))}
                className="mt-2 w-full accent-sky-400"
              />
            </div>
            <div>
              <label className="label" htmlFor="maxTokens">
                Max output tokens
              </label>
              <input
                id="maxTokens"
                type="number"
                min={1}
                max={4096}
                className="input font-mono"
                value={maxTokens}
                onChange={(event) => setMaxTokens(Math.max(1, Number(event.target.value) || 1))}
              />
              <p className="mt-1 text-[10px] text-slate-600">
                The gateway also enforces its own MAX_OUTPUT_TOKENS ceiling.
              </p>
            </div>
            <div>
              <label className="label" htmlFor="systemPrompt">
                System prompt
              </label>
              <textarea
                id="systemPrompt"
                className="input min-h-[64px] resize-y text-xs"
                placeholder="Optional. Prepended to the conversation."
                value={systemPrompt}
                onChange={(event) => setSystemPrompt(event.target.value)}
              />
            </div>
          </div>
        </div>

        {lastAssistant?.meta?.usage && (
          <div className="card">
            <div className="card-header">
              <span className="card-title">Last response</span>
              <SimBadge simulated={lastAssistant.meta.simulated} />
            </div>
            <dl className="grid grid-cols-2 gap-x-3 gap-y-2 px-4 py-4 text-[11px]">
              {[
                ['Provider', lastAssistant.meta.provider],
                ['Model', lastAssistant.meta.model],
                ['TTFT', formatMs(lastAssistant.meta.ttftMs)],
                ['Latency', formatMs(lastAssistant.meta.latencyMs)],
                ['Prompt tokens', String(lastAssistant.meta.usage.prompt_tokens)],
                ['Completion tokens', String(lastAssistant.meta.usage.completion_tokens)],
                ['Tokens / s', formatNumber(lastAssistant.meta.tokensPerSecond, 1)],
                ['Finish', lastAssistant.meta.finishReason ?? '—'],
              ].map(([label, value]) => (
                <div key={label}>
                  <dt className="text-[10px] uppercase tracking-wide text-slate-600">{label}</dt>
                  <dd className="truncate font-mono text-slate-300" title={value}>
                    {value}
                  </dd>
                </div>
              ))}
            </dl>
            {lastAssistant.meta.usage.estimated && (
              <p className="px-4 pb-3 text-[10px] leading-relaxed text-slate-600">
                Token counts marked estimated come from the gateway, not the provider.
              </p>
            )}
          </div>
        )}

        <div className="rounded-lg border border-line bg-ink-900/50 px-4 py-3 text-[10px] leading-relaxed text-slate-600">
          Cancellation stops the provider, not just the browser: the server sets a cancel flag the
          generation loop checks between tokens, then records the request as cancelled.
        </div>
      </div>
    </div>
  )
}
