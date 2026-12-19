import type {
  BenchmarkOverview,
  EvaluationOverview,
  EvaluationRun,
  BenchmarkRun,
  CacheConfig,
  CacheEntryPage,
  CacheInvalidateResult,
  CacheStats,
  ChatRequestPayload,
  LabExperiment,
  LabInternals,
  LabOverview,
  Metrics,
  ModelInfo,
  Page,
  ProviderInfo,
  RequestRow,
  RouterInfo,
  RouterStats,
  RoutingDecision,
  SchedulerSnapshot,
  StreamMeta,
  StreamUsage,
  TokenResponse,
  Usage,
  User,
} from './types'

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? ''
const TOKEN_KEY = 'inferscale.access_token'

export function getToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token)
    else window.localStorage.removeItem(TOKEN_KEY)
  } catch {
    /* private mode: the session simply does not persist */
  }
}

export class ApiError extends Error {
  code: string
  status: number
  details: unknown
  requestId: string | null

  constructor(
    message: string,
    options: { code?: string; status?: number; details?: unknown; requestId?: string | null } = {},
  ) {
    super(message)
    this.name = 'ApiError'
    this.code = options.code ?? 'request_failed'
    this.status = options.status ?? 0
    this.details = options.details ?? null
    this.requestId = options.requestId ?? null
  }
}

function authHeaders(): Record<string, string> {
  const token = getToken()
  return token ? { Authorization: `Bearer ${token}` } : {}
}

async function parseError(response: Response): Promise<ApiError> {
  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    /* non-JSON error body */
  }
  const envelope = (
    body as {
      error?: { code?: string; message?: string; details?: unknown; request_id?: string }
    } | null
  )?.error
  return new ApiError(envelope?.message ?? `Request failed with HTTP ${response.status}`, {
    code: envelope?.code ?? 'request_failed',
    status: response.status,
    details: envelope?.details,
    requestId: envelope?.request_id ?? response.headers.get('X-Request-ID'),
  })
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      ...(init.body ? { 'Content-Type': 'application/json' } : {}),
      ...authHeaders(),
      ...(init.headers as Record<string, string> | undefined),
    },
  })
  if (!response.ok) throw await parseError(response)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export const api = {
  register: (body: { email: string; password: string; full_name?: string }) =>
    request<TokenResponse>('/api/v1/auth/register', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  login: (body: { email: string; password: string }) =>
    request<TokenResponse>('/api/v1/auth/login', { method: 'POST', body: JSON.stringify(body) }),
  me: () => request<User>('/api/v1/auth/me'),
  providers: () => request<ProviderInfo[]>('/api/v1/providers'),
  models: () => request<ModelInfo[]>('/api/v1/models'),
  metrics: () => request<Metrics>('/api/v1/metrics'),
  requests: (limit = 20, cache?: 'hit' | 'miss' | 'bypass') =>
    request<Page<RequestRow>>(
      `/api/v1/requests?limit=${limit}${cache ? `&cache=${cache}` : ''}`,
    ),
  cacheStats: () => request<CacheStats>('/api/v1/cache/stats'),
  cacheConfig: () => request<CacheConfig>('/api/v1/cache/config'),
  cacheEntries: (limit = 50) => request<CacheEntryPage>(`/api/v1/cache/entries?limit=${limit}`),
  invalidateCache: (body: { scope: 'all' | 'key' | 'conversation'; key?: string; conversation_id?: string }) =>
    request<CacheInvalidateResult>('/api/v1/cache/invalidate', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  routerInfo: () => request<RouterInfo>('/api/v1/router/info'),
  routerStats: () => request<RouterStats>('/api/v1/router/stats'),
  routerDecide: (body: {
    messages: { role: string; content: string }[]
    system_prompt?: string | null
    provider?: string | null
    model?: string | null
    max_tokens?: number
    priority?: 'interactive' | 'normal' | 'batch'
  }) =>
    request<RoutingDecision>('/api/v1/router/decide', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  benchmarkOverview: () => request<BenchmarkOverview>('/api/v1/benchmarks/overview'),
  labOverview: () => request<LabOverview>('/api/v1/lab/overview'),
  evaluationOverview: () => request<EvaluationOverview>('/api/v1/evaluation/overview'),
  evaluationRun: (id: string, configKey?: string) =>
    request<EvaluationRun>(
      `/api/v1/evaluation/runs/${id}${configKey ? `?config_key=${encodeURIComponent(configKey)}` : ''}`,
    ),
  deleteEvaluationRun: (id: string) =>
    request<void>(`/api/v1/evaluation/runs/${id}`, { method: 'DELETE' }),
  labInternals: () => request<LabInternals>('/api/v1/lab/internals'),
  labExperiment: (id: string) => request<LabExperiment>(`/api/v1/lab/experiments/${id}`),
  deleteLabExperiment: (id: string) =>
    request<void>(`/api/v1/lab/experiments/${id}`, { method: 'DELETE' }),
  benchmarkRun: (runId: string) => request<BenchmarkRun>(`/api/v1/benchmarks/runs/${runId}`),
  deleteBenchmarkRun: (runId: string) =>
    request<void>(`/api/v1/benchmarks/runs/${runId}`, { method: 'DELETE' }),
  benchmarkCsvUrl: (runId: string) => `${BASE}/api/v1/benchmarks/runs/${runId}/csv`,
  scheduler: () => request<SchedulerSnapshot>('/api/v1/scheduler'),
  schedulerQueue: () =>
    request<{
      enabled: boolean
      queue: SchedulerSnapshot['queue']
      queue_depth: number
      limits: SchedulerSnapshot['limits']
      counters: Record<string, number>
    }>('/api/v1/scheduler/queue'),
  cancel: (requestId: string) =>
    request<{ request_id: string; status: string; cancelled: boolean; detail: string | null }>(
      `/api/v1/requests/${requestId}/cancel`,
      { method: 'POST' },
    ),
}

export interface StreamHandlers {
  onOpen?: (requestId: string) => void
  onMeta?: (meta: StreamMeta) => void
  onDelta?: (text: string) => void
  onUsage?: (usage: StreamUsage) => void
  onDone?: (payload: {
    request_id: string
    finish_reason: string
    conversation_id: string | null
  }) => void
  onCancelled?: (payload: {
    request_id: string
    content: string
    usage: Usage
    latency_ms: number
    ttft_ms: number | null
    tokens_per_second: number | null
  }) => void
  onError?: (error: ApiError) => void
}

interface ParsedEvent {
  event: string
  data: Record<string, unknown>
}

function parseBlock(block: string): ParsedEvent | null {
  let event = 'message'
  const dataLines: string[] = []
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
  }
  if (dataLines.length === 0) return null
  try {
    return { event, data: JSON.parse(dataLines.join('\n')) as Record<string, unknown> }
  } catch {
    return null
  }
}

function dispatch(parsed: ParsedEvent, handlers: StreamHandlers): void {
  switch (parsed.event) {
    case 'meta':
      handlers.onMeta?.(parsed.data as unknown as StreamMeta)
      break
    case 'delta':
      handlers.onDelta?.((parsed.data as { text?: string }).text ?? '')
      break
    case 'usage':
      handlers.onUsage?.(parsed.data as unknown as StreamUsage)
      break
    case 'done':
      handlers.onDone?.(
        parsed.data as unknown as {
          request_id: string
          finish_reason: string
          conversation_id: string | null
        },
      )
      break
    case 'cancelled':
      handlers.onCancelled?.(
        parsed.data as unknown as {
          request_id: string
          content: string
          usage: Usage
          latency_ms: number
          ttft_ms: number | null
          tokens_per_second: number | null
        },
      )
      break
    case 'error': {
      const error = (
        parsed.data as {
          error?: { code?: string; message?: string; details?: unknown; request_id?: string }
        }
      ).error
      handlers.onError?.(
        new ApiError(error?.message ?? 'Streaming failed', {
          code: error?.code,
          details: error?.details,
          requestId: error?.request_id,
        }),
      )
      break
    }
    default:
      break
  }
}

/** POST a chat request and consume the SSE stream. Resolves when the stream ends. */
export async function streamChat(
  payload: ChatRequestPayload,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${BASE}/api/v1/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...authHeaders(),
    },
    body: JSON.stringify(payload),
    signal,
  })
  if (!response.ok) {
    const error = await parseError(response)
    handlers.onError?.(error)
    throw error
  }
  const headerRequestId = response.headers.get('X-Request-ID')
  if (headerRequestId) handlers.onOpen?.(headerRequestId)
  if (!response.body) {
    const error = new ApiError('This browser cannot read a streaming response', {
      code: 'stream_unsupported',
    })
    handlers.onError?.(error)
    throw error
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      const parsed = parseBlock(block)
      if (parsed) dispatch(parsed, handlers)
      boundary = buffer.indexOf('\n\n')
    }
  }
  const tail = parseBlock(buffer)
  if (tail) dispatch(tail, handlers)
}
