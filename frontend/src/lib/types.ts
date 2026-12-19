export type Role = 'system' | 'user' | 'assistant'

export interface User {
  id: string
  email: string
  full_name: string | null
  role: string
  created_at: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  expires_at: string
  user: User
}

export interface ModelInfo {
  id: string
  label: string
  provider: string
  simulated: boolean
  parameter_count: string | null
  quantization: string | null
  context_length: number | null
  description: string | null
}

export interface ProviderHealth {
  provider: string
  status: 'healthy' | 'degraded' | 'unavailable'
  simulated: boolean
  latency_ms: number | null
  detail: string | null
  models_available: number | null
  checked_at: string
}

export interface ProviderInfo {
  name: string
  label: string
  simulated: boolean
  models: ModelInfo[]
  health: ProviderHealth
}

export interface Usage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  estimated: boolean
}

export interface CacheInfo {
  hit: boolean
  kind: 'exact' | 'semantic' | null
  cacheable: boolean
  exact: string | null
  semantic: string | null
  semantic_reason: string | null
  bypass_reason: string | null
  bypass_reasons: string[]
  similarity: number | null
  threshold: number | null
  lookup_ms: number | null
  key: string | null
  scope: string | null
  saved_prompt_tokens: number
  saved_completion_tokens: number
  age_seconds: number | null
  ttl_remaining_seconds: number | null
  validation: Record<string, unknown> | null
}

export interface CacheConfig {
  enabled: boolean
  key_version: string
  share_across_users: boolean
  exact: {
    enabled: boolean
    backend: string
    ttl_seconds: number
    entries: number | null
  }
  semantic: {
    enabled: boolean
    backend: string
    threshold: number
    ttl_seconds: number
    candidates: number
    min_token_overlap: number
    multi_turn: boolean
    points: number
    store: Record<string, unknown> | null
  }
  embedder: {
    backend: string
    model: string
    dim: number
    device: string
    loaded: boolean
    load_ms: number | null
    is_fallback: boolean
    fallback_reason?: string
  }
  stats_backend: string
}

export interface CacheStats {
  enabled: boolean
  exact_hits: number
  semantic_hits: number
  hits: number
  misses: number
  lookups: number
  bypasses: number
  hit_rate: number
  coverage: number
  stores: { exact: number; semantic: number }
  invalidations: number
  entries_invalidated: number
  guard_rejections: number
  avg_semantic_similarity: number | null
  latency_saved_ms: number
  avg_lookup_ms: number | null
  bypass_reasons: Record<string, number>
  guard_rejection_reasons: Record<string, number>
  backend: string
  generated_at: number
  status: CacheConfig
}

export interface CacheEntryRow {
  key: string
  kind: string
  scope: string
  query: string
  response_preview: string
  response_chars: number
  model: string
  provider: string
  simulated: boolean
  finish_reason: string
  usage: Usage
  latency_ms: number | null
  created_at: number
  expires_at: number
  ttl_remaining_seconds: number
  age_seconds: number
  conversation_id: string | null
  turn_depth: number
  hits: number
}

export interface CacheEntryPage {
  items: CacheEntryRow[]
  total: number
}

export interface CacheInvalidateResult {
  scope: string
  exact_deleted: number
  semantic_deleted: number
  entries_invalidated: number
}

export interface RequestRow {
  id: string
  provider: string
  model: string
  simulated: boolean
  status: string
  streamed: boolean
  prompt_tokens: number
  completion_tokens: number
  usage_estimated: boolean
  latency_ms: number | null
  ttft_ms: number | null
  tokens_per_second: number | null
  finish_reason: string | null
  error_code: string | null
  conversation_id: string | null
  created_at: string
  completed_at: string | null
  cache_hit: boolean
  cache_kind: string | null
  cache_similarity: number | null
  cache_key: string | null
  cache_bypass_reason: string | null
  saved_prompt_tokens: number
  saved_completion_tokens: number
}

export interface Page<T> {
  items: T[]
  total: number
  limit: number
  offset: number
}

export interface ProviderUsage {
  provider: string
  model: string
  status: string
  simulated: boolean
  count: number
}

export interface Metrics {
  generated_at: string
  requests_total: number
  requests_completed: number
  requests_failed: number
  requests_cancelled: number
  requests_simulated: number
  active_requests: number
  avg_latency_ms: number | null
  p50_latency_ms: number | null
  p95_latency_ms: number | null
  p99_latency_ms: number | null
  avg_ttft_ms: number | null
  tokens_prompt_total: number
  tokens_completion_total: number
  tokens_per_second: number | null
  by_provider: ProviderUsage[]
  cache: {
    exact_hits: number
    semantic_hits: number
    misses: number
    hit_rate: number
    enabled: boolean
    bypasses: number
    latency_saved_ms: number
    backend: string | null
  }
  active: Array<{
    request_id: string
    user_id: string
    provider: string
    model: string
    simulated: boolean
    status: string
    age_ms: number
    ttft_ms: number | null
  }>
  scheduler: {
    queue_depth: number
    max_concurrency: number | null
    queued: number
    note: string
  }
}

export interface ChatMessage {
  role: Role
  content: string
}

export interface StreamMeta {
  request_id: string
  provider: string
  provider_label: string
  model: string
  simulated: boolean
  fallback_from: string | null
  conversation_id: string | null
  created_at: string
  temperature: number
  top_p: number
  max_tokens: number
  prompt_tokens_estimated: number
  cache?: CacheInfo | null
  cached?: boolean
}

export interface StreamUsage {
  request_id: string
  usage: Usage
  latency_ms: number
  ttft_ms: number | null
  tokens_per_second: number | null
}

export interface ResponseMeta {
  requestId: string
  provider: string
  providerLabel: string
  model: string
  simulated: boolean
  fallbackFrom: string | null
  conversationId: string | null
  ttftMs: number | null
  latencyMs: number | null
  tokensPerSecond: number | null
  usage: Usage | null
  finishReason: string | null
  cancelled: boolean
  cache: CacheInfo | null
}

export interface ContextDocument {
  id?: string | null
  title?: string | null
  content: string
}

export interface ChatRequestPayload {
  messages: ChatMessage[]
  provider?: string
  model?: string
  temperature: number
  top_p: number
  max_tokens: number
  conversation_id?: string | null
  system_prompt?: string | null
  context?: ContextDocument[] | null
  cache?: boolean | null
}

// --- Phase 3: routing and scheduling ---------------------------------

export interface ComplexityPrediction {
  label: 'simple' | 'moderate' | 'complex'
  confidence: number
  probabilities: Record<string, number>
  mode: 'model' | 'model-tabular' | 'heuristic'
  model: string
  artifact: string | null
  embedding_used: boolean
  fallback_reason: string | null
  explanation: string
  features: Record<string, unknown>
}

export interface LatencyPrediction {
  total_ms: number
  ttft_ms: number
  tokens_per_second: number | null
  basis: 'measured-regression' | 'heuristic'
  model: string
  inputs: Record<string, unknown>
  metrics: { mae_ms?: number | null; rmse_ms?: number | null; r2?: number | null }
  caveat: string
}

export interface CandidatePlan {
  provider: string
  model: string
  simulated: boolean
  tier: string
  params_billions: number | null
  architecture: {
    layers: number
    kv_heads: number
    head_dim: number
    dtype_bytes: number
    params_billions: number | null
    context_length: number | null
    source: string
    allocates_kv: boolean
  }
  kv_cache_bytes: number
  kv_cache_mb: number
  estimated_total_ms: number
  estimated_ttft_ms: number
  latency_basis: string
  fits_resources: boolean
  score: number
  notes: string[]
}

export interface RoutingDecision {
  enabled: boolean
  mode: string
  policy: string
  pinned: boolean
  complexity: ComplexityPrediction
  target_tier: string
  chosen: CandidatePlan
  alternatives: CandidatePlan[]
  latency: LatencyPrediction
  explanation: string[]
  input_tokens: number
  output_tokens_budget: number
  kv_cache_bytes: number
  cache_status: string
  concurrency: number
  queue_length: number
  features: Record<string, unknown>
}

export interface RouterInfo {
  enabled: boolean
  policy: string
  classifier: {
    ready: boolean
    mode: string
    model: string | null
    trained_at: string | null
    label_source: string
    embedding_dim: number | null
    load_error: string | null
    metrics: ClassifierMetrics | null
  } | null
  latency_predictor: {
    ready: boolean
    mode: string
    model: string | null
    trained_at: string | null
    training_rows: number | null
    measured_on: string | null
    metrics: PredictorMetrics | null
  } | null
  label_source: string
  models: ModelInfo[]
  tiers: Record<string, string>
  artifact_dir: string
}

export interface ClassifierMetrics {
  accuracy: number
  macro_f1: number
  weighted_f1: number
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>
  confusion_matrix: number[][]
  n: number
}

export interface PredictorMetrics {
  mae: number
  rmse: number
  r2: number
  mape_percent: number
  n: number
}

export interface RouterStats {
  complexity: Record<string, number>
  routing_mode: Record<string, number>
  admission: Record<string, number>
  models: { model: string; requests: number }[]
  queue_wait_ms: { count: number; average: number | null; max: number | null }
  classifier_metrics: ClassifierMetrics | null
  classifier_hand_labelled: {
    n: number
    accuracy: number | null
    macro_f1: number | null
    caveat: string
  } | null
  predictor_metrics: PredictorMetrics | null
  recent: {
    request_id: string
    created_at: string | null
    model: string
    complexity: string
    confidence: number
    routing_mode: string
    queue_wait_ms: number | null
    latency_ms: number | null
    status: string
  }[]
}

export interface SchedulerLimits {
  max_concurrency: number
  max_queue: number
  max_kv_bytes: number
  token_budget_per_window: number
  token_budget_window_seconds: number
  max_concurrent_per_user: number
  queue_timeout_seconds: number
}

export interface ActiveSlot {
  request_id: string
  user_id: string
  model: string
  provider: string
  priority: string
  decision: string
  queued_ms: number
  running_ms: number
  kv_cache_bytes: number
  kv_cache_mb: number
  estimated_total_ms: number
  cancelling: boolean
  admitted_at: string
  reasons: string[]
}

export interface QueuedSlot {
  position: number
  request_id: string
  user_id: string
  model: string
  provider: string
  priority: string
  waited_ms: number
  expires_in_ms: number
  kv_cache_bytes: number
  estimated_total_ms: number
}

export interface SchedulerSnapshot {
  enabled: boolean
  active: ActiveSlot[]
  queue: QueuedSlot[]
  active_count: number
  queue_depth: number
  tokens_in_window: number
  limits: SchedulerLimits
  counters: Record<string, number>
  average_queue_wait_ms: number
  generated_at: string
  active_requests?: { request_id: string; status: string; age_ms: number }[]
}

// --- Phase 4: benchmarks ------------------------------------------------
export interface BenchmarkMeasurement {
  id: string
  concurrency: number
  phase: string
  requests: number
  successes: number
  errors: number
  error_breakdown: Record<string, number>
  wall_seconds: number
  rps: number | null
  output_tokens_total: number
  tokens_per_second: number | null
  ttft_p50_ms: number | null
  ttft_p95_ms: number | null
  ttft_p99_ms: number | null
  tpot_p50_ms: number | null
  tpot_p95_ms: number | null
  tpot_p99_ms: number | null
  e2e_p50_ms: number | null
  e2e_p95_ms: number | null
  e2e_p99_ms: number | null
  queue_wait_p50_ms: number | null
  queue_wait_p95_ms: number | null
  queue_wait_p99_ms: number | null
  active_max: number
  active_mean: number | null
  submitted_max: number
  queue_depth_mean: number | null
  cache_hits: number
  cache_misses: number
  cache_bypasses: number
  cache_disabled: number
  hit_rate: number | null
  memory_rss_peak_mb: number | null
  memory_used_peak_mb: number | null
  skipped: boolean
  skip_reason: string | null
}

export interface BenchmarkRunSummary {
  id: string
  external_id: string
  label: string
  scenario: string
  harness: string
  status: string
  started_at: string
  finished_at: string | null
  created_at: string
  measurement_count: number
  notes: string | null
}

export interface BenchmarkRun extends BenchmarkRunSummary {
  config: Record<string, unknown>
  environment: Record<string, unknown>
  summary: Record<string, unknown>
  measurements: BenchmarkMeasurement[]
}

export interface BenchmarkOverview {
  runs: BenchmarkRunSummary[]
  latest_by_scenario: Record<string, string>
  scenarios: string[]
}

// --- Phase 5: laboratory -------------------------------------------------
export type LabTrialStatus =
  | 'measured'
  | 'estimated'
  | 'unavailable'
  | 'not_supported'
  | 'not_implemented'

export interface LabTrial {
  id: string
  position: number
  name: string
  variant: string
  status: LabTrialStatus
  status_reason: string | null
  metrics: Record<string, number | string | boolean | null>
  config: Record<string, unknown>
  evidence: Record<string, unknown>
}

export interface LabExperimentSummary {
  id: string
  external_id: string
  experiment: string
  title: string
  status: string
  backend: string | null
  started_at: string | null
  created_at: string
  trial_count: number
  measured_count: number
  unavailable_count: number
}

export interface LabExperiment extends LabExperimentSummary {
  question: string | null
  finished_at: string | null
  config: Record<string, unknown>
  environment: Record<string, unknown>
  findings: string[]
  notes: string | null
  trials: LabTrial[]
}

export interface LabOverview {
  experiments: LabExperimentSummary[]
  latest_by_key: Record<string, string>
  keys: string[]
}

export interface LabMechanism {
  key: string
  name: string
  status: 'implemented' | 'delegated' | 'documented' | 'not_supported'
  summary: string
  inferscale: string
  evidence: string
  limits: string
}

export interface LabInternals {
  mechanisms: LabMechanism[]
  counts: Record<string, number>
  status_labels: Record<string, string>
}

// --- Phase 6: evaluation ------------------------------------------------

export interface EvaluationCheck {
  name: string
  passed: boolean
  detail: string | null
}

export interface EvaluationResult {
  id: string
  position: number
  config_key: string
  model: string | null
  quantization: string | null
  item_id: string
  category: string
  difficulty: string | null
  prompt: string
  expected: string | null
  answer: string | null
  correct: boolean | null
  score: number | null
  exact_match: boolean | null
  json_valid: boolean | null
  grounded: boolean | null
  semantic_similarity: number | null
  checks: EvaluationCheck[]
  ttft_ms: number | null
  latency_ms: number | null
  completion_tokens: number | null
  tokens_per_second: number | null
  error: string | null
}

export interface EvaluationSummaryRow {
  config_key: string
  quantization: string | null
  accuracy: number | null
  correct: number | null
  items: number | null
  mean_semantic_similarity: number | null
  latency_p50_ms: number | null
  ttft_p50_ms: number | null
  tokens_per_second_mean: number | null
  peak_rss_mb: number | null
  model_size_bytes: number | null
  seconds_per_correct_answer: number | null
}

export interface EvaluationRunSummary {
  id: string
  external_id: string
  label: string
  suite: string
  status: string
  started_at: string | null
  finished_at: string | null
  created_at: string
  result_count: number
  summary: {
    comparison?: EvaluationSummaryRow[]
    categories?: string[]
    item_count?: number
    dataset_digest?: string
  }
}

export interface EvaluationRun extends EvaluationRunSummary {
  dataset_digest: string | null
  config: Record<string, unknown>
  environment: Record<string, unknown>
  findings: string[]
  notes: string | null
  results: EvaluationResult[]
}

export interface EvaluationOverview {
  runs: EvaluationRunSummary[]
  latest_by_suite: Record<string, EvaluationRunSummary>
}
