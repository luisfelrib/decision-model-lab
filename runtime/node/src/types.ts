export interface DecisionMeta {
  readonly model_name: string;
  readonly hf_id: string;
  readonly max_length: number;
  readonly labels: readonly string[];
  readonly temperature: number;
  readonly confidence_threshold: number;
  readonly margin_threshold: number;
  readonly fallback_label: string;
}

export interface DecideOptions {
  readonly confidenceThreshold?: number;
  readonly marginThreshold?: number;
}

export interface DecisionResult {
  readonly decision: string;
  readonly top_label: string;
  readonly confidence: number;
  readonly margin: number;
  readonly is_fallback: boolean;
  readonly fallback_reason: string | null;
  readonly latency_ms: number;
  readonly scores: Readonly<Record<string, number>>;
}

export interface DecisionEngineConfig {
  readonly bundleDir: string;
  readonly intraThreads?: number;
  readonly fallbackLogPath?: string;
}

export interface DecideHttpRequest {
  readonly text: string;
  readonly confidence_threshold?: number;
  readonly margin_threshold?: number;
}

export interface ConversationTurn {
  readonly role: string;
  readonly text: string;
}

export interface RouteHttpRequest {
  readonly message: string;
  readonly current_context?: string | null;
  readonly recent_turns?: readonly ConversationTurn[];
  readonly confidence_threshold?: number;
  readonly margin_threshold?: number;
}

export interface RouteDecisionResult extends DecisionResult {
  readonly formatted_input: string;
  readonly next_context: string;
}

export interface HealthResponse {
  readonly status: "ok";
  readonly model: string;
  readonly labels: readonly string[];
  readonly confidence_threshold: number;
  readonly margin_threshold: number;
}
