import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import * as ort from "onnxruntime-node";
import { AutoTokenizer, env, type PreTrainedTokenizer } from "@huggingface/transformers";
import type {
  DecideOptions,
  DecisionEngineConfig,
  DecisionMeta,
  DecisionResult,
} from "./types.js";

// Enforce strictly offline loading from the local bundle directory
env.allowRemoteModels = false;
env.allowLocalModels = true;

function softmax(logits: Float32Array, temperature: number): number[] {
  const safeTemp = Math.max(temperature, 1e-4);
  let maxVal = -Infinity;
  const scaled: number[] = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    const val = logits[i] / safeTemp;
    scaled[i] = val;
    if (val > maxVal) {
      maxVal = val;
    }
  }
  let sumExp = 0;
  const exps: number[] = new Array<number>(logits.length);
  for (let i = 0; i < scaled.length; i++) {
    const e = Math.exp(scaled[i] - maxVal);
    exps[i] = e;
    sumExp += e;
  }
  return exps.map((e: number): number => e / sumExp);
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

function toBigInt64Array(values: readonly (number | bigint)[]): BigInt64Array {
  const out = new BigInt64Array(values.length);
  for (let i = 0; i < values.length; i++) {
    out[i] = BigInt(values[i]);
  }
  return out;
}

export class DecisionEngine {
  public readonly meta: DecisionMeta;
  private readonly session: ort.InferenceSession;
  private readonly tokenizer: PreTrainedTokenizer;
  private readonly fallbackLogPath?: string;

  private constructor(
    meta: DecisionMeta,
    session: ort.InferenceSession,
    tokenizer: PreTrainedTokenizer,
    fallbackLogPath?: string
  ) {
    this.meta = meta;
    this.session = session;
    this.tokenizer = tokenizer;
    this.fallbackLogPath = fallbackLogPath;
  }

  public static async load(config: DecisionEngineConfig): Promise<DecisionEngine> {
    const bundleDir = resolve(config.bundleDir);
    const metaRaw = readFileSync(join(bundleDir, "decision_meta.json"), "utf-8");
    const meta = JSON.parse(metaRaw) as DecisionMeta;

    const modelPath = join(bundleDir, "model_int8.onnx");
    const session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ["cpu"],
      intraOpNumThreads: config.intraThreads ?? 2,
      interOpNumThreads: 1,
      graphOptimizationLevel: "all",
    });

    const tokenizer = await AutoTokenizer.from_pretrained(bundleDir, {
      local_files_only: true,
    });

    return new DecisionEngine(meta, session, tokenizer, config.fallbackLogPath);
  }

  public async decide(text: string, options?: DecideOptions): Promise<DecisionResult> {
    const t0 = performance.now();
    const cleaned = text.trim();
    if (cleaned.length === 0) {
      return {
        decision: this.meta.fallback_label,
        top_label: this.meta.fallback_label,
        confidence: 0,
        margin: 0,
        is_fallback: true,
        fallback_reason: "empty_input",
        latency_ms: round2(performance.now() - t0),
        scores: {},
      };
    }

    const encoded = this.tokenizer(cleaned, {
      truncation: true,
      max_length: this.meta.max_length,
      return_tensor: false,
    }) as { input_ids: number[]; attention_mask: number[] };

    const seqLen = encoded.input_ids.length;
    const inputIdsTensor = new ort.Tensor("int64", toBigInt64Array(encoded.input_ids), [1, seqLen]);
    const attentionMaskTensor = new ort.Tensor(
      "int64",
      toBigInt64Array(encoded.attention_mask),
      [1, seqLen]
    );

    const outputs = await this.session.run({
      input_ids: inputIdsTensor,
      attention_mask: attentionMaskTensor,
    });

    const logitsTensor = outputs.logits;
    const logits = logitsTensor.data as Float32Array;
    const probs = softmax(logits, this.meta.temperature);

    const indices = probs.map((_: number, idx: number): number => idx);
    indices.sort((a: number, b: number): number => probs[b] - probs[a]);

    const top1Idx = indices[0];
    const top2Idx = indices.length > 1 ? indices[1] : top1Idx;
    const top1Prob = probs[top1Idx];
    const top2Prob = indices.length > 1 ? probs[top2Idx] : 0;
    const margin = top1Prob - top2Prob;
    const topLabel = this.meta.labels[top1Idx];

    const confThr = options?.confidenceThreshold ?? this.meta.confidence_threshold;
    const margThr = options?.marginThreshold ?? this.meta.margin_threshold;

    let fallbackReason: string | null = null;
    if (top1Prob < confThr) {
      fallbackReason = `low_confidence(${top1Prob.toFixed(3)}<${confThr.toFixed(3)})`;
    } else if (margin < margThr) {
      fallbackReason = `low_margin(${margin.toFixed(3)}<${margThr.toFixed(3)})`;
    }

    const isFallback = fallbackReason !== null;
    const decision = isFallback ? this.meta.fallback_label : topLabel;
    const scores: Record<string, number> = {};
    for (const idx of indices) {
      scores[this.meta.labels[idx]] = round4(probs[idx]);
    }

    const result: DecisionResult = {
      decision,
      top_label: topLabel,
      confidence: round4(top1Prob),
      margin: round4(margin),
      is_fallback: isFallback,
      fallback_reason: fallbackReason,
      latency_ms: round2(performance.now() - t0),
      scores,
    };

    if (isFallback && this.fallbackLogPath) {
      this.logFallback(cleaned, result);
    }

    return result;
  }

  private logFallback(text: string, result: DecisionResult): void {
    if (!this.fallbackLogPath) {
      return;
    }
    mkdirSync(dirname(this.fallbackLogPath), { recursive: true });
    const record = {
      timestamp_utc: new Date().toISOString(),
      text,
      suggested_label: result.top_label,
      confidence: result.confidence,
      margin: result.margin,
      reason: result.fallback_reason,
    };
    appendFileSync(this.fallbackLogPath, `${JSON.stringify(record)}\n`, "utf-8");
  }
}
