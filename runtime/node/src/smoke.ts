import { DecisionEngine } from "./decisionEngine.js";

async function runSmoke(): Promise<void> {
  const bundleDir = process.env.MODEL_BUNDLE_DIR ?? "../../artifacts/bertimbau-base/bundle";
  const engine = await DecisionEngine.load({ bundleDir, intraThreads: 2 });

  const samples: readonly string[] = [
    "ja paguei o pix do ingresso faz 2 horas e continua pendente",
    "nao quero cancelar meu ingresso nao, so quero transferir pro nome da minha irma",
    "quero falar com um humano, o robo nao resolve",
    "qual foi o placar do jogo ontem a noite?",
  ];

  for (const text of samples) {
    const res = await engine.decide(text);
    console.log(
      JSON.stringify({
        text,
        decision: res.decision,
        top_label: res.top_label,
        confidence: res.confidence,
        margin: res.margin,
        is_fallback: res.is_fallback,
        latency_ms: res.latency_ms,
      })
    );
  }
}

void runSmoke();
