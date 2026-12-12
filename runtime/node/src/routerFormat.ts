import type { ConversationTurn } from "./types.js";

const EMAIL_RE = /[\w.+-]+@[\w-]+\.[\w.-]+/g;
const CPF_RE = /\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b/g;
const TEL_RE = /\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b/g;
const CEP_RE = /\b\d{5}-?\d{3}\b/g;
const NUM_RE = /\d{6,}/g;
const WS_RE = /\s+/g;

export function maskPii(text: string): string {
  return text
    .replace(EMAIL_RE, "<email>")
    .replace(CPF_RE, "<cpf>")
    .replace(TEL_RE, "<tel>")
    .replace(CEP_RE, "<cep>")
    .replace(NUM_RE, "<num>");
}

export function normalizeWs(text: string): string {
  return text.replace(WS_RE, " ").trim();
}

export function truncateChars(text: string, limit: number): string {
  if (text.length <= limit) {
    return text;
  }
  return `${text.slice(0, Math.max(1, limit - 1)).trimEnd()}…`;
}

export function formatRouterInput(
  message: string,
  currentContext?: string | null,
  recentTurns?: readonly ConversationTurn[],
  maxCustomerTurnChars: number = 140,
  maxAssistantTurnChars: number = 200
): string {
  const ctx = (currentContext ?? "general").trim().toLowerCase() || "general";
  const msg = normalizeWs(maskPii(message || ""));
  const lines: string[] = [`contexto_atual: ${ctx}`, `mensagem: ${msg}`];

  const turns = recentTurns ?? [];
  if (turns.length > 0) {
    const histParts: string[] = [];
    for (const turn of turns.slice(-4)) {
      const roleRaw = (turn.role ?? "").trim().toLowerCase();
      const role =
        roleRaw === "customer" || roleRaw === "user" || roleRaw === "cliente"
          ? "cliente"
          : "assistente";
      const cap = role === "cliente" ? maxCustomerTurnChars : maxAssistantTurnChars;
      const tText = truncateChars(normalizeWs(maskPii(turn.text ?? "")), cap);
      if (tText.length > 0) {
        histParts.push(`${role}: ${tText}`);
      }
    }
    if (histParts.length > 0) {
      lines.push(`historico: ${histParts.join(" | ")}`);
    }
  }

  return lines.join("\n");
}
