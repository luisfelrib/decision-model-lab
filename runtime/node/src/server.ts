import { existsSync, readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { DecisionEngine } from "./decisionEngine.js";
import { formatRouterInput } from "./routerFormat.js";
import type {
  DecideHttpRequest,
  HealthResponse,
  RouteDecisionResult,
  RouteHttpRequest,
} from "./types.js";

const __dirname = dirname(fileURLToPath(import.meta.url));

function loadUiHtml(): string {
  const candidates: readonly string[] = [
    resolve(__dirname, "../ui/index.html"),
    resolve(__dirname, "../../ui/index.html"),
  ];
  for (const path of candidates) {
    if (existsSync(path)) {
      return readFileSync(path, "utf-8");
    }
  }
  return "<html><body><h1>decision-model-lab API (Node)</h1><p>UI file not bundled.</p></body></html>";
}

function sendJson(res: ServerResponse, statusCode: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.writeHead(statusCode, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(payload),
  });
  res.end(payload);
}

function sendHtml(res: ServerResponse, statusCode: number, html: string): void {
  res.writeHead(statusCode, {
    "content-type": "text/html; charset=utf-8",
    "content-length": Buffer.byteLength(html),
  });
  res.end(html);
}

async function readJsonBody(req: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : (chunk as Buffer));
  }
  const raw = Buffer.concat(chunks).toString("utf-8");
  return raw.length > 0 ? (JSON.parse(raw) as unknown) : {};
}

async function main(): Promise<void> {
  const bundleDir = process.env.MODEL_BUNDLE_DIR ?? "../../artifacts/bertimbau-base/bundle";
  const intraThreads = Number(process.env.ORT_INTRA_THREADS ?? "2");
  const fallbackLogPath = process.env.FALLBACK_LOG_PATH;
  const port = Number(process.env.PORT ?? "8080");
  const uiHtml = loadUiHtml();

  const engine = await DecisionEngine.load({
    bundleDir,
    intraThreads,
    fallbackLogPath,
  });

  const server = createServer(async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    try {
      if (req.method === "GET" && (req.url === "/" || req.url === "/index.html")) {
        sendHtml(res, 200, uiHtml);
        return;
      }

      if (req.method === "GET" && req.url === "/health") {
        const health: HealthResponse = {
          status: "ok",
          model: engine.meta.model_name,
          labels: engine.meta.labels,
          confidence_threshold: engine.meta.confidence_threshold,
          margin_threshold: engine.meta.margin_threshold,
        };
        sendJson(res, 200, health);
        return;
      }

      if (req.method === "POST" && req.url === "/v1/decide") {
        const body = (await readJsonBody(req)) as Partial<DecideHttpRequest>;
        if (typeof body.text !== "string") {
          sendJson(res, 400, { error: "Field 'text' (string) is required." });
          return;
        }
        const decision = await engine.decide(body.text, {
          confidenceThreshold: body.confidence_threshold,
          marginThreshold: body.margin_threshold,
        });
        sendJson(res, 200, decision);
        return;
      }

      if (req.method === "POST" && req.url === "/v1/route") {
        const body = (await readJsonBody(req)) as Partial<RouteHttpRequest>;
        if (typeof body.message !== "string") {
          sendJson(res, 400, { error: "Field 'message' (string) is required." });
          return;
        }
        const currentCtx = (body.current_context ?? "general").trim().toLowerCase() || "general";
        const formatted = formatRouterInput(
          body.message,
          currentCtx,
          Array.isArray(body.recent_turns) ? body.recent_turns : []
        );
        const decision = await engine.decide(formatted, {
          confidenceThreshold: body.confidence_threshold,
          marginThreshold: body.margin_threshold,
        });
        const response: RouteDecisionResult = {
          ...decision,
          formatted_input: formatted,
          next_context: decision.is_fallback ? currentCtx : decision.decision,
        };
        sendJson(res, 200, response);
        return;
      }

      sendJson(res, 404, { error: "Not found" });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Unexpected error";
      sendJson(res, 500, { error: message });
    }
  });

  server.listen(port, "0.0.0.0", (): void => {
    console.log(
      `[decision-runtime-node] model=${engine.meta.model_name} listening on http://0.0.0.0:${port}`
    );
  });
}

void main();
