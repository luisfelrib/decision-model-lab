#!/usr/bin/env python3
"""Evaluate Brazilian Portuguese WhatsApp slang & abbreviation robustness.

Supports two modes:
  1. Public heavy-WhatsApp stress suite (48 hand-crafted PT-BR chat messages
     across the 8 `data/sample_ptbr` intents packed with realistic Brazilian
     abbreviations: vc/vcs, pq, n/ñ, td, blz, pfv, vlw, hj, agr, nd, qro,
     c/, s/, p/, mano, kkk, typos, missing accents, and negation traps).
  2. Real-dataset slang slice (`--jsonl path.jsonl`): splits any labeled JSONL
     into `slang_heavy` vs `standard` turns using PT-BR WhatsApp abbreviation
     patterns and measures accuracy/F1 gap across local ONNX bundles or saved
     Phase 2 logits (`--logits-npy`).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score
from tokenizers import Tokenizer

# Realistic PT-BR WhatsApp chat patterns (abbreviations, slang, dropped vowels)
SLANG_PATTERNS = re.compile(
    r"\b("
    r"vc|vcs|pq|pqq|q|qd|qnd|ql|qto|qro|qr|qria|n|ñ|nn|nao|num|nd|nda|"
    r"td|tdo|tudo|blz|tmb|tb|tbm|hj|agr|obg|obgd|pfv|pfvr|pf|vlw|tmj|"
    r"mto|mt|cmg|ctg|msg|msgs|cel|app|zap|wpp|whats|"
    r"ta|tá|to|tô|tava|vamo|bora|pra|pro|eh|ae|ai|aí|aq|aki|dps|msm|vdd|"
    r"algm|ngm|pessoal|mano|cara|moço|moca|oii+|olaa+|kk+|rs+|aff|poxa"
    r")\b|(?:^|\s)[cps]/(?:\s|$)",
    flags=re.IGNORECASE,
)

# 48 heavy-WhatsApp PT-BR stress test cases for the 8 public `data/sample_ptbr` intents
PUBLIC_SLANG_CASES: list[dict[str, str]] = [
    # acesso_qr_ingresso (6)
    {"text": "oii mano o qr do meu ingresso n abre aq no cel de jeito nenhum, ja reiniciei e nd", "label": "acesso_qr_ingresso"},
    {"text": "pfv me ajuda, esqueci a senha e o link n chega no email p baixar meu bilhete", "label": "acesso_qr_ingresso"},
    {"text": "comprei hj e ta pago mas o ingresso sumiu do app, q q eu faco?", "label": "acesso_qr_ingresso"},
    {"text": "n qro cancelar n, so quero conseguir abrir o pdf do qr code pq o evento e amanha", "label": "acesso_qr_ingresso"},
    {"text": "troquei de cel e perdi o 2fa, n consigo logar p ver meus ingressos", "label": "acesso_qr_ingresso"},
    {"text": "o codigo sms n ta chegando aq no meu num p destravar minha conta", "label": "acesso_qr_ingresso"},
    # cancelamento_reembolso (6)
    {"text": "e ai blz? qria cancelar minha compra pq surgiu imprevisto hj, da p estornar no pix?", "label": "cancelamento_reembolso"},
    {"text": "comprei faz 3 dias e desisti de ir, qro reembolso total pfv", "label": "cancelamento_reembolso"},
    {"text": "n vou conseguir ir msm, pode cancelar o pedido e devolver a grana no cartao?", "label": "cancelamento_reembolso"},
    {"text": "o evento mudou de data e eu n posso, qro cancelar e pegar meu dinheiro de volta", "label": "cancelamento_reembolso"},
    {"text": "qnd cai o estorno? cancelei ontem e ate agr nd na conta", "label": "cancelamento_reembolso"},
    {"text": "desisti do curso, qro exercer os 7 dias e cancelar td pfv", "label": "cancelamento_reembolso"},
    # cobranca_pagamento (6)
    {"text": "poxa cobrou 2x no meu cartao a msm compra, olha isso ae pfv", "label": "cobranca_pagamento"},
    {"text": "tentei pagar no pix mas deu erro e o valor saiu da minha conta msm assim", "label": "cobranca_pagamento"},
    {"text": "vcs parcelam em qtas vzs s/ juros no cartao?", "label": "cobranca_pagamento"},
    {"text": "paguei o boleto faz 2 dias e ate agr ta pendente aq no app", "label": "cobranca_pagamento"},
    {"text": "o cupom de desconto n aplicou na hora q fechei o pgto, cobraram cheio", "label": "cobranca_pagamento"},
    {"text": "qria trocar a forma de pgto do cartao p pix pq meu cartao recusou", "label": "cobranca_pagamento"},
    # duvida_evento_regras (6)
    {"text": "oii q hrs abre os portoes e pode levar garrafa de agua p la?", "label": "duvida_evento_regras"},
    {"text": "q doc precisa levar na entrada p comprovar meia de estudante?", "label": "duvida_evento_regras"},
    {"text": "tem estacionamento no local ou eh melhor ir de uber msm?", "label": "duvida_evento_regras"},
    {"text": "crianca de 8 anos paga entrada ou entra gratis c/ os pais?", "label": "duvida_evento_regras"},
    {"text": "qual o endereco certinho do evento e q hrs acaba mais ou menos?", "label": "duvida_evento_regras"},
    {"text": "pode entrar c/ mochila pequena e carregador portatil no show?", "label": "duvida_evento_regras"},
    # falar_com_humano (6)
    {"text": "aff esse robo n ta entendendo nd, chama algm de vdd ae pfv", "label": "falar_com_humano"},
    {"text": "qro falar c/ um atendente humano urgente, ja tentei 3x aq", "label": "falar_com_humano"},
    {"text": "me passa p uma pessoa real pfv pq meu caso eh bem complicado", "label": "falar_com_humano"},
    {"text": "para de mandar msg automatica e chama um especialista p resolver isso", "label": "falar_com_humano"},
    {"text": "n quero bot n, transfere p suporte humano agr", "label": "falar_com_humano"},
    {"text": "preciso de um atendente de vdd p olhar minha situacao c/ calma", "label": "falar_com_humano"},
    # reagendamento_sessao (6)
    {"text": "oii da p mudar o dia da minha sessao de sabado p domingo? n vou conseguir ir", "label": "reagendamento_sessao"},
    {"text": "n qro cancelar n, so trocar o horario da manha p noite blz?", "label": "reagendamento_sessao"},
    {"text": "vcs tem vaga p remarcar minha entrada p semana q vem?", "label": "reagendamento_sessao"},
    {"text": "comprei pro turno das 14h errado, consigo passar pras 19h?", "label": "reagendamento_sessao"},
    {"text": "surgiu viagem a trabalho, qria adiar minha participacao p proxima turma", "label": "reagendamento_sessao"},
    {"text": "eh possivel alterar a data do ingresso s/ perder o valor pago?", "label": "reagendamento_sessao"},
    # saudacao_encerramento (6)
    {"text": "vlw msm, deu td certo aq! brigadao e bom trampo", "label": "saudacao_encerramento"},
    {"text": "blz obg pela ajuda, era so isso msm pode encerrar", "label": "saudacao_encerramento"},
    {"text": "oii td bem? boa tarde!", "label": "saudacao_encerramento"},
    {"text": "show de bola, resolvido! tmj abraço", "label": "saudacao_encerramento"},
    {"text": "opa bom dia pessoal, td certo por ai?", "label": "saudacao_encerramento"},
    {"text": "perfeito obgd!! ja consegui aq, ate mais", "label": "saudacao_encerramento"},
    # transferencia_titularidade (6)
    {"text": "n vou conseguir ir mas minha irma vai, como passo o ingresso pro nome dela?", "label": "transferencia_titularidade"},
    {"text": "n qro estorno n, so mudar o titular do bilhete pro cpf do meu amigo blz?", "label": "transferencia_titularidade"},
    {"text": "comprei 2 ingressos no meu nome, preciso botar 1 no nome da minha esposa", "label": "transferencia_titularidade"},
    {"text": "da p transferir a titularidade da entrada ate q hrs antes do evento?", "label": "transferencia_titularidade"},
    {"text": "vendi meu ingresso p um colega, como faco p alterar o participante no app?", "label": "transferencia_titularidade"},
    {"text": "qria repassar minha inscricao p outra pessoa da equipe, tem taxa?", "label": "transferencia_titularidade"},
]


def count_slang_hits(text: str) -> int:
    return len(SLANG_PATTERNS.findall(text))


def eval_onnx_bundle(bundle_dir: Path, rows: list[dict[str, str]]) -> tuple[np.ndarray, list[str]]:
    meta = json.loads((bundle_dir / "decision_meta.json").read_text(encoding="utf-8"))
    labels: list[str] = meta["labels"]
    max_length = int(meta["max_length"])

    onnx_path = bundle_dir / "model_int4.onnx"
    if not onnx_path.exists():
        onnx_path = bundle_dir / "model_int8.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"No model_int8.onnx or model_int4.onnx found in {bundle_dir}")

    tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    tok.no_padding()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    logits_list: list[np.ndarray] = []
    for r in rows:
        enc = tok.encode(r["text"])
        out = sess.run(
            None,
            {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            },
        )[0]
        logits_list.append(out[0])
    return np.stack(logits_list, axis=0), labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PT-BR WhatsApp slang & abbreviation robustness")
    parser.add_argument(
        "--bundle",
        action="append",
        default=[],
        help="Model bundle as name=path (e.g. bertimbau=artifacts/bertimbau-base/bundle)",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Optional labeled JSONL to slice into slang_heavy (>=2 hits) vs standard. Defaults to built-in 48-case public WhatsApp stress suite.",
    )
    parser.add_argument(
        "--save-public-suite",
        type=Path,
        default=None,
        help="Optional path to dump the 48-case public WhatsApp slang stress suite as JSONL",
    )
    args = parser.parse_args()

    if args.save_public_suite:
        args.save_public_suite.parent.mkdir(parents=True, exist_ok=True)
        with args.save_public_suite.open("w", encoding="utf-8") as fh:
            for r in PUBLIC_SLANG_CASES:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(PUBLIC_SLANG_CASES)} public WhatsApp slang cases -> {args.save_public_suite}")

    if args.jsonl is not None:
        rows = [json.loads(l) for l in args.jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        mode = f"sliced:{args.jsonl.name}"
    else:
        rows = PUBLIC_SLANG_CASES
        mode = "public_whatsapp_slang_48"

    if not args.bundle:
        slang_mask = np.array([count_slang_hits(r["text"]) >= 2 for r in rows])
        print(f"[{mode}] n={len(rows)} | slang_heavy(>=2 hits)={int(slang_mask.sum())} ({slang_mask.mean()*100:.1f}%)")
        return

    print(f"\n=== WhatsApp PT-BR Slang Robustness ({mode}, n={len(rows)}) ===")
    for spec in args.bundle:
        name, path_str = spec.split("=", 1)
        logits, labels = eval_onnx_bundle(Path(path_str), rows)
        label2id = {l: i for i, l in enumerate(labels)}
        y_true = np.array([label2id[r["label"]] for r in rows], dtype=np.int64)
        preds = np.argmax(logits, axis=-1)

        acc = accuracy_score(y_true, preds)
        mf1 = f1_score(y_true, preds, average="macro", zero_division=0)
        print(f"- {name:24s} | ALL (n={len(rows):5d}): Acc={acc*100:5.2f}% | Macro-F1={mf1*100:5.2f}%")

        if args.jsonl is not None:
            slang_mask = np.array([count_slang_hits(r["text"]) >= 2 for r in rows])
            for tag, mask in [("slang_heavy", slang_mask), ("standard   ", ~slang_mask)]:
                if mask.sum() == 0:
                    continue
                s_acc = accuracy_score(y_true[mask], preds[mask])
                s_f1 = f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)
                print(f"    {tag} (n={int(mask.sum()):5d}): Acc={s_acc*100:5.2f}% | Macro-F1={s_f1*100:5.2f}%")
        else:
            wrong = [(rows[i]["text"], rows[i]["label"], labels[int(preds[i])]) for i in range(len(rows)) if preds[i] != y_true[i]]
            if wrong:
                print(f"    Errors ({len(wrong)}/{len(rows)}):")
                for txt, yt, yp in wrong[:6]:
                    print(f"      [{yt} -> {yp}] {txt}")


if __name__ == "__main__":
    main()
