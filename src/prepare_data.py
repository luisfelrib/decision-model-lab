#!/usr/bin/env python3
"""Prepare, clean, deduplicate, and split PT-BR decision datasets.

Supports two modes:
  1. --generate-sample: creates a realistic Brazilian Portuguese digital events
     & ticketing platform SAC benchmark (8 intents + held-out OOD split) with
     natural colloquial phrasing, typos, negation traps, and zero template
     leakage across splits.
  2. --input path.jsonl: cleans and splits a real JSONL dataset with strict
     schema checks, deduplication, and stratified (or chronological) splitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------------------
# Realistic PT-BR sample dataset generator (Digital Events & Ticketing SAC)
# ---------------------------------------------------------------------------
# Train / val / test use COMPLETELY DISJOINT base phrasing templates so models
# must learn intent semantics (including negation traps) rather than memorize
# surface strings.

INTENT_SCENARIOS: dict[str, dict[str, list[str]]] = {
    "acesso_qr_ingresso": {
        "train": [
            "nao consigo abrir o qr code do meu ingresso {code} no app",
            "esqueci minha senha e o link de recuperacao nao chega no email",
            "meus ingressos sumiram da minha conta depois que atualizei o aplicativo",
            "ta dando erro 500 quando tento fazer login pra baixar o ingresso de {event}",
            "o codigo sms de verificacao em duas etapas nao chega no meu celular",
            "como faco pra baixar o pdf do ingresso {code} antes de ir pro {event}?",
            "a tela do app fica carregando infinito na aba meus ingressos",
            "meu login foi bloqueado depois que errei a senha algumas vezes",
            "nao recebi o ingresso no email mesmo com a confirmacao {code}",
            "preciso trocar o email de acesso da conta pq perdi o antigo",
            "o qr code fica todo borrado ou em branco quando abro no celular",
            "nao consigo acessar meu cadastro, diz que meu cpf ja ta cadastrado",
            "o ingresso aparece bloqueado pra download mesmo faltando {n} dias pro {event}",
            "troquei de celular e perdi o acesso ao autenticador 2fa da conta",
            "nao quero cancelar nada, so quero conseguir abrir o qr code do ingresso {code}",
            "consigo adicionar meu ingresso na carteira digital do celular?",
            "o link do ingresso que chegou por email diz que expirou",
            "minha conta da acesso negado quando tento ver minha inscricao de {event}",
            "o aplicativo fecha sozinho toda vez que clico no ingresso de {day}",
            "onde encontro o codigo de barras do ingresso {code} pra imprimir?",
            "ja ta tudo pago certinho mas o ingresso nao liberou na minha conta",
            "nao consigo confirmar meu email pra destravar o acesso aos ingressos",
            "o botao de baixar ingresso nao responde no navegador do celular",
            "preciso de ajuda tecnica pra recuperar acesso aos meus ingressos de {city}",
        ],
        "val": [
            "tento entrar na plataforma pra pegar o ingresso {code} e diz credenciais invalidas",
            "o aplicativo trava e fecha quando abro o qr code do {event}",
            "nao chega o token por sms pra logar e ver meus bilhetes",
            "perdi acesso ao email antigo e preciso acessar meu ingresso de {day}",
            "nao to pedindo estorno, so nao acho o qr code do ingresso no app",
            "meu ingresso consta confirmado mas da erro ao gerar o pdf",
        ],
        "test": [
            "nao consigo logar na minha conta, o email de redefinir senha nao funciona",
            "o qr code do ingresso {code} nao carrega de jeito nenhum no aplicativo",
            "minha conta ficou bloqueada depois que mudei de aparelho celular",
            "quando clico pra abrir os ingressos do {event} aparece erro 502",
            "preciso atualizar o email de login pra conseguir baixar minha entrada",
            "a confirmacao ja chegou mas os ingressos nao aparecem na carteira do app",
        ],
    },
    "pagamento_pix_fatura": {
        "train": [
            "ja paguei o pix do ingresso faz {n} horas e continua constando como pendente",
            "nao consigo pagar o boleto da inscricao, da codigo de barras invalido",
            "pode gerar uma nova via do boleto? o meu venceu ontem",
            "meu cartao foi recusado na hora de fechar o ingresso {code} mas tem limite",
            "caiu cobranca duplicada na minha fatura do cartao referente ao {event}",
            "o qr code do pix expirou antes de eu conseguir pagar, manda outro",
            "preciso do recibo ou nota fiscal de servico da inscricao {code}",
            "consigo parcelar a inscricao em mais vezes ou usar dois cartoes?",
            "fiz o pix com comprovante aqui, podem confirmar a compensacao?",
            "ta dando erro no checkout na hora de finalizar o pagamento do {event}",
            "o boleto que chegou no email veio com taxa diferente do exibido",
            "o banco aprovou a transacao mas no portal ainda aparece aguardando pagamento",
            "como atualizo o cartao cadastrado da minha assinatura mensal do clube?",
            "a fatura desse mes veio com juros sendo que paguei em dia",
            "gera um novo link de pagamento no cartao pra eu quitar a reserva {code}",
            "nao chegou a fatura no meu email, pode reenviar o comprovante?",
            "paguei a parcela {day} via pix e continuo recebendo aviso de cobranca",
            "qual a chave pix pra quitar a taxa de inscricao do {event}?",
            "o pagamento ficou em analise desde ontem, demora muito pra aprovar?",
            "deu falha na transacao mas descontou o valor da minha conta bancaria",
            "queria trocar a forma de pagamento de boleto pra pix na reserva {code}",
            "nao quero cancelar a inscricao, so preciso de um boleto atualizado pra pagar hoje",
            "pode conferir se o comprovante do pix de {day} ja deu baixa no sistema?",
            "preciso emitir recibo com cnpj da empresa pro reembolso corporativo",
        ],
        "val": [
            "o banco descontou o pix mas a reserva {code} ainda aparece nao paga",
            "preciso reemitir a guia pq o boleto da inscricao passou do vencimento",
            "tentei passar dois cartoes diferentes e o pagamento recusa os dois",
            "veio uma cobranca dobrada no meu cartao da inscricao de {day}",
            "tem como mandar outro qr code pix? o anterior expirou",
            "nao to pedindo cancelamento, so quero entender pq veio esse valor na fatura",
        ],
        "test": [
            "realizei a transferencia via pix agora pouco e queria confirmar a baixa",
            "minha guia venceu {day}, consigo outra via do boleto sem multa?",
            "o pagamento no cartao deu erro na tela mas lancou no meu extrato",
            "queria mudar o metodo de cobranca da minha assinatura pro pix",
            "vcs podem reenviar o comprovante e a nota fiscal do pagamento {code}?",
            "o link de checkout nao abre no celular, pode gerar outro pra eu pagar?",
        ],
    },
    "cancelamento_reembolso": {
        "train": [
            "quero cancelar meu ingresso {code} e pedir o estorno no cartao",
            "desisti de ir no {event}, como faco pra cancelar e pegar meu dinheiro de volta?",
            "nao quero mais a assinatura do clube de eventos, encerra meu plano hoje",
            "fiz a inscricao ontem e quero exercer o direito de arrependimento de 7 dias",
            "o {event} foi adiado e eu quero cancelamento com reembolso total",
            "ja faz {n} dias que cancelei e ainda nao caiu o reembolso no pix",
            "pode cancelar a reserva {code}? surgiu um imprevisto e nao vou poder ir",
            "preciso encerrar minha conta e cancelar a renovacao automatica",
            "comprei ingresso pro dia errado e prefiro cancelar com estorno",
            "solicitei cancelamento {day} e ainda nao recebi confirmacao por email",
            "como peco estorno de uma inscricao cancelada pela organizacao?",
            "nao vou conseguir comparecer em {city}, quero devolver o ingresso e receber de volta",
            "quero parar de pagar a mensalidade do passaporte, cancela pfv",
            "cancela o ingresso {code} urgente antes de fechar o prazo de estorno",
            "quando vai entrar o estorno do cancelamento na fatura do meu cartao?",
            "quero desfazer a reserva que acabei de fazer por engano",
            "nao gostei do servico, quero cancelar e receber o estorno proporcional",
            "ja pedi pra cancelar a assinatura e continuam tentando cobrar no cartao",
            "me devolve o valor pago no pix, nao quero credito nem voucher pra outro evento",
            "quero cancelar minha inscricao no workshop de {day} e receber reembolso",
            "tentei cancelar pelo app mas o botao de estorno nao funciona, cancela por aqui",
            "decidi nao ir mais ao {event}, quero cancelar tudo e estornar",
            "qual o prazo pro dinheiro voltar depois que aprova o cancelamento {code}?",
            "pode estornar os {n} ingressos da reserva {code} pfv?",
        ],
        "val": [
            "gostaria de cancelar minha assinatura antes da proxima cobranca",
            "nao poderei comparecer ao {event}, quero cancelar e pedir reembolso",
            "pode estornar o valor da inscricao {code}? fiz a reserva errada",
            "solicitei o cancelamento {day} e o dinheiro ainda nao voltou pro pix",
            "quero encerrar meu plano recorrente imediatamente",
            "nao quero transferir pra outra pessoa, quero cancelar e receber o estorno",
        ],
        "test": [
            "preciso cancelar o ingresso {code} pq nao vou conseguir ir e quero reembolso",
            "nao vou continuar no plano mensal, faz o cancelamento da assinatura",
            "quero cancelar minha inscricao dentro dos 7 dias com estorno no cartao",
            "quanto tempo demora pro estorno cair depois do cancelamento aprovado?",
            "desisti de participar do {event} em {city}, pode cancelar e devolver o valor?",
            "quero cancelar tudo e receber de volta no pix, nao quero credito na plataforma",
        ],
    },
    "transferencia_titularidade": {
        "train": [
            "quero transferir meu ingresso {code} pro nome da minha irma",
            "nao vou poder ir no {event}, posso passar o bilhete pra um amigo?",
            "preciso trocar o nome e o cpf do participante no ingresso {code}",
            "errei a digitacao do cpf do titular na hora da inscricao, como corrijo?",
            "nao quero cancelar meu ingresso nao, so quero transferir pra outra pessoa",
            "ate quando consigo alterar a titularidade do ingresso de {day}?",
            "comprei {n} ingressos no meu cpf, preciso colocar cada um no nome de quem vai",
            "transferi o ingresso pro email errado, consigo cancelar a transferencia e reenviar?",
            "como funciona a transferencia de ingresso pelo app?",
            "meu amigo nao recebeu o convite de transferencia do bilhete {code}",
            "preciso mudar o participante cadastrado na palestra de {event}",
            "tem taxa pra trocar o titular do ingresso {code}?",
            "posso transferir ingresso de meia-entrada pra alguem que tambem tem direito?",
            "coloquei meu nome nos dois bilhetes sem querer, quero editar o segundo participante",
            "quero ceder minha vaga no workshop de {city} pro meu colega de trabalho",
            "o botao de transferir titularidade ta desabilitado no ingresso {code}",
            "quantas vezes posso transferir o mesmo ingresso antes do {event}?",
            "preciso corrigir o sobrenome do participante no certificado e no ingresso",
            "minha esposa vai no meu lugar {day}, como faco a troca de nome?",
            "consigo transferir so 1 dos {n} ingressos da reserva {code}?",
            "quero atualizar o documento rg/cpf vinculado ao participante do ingresso",
            "o novo titular precisa criar conta no app pra aceitar a transferencia?",
            "passei meu bilhete pra outra pessoa e ainda aparece no meu nome",
            "preciso transferir a inscricao {code} pro outro membro da minha equipe",
        ],
        "val": [
            "nao quero estorno, so quero passar o ingresso {code} pro nome do meu irmao",
            "como altero o nome e cpf do titular antes do {event}?",
            "enviei a transferencia pro email errado do meu colega, consegue corrigir?",
            "posso ceder minha entrada de {day} pra outra pessoa usar na portaria?",
            "comprei {n} entradas no mesmo nome e preciso distribuir pros participantes",
            "tem prazo limite pra fazer troca de titularidade no app?",
        ],
        "test": [
            "preciso transferir o ingresso {code} pra outra pessoa pq nao consigo ir",
            "digitei o cpf errado do participante na inscricao do {event}, como mudo?",
            "nao vou cancelar a reserva, so quero colocar o bilhete no nome da minha amiga",
            "meu colega ainda nao conseguiu aceitar o ingresso transferido no app",
            "consigo trocar o titular de apenas um bilhete da minha reserva de {day}?",
            "quero alterar os dados do participante cadastrado antes do credenciamento",
        ],
    },
    "reagendamento_sessao": {
        "train": [
            "quero trocar a data do meu ingresso de {day} pra outra sessao",
            "preciso remarcar minha sessao do {event} pq surgiu um imprevisto",
            "tem vaga disponivel na sessao da noite em vez da tarde?",
            "consigo mudar o horario das 14h pras 19h no mesmo dia?",
            "queria confirmar se minha sessao de {day} ta mantida no mesmo horario",
            "quais datas e horarios livres vcs tem na proxima semana em {city}?",
            "vou atrasar uns 20 minutos, da pra entrar na proxima sessao ou melhor reagendar?",
            "quero agendar uma nova data pro meu workshop de {event}",
            "nao vou conseguir ir no horario marcado, tem como passar pro proximo sabado?",
            "quais dias da semana acontecem as sessoes presenciais?",
            "preciso alterar a data da reserva {code} pro proximo mes",
            "tem sessao de manha cedo tipo 9h ou 10h?",
            "confirma pra mim a data e o horario da minha sessao agendada pfv",
            "da pra remarcar a data da entrada sem pagar diferenca? avisei antes",
            "quero mudar o horario de todos os {n} ingressos da reserva {code} juntos",
            "vcs tem sessao extra aberta pro domingo a noite?",
            "preciso antecipar minha data se abrir alguma vaga antes de {day}",
            "nao quero cancelar definitivo, so preciso mudar a data da minha sessao",
            "tem como trocar a sessao presencial de {city} pela transmissao online?",
            "esqueci que horas ficou agendada minha entrada {code}, pode checar?",
            "queria reagendar o horario de check-in que tava previsto pra {day}",
            "posso remarcar minha sessao pra semana seguinte usando o mesmo ingresso?",
            "o horario do {event} mudou, quero escolher outra data disponivel",
            "me passa as opcoes de data e hora pra remarcar a reserva {code}",
        ],
        "val": [
            "tem como mudar minha sessao de {day} pra outro dia da semana?",
            "surgiu um compromisso no trabalho e preciso reagendar meu horario",
            "quais horarios ainda tem vaga disponivel pro {event} em {city}?",
            "pode confirmar a data e a hora que ficou reservada na entrada {code}?",
            "nao vou pedir estorno, so quero trocar a sessao das 16h pras 20h",
            "gostaria de remanejar minha inscricao pra turma da proxima semana",
        ],
        "test": [
            "preciso trocar a data da minha sessao pq nao vou estar em {city}",
            "vcs tem vaga aberta pra remarcar minha entrada pra quinta a noite?",
            "nao quero cancelar, so quero passar a sessao de amanha pra semana que vem",
            "consegue checar se meu horario de {day} ja foi remarcado no sistema?",
            "quero alterar o turno da minha inscricao do periodo da manha pra tarde",
            "se abrir desistencia na sessao de {day}, consigo trocar meu horario?",
        ],
    },
    "duvida_evento_regras": {
        "train": [
            "quais documentos preciso levar na portaria pra validar meia-entrada?",
            "qual a classificacao etaria do {event}? menor de 16 anos pode entrar acompanhado?",
            "que horas abrem os portoes no dia do {event} em {city}?",
            "qual a diferenca entre o setor pista, vip e camarote?",
            "quanto custa o plano pro anual da plataforma de eventos?",
            "estudante e professor tem direito a meia-entrada nesse evento?",
            "pode entrar com mochila, garrafa de agua ou powerbank no local?",
            "qual o endereco completo e se tem estacionamento perto do {event}?",
            "tem acessibilidade pra cadeirante e acompanhante no setor escolhido?",
            "o ingresso vip inclui acesso antecipado ou lounge exclusivo?",
            "esse workshop emite certificado digital de participacao no final?",
            "crianca ate quantos anos entra gratis sem precisar de ingresso?",
            "preciso imprimir o ingresso ou posso mostrar direto na tela do celular?",
            "vcs tem desconto pra grupos acima de {n} pessoas ou empresas?",
            "quais recursos estao incluidos na assinatura do clube de beneficios?",
            "qual a politica de meia-entrada solidaria com doacao de alimento?",
            "pode sair e voltar do local do {event} durante o dia?",
            "tem guarda-volumes disponivel dentro do espaco em {city}?",
            "qual a diferenca entre o ingresso online e o presencial?",
            "aceitam carteirinha de estudante digital dme na entrada?",
            "como funciona a fila preferencial pra idosos e gestantes?",
            "tem fidelidade ou multa se eu assinar o plano mensal e sair depois?",
            "me explica melhor como funciona o acesso ao {event} no dia {day}",
            "quanto custa a taxa de conveniencia por ingresso na plataforma?",
        ],
        "val": [
            "quais comprovantes sao aceitos na entrada pra meia-entrada estudantil?",
            "qual a diferenca entre o passe basico e o passe vip do {event}?",
            "menor de idade pode entrar com autorizacao assinada pelos pais?",
            "que horas comeca o credenciamento e a abertura dos portoes em {city}?",
            "o evento oferece certificado de horas complementares?",
            "precisa levar ingresso impresso ou so o qr code no celular basta?",
        ],
        "test": [
            "quanto fica o pacote pra {n} participantes e vcs emitem certificado?",
            "qual a principal diferenca entre os setores pista premium e arquibancada?",
            "que documento preciso apresentar na portaria pra comprovar meia-entrada?",
            "qual a classificacao indicativa e o horario de abertura do {event}?",
            "se eu assinar o plano mensal da plataforma tem contrato de fidelidade?",
            "pode levar comida, agua ou camera fotografica no local em {city}?",
        ],
    },
    "falar_com_humano": {
        "train": [
            "quero falar com um atendente humano por favor",
            "me transfere pra uma pessoa de verdade, o robo nao ta entendendo",
            "nao quero falar com bot, chama alguem do suporte ai",
            "preciso falar com um consultor humano urgente",
            "esse atendimento automatico nao resolve meu caso, passa pra um agente",
            "alguem real pode me responder aqui?",
            "quero abrir uma reclamacao com a ouvidoria ou supervisor",
            "para de mandar menu automatico e chama um atendente",
            "tem alguem disponivel pra falar por telefone ou whatsapp?",
            "preciso conversar com o suporte humano sobre um caso especifico",
            "ja tentei todas as opcoes do menu, quero falar com uma pessoa",
            "me passa pro suporte nivel 2, isso aqui precisa de analise manual",
            "chama o gerente ou responsavel pelo atendimento pfv",
            "falar com atendente",
            "atendimento humano pfv",
            "quero suporte de uma pessoa real agora",
            "bot burro nao entende nada, me passa pra um humano",
            "preciso explicar meu problema pra alguem de verdade",
            "qual o telefone do sac pra falar direto com um atendente?",
            "pode transferir essa conversa pra equipe humana?",
            "nao quero resposta pronta, preciso falar com alguem do time",
            "me conecta com um especialista humano por gentileza",
            "tem como alguem da central me ligar?",
            "encerra o robo e chama um atendente humano",
        ],
        "val": [
            "por favor me transfere pra um atendente real",
            "nao quero mais falar com assistente virtual, chama alguem ai",
            "preciso falar direto com uma pessoa do suporte",
            "esse robo nao resolve, passa pra um humano",
            "tem algum agente disponivel pra assumir esse chat?",
            "quero conversar com a ouvidoria ou um supervisor humano",
        ],
        "test": [
            "me coloca na fila pra falar com um atendente de verdade por favor",
            "chega de menu automatico, quero falar com uma pessoa",
            "preciso que alguem humano analise meu caso pq e bem especifico",
            "pode transferir pro time de atendimento real agora?",
            "nao to conseguindo resolver com o bot, chama um especialista",
            "quero falar com alguem da equipe por voz ou chat humano",
        ],
    },
    "saudacao_encerramento": {
        "train": [
            "oi, bom dia!",
            "ola, boa tarde tudo bem?",
            "boa noite",
            "opa, tudo certo por ai?",
            "e ai blz?",
            "muito obrigado pela ajuda, resolveu tudo!",
            "valeu mesmo, era so isso por hoje",
            "perfeito, obrigado e bom trabalho",
            "show de bola, deu certo aqui, ate mais",
            "brigadao, pode encerrar o atendimento",
            "ok entendi, muito obrigada!",
            "ta otimo, valeu pela atencao, tchau",
            "oi",
            "ola tudo bem",
            "bom dia equipe",
            "boa tarde pessoal",
            "excelente atendimento, parabens e obrigado",
            "era so isso mesmo, forte abraco",
            "beleza, qualquer coisa volto a chamar, valeu",
            "combinado, obrigado!",
            "certo, resolvido aqui, grato",
            "tudo certo entao, boa semana pra vcs",
            "opa bom dia",
            "agradeco demais o retorno rapido, ate logo",
        ],
        "val": [
            "bom dia, tudo bem?",
            "muito obrigado, ja consegui resolver tudo por aqui!",
            "valeu pela ajuda, pode fechar o chamado",
            "ola boa noite",
            "perfeito, era so isso mesmo, tchau!",
            "show, brigadao e otimo dia",
        ],
        "test": [
            "boa tarde, tudo joia?",
            "muito obrigada pelo suporte, deu tudo certo!",
            "era so essa duvida mesmo, valeu e ate a proxima",
            "oi pessoal, bom dia",
            "excelente, resolvido! pode encerrar aqui",
            "beleza, obrigado pela paciencia, bom fim de semana",
        ],
    },
}

# Realistic Out-of-Domain (OOD) / ambiguous messages that MUST trigger FALLBACK
OOD_SAMPLES: list[str] = [
    "vcs contratam dev backend pleno? onde mando meu curriculo?",
    "qual foi o placar do jogo ontem a noite?",
    "receita de bolo de cenoura com cobertura de chocolate",
    "to procurando parceria de influencia no instagram pro meu canal",
    "mandei no grupo errado desculpa kkkkk",
    "alguem sabe que horas abre o cartorio do centro hoje?",
    "escreve um poema sobre cafe e chuva em sao paulo",
    "voce e uma inteligencia artificial ou o chatgpt?",
    "preciso de um advogado trabalhista urgente na zona sul",
    "quanto ta a cotacao do dolar comercial agora?",
    "asdfghjkl 12345 teste teste",
    "oi mae compra pao quando voltar do mercado",
    "quero oferecer meu servico de trafego pago pra empresa de vcs",
    "qual o melhor restaurante japones perto da paulista?",
    "me resume o livro dom casmurro em 3 paragrafos",
    "voces aceitam doacao de roupas usadas?",
    "meu cachorro comeu chocolate o que eu faco socorro",
    "como faz pra declarar imposto de renda de criptomoeda?",
    "opa to anunciando um notebook seminovo interessa?",
    "qual a previsao do tempo pro fim de semana em curitiba?",
    "pode traduzir esse texto em alemao pra portugues?",
    "eu queria saber quem e o dono dessa empresa e qual o cnpj pra processo judicial",
    "queria sugerir uma funcionalidade nova de modo escuro no app",
    "vcs tem vaga de estagio em design grafico remoto?",
    "testando 1 2 3 ignora essa mensagem",
    "kkkkk nem te conto o que aconteceu hoje no trabalho",
    "gostaria de propor uma integracao b2b white-label entre nossas startups",
    "preciso de segunda via da certidao de nascimento",
    "qual comando linux limpa o cache de memoria ram?",
    "vcs patrocinam eventos academicos universitarios?",
    "me indica um filme bom de ficcao cientifica",
    "achei uma vulnerabilidade de seguranca no subdominio de vcs, tem bug bounty?",
    "quero exercer meu direito da lgpd pra exportar e excluir todos os meus dados pessoais",
    "como faco pra virar fornecedor de som e iluminacao dos eventos?",
    "alguem perdeu uma carteira perto da entrada do teatro?",
    "manda o pix da vaquinha do churrasco",
    "nao lembro pq abri esse chat, deixa quieto",
    "estou fazendo uma pesquisa academica sobre atendimento digital, podem responder um form?",
    "tem farmacia 24 horas perto da estacao?",
    "quero denunciar um perfil falso usando o nome da plataforma no instagram",
]

SLOTS = {
    "n": ["2", "3", "4", "5", "7", "10", "15"],
    "code": ["#4821", "#9034", "ING-774", "109283", "#5512", "RES-319"],
    "day": ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"],
    "event": ["o festival", "o show", "o congresso", "o workshop", "a peca", "a palestra", "a exposicao"],
    "city": ["Sao Paulo", "Belo Horizonte", "Curitiba", "Recife", "Campinas", "Porto Alegre"],
}

PREFIXES = [
    "", "", "", "",
    "oi ", "ola ", "bom dia, ", "boa tarde, ", "opa ", "por favor, ", "pessoal, ",
]
SUFFIXES = [
    "", "", "", "",
    " pfv", " obrigado", "!", "??", " urgente", " me ajuda",
]


def _render_variant(template: str, rng: random.Random, add_noise: bool) -> str:
    text = template
    for key, values in SLOTS.items():
        token = "{" + key + "}"
        if token in text:
            text = text.replace(token, rng.choice(values))
    if add_noise:
        prefix = rng.choice(PREFIXES)
        suffix = rng.choice(SUFFIXES)
        if prefix and not text.startswith(("oi", "ola", "bom ", "boa ", "opa")):
            text = prefix + text
        if suffix and not text.endswith(("!", "?")):
            text = text + suffix
        if rng.random() < 0.25:
            text = text.replace("voce", "vc").replace("porque", "pq").replace("nao", "n")
        if rng.random() < 0.15:
            text = text.capitalize()
    return re.sub(r"\s+", " ", text).strip()


def generate_sample_dataset(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Generate realistic PT-BR train/val/test + OOD splits with zero template overlap."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_records: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    seen_norm: set[str] = set()

    multipliers = {"train": 6, "val": 4, "test": 4}

    for label, buckets in INTENT_SCENARIOS.items():
        for split_name in ("train", "val", "test"):
            templates = buckets[split_name]
            target_mult = multipliers[split_name]
            for tmpl in templates:
                attempts = 0
                added = 0
                while added < target_mult and attempts < target_mult * 6:
                    attempts += 1
                    rendered = _render_variant(tmpl, rng, add_noise=(added > 0))
                    norm = normalize_text(rendered)
                    if norm in seen_norm:
                        continue
                    seen_norm.add(norm)
                    split_records[split_name].append({"text": rendered, "label": label})
                    added += 1

    for split_name in ("train", "val", "test"):
        rng.shuffle(split_records[split_name])
        _write_jsonl(out_dir / f"{split_name}.jsonl", split_records[split_name])

    ood_records = [{"text": t, "label": "OOD"} for t in OOD_SAMPLES]
    _write_jsonl(out_dir / "ood.jsonl", ood_records)

    labels = sorted(INTENT_SCENARIOS.keys())
    report = {
        "mode": "sample_ptbr_events_sac",
        "seed": seed,
        "labels": labels,
        "num_labels": len(labels),
        "counts": {k: len(v) for k, v in split_records.items()},
        "ood_count": len(ood_records),
        "per_label_counts": {
            split: dict(Counter(r["label"] for r in rows))
            for split, rows in split_records.items()
        },
        "leakage_check": _verify_no_overlap(split_records),
    }
    (out_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def prepare_real_dataset(
    input_path: Path,
    out_dir: Path,
    text_col: str,
    label_col: str,
    time_col: str | None,
    val_ratio: float,
    test_ratio: float,
    min_class_count: int,
    ood_label: str | None,
    seed: int,
) -> dict[str, Any]:
    """Clean, validate, deduplicate, and split a real JSONL dataset."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    malformed = 0
    missing_text = 0
    missing_label = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            text = obj.get(text_col)
            label = obj.get(label_col)
            if not isinstance(text, str) or not text.strip():
                missing_text += 1
                continue
            if label is None or str(label).strip() == "":
                missing_label += 1
                continue
            rec: dict[str, Any] = {"text": text.strip(), "label": str(label).strip()}
            if time_col and time_col in obj:
                rec["_ts"] = str(obj[time_col])
            raw_rows.append(rec)

    by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_rows:
        by_norm[normalize_text(rec["text"])].append(rec)

    deduped: list[dict[str, Any]] = []
    conflicts_dropped = 0
    exact_dups_removed = 0
    for norm, items in by_norm.items():
        if len(items) > 1:
            exact_dups_removed += len(items) - 1
        label_counts = Counter(i["label"] for i in items)
        if len(label_counts) > 1:
            top_two = label_counts.most_common(2)
            if top_two[0][1] == top_two[1][1]:
                conflicts_dropped += 1
                continue
            chosen_label = top_two[0][0]
            chosen = next(i for i in items if i["label"] == chosen_label)
        else:
            chosen = items[0]
        deduped.append(chosen)

    ood_rows: list[dict[str, str]] = []
    in_domain: list[dict[str, Any]] = []
    for rec in deduped:
        if ood_label and rec["label"] == ood_label:
            ood_rows.append({"text": rec["text"], "label": "OOD"})
        else:
            in_domain.append(rec)

    counts = Counter(r["label"] for r in in_domain)
    dropped_classes = {lbl: c for lbl, c in counts.items() if c < min_class_count}
    in_domain = [r for r in in_domain if r["label"] not in dropped_classes]

    if not in_domain:
        raise ValueError("No valid rows remain after cleaning and class filtering.")

    split_records: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}

    if time_col:
        in_domain.sort(key=lambda r: r.get("_ts", ""))
        n = len(in_domain)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        n_train = max(1, n - n_val - n_test)
        for rec in in_domain[:n_train]:
            split_records["train"].append({"text": rec["text"], "label": rec["label"]})
        for rec in in_domain[n_train : n_train + n_val]:
            split_records["val"].append({"text": rec["text"], "label": rec["label"]})
        for rec in in_domain[n_train + n_val :]:
            split_records["test"].append({"text": rec["text"], "label": rec["label"]})
    else:
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in in_domain:
            by_label[rec["label"]].append(rec)
        for lbl, rows in sorted(by_label.items()):
            rng.shuffle(rows)
            n = len(rows)
            n_test = max(1, int(round(n * test_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_test + n_val >= n:
                n_test = max(1, n // 5)
                n_val = max(1, n // 5)
            n_train = n - n_val - n_test
            for rec in rows[:n_train]:
                split_records["train"].append({"text": rec["text"], "label": rec["label"]})
            for rec in rows[n_train : n_train + n_val]:
                split_records["val"].append({"text": rec["text"], "label": rec["label"]})
            for rec in rows[n_train + n_val :]:
                split_records["test"].append({"text": rec["text"], "label": rec["label"]})
        for split_name in ("train", "val", "test"):
            rng.shuffle(split_records[split_name])

    for split_name in ("train", "val", "test"):
        _write_jsonl(out_dir / f"{split_name}.jsonl", split_records[split_name])
    if ood_rows:
        _write_jsonl(out_dir / "ood.jsonl", ood_rows)

    labels = sorted({r["label"] for r in in_domain})
    report = {
        "mode": "real_jsonl",
        "source": str(input_path),
        "split_strategy": "chronological" if time_col else "stratified",
        "seed": seed,
        "cleaning": {
            "raw_valid_rows": len(raw_rows),
            "malformed_json_lines": malformed,
            "missing_text_rows": missing_text,
            "missing_label_rows": missing_label,
            "exact_duplicates_removed": exact_dups_removed,
            "conflicting_label_ties_dropped": conflicts_dropped,
            "rare_classes_dropped": dropped_classes,
        },
        "labels": labels,
        "num_labels": len(labels),
        "counts": {k: len(v) for k, v in split_records.items()},
        "ood_count": len(ood_rows),
        "leakage_check": _verify_no_overlap(split_records),
    }
    (out_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def _verify_no_overlap(splits: dict[str, list[dict[str, str]]]) -> dict[str, int]:
    sets = {
        name: {hashlib.sha1(normalize_text(r["text"]).encode("utf-8")).hexdigest() for r in rows}
        for name, rows in splits.items()
    }
    return {
        "train_val_overlap": len(sets["train"] & sets["val"]),
        "train_test_overlap": len(sets["train"] & sets["test"]),
        "val_test_overlap": len(sets["val"] & sets["test"]),
    }


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PT-BR decision dataset")
    parser.add_argument("--generate-sample", action="store_true", help="Generate realistic PT-BR events/ticketing SAC seed dataset")
    parser.add_argument("--input", type=Path, help="Input JSONL path for real data")
    parser.add_argument("--out-dir", type=Path, default=Path("data/sample_ptbr"))
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--time-col", type=str, default=None, help="Optional timestamp field for chronological split")
    parser.add_argument("--ood-label", type=str, default=None, help="Optional label name treated as OOD fallback split")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--min-class-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.generate_sample:
        report = generate_sample_dataset(args.out_dir, seed=args.seed)
    elif args.input:
        report = prepare_real_dataset(
            input_path=args.input,
            out_dir=args.out_dir,
            text_col=args.text_col,
            label_col=args.label_col,
            time_col=args.time_col,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            min_class_count=args.min_class_count,
            ood_label=args.ood_label,
            seed=args.seed,
        )
    else:
        parser.error("Pass either --generate-sample or --input <path.jsonl>.")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
