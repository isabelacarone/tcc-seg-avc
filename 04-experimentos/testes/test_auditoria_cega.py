"""Testes da auditoria visual às cegas (PREP-05; D-82, D-71, D-83, D-89).

Estes testes existem porque `auditoria_cega.py` guarda as regras que decidem se o
critério de pseudo-paciente é confiável (gate, D-71) e qual τ vale (D-83). Uma
regra errada aqui não quebra nada: só decide o caminho da fase 06.1 inteira (split
v2 + retreino de cinco modelos, ou manter o v1) pela razão errada. Por isso cada
limite tem um caso na fronteira (15 de 60 "não sei" passa, 16 falha) e cada regra
tem um caso em que ela é a única a falhar.

Sem GPU e sem a base real: as arestas são sintéticas e os splits, fictícios.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import cohen_kappa_score

from preprocessamento import auditoria_cega
from preprocessamento.auditoria_cega import (
    FAIXAS_DE_R,
    PARES_POR_FAIXA,
    GateNaoAprovado,
    ParAuditoria,
    RegrasAlteradas,
    avaliar_gate,
    combinar_avaliadores,
    exigir_calibracao_registrada,
    exigir_gate_aprovado,
    faixa_de,
    ler_respostas,
    maior_componente,
    principal,
    regras_canonicas,
    sha256_das_regras,
    sortear_pares,
    tabela_por_faixa,
)
from preprocessamento.materializar import raiz_do_cache
from preprocessamento.pseudo_pacientes import COLUNAS_ARESTAS

N_POOL_INTERNO = 6630
COMPONENTES_PEQUENOS = {0.90: 30, 0.93: 20, 0.95: 10, 0.97: 5, 0.98: 3}


# --------------------------------------------------------------------------- #
# Construção das entradas sintéticas
# --------------------------------------------------------------------------- #
def _arestas_aleatorias(semente: int = 123, n_nos: int = 400, n_arestas: int = 1500):
    """Arestas sintéticas sobre 400 nós, com r espalhado pelas cinco faixas.

    Nós 0-299 são treino/validação, 300-349 são teste v1 e 350-399 não constam do
    split interno (externos). Um mesmo nó aparece em várias arestas e em faixas
    diferentes, como na base real: sem isso a regra de não repetir imagem seria
    testada sobre um caso fácil demais.
    """
    gerador = np.random.default_rng(semente)
    split_por_id: dict[str, str] = {}
    for no in range(n_nos):
        if no < 300:
            split_por_id[str(no)] = "treino" if no % 3 else "validacao"
        elif no < 350:
            split_por_id[str(no)] = "teste"
    arestas: list[dict] = []
    vistas: set[tuple[int, int]] = set()
    while len(arestas) < n_arestas:
        a, b = sorted(int(x) for x in gerador.choice(n_nos, size=2, replace=False))
        if (a, b) in vistas:
            continue
        vistas.add((a, b))
        faixa = int(gerador.integers(0, len(FAIXAS_DE_R)))
        inferior, superior = FAIXAS_DE_R[faixa]
        topo = superior if superior is not None else 1.0
        r = round(float(gerador.uniform(inferior, topo - 1e-4)), 6)
        arestas.append(
            {"grupo_a": "Bleeding", "id_a": str(a), "grupo_b": "Normal", "id_b": str(b), "r": r}
        )
    return arestas, split_por_id


def _pares_sinteticos() -> list[ParAuditoria]:
    """60 pares fictícios, 12 por faixa, na ordem das faixas (só para a tabela)."""
    return [
        ParAuditoria(
            ordem=ordem,
            arquivo=f"par_{ordem:03d}.png",
            grupo_a="Bleeding",
            id_a=str(2 * ordem),
            grupo_b="Bleeding",
            id_b=str(2 * ordem + 1),
            r=FAIXAS_DE_R[(ordem - 1) // 12][0] + 0.001,
            faixa=(ordem - 1) // 12,
            esquerda="a",
        )
        for ordem in range(1, 61)
    ]


def _respostas(contagens):
    """`contagens` = (n_sim, n_nao, n_nao_sei) por faixa; devolve ordem -> resposta."""
    respostas: dict[int, str] = {}
    ordem = 1
    for n_sim, n_nao, n_nao_sei in contagens:
        for valor, quantas in (("sim", n_sim), ("nao", n_nao), ("nao sei", n_nao_sei)):
            for _ in range(quantas):
                respostas[ordem] = valor
                ordem += 1
    assert len(respostas) == 60
    return respostas


def _tabela(contagens):
    return tabela_por_faixa(_respostas(contagens), _pares_sinteticos())


def _gate(contagens, componentes=None, n_pool=N_POOL_INTERNO):
    return avaliar_gate(
        _tabela(contagens),
        n_pares_total=60,
        maior_componente_por_tau=componentes or COMPONENTES_PEQUENOS,
        n_pool_interno=n_pool,
    )


# Faixa alta com 11 sim / 1 nao e a primeira faixa baixa; (b) e a separação por r.
CONTAGENS_BOAS = [(2, 9, 1), (7, 5, 0), (9, 2, 1), (8, 1, 3), (11, 1, 0)]


def _escrever_respostas(caminho, valores, *, bom=True, cabecalho=None):
    """CSV `;` como o Excel pt-BR grava; `valores` é uma lista de (ordem, resposta)."""
    cabecalho = cabecalho or "ordem;arquivo;mesmo_paciente;observacao"
    linhas = [cabecalho] + [f"{ordem};par_{ordem:03d}.png;{valor};" for ordem, valor in valores]
    caminho.write_bytes(
        (("﻿" if bom else "") + "\n".join(linhas) + "\n").encode("utf-8")
    )
    return caminho


# --------------------------------------------------------------------------- #
# Faixas e sorteio (D-82)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("r", "esperada"),
    [
        (0.8999, None),
        (0.90, 0),
        (0.9299, 0),
        (0.93, 1),
        (0.9499, 1),
        (0.95, 2),
        (0.97, 3),
        (0.9799, 3),
        (0.98, 4),
        (1.0, 4),
    ],
)
def test_faixa_de(r, esperada):
    """As fronteiras pertencem à faixa de cima: [inferior, superior), a última aberta."""
    assert faixa_de(r) == esperada


def test_sortear_pares_so_treino_validacao():
    """T-06.1-20: nenhuma ponta de par sorteado é teste v1, externo ou fora do split."""
    arestas, split_por_id = _arestas_aleatorias()
    pares = sortear_pares(arestas, split_por_id, semente=42)
    for par in pares:
        assert split_por_id.get(par.id_a) in {"treino", "validacao"}, par
        assert split_por_id.get(par.id_b) in {"treino", "validacao"}, par


def test_sortear_pares_12_por_faixa_sem_repetir_imagem():
    arestas, split_por_id = _arestas_aleatorias()
    pares = sortear_pares(arestas, split_por_id, semente=42)

    assert len(pares) == 5 * PARES_POR_FAIXA == 60
    assert Counter(par.faixa for par in pares) == {faixa: 12 for faixa in range(5)}
    imagens = [i for par in pares for i in (par.id_a, par.id_b)]
    assert len(imagens) == len(set(imagens)), "uma imagem apareceu em dois pares"
    assert [par.ordem for par in pares] == list(range(1, 61))
    assert [par.arquivo for par in pares] == [f"par_{ordem:03d}.png" for ordem in range(1, 61)]
    for par in pares:
        assert faixa_de(par.r) == par.faixa


def test_sortear_pares_ordem_embaralhada_e_lado_sorteado():
    """A ordem das faixas e o lado esquerdo não podem delatar o r a quem julga."""
    arestas, split_por_id = _arestas_aleatorias()
    pares = sortear_pares(arestas, split_por_id, semente=42)
    faixas = [par.faixa for par in pares]
    assert faixas != sorted(faixas), "a ordem global não foi embaralhada"
    assert {par.esquerda for par in pares} == {"a", "b"}


def test_sortear_pares_deterministico():
    arestas, split_por_id = _arestas_aleatorias()
    primeira = sortear_pares(arestas, split_por_id, semente=42)
    segunda = sortear_pares(list(reversed(arestas)), split_por_id, semente=42)
    outra = sortear_pares(arestas, split_por_id, semente=7)

    assert primeira == segunda, "a ordem das arestas na entrada não pode mudar o sorteio"
    assert [(p.id_a, p.id_b) for p in primeira] != [(p.id_a, p.id_b) for p in outra]


def test_sortear_pares_insuficiente_levanta():
    """Faixa com menos de 12 pares disjuntos é erro, nunca amostra menor em silêncio."""
    arestas, split_por_id = _arestas_aleatorias()
    # Faixa 2 passa a ter só 5 pares disjuntos: todo o resto dela é refeito em torno de 10 nós.
    sem_faixa_2 = [a for a in arestas if faixa_de(a["r"]) != 2]
    split_por_id.update({str(no): "treino" for no in range(1000, 1010)})
    cinco = [
        {
            "grupo_a": "Bleeding",
            "id_a": str(1000 + 2 * k),
            "grupo_b": "Bleeding",
            "id_b": str(1001 + 2 * k),
            "r": 0.96,
        }
        for k in range(5)
    ]
    with pytest.raises(ValueError, match=r"0\.95") as erro:
        sortear_pares(sem_faixa_2 + cinco, split_por_id, semente=42)
    assert "5 pares disjuntos" in str(erro.value)


# --------------------------------------------------------------------------- #
# Leitura e combinação das respostas
# --------------------------------------------------------------------------- #
def test_ler_respostas_normaliza(tmp_path):
    caminho = _escrever_respostas(
        tmp_path / "r.csv", [(1, " Sim"), (2, "NÃO"), (3, "não sei"), (4, "Nao Sei"), (5, "nao")]
    )
    assert ler_respostas(caminho, {1, 2, 3, 4, 5}) == {
        1: "sim",
        2: "nao",
        3: "nao sei",
        4: "nao sei",
        5: "nao",
    }


def test_ler_respostas_ignora_linha_totalmente_vazia(tmp_path):
    """Excel deixa `;;;` no fim da planilha; linha sem nenhuma célula não carrega informação."""
    caminho = tmp_path / "r.csv"
    caminho.write_bytes(
        "﻿ordem;arquivo;mesmo_paciente;observacao\n1;par_001.png;sim;\n;;;\n".encode("utf-8")
    )
    assert ler_respostas(caminho, {1}) == {1: "sim"}


@pytest.mark.parametrize(
    ("valores", "trecho"),
    [
        ([(1, "sim"), (2, "nao"), (3, "sim")], "faltam"),
        ([(1, "sim"), (2, "talvez"), (3, "sim"), (4, "nao")], "talvez"),
        ([(1, "sim"), (2, ""), (3, "sim"), (4, "nao")], "vazi"),
        ([(1, "sim"), (2, "sim"), (2, "nao"), (3, "sim"), (4, "nao")], "repetid"),
        ([(1, "sim"), (2, "sim"), (3, "sim"), (4, "nao"), (9, "sim")], "fora da chave"),
    ],
)
def test_ler_respostas_rejeita(tmp_path, valores, trecho):
    """Falha fechada: linha faltante, valor estranho, ordem repetida ou fora da chave."""
    caminho = _escrever_respostas(tmp_path / "r.csv", valores)
    with pytest.raises(ValueError, match=trecho):
        ler_respostas(caminho, {1, 2, 3, 4})


def test_ler_respostas_rejeita_cabecalho_errado(tmp_path):
    caminho = _escrever_respostas(
        tmp_path / "r.csv", [(1, "sim")], cabecalho="numero;arquivo;resposta;observacao"
    )
    with pytest.raises(ValueError, match="cabeçalho"):
        ler_respostas(caminho, {1})


def test_ler_respostas_rejeita_arquivo_que_nao_e_utf8(tmp_path):
    """Excel em pt-BR grava ANSI por padrão: erro explícito em vez de "nÃ£o" lido como valor."""
    caminho = tmp_path / "r.csv"
    caminho.write_bytes(
        "ordem;arquivo;mesmo_paciente;observacao\n1;par_001.png;sim;não sei bem\n".encode("cp1252")
    )
    with pytest.raises(ValueError, match="UTF-8"):
        ler_respostas(caminho, {1})


def test_combinar_avaliadores():
    a = {1: "sim", 2: "sim", 3: "nao", 4: "nao sei", 5: "nao", 6: "sim"}
    b = {1: "sim", 2: "nao", 3: "nao", 4: "nao sei", 5: "sim", 6: "sim"}
    combinadas, kappa = combinar_avaliadores(a, b)

    assert combinadas == {1: "sim", 2: "nao sei", 3: "nao", 4: "nao sei", 5: "nao sei", 6: "sim"}
    esperado = cohen_kappa_score([a[o] for o in sorted(a)], [b[o] for o in sorted(b)])
    assert kappa == pytest.approx(esperado)


def test_combinar_avaliadores_exige_as_mesmas_ordens():
    with pytest.raises(ValueError, match="mesmas"):
        combinar_avaliadores({1: "sim", 2: "nao"}, {1: "sim"})


def test_combinar_avaliadores_kappa_indefinido_vira_nan():
    """Dois avaliadores que só disseram "sim": kappa é 0/0; vira nan, sem aviso solto."""
    combinadas, kappa = combinar_avaliadores({1: "sim", 2: "sim"}, {1: "sim", 2: "sim"})
    assert combinadas == {1: "sim", 2: "sim"}
    assert np.isnan(kappa)


# --------------------------------------------------------------------------- #
# Tabela e gate (D-71, D-83, D-89)
# --------------------------------------------------------------------------- #
def test_tabela_denominador_sim_mais_nao():
    """D-89: fração = sim / (sim + não); "não sei" fica fora do denominador."""
    contagens = [(6, 3, 3), (0, 0, 12), (12, 0, 0), (0, 12, 0), (1, 1, 10)]
    tabela = _tabela(contagens)

    assert tabela[0]["fracao_sim"] == pytest.approx(6 / 9)
    assert (tabela[0]["n_sim"], tabela[0]["n_nao"], tabela[0]["n_nao_sei"]) == (6, 3, 3)
    assert tabela[1]["fracao_sim"] is None, "faixa só com 'nao sei' não tem fração"
    assert tabela[2]["fracao_sim"] == 1.0
    assert tabela[3]["fracao_sim"] == 0.0
    assert tabela[4]["fracao_sim"] == pytest.approx(0.5)
    assert [linha["n_pares"] for linha in tabela] == [12] * 5
    assert [linha["limite_inferior"] for linha in tabela] == [f[0] for f in FAIXAS_DE_R]


def test_tabela_exige_resposta_para_todo_par():
    respostas = _respostas(CONTAGENS_BOAS)
    del respostas[7]
    with pytest.raises(ValueError, match="7"):
        tabela_por_faixa(respostas, _pares_sinteticos())


def test_gate_passa_e_tau():
    resultado = _gate(CONTAGENS_BOAS)

    assert resultado["gate"] == "passou"
    assert resultado["motivos"] == []
    assert resultado["tau_d83"] == 0.93
    assert resultado["tau"] == 0.93
    assert resultado["subiu_faixa"] is False
    assert resultado["condicao_a"]["passou"] is True
    assert resultado["condicao_b"]["passou"] is True
    assert resultado["condicao_c"]["passou"] is True
    assert resultado["condicao_c"]["n_nao_sei"] == 5


def test_gate_falha_condicao_a():
    contagens = list(CONTAGENS_BOAS)
    contagens[4] = (10, 2, 0)  # 10/12 = 83% < 90%
    resultado = _gate(contagens)

    assert resultado["gate"] == "falhou"
    assert resultado["tau"] is None
    assert resultado["condicao_a"]["passou"] is False
    assert any("D-71(a)" in motivo for motivo in resultado["motivos"])
    assert not any("D-71(b)" in motivo for motivo in resultado["motivos"])


def test_gate_condicao_a_aceita_exatamente_90_por_cento():
    contagens = list(CONTAGENS_BOAS)
    contagens[4] = (9, 1, 2)  # 9/10 = 90%: o limite é inclusivo
    assert _gate(contagens)["condicao_a"]["passou"] is True


def test_gate_falha_condicao_b():
    contagens = list(CONTAGENS_BOAS)
    contagens[0] = (7, 5, 0)  # as duas faixas abaixo de 0,95 com >= 50% de sim
    contagens[1] = (6, 6, 0)
    resultado = _gate(contagens)

    assert resultado["gate"] == "falhou"
    assert resultado["condicao_b"]["passou"] is False
    assert any("D-71(b)" in motivo for motivo in resultado["motivos"])
    assert resultado["tau_d83"] == 0.90


def test_gate_falha_condicao_c():
    contagens = [(2, 6, 4), (6, 2, 4), (6, 2, 4), (6, 2, 4), (11, 1, 0)]  # 16 "nao sei" em 60
    resultado = _gate(contagens)

    assert resultado["gate"] == "falhou"
    assert resultado["condicao_c"]["passou"] is False
    assert any("D-71(c)" in motivo for motivo in resultado["motivos"])
    outras = [m for m in resultado["motivos"] if "D-71(c)" not in m]
    assert outras == [], f"só a condição (c) deveria falhar: {outras}"


def test_gate_condicao_c_aceita_exatamente_25_por_cento():
    contagens = [(2, 6, 4), (6, 2, 4), (6, 2, 4), (6, 3, 3), (11, 1, 0)]  # 15 em 60
    resultado = _gate(contagens)
    assert resultado["condicao_c"]["passou"] is True
    assert resultado["gate"] == "passou"


def test_gate_condicao_b_ignora_faixa_sem_resposta_valida():
    """Faixa só com "nao sei" não tem fração: não conta como faixa que separa."""
    contagens = [(0, 0, 12), (7, 5, 0), (9, 2, 1), (8, 1, 3), (11, 1, 0)]
    resultado = _gate(contagens)
    assert resultado["condicao_b"]["passou"] is False


def test_tau_literal_d83():
    """τ é a faixa mais baixa com >= 50%, mesmo com uma intermediária abaixo de 50%."""
    contagens = [(6, 6, 0), (4, 6, 2), (9, 2, 1), (8, 2, 2), (11, 1, 0)]
    resultado = _gate(contagens)

    assert resultado["tau_d83"] == 0.90
    assert resultado["tau"] == 0.90
    assert resultado["gate"] == "passou"


def test_gate_sem_faixa_com_metade_de_sim():
    contagens = [(2, 9, 1), (3, 8, 1), (4, 7, 1), (5, 6, 1), (5, 6, 1)]
    resultado = _gate(contagens)

    assert resultado["gate"] == "falhou"
    assert resultado["tau_d83"] is None
    assert any("D-83 sem faixa com >= 50%" in motivo for motivo in resultado["motivos"])


def test_componente_sobe_uma_faixa():
    componentes = {0.90: 400, 0.93: 100, 0.95: 60, 0.97: 5, 0.98: 3}
    resultado = _gate(CONTAGENS_BOAS, componentes)

    assert resultado["tau_d83"] == 0.93
    assert resultado["subiu_faixa"] is True
    assert resultado["tau"] == 0.95
    assert resultado["gate"] == "passou"


@pytest.mark.parametrize(("maior", "sobe"), [(66, False), (67, True)])
def test_componente_limite_de_um_por_cento(maior, sobe):
    """1% de 6.630 é 66,3: 66 imagens passam, 67 não (a regra diz "mais de 1%")."""
    componentes = {**COMPONENTES_PEQUENOS, 0.93: maior}
    resultado = _gate(CONTAGENS_BOAS, componentes)
    assert resultado["subiu_faixa"] is sobe


def test_componente_sobe_e_ainda_viola():
    componentes = {0.90: 400, 0.93: 100, 0.95: 80, 0.97: 5, 0.98: 3}
    resultado = _gate(CONTAGENS_BOAS, componentes)

    assert resultado["gate"] == "falhou"
    assert resultado["tau"] is None
    assert any("D-83/D-71 componente" in motivo for motivo in resultado["motivos"])


def test_componente_na_faixa_mais_alta_nao_tem_para_onde_subir():
    contagens = [(2, 9, 1), (3, 8, 1), (4, 7, 1), (5, 6, 1), (11, 1, 0)]  # só a faixa >= 0,98
    componentes = {**COMPONENTES_PEQUENOS, 0.98: 100}
    resultado = _gate(contagens, componentes)

    assert resultado["tau_d83"] == 0.98
    assert resultado["gate"] == "falhou"
    assert any("D-83/D-71 componente" in motivo for motivo in resultado["motivos"])


def test_gate_exige_o_componente_de_cada_tau_usado():
    with pytest.raises(ValueError, match="0.93"):
        _gate(CONTAGENS_BOAS, {0.90: 3, 0.95: 3})


# --------------------------------------------------------------------------- #
# Maior componente do pool interno
# --------------------------------------------------------------------------- #
def test_maior_componente_so_do_pool_interno_e_por_tau():
    arestas = [
        {"grupo_a": "G", "id_a": "1", "grupo_b": "G", "id_b": "2", "r": 0.99},
        {"grupo_a": "G", "id_a": "2", "grupo_b": "G", "id_b": "3", "r": 0.94},
        {"grupo_a": "G", "id_a": "3", "grupo_b": "G", "id_b": "4", "r": 0.91},
        # Ponte externa: ligaria {1,2,3,4} a 5 e 6 se o externo entrasse no pool interno.
        {"grupo_a": "G", "id_a": "4", "grupo_b": "External_Test", "id_b": "900", "r": 0.99},
        {"grupo_a": "G", "id_a": "5", "grupo_b": "External_Test", "id_b": "900", "r": 0.99},
    ]
    pool = ["1", "2", "3", "4", "5", "6"]

    assert maior_componente(arestas, pool, 0.90) == 4
    assert maior_componente(arestas, pool, 0.93) == 3
    assert maior_componente(arestas, pool, 0.95) == 2
    assert maior_componente(arestas, pool, 0.98) == 2


def test_maior_componente_pool_sem_arestas_e_um():
    assert maior_componente([], ["1", "2", "3"], 0.93) == 1


# --------------------------------------------------------------------------- #
# Regras pré-registradas e exigência do gate
# --------------------------------------------------------------------------- #
def test_regras_canonicas_trazem_a_convencao_d89():
    regras = regras_canonicas()
    json.dumps(regras)  # serializável
    assert regras["denominador"] == "sim+nao"
    assert regras["pares_por_faixa"] == 12
    assert regras["faixas_de_r"][-1] == [0.98, None]
    assert regras["splits_auditaveis"] == ["treino", "validacao"]


def test_sha256_das_regras_estavel():
    assert sha256_das_regras() == sha256_das_regras()
    assert len(sha256_das_regras()) == 64


@pytest.mark.parametrize(
    ("nome", "novo"),
    [
        ("FAIXAS_DE_R", ((0.90, 0.94), (0.94, None))),
        ("PARES_POR_FAIXA", 13),
        ("LIMITE_SIM_FAIXA_ALTA", 0.85),
        ("LIMITE_SIM_SEPARACAO", 0.40),
        ("LIMITE_R_SEPARACAO", 0.93),
        ("LIMITE_NAO_SEI", 0.30),
        ("LIMITE_SIM_TAU", 0.45),
        ("FRACAO_MAX_COMPONENTE", 0.02),
        ("SUBIDAS_MAXIMAS_DE_FAIXA", 2),
        ("RESPOSTAS_VALIDAS", ("sim", "nao")),
        ("SPLITS_AUDITAVEIS", frozenset({"treino"})),
        ("CONVENCAO_DENOMINADOR", "sim+nao+nao sei"),
    ],
)
def test_sha256_das_regras_sensivel_a_cada_constante(monkeypatch, nome, novo):
    original = sha256_das_regras()
    monkeypatch.setattr(auditoria_cega, nome, novo)
    assert sha256_das_regras() != original, f"mudar {nome} não mudou o hash das regras"


def _calibracao(tmp_path, *, gate="passou", tau=0.93, aprovacao=True, regras=None):
    conteudo = {
        "sha256_regras": regras or sha256_das_regras(),
        "gate": gate,
        "tau": tau,
    }
    if aprovacao:
        conteudo["aprovacao"] = {"decisao": "aprovado", "data": "2026-12-03", "nota": "ok"}
    caminho = tmp_path / "calibracao_tau.json"
    caminho.write_text(json.dumps(conteudo), encoding="utf-8")
    return caminho


def test_exigir_gate_aprovado_devolve_tau(tmp_path):
    assert exigir_gate_aprovado(_calibracao(tmp_path)) == 0.93


def test_exigir_gate_aprovado_recusa_arquivo_ausente(tmp_path):
    with pytest.raises(GateNaoAprovado, match="caminho A"):
        exigir_gate_aprovado(tmp_path / "nao_existe.json")


def test_exigir_gate_aprovado_recusa_gate_falhou(tmp_path):
    caminho = _calibracao(tmp_path, gate="falhou", tau=None)
    with pytest.raises(GateNaoAprovado, match="caminho A"):
        exigir_gate_aprovado(caminho)


def test_exigir_gate_aprovado_recusa_sem_aprovacao(tmp_path):
    caminho = _calibracao(tmp_path, aprovacao=False)
    with pytest.raises(GateNaoAprovado, match="caminho A"):
        exigir_gate_aprovado(caminho)


def test_exigir_gate_aprovado_recusa_regras_alteradas(tmp_path):
    caminho = _calibracao(tmp_path, regras="0" * 64)
    with pytest.raises(RegrasAlteradas):
        exigir_gate_aprovado(caminho)


def test_exigir_calibracao_registrada_aceita_gate_falhou_com_aprovacao(tmp_path):
    caminho = _calibracao(tmp_path, gate="falhou", tau=None)
    assert exigir_calibracao_registrada(caminho)["gate"] == "falhou"


def test_exigir_calibracao_registrada_recusa_sem_aprovacao(tmp_path):
    caminho = _calibracao(tmp_path, gate="falhou", tau=None, aprovacao=False)
    with pytest.raises(GateNaoAprovado, match="aprovação"):
        exigir_calibracao_registrada(caminho)


def test_exigir_calibracao_registrada_recusa_regras_alteradas(tmp_path):
    caminho = _calibracao(tmp_path, gate="falhou", tau=None, regras="0" * 64)
    with pytest.raises(RegrasAlteradas):
        exigir_calibracao_registrada(caminho)


# --------------------------------------------------------------------------- #
# CLI: montar / calibrar / registrar-aprovacao / exigir-gate
# --------------------------------------------------------------------------- #
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
NOME_CHAVE = "NAO-ABRIR-chave_auditoria.csv"

# Arestas entre imagens de treino/validação (ids 100-123): dois pares disjuntos por
# faixa, mais arestas sobrepostas (100-120, 116-121) que o sorteio tem de evitar. Toda
# escolha gulosa completa 2 pares por faixa: um par fica livre de qualquer sobreposição.
ARESTAS_DE_TREINO = [
    ("100", "101", 0.91),
    ("102", "103", 0.92),
    ("100", "120", 0.915),
    ("104", "105", 0.94),
    ("106", "107", 0.935),
    ("108", "109", 0.96),
    ("110", "111", 0.955),
    ("112", "113", 0.975),
    ("114", "115", 0.972),
    ("116", "117", 0.99),
    ("118", "119", 0.985),
    ("116", "121", 0.995),
]
# Pontas no teste v1 (200-203, `teste`) ou no externo (300-301): nunca auditáveis. As
# imagens 200-203, 300 e 301 NÃO têm arquivo no cache: se `montar` tentasse ler
# o pixel de alguma delas, o teste quebraria.
ARESTAS_FORA_DA_AMOSTRA = [
    ("100", "200", 0.91),
    ("200", "201", 0.99),
    ("116", "300", 0.99),
    ("105", "202", 0.94),
]
GRUPO_POR_PRIMEIRO_DIGITO = {"2": "Ischemia", "3": "External_Test"}
N_PREENCHIMENTO = 500  # imagens do pool sem aresta: fazem 1% do pool maior que os componentes
RESPOSTAS_QUE_PASSAM = {0: ["nao", "nao"], 1: ["sim", "nao"], 2: ["sim", "sim"], 3: ["sim", "nao sei"], 4: ["sim", "sim"]}
RESPOSTAS_QUE_FALHAM = {0: ["nao", "nao"], 1: ["nao", "nao"], 2: ["nao", "nao"], 3: ["nao", "nao"], 4: ["nao", "sim"]}


def _hu_da_imagem(identificador: int) -> np.ndarray:
    """HU 512x512 distinta por id, com valores abaixo de 0 e acima de 80 para exercitar a janela."""
    linhas = np.arange(512)[:, None] * 2
    colunas = np.arange(512)[None, :]
    return ((linhas + colunas + 7 * identificador) % 120 - 20).astype(np.int16)


def _janela_de_referencia(hu: np.ndarray) -> np.ndarray:
    """WL 40 / WW 80: [0, 80] HU viram [0, 255], recortado (D-82)."""
    return np.rint(np.clip(hu.astype(np.float64) / 80.0, 0.0, 1.0) * 255.0).astype(np.uint8)


def _grupo_de(identificador: str) -> str:
    return GRUPO_POR_PRIMEIRO_DIGITO.get(identificador[0], "Bleeding")


@pytest.fixture
def montado(tmp_path):
    """Cenário sintético já montado por `montar` (2 pares por faixa, semente 42)."""
    raiz_saida = tmp_path / "saida"
    raiz_cache = raiz_do_cache(raiz_saida, "v1")
    linhas_indice = []
    hu_por_id: dict[str, np.ndarray] = {}
    todos = (
        [(i, "Bleeding") for i in range(100, 124)]
        + [(i, "Ischemia") for i in range(200, 204)]
        + [(i, "External_Test") for i in (300, 301)]
        + [(1000 + i, "Normal") for i in range(N_PREENCHIMENTO)]
    )
    for identificador, grupo in todos:
        relativo = f"hu/{grupo}/{identificador}.npy"
        linhas_indice.append(
            {
                "id": str(identificador),
                "grupo": grupo,
                "caminho_origem": f"{grupo}/DICOM/{identificador}.dcm",
                "caminho_hu": relativo,
            }
        )
        if 100 <= identificador < 124:
            destino_hu = raiz_cache / relativo
            destino_hu.parent.mkdir(parents=True, exist_ok=True)
            hu = _hu_da_imagem(identificador)
            np.save(destino_hu, hu)
            hu_por_id[str(identificador)] = hu

    def escrever(caminho, colunas, linhas):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(linhas)
        return caminho

    caminho_indice = escrever(
        raiz_cache / "indice_cache.csv", ("id", "grupo", "caminho_origem", "caminho_hu"), linhas_indice
    )
    split_v1 = escrever(
        tmp_path / "split_interno.csv",
        ("id", "grupo", "split"),
        [
            {"id": str(i), "grupo": "Bleeding", "split": "treino" if i % 2 else "validacao"}
            for i in range(100, 124)
        ]
        + [{"id": str(i), "grupo": "Ischemia", "split": "teste"} for i in range(200, 204)],
    )
    arestas = escrever(
        tmp_path / "arestas.csv",
        COLUNAS_ARESTAS,
        [
            {
                "grupo_a": _grupo_de(a),
                "id_a": a,
                "grupo_b": _grupo_de(b),
                "id_b": b,
                "r": f"{r:.6f}",
            }
            for a, b, r in ARESTAS_DE_TREINO + ARESTAS_FORA_DA_AMOSTRA
        ],
    )
    cenario = {
        "raiz_saida": raiz_saida,
        "indice": caminho_indice,
        "split_v1": split_v1,
        "arestas": arestas,
        "destino": tmp_path / "saida" / "auditoria-cega-v2",
        "preregistro": tmp_path / "repositorio" / "preregistro.json",
        "calibracao": tmp_path / "repositorio" / "calibracao_tau.json",
        "hu_por_id": hu_por_id,
        "tmp_path": tmp_path,
    }
    assert principal(_argumentos_montar(cenario)) == 0
    return cenario


def _argumentos_montar(cenario, **trocas):
    argumentos = {
        "--indice": cenario["indice"],
        "--raiz-saida": cenario["raiz_saida"],
        "--arestas": cenario["arestas"],
        "--split-v1": cenario["split_v1"],
        "--destino": cenario["destino"],
        "--preregistro": cenario["preregistro"],
        "--pares-por-faixa": 2,
    }
    argumentos.update(trocas)
    return ["montar"] + [str(item) for par in argumentos.items() for item in par]


def _ler_chave(cenario):
    caminho = cenario["destino"] / "chave" / NOME_CHAVE
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _planilha_por_faixa(cenario, caminho, por_faixa):
    """Escreve as respostas de `por_faixa[faixa]` (em ordem) nos pares dessa faixa."""
    restantes = {faixa: list(valores) for faixa, valores in por_faixa.items()}
    valores = [
        (int(linha["ordem"]), restantes[int(linha["faixa"])].pop(0)) for linha in _ler_chave(cenario)
    ]
    return _escrever_respostas(caminho, sorted(valores))


def _argumentos_calibrar(cenario, respostas, **extra):
    argumentos = {
        "--destino": cenario["destino"],
        "--respostas": respostas,
        "--arestas": cenario["arestas"],
        "--indice": cenario["indice"],
        "--preregistro": cenario["preregistro"],
        "--saida": cenario["calibracao"],
    }
    argumentos.update(extra)
    return ["calibrar"] + [str(item) for par in argumentos.items() for item in par]


def _sha256_do_arquivo(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def _tipos_de_bloco_png(conteudo: bytes) -> list[str]:
    assert conteudo[:8] == b"\x89PNG\r\n\x1a\n"
    posicao, tipos = 8, []
    while posicao < len(conteudo):
        (tamanho,) = struct.unpack(">I", conteudo[posicao : posicao + 4])
        tipos.append(conteudo[posicao + 4 : posicao + 8].decode("ascii"))
        posicao += 12 + tamanho
    return tipos


def test_montar_grava_png_sem_metadados(montado):
    pngs = sorted((montado["destino"] / "pares").iterdir())
    assert [p.name for p in pngs] == [f"par_{n:03d}.png" for n in range(1, 11)]
    for png in pngs:
        imagem = Image.open(png)
        assert imagem.mode == "L"
        assert imagem.size == (512 + 8 + 512, 512)
        assert imagem.info == {}
        assert set(_tipos_de_bloco_png(png.read_bytes())) <= {"IHDR", "IDAT", "IEND"}, (
            "o PNG carrega bloco auxiliar (texto, data, resolução) que poderia vazar algo"
        )


def test_montar_png_tem_o_lado_certo_e_separador_neutro(montado):
    """A imagem à esquerda é a que a chave diz, na janela WL 40/WW 80, e o meio é neutro."""
    for linha in _ler_chave(montado):
        quadro = np.asarray(Image.open(montado["destino"] / "pares" / linha["arquivo"]))
        esquerda, direita = (linha["id_a"], linha["id_b"])[:: 1 if linha["esquerda"] == "a" else -1]
        assert np.array_equal(quadro[:, :512], _janela_de_referencia(montado["hu_por_id"][esquerda]))
        assert np.array_equal(quadro[:, 520:], _janela_de_referencia(montado["hu_por_id"][direita]))
        assert np.unique(quadro[:, 512:520]).size == 1


def test_montar_planilha(montado):
    bruto = (montado["destino"] / "respostas.csv").read_bytes()
    assert bruto.startswith(b"\xef\xbb\xbf")
    linhas = bruto.decode("utf-8-sig").splitlines()
    assert linhas[0] == "ordem;arquivo;mesmo_paciente;observacao"
    assert linhas[1:] == [f"{n};par_{n:03d}.png;;" for n in range(1, 11)]
    assert b"\r" not in bruto


def test_montar_chave_e_preregistro(montado):
    caminho_chave = montado["destino"] / "chave" / NOME_CHAVE
    cabecalho = caminho_chave.read_text(encoding="utf-8").splitlines()[0]
    assert cabecalho == "ordem,arquivo,grupo_a,id_a,grupo_b,id_b,r,faixa,esquerda"
    prereg = json.loads(montado["preregistro"].read_text(encoding="utf-8"))

    assert prereg["sha256_chave"] == _sha256_do_arquivo(caminho_chave)
    assert set(prereg["sha256_pngs"]) == {f"par_{n:03d}.png" for n in range(1, 11)}
    for nome, hash_png in prereg["sha256_pngs"].items():
        assert hash_png == _sha256_do_arquivo(montado["destino"] / "pares" / nome)
    assert prereg["sha256_planilha_em_branco"] == _sha256_do_arquivo(montado["destino"] / "respostas.csv")
    assert prereg["semente"] == 42
    assert prereg["pares_por_faixa"] == 2
    assert prereg["n_pares"] == 10
    assert prereg["faixas_de_r"] == [list(faixa) for faixa in FAIXAS_DE_R]
    assert prereg["candidatos_por_faixa"] == [3, 2, 2, 2, 3]


def test_preregistro_guarda_as_regras(montado):
    prereg = json.loads(montado["preregistro"].read_text(encoding="utf-8"))
    assert prereg["regras"] == regras_canonicas()
    assert prereg["sha256_regras"] == sha256_das_regras()
    assert set(prereg["frases"]) >= {"D-71", "D-82", "D-83", "D-89", "teste_v1_como_no"}
    assert "só como nós do grafo de pixels" in prereg["frases"]["teste_v1_como_no"]
    assert "sem rótulo" in prereg["frases"]["teste_v1_como_no"]
    assert "sim+não" in prereg["frases"]["D-89"]


def test_preregistro_nao_revela_a_amostra_nem_tem_carimbo_de_tempo(montado):
    """Só hashes e contagens agregadas; nada que ligue um número de par a um r, id ou faixa."""
    prereg = json.loads(montado["preregistro"].read_text(encoding="utf-8"))
    assert set(prereg) == {
        "semente",
        "n_pares",
        "pares_por_faixa",
        "faixas_de_r",
        "candidatos_por_faixa",
        "regra_sem_repeticao",
        "regras",
        "sha256_regras",
        "frases",
        "sha256_chave",
        "sha256_pngs",
        "sha256_planilha_em_branco",
    }
    texto = montado["preregistro"].read_text(encoding="utf-8")
    assert "\r" not in texto
    for linha in _ler_chave(montado):
        assert f",{linha['id_a']}," not in texto and f'"{linha["id_a"]}"' not in texto


def test_montar_so_usa_treino_e_validacao(montado):
    permitidos = {str(i) for i in range(100, 124)}
    for linha in _ler_chave(montado):
        assert {linha["id_a"], linha["id_b"]} <= permitidos
    imagens = [i for linha in _ler_chave(montado) for i in (linha["id_a"], linha["id_b"])]
    assert len(imagens) == len(set(imagens))


def test_montar_recusa_destino_com_chave(montado):
    antes = _sha256_do_arquivo(montado["preregistro"])
    outro_preregistro = montado["tmp_path"] / "outro" / "preregistro.json"
    with pytest.raises(ValueError, match="já existe"):
        principal(_argumentos_montar(montado, **{"--preregistro": outro_preregistro}))
    assert not outro_preregistro.exists()
    assert _sha256_do_arquivo(montado["preregistro"]) == antes


def test_montar_recusa_preregistro_existente(montado):
    """A amostra é sorteada uma vez: outro destino não pode sobrescrever o pré-registro."""
    with pytest.raises(ValueError, match="pré-registro"):
        principal(
            _argumentos_montar(montado, **{"--destino": montado["tmp_path"] / "saida" / "auditoria-2"})
        )
    assert not (montado["tmp_path"] / "saida" / "auditoria-2").exists()


def test_montar_recusa_destino_dentro_do_repositorio(montado):
    """T-06.1-18: a chave e os PNGs ficam fora do git, nunca dentro da árvore do repositório."""
    dentro = RAIZ_REPOSITORIO / "auditoria-que-nao-deve-existir"
    outro_preregistro = montado["tmp_path"] / "outro" / "preregistro.json"
    with pytest.raises(ValueError, match="repositório"):
        principal(
            _argumentos_montar(
                montado, **{"--destino": dentro, "--preregistro": outro_preregistro}
            )
        )
    assert not dentro.exists()


def test_calibrar_grava_json(montado):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    assert principal(_argumentos_calibrar(montado, respostas)) == 0

    bruto = montado["calibracao"].read_bytes()
    assert b"\r" not in bruto
    calibracao = json.loads(bruto.decode("utf-8"))
    prereg = json.loads(montado["preregistro"].read_text(encoding="utf-8"))
    assert calibracao["regras"] == regras_canonicas()
    assert calibracao["sha256_regras"] == sha256_das_regras() == prereg["sha256_regras"]
    assert calibracao["sha256_chave"] == prereg["sha256_chave"]
    assert calibracao["sha256_respostas"] == _sha256_do_arquivo(respostas)
    assert calibracao["n_pares_total"] == 10
    assert calibracao["n_pool_interno"] == 24 + 4 + N_PREENCHIMENTO  # tudo menos o externo
    assert set(calibracao["maior_componente_por_tau"]) == {"0.90", "0.93", "0.95", "0.97", "0.98"}
    # Componentes (só o pool interno; a aresta 116-300 do externo não conta; 202 é teste v1 e entra como nó):
    assert calibracao["maior_componente_por_tau"] == {
        "0.90": 5, "0.93": 3, "0.95": 3, "0.97": 3, "0.98": 3,
    }
    assert [linha["n_sim"] for linha in calibracao["tabela_por_faixa"]] == [0, 1, 2, 1, 2]
    assert calibracao["condicao_a"]["passou"] is True
    assert calibracao["condicao_b"]["passou"] is True
    assert calibracao["condicao_c"]["passou"] is True
    assert calibracao["tau_d83"] == 0.93
    assert calibracao["tau"] == 0.93
    assert calibracao["gate"] == "passou"
    assert calibracao["motivos"] == []
    assert calibracao["n_avaliadores"] == 1
    assert calibracao["kappa"] is None


def test_calibrar_com_orientador_registra_kappa(montado):
    pesquisadora = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    divergente = {faixa: list(valores) for faixa, valores in RESPOSTAS_QUE_PASSAM.items()}
    divergente[2] = ["sim", "nao"]  # diverge num par da faixa 2
    orientador = _planilha_por_faixa(
        montado, montado["tmp_path"] / "respostas_orientador.csv", divergente
    )
    assert principal(
        _argumentos_calibrar(montado, pesquisadora, **{"--respostas-orientador": orientador})
    ) == 0

    calibracao = json.loads(montado["calibracao"].read_text(encoding="utf-8"))
    assert calibracao["n_avaliadores"] == 2
    assert calibracao["sha256_respostas_orientador"] == _sha256_do_arquivo(orientador)
    assert isinstance(calibracao["kappa"], float)
    assert 0.0 < calibracao["kappa"] < 1.0
    # a divergência virou "nao sei": a faixa 2 passa a ter um "nao sei" a mais
    assert calibracao["tabela_por_faixa"][2]["n_nao_sei"] == 1


def test_calibrar_recusa_chave_diferente_da_pre_registrada(montado):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    caminho_chave = montado["destino"] / "chave" / NOME_CHAVE
    caminho_chave.write_bytes(caminho_chave.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="chave"):
        principal(_argumentos_calibrar(montado, respostas))
    assert not montado["calibracao"].exists()


def test_calibrar_recusa_png_alterado(montado):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    png = montado["destino"] / "pares" / "par_003.png"
    png.write_bytes(png.read_bytes() + b"x")
    with pytest.raises(ValueError, match="par_003.png"):
        principal(_argumentos_calibrar(montado, respostas))
    assert not montado["calibracao"].exists()


def test_calibrar_recusa_respostas_invalidas_sem_gravar(montado):
    respostas = montado["tmp_path"] / "respostas.csv"
    _escrever_respostas(respostas, [(n, "talvez") for n in range(1, 11)])
    with pytest.raises(ValueError, match="talvez"):
        principal(_argumentos_calibrar(montado, respostas))
    assert not montado["calibracao"].exists()


def test_calibrar_recusa_regras_alteradas(montado, monkeypatch):
    """Mudar uma constante depois do `montar` é ajustar a regra depois do pré-registro."""
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    monkeypatch.setattr(auditoria_cega, "LIMITE_NAO_SEI", 0.30)
    with pytest.raises(RegrasAlteradas, match="limite_nao_sei"):
        principal(_argumentos_calibrar(montado, respostas))
    assert not montado["calibracao"].exists()


def test_registrar_aprovacao(montado):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    principal(_argumentos_calibrar(montado, respostas))
    antes = json.loads(montado["calibracao"].read_text(encoding="utf-8"))

    codigo = principal(
        [
            "registrar-aprovacao",
            "--calibracao", str(montado["calibracao"]),
            "--data", "2026-12-03",
            "--nota", "Aprovado: regras aplicadas como pré-registradas.",
        ]
    )
    depois = json.loads(montado["calibracao"].read_text(encoding="utf-8"))

    assert codigo == 0
    assert depois.pop("aprovacao") == {
        "decisao": "aprovado",
        "data": "2026-12-03",
        "nota": "Aprovado: regras aplicadas como pré-registradas.",
    }
    assert depois == antes, "registrar a aprovação alterou outro campo"


def test_registrar_aprovacao_recusa_data_invalida_e_segunda_aprovacao(montado):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    principal(_argumentos_calibrar(montado, respostas))
    base = ["registrar-aprovacao", "--calibracao", str(montado["calibracao"]), "--nota", "ok"]

    with pytest.raises(ValueError, match="AAAA-MM-DD"):
        principal(base + ["--data", "03/12/2026"])
    assert principal(base + ["--data", "2026-12-03"]) == 0
    with pytest.raises(ValueError, match="já"):
        principal(base + ["--data", "2026-12-04"])


def test_exigir_gate_codigo_de_saida(montado, capsys):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    principal(_argumentos_calibrar(montado, respostas))
    exigir = ["exigir-gate", "--calibracao", str(montado["calibracao"])]

    capsys.readouterr()
    assert principal(exigir) == 1, "gate passou mas sem aprovação registrada"
    assert "caminho A" in capsys.readouterr().err

    principal(
        ["registrar-aprovacao", "--calibracao", str(montado["calibracao"]), "--data", "2026-12-03", "--nota", "ok"]
    )
    capsys.readouterr()
    assert principal(exigir) == 0
    assert capsys.readouterr().out.strip() == "0.93"


def test_exigir_gate_sai_1_quando_o_gate_falhou_mesmo_aprovado(montado, capsys):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_FALHAM)
    principal(_argumentos_calibrar(montado, respostas))
    calibracao = json.loads(montado["calibracao"].read_text(encoding="utf-8"))
    assert calibracao["gate"] == "falhou"
    assert calibracao["tau"] is None
    principal(
        ["registrar-aprovacao", "--calibracao", str(montado["calibracao"]), "--data", "2026-12-03", "--nota", "ok"]
    )

    capsys.readouterr()
    assert principal(["exigir-gate", "--calibracao", str(montado["calibracao"])]) == 1
    assert "caminho A" in capsys.readouterr().err


def test_exigir_gate_recusa_regras_alteradas(montado, monkeypatch, capsys):
    respostas = _planilha_por_faixa(montado, montado["tmp_path"] / "respostas.csv", RESPOSTAS_QUE_PASSAM)
    principal(_argumentos_calibrar(montado, respostas))
    principal(
        ["registrar-aprovacao", "--calibracao", str(montado["calibracao"]), "--data", "2026-12-03", "--nota", "ok"]
    )
    monkeypatch.setattr(auditoria_cega, "PARES_POR_FAIXA", 13)

    capsys.readouterr()
    assert principal(["exigir-gate", "--calibracao", str(montado["calibracao"])]) == 1
    assert "pares_por_faixa" in capsys.readouterr().err
