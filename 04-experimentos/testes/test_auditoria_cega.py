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

import json
from collections import Counter

import numpy as np
import pytest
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
    regras_canonicas,
    sha256_das_regras,
    sortear_pares,
    tabela_por_faixa,
)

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
