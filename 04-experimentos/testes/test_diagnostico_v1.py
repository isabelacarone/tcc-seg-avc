"""Testes do diagnóstico de vazamento do v1 (`avaliacao.diagnostico_vazamento_v1`) — D-86.

O diagnóstico separa o Dice por imagem das positivas do teste v1 em "com gêmeo
no treino v1" e "sem gêmeo", a partir das máscaras já gravadas. O que ele pode
errar em silêncio, e que tem teste aqui:

1. **gêmeo mal definido**: vizinho em validação ou em outra imagem de teste não é
   vazamento do treino; o limiar de r é inclusivo (r >= limiar);
2. **Dice de outra conta**: tem de ser o de `treinamento.metricas`, o mesmo das
   tabelas do 05-03;
3. **ordem**: sem calibração aprovada a CLI recusa ANTES de ler split ou predição
   (o τ não pode ter sido escolhido olhando o teste v1, T-06.1-25);
4. **leitura de modelo ou reserva no registro D-80**: o módulo lê arquivos, não
   roda modelo; a varredura AST impede que isso mude sem querer (T-06.1-26).
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from avaliacao import bootstrap
from avaliacao import diagnostico_vazamento_v1 as modulo
from preprocessamento.auditoria_cega import GateNaoAprovado
from treinamento import metricas
from treinamento.inferencia import COLUNAS_PREDICOES

CAMINHO_MODULO = Path(modulo.__file__)
LADO = 16
SEMENTE = 42
N_REAMOSTRAGENS_TESTE = 200


def _aresta(id_a: str, id_b: str, r: float, grupo: str = "Bleeding") -> dict:
    return {"grupo_a": grupo, "id_a": id_a, "grupo_b": grupo, "id_b": id_b, "r": r}


# --- gemeos_no_treino ----------------------------------------------------------


def test_gemeos_no_treino():
    split = {"1": "teste", "2": "treino", "3": "teste", "4": "validacao", "5": "teste", "6": "teste"}
    arestas = [
        _aresta("1", "2", 0.96),  # teste -> treino, r 0,96
        _aresta("3", "4", 0.99),  # teste -> validação: não conta
        _aresta("5", "6", 0.99),  # teste -> teste: não conta
    ]
    assert modulo.gemeos_no_treino(arestas, split, limiar=0.95) == {"1"}
    assert modulo.gemeos_no_treino(arestas, split, limiar=0.98) == set()


def test_gemeos_no_treino_aceita_a_aresta_nos_dois_sentidos_e_limiar_inclusivo():
    split = {"1": "teste", "2": "treino"}
    # O teste aparece como `id_b`; r exatamente no limiar entra.
    arestas = [_aresta("2", "1", 0.95)]
    assert modulo.gemeos_no_treino(arestas, split, limiar=0.95) == {"1"}


def test_gemeos_no_treino_nao_inclui_ids_do_treino():
    split = {"1": "treino", "2": "treino", "3": "teste"}
    assert modulo.gemeos_no_treino([_aresta("1", "2", 0.99)], split, limiar=0.95) == set()


def test_gemeos_no_treino_recusa_id_fora_do_split():
    with pytest.raises(ValueError, match="999"):
        modulo.gemeos_no_treino([_aresta("1", "999", 0.99)], {"1": "teste"}, limiar=0.95)


def test_gemeos_no_treino_ignora_aresta_para_imagem_externa():
    split = {"1": "teste", "2": "treino"}
    arestas = [_aresta("1", "900", 0.99), _aresta("1", "2", 0.96)]
    assert modulo.gemeos_no_treino(arestas, split, limiar=0.95, ids_externos={"900"}) == {"1"}
    assert modulo.gemeos_no_treino(arestas[:1], split, limiar=0.95, ids_externos={"900"}) == set()


# --- dice_por_imagem -----------------------------------------------------------


def test_dice_por_imagem_bate_com_metricas():
    rng = np.random.default_rng(0)
    for _ in range(5):
        predita = rng.random((LADO, LADO)) > 0.5
        referencia = rng.random((LADO, LADO)) > 0.5
        assert modulo.dice_por_imagem(predita, referencia) == metricas.dice_binario(
            predita, referencia
        )


# --- comparar_com_e_sem_gemeo ---------------------------------------------------


def test_comparar_com_e_sem_gemeo():
    dices = {"1": 1.0, "2": 1.0, "3": 1.0, "4": 0.5, "5": 0.5, "6": 0.5}
    gemeos = {"1", "2", "3"}
    saida = modulo.comparar_com_e_sem_gemeo(
        dices, gemeos, semente=SEMENTE, n_reamostragens=N_REAMOSTRAGENS_TESTE
    )
    assert saida["com_gemeo"]["n"] == 3
    assert saida["sem_gemeo"]["n"] == 3
    assert saida["com_gemeo"]["media"] == pytest.approx(1.0)
    assert saida["sem_gemeo"]["media"] == pytest.approx(0.5)
    assert saida["diferenca_media"] == pytest.approx(0.5)
    esperado = bootstrap.ic_percentil(
        [0.5, 0.5, 0.5], semente=SEMENTE, n_reamostragens=N_REAMOSTRAGENS_TESTE
    )
    assert saida["sem_gemeo"]["ic"] == esperado.como_dicionario()
    assert saida["com_gemeo"]["ic"]["semente"] == SEMENTE


def test_comparar_com_e_sem_gemeo_inclui_o_agregado_quando_ha_componentes():
    dices = {"1": 1.0, "2": 0.5}
    componentes = {"1": (10, 10), "2": (2, 4)}
    saida = modulo.comparar_com_e_sem_gemeo(
        dices, {"1"}, semente=SEMENTE, n_reamostragens=N_REAMOSTRAGENS_TESTE, componentes=componentes
    )
    # Um lado com um só elemento: razão de somas = 10/10 e 2/4.
    assert saida["com_gemeo"]["dice_agregado"] == pytest.approx(1.0)
    assert saida["sem_gemeo"]["dice_agregado"] == pytest.approx(0.5)


def test_comparar_com_e_sem_gemeo_lado_vazio_nao_inventa_numero():
    saida = modulo.comparar_com_e_sem_gemeo(
        {"1": 0.8, "2": 0.6}, set(), semente=SEMENTE, n_reamostragens=N_REAMOSTRAGENS_TESTE
    )
    assert saida["com_gemeo"] == {"n": 0, "media": None, "ic": None}
    assert saida["diferenca_media"] is None
    assert saida["sem_gemeo"]["n"] == 2


def test_comparar_recusa_gemeo_que_nao_e_positiva():
    with pytest.raises(ValueError, match="9"):
        modulo.comparar_com_e_sem_gemeo(
            {"1": 0.8}, {"9"}, semente=SEMENTE, n_reamostragens=N_REAMOSTRAGENS_TESTE
        )


# --- varreduras AST -------------------------------------------------------------


def _importados(caminho: Path) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
        if isinstance(no, ast.Import):
            nomes.update(alias.name for alias in no.names)
        elif isinstance(no, ast.ImportFrom):
            base = no.module or ""
            nomes.add(base)
            nomes.update(f"{base}.{alias.name}" for alias in no.names)
    return nomes


def _chamados(caminho: Path) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
        if isinstance(no, ast.Call):
            if isinstance(no.func, ast.Name):
                nomes.add(no.func.id)
            elif isinstance(no.func, ast.Attribute):
                nomes.add(no.func.attr)
    return nomes


def test_nao_importa_torch_nem_avaliar():
    proibidos = ("torch", "avaliacao.avaliar", "avaliacao.inferir_teste", "treinamento.inferencia")
    for nome in _importados(CAMINHO_MODULO):
        for proibido in proibidos:
            assert nome != proibido and not nome.startswith(proibido + "."), nome


def test_nao_reserva_leitura():
    """Sem modelo, sem registro D-80: o diagnóstico só lê arquivos já gravados."""
    assert "reservar_leitura" not in _chamados(CAMINHO_MODULO)
    assert "avaliacao.registro_leituras" not in _importados(CAMINHO_MODULO)


def test_chama_a_porta_do_teste_so_depois_da_calibracao():
    """`exigir_calibracao_registrada` vem antes de `carregar_split_de_avaliacao` em `principal`."""
    arvore = ast.parse(CAMINHO_MODULO.read_text(encoding="utf-8"))
    principal = next(
        no for no in ast.walk(arvore) if isinstance(no, ast.FunctionDef) and no.name == "principal"
    )
    ordem = []
    for no in ast.walk(principal):
        if isinstance(no, ast.Call):
            nome = no.func.id if isinstance(no.func, ast.Name) else getattr(no.func, "attr", "")
            if nome in {"exigir_calibracao_registrada", "carregar_split_de_avaliacao"}:
                ordem.append((no.lineno, nome))
    assert [n for _, n in sorted(ordem)][:1] == ["exigir_calibracao_registrada"]


# --- CLI ------------------------------------------------------------------------


def test_recusa_sem_calibracao(tmp_path, monkeypatch, capsys):
    """Sem `calibracao_tau.json` aprovado: erro antes de ler split ou predição."""

    def nao_deve_ler(*argumentos, **nomeados):
        raise AssertionError("o teste v1 foi lido antes da calibração aprovada")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", nao_deve_ler)
    monkeypatch.setattr(modulo, "ler_arestas", nao_deve_ler)
    monkeypatch.setattr(modulo, "_ler_indice_predicoes", nao_deve_ler)

    codigo = modulo.principal(
        [
            "--calibracao", str(tmp_path / "ausente.json"),
            "--arestas", str(tmp_path / "arestas.csv"),
            "--split-v1", str(tmp_path / "split.csv"),
            "--split-externo", str(tmp_path / "externo.csv"),
            "--predicoes-unet", str(tmp_path / "u"),
            "--predicoes-nnunet", str(tmp_path / "n"),
            "--raiz-saida", str(tmp_path),
            "--destino", str(tmp_path / "saida"),
        ]
    )
    assert codigo == 1
    assert "ausente" in capsys.readouterr().err
    assert not (tmp_path / "saida").exists()


# Cenário sintético ponta a ponta: 2 positivas com gêmeo (teste 1, 2), 2 sem (3, 4),
# 1 negativa (5). Treino: 10 e 11. Validação: 20.
LINHAS_SPLIT = [
    ("1", "Bleeding", "teste"), ("2", "Bleeding", "teste"), ("3", "Bleeding", "teste"),
    ("4", "Bleeding", "teste"), ("5", "Normal", "teste"),
    ("10", "Bleeding", "treino"), ("11", "Bleeding", "treino"), ("20", "Bleeding", "validacao"),
]


def _quadrado(lado: int) -> np.ndarray:
    mascara = np.zeros((LADO, LADO), dtype=np.uint8)
    mascara[2 : 2 + lado, 2 : 2 + lado] = 1
    return mascara


def _montar_cenario(tmp_path: Path) -> dict[str, Path]:
    cache = tmp_path / "saida" / "preproc" / "v1"
    colunas = [
        "id", "grupo", "classe", "rotulo", "caminho_hu", "caminho_mascara", "split", "tercil",
        "estrato", "area_px", "area_mm2", "fracao_area", "linhas_validas", "colunas_validas",
        "spacing_efetivo_linha", "spacing_efetivo_coluna", "alvo_trilha_b", "avaliacao_trilha_b",
        "sha256_pixeldata",
    ]
    caminho_split = tmp_path / "split_interno.csv"
    with caminho_split.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        for identificador, classe, split in LINHAS_SPLIT:
            positiva = classe == "Bleeding"
            relativo = f"mascara/{classe}/{identificador}.npy"
            referencia = _quadrado(6) if positiva else np.zeros((LADO, LADO), dtype=np.uint8)
            (cache / "mascara" / classe).mkdir(parents=True, exist_ok=True)
            np.save(cache / relativo, referencia)
            escritor.writerow(
                {
                    "id": identificador, "grupo": classe, "classe": classe,
                    "rotulo": int(positiva), "caminho_hu": f"hu/{classe}/{identificador}.npy",
                    "caminho_mascara": relativo, "split": split, "tercil": 1,
                    "estrato": f"{classe}_t1", "area_px": int(referencia.sum()),
                    "area_mm2": 1.0, "fracao_area": 0.1, "linhas_validas": LADO,
                    "colunas_validas": LADO, "spacing_efetivo_linha": 0.5,
                    "spacing_efetivo_coluna": 0.5, "alvo_trilha_b": str(positiva).lower(),
                    "avaliacao_trilha_b": "true", "sha256_pixeldata": "0" * 64,
                }
            )

    caminho_arestas = tmp_path / "arestas.csv"
    with caminho_arestas.open("w", encoding="utf-8", newline="") as fh:
        fh.write("grupo_a,id_a,grupo_b,id_b,r\n")
        fh.write("Bleeding,1,Bleeding,10,0.960000\n")  # gêmeo a 0,95, não a 0,98
        fh.write("Bleeding,2,Bleeding,11,0.990000\n")  # gêmeo nos dois limiares
        fh.write("Bleeding,3,Bleeding,20,0.990000\n")  # só validação: não é gêmeo
        fh.write("Bleeding,3,Bleeding,4,0.990000\n")  # teste com teste: não é gêmeo
        fh.write("Bleeding,4,Bleeding,900,0.990000\n")  # External_Test: ignorada
    caminho_externo = tmp_path / "split_externo.csv"
    caminho_externo.write_text("id,split\n900,externo\n", encoding="utf-8", newline="\n")

    raizes = {}
    for nome, lado_predito in (("unet", 6), ("nnunet", 4)):
        raiz_execucao = tmp_path / nome
        raiz_predicoes = raiz_execucao / "predicoes" / "teste"
        (raiz_predicoes / "mascara" / "Bleeding").mkdir(parents=True)
        (raiz_predicoes / "mascara" / "Normal").mkdir(parents=True)
        with (raiz_predicoes / "predicoes.csv").open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(COLUNAS_PREDICOES), lineterminator="\n")
            escritor.writeheader()
            for identificador, classe, split in LINHAS_SPLIT:
                if split != "teste":
                    continue
                predita = _quadrado(lado_predito if classe == "Bleeding" else 0)
                relativo = f"predicoes/teste/mascara/{classe}/{identificador}.npy"
                np.save(raiz_execucao / relativo, predita)
                escritor.writerow(
                    {
                        "id": identificador, "grupo": classe, "classe": classe, "split": "teste",
                        "caminho_predicao": relativo, "caminho_probabilidade": "",
                        "area_predita_px": int(predita.sum()),
                    }
                )
        (raiz_predicoes / "predicoes.json").write_text(
            json.dumps({"split": "teste"}), encoding="utf-8"
        )
        raizes[nome] = raiz_predicoes
    return {
        "split": caminho_split, "externo": caminho_externo, "arestas": caminho_arestas, "unet": raizes["unet"],
        "nnunet": raizes["nnunet"], "raiz_saida": tmp_path / "saida",
    }


def test_principal_ponta_a_ponta(tmp_path, monkeypatch):
    cenario = _montar_cenario(tmp_path)
    chamadas = []
    monkeypatch.setattr(
        modulo, "exigir_calibracao_registrada",
        lambda caminho: chamadas.append(caminho) or {"tau": 0.9},
    )
    monkeypatch.setattr(modulo, "commit_git", lambda *a, **k: {"commit": "abc", "branch": "x"})
    (tmp_path / "calibracao_tau.json").write_text('{"tau": 0.9}', encoding="utf-8")
    destino = tmp_path / "resultado"
    codigo = modulo.principal(
        [
            "--calibracao", str(tmp_path / "calibracao_tau.json"),
            "--arestas", str(cenario["arestas"]),
            "--split-v1", str(cenario["split"]),
            "--split-externo", str(cenario["externo"]),
            "--predicoes-unet", str(cenario["unet"]),
            "--predicoes-nnunet", str(cenario["nnunet"]),
            "--raiz-saida", str(cenario["raiz_saida"]),
            "--destino", str(destino),
            "--n-reamostragens", str(N_REAMOSTRAGENS_TESTE),
        ]
    )
    assert codigo == 0
    assert chamadas  # a pré-condição de ordem rodou
    bruto = (destino / "diagnostico.json").read_bytes()
    assert b"\r\n" not in bruto
    saida = json.loads(bruto.decode("utf-8"))
    assert saida["n_positivas_teste"] == 4
    for modelo in ("U-Net", "nnU-Net"):
        por_limiar = saida["modelos"][modelo]["por_limiar"]
        assert set(por_limiar) == {"0.95", "0.98"}
        assert por_limiar["0.95"]["com_gemeo"]["n"] == 2
        assert por_limiar["0.95"]["sem_gemeo"]["n"] == 2
        assert por_limiar["0.98"]["com_gemeo"]["n"] == 1
        assert por_limiar["0.98"]["sem_gemeo"]["n"] == 3
    # U-Net prediz exatamente a referência (Dice 1); nnU-Net, um quadrado 4 contra 6.
    assert saida["modelos"]["U-Net"]["dice_medio_todas_positivas"] == pytest.approx(1.0)
    esperado = metricas.dice_binario(_quadrado(4), _quadrado(6))
    assert saida["modelos"]["nnU-Net"]["dice_medio_todas_positivas"] == pytest.approx(esperado)
    assert "depois de ver o teste" in saida["enquadramento"]
    assert set(saida["proveniencia"]) >= {"sha256_split_v1", "sha256_arestas", "commit"}


def test_principal_recusa_calibracao_nao_aprovada(tmp_path, monkeypatch):
    def recusa(caminho):
        raise GateNaoAprovado("calibração não registrada")

    monkeypatch.setattr(modulo, "exigir_calibracao_registrada", recusa)
    codigo = modulo.principal(
        [
            "--calibracao", str(tmp_path / "c.json"), "--arestas", str(tmp_path / "a.csv"),
            "--split-v1", str(tmp_path / "s.csv"), "--split-externo", str(tmp_path / "e.csv"),
            "--predicoes-unet", str(tmp_path / "u"),
            "--predicoes-nnunet", str(tmp_path / "n"), "--raiz-saida", str(tmp_path),
            "--destino", str(tmp_path / "d"),
        ]
    )
    assert codigo == 1
