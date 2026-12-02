"""Testes da guarda do teste congelado (PREP-06, D-22).

A guarda é por construção, e estes testes existem para que ela continue sendo:
um `ValueError` pode ser removido num refactor sem que nada mais quebre, e o
vazamento resultante só apareceria no número final do artigo — tarde demais
(D-17).
"""

from __future__ import annotations

import ast
import csv
import inspect
from pathlib import Path

import pytest

from avaliacao.dados_avaliacao import carregar_split_de_avaliacao
from preprocessamento.gerar_splits import COLUNAS_SPLIT
from treinamento.dados import RegistroSplit, carregar_split

PASTA_TREINAMENTO = Path(__file__).resolve().parents[1] / "treinamento"


def _csv_de_split(tmp_path):
    caminho = tmp_path / "split_interno.csv"
    linhas = []
    for identificador, split in enumerate(("treino", "validacao", "teste", "externo"), start=1):
        linhas.append(
            {
                "id": str(identificador),
                "grupo": "Bleeding",
                "classe": "Bleeding",
                "rotulo": 1,
                "caminho_hu": f"hu/Bleeding/{identificador}.npy",
                "caminho_mascara": f"mascara/Bleeding/{identificador}.npy",
                "split": split,
                "tercil": 2,
                "estrato": "Bleeding_t2",
                "area_px": 400,
                "area_mm2": "100.000000",
                "fracao_area": "0.001526",
                "linhas_validas": 512,
                "colunas_validas": 512,
                "spacing_efetivo_linha": "0.500000",
                "spacing_efetivo_coluna": "0.500000",
                "alvo_trilha_b": "true",
                "avaliacao_trilha_b": "true",
                "sha256_pixeldata": f"pixel{identificador:059d}",
            }
        )
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(COLUNAS_SPLIT), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return caminho


def test_carregar_split_recusa_teste(tmp_path):
    caminho = _csv_de_split(tmp_path)
    with pytest.raises(ValueError, match="'teste'"):
        carregar_split(caminho, "teste")


def test_carregar_split_aceita_treino_e_validacao(tmp_path):
    caminho = _csv_de_split(tmp_path)
    for split in ("treino", "validacao"):
        registros = carregar_split(caminho, split)
        assert len(registros) == 1
        assert isinstance(registros[0], RegistroSplit)
        assert registros[0].split == split
        # Tipos convertidos, não strings cruas: um `rotulo` em texto seria
        # verdadeiro em qualquer teste booleano, inclusive para "0".
        assert registros[0].rotulo == 1
        assert registros[0].alvo_trilha_b is True


def test_nao_existe_parametro_que_libere_o_teste():
    assinatura = inspect.signature(carregar_split)
    assert list(assinatura.parameters) == ["caminho_csv", "split"]
    assert all(p.default is inspect.Parameter.empty for p in assinatura.parameters.values())


def test_funcao_de_avaliacao_le_teste_e_externo(tmp_path):
    caminho = _csv_de_split(tmp_path)
    for split in ("teste", "externo"):
        assert carregar_split_de_avaliacao(caminho, split)[0].split == split
    with pytest.raises(ValueError, match="'treino'"):
        carregar_split_de_avaliacao(caminho, "treino")


def test_carregar_split_de_avaliacao_externo():
    """D-61: o split externo carrega as 200 imagens da External_Test.

    Lê só o CSV (metadados), nunca uma imagem. A função já aceitava "externo";
    faltava a prova sobre o arquivo real.
    """
    caminho = (
        Path(__file__).resolve().parents[2] / "02-dados" / "splits" / "split_externo.csv"
    )
    registros = carregar_split_de_avaliacao(caminho, "externo")
    assert len(registros) == 200
    assert {reg.split for reg in registros} == {"externo"}
    assert sum(reg.rotulo for reg in registros) == 70


def test_nenhum_modulo_de_treinamento_importa_avaliacao():
    """A guarda que não depende de ninguém ler a docstring (D-22)."""
    modulos = sorted(PASTA_TREINAMENTO.glob("*.py"))
    assert modulos, f"nenhum modulo em {PASTA_TREINAMENTO}"
    for modulo in modulos:
        arvore = ast.parse(modulo.read_text(encoding="utf-8"), filename=str(modulo))
        for no in ast.walk(arvore):
            if isinstance(no, ast.Import):
                nomes = [alias.name for alias in no.names]
            elif isinstance(no, ast.ImportFrom):
                nomes = [no.module or ""]
            else:
                continue
            for nome in nomes:
                assert not nome.split(".")[0] == "avaliacao", (
                    f"{modulo.name} importa {nome!r}: o teste congelado ficaria a uma linha "
                    "de distância de qualquer código de treino (D-22)"
                )
