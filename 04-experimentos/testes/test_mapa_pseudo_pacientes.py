"""Testes do leitor fail-closed do `pseudo_pacientes.csv` (`avaliacao.mapa_pseudo_pacientes`).

O IC por pseudo-paciente (D-79) é só tão honesto quanto o mapa imagem -> grupo: uma
imagem sem linha que virasse grupo unitário devolveria o IC por imagem com o nome
de IC por grupo. Cada recusa abaixo é uma forma de isso acontecer em silêncio
(T-06.1-48). Fixtures sintéticas em `tmp_path`: nunca o split v2 real.
"""

from __future__ import annotations

import ast
import csv
import hashlib
from pathlib import Path

import pytest

from avaliacao import mapa_pseudo_pacientes as modulo

COLUNAS = (
    "id", "grupo", "pseudo_paciente", "classe_do_grupo", "tercil_do_grupo",
    "estrato_do_grupo", "tamanho_do_grupo", "assinatura", "split",
)


def _escrever(caminho: Path, linhas: list[tuple[str, str, str, str, str]], colunas=COLUNAS) -> Path:
    """Cada linha: (id, grupo, pseudo_paciente, classe_do_grupo, split)."""
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n", extrasaction="ignore")
        escritor.writeheader()
        for id_, grupo, pseudo, classe, split in linhas:
            escritor.writerow(
                {
                    "id": id_, "grupo": grupo, "pseudo_paciente": pseudo, "classe_do_grupo": classe,
                    "tercil_do_grupo": "1", "estrato_do_grupo": "x", "tamanho_do_grupo": "1",
                    "assinatura": "a", "split": split,
                }
            )
    return caminho


BASE = [
    ("1", "Bleeding", "pp1", "Bleeding", "teste"),
    ("2", "Bleeding", "pp1", "Bleeding", "teste"),
    ("3", "Normal", "pp2", "Normal", "teste"),
    ("1", "Normal", "pp9", "Normal", "treino"),
    ("7", "External_Test", "pe1", "externo_positivo", "externo"),
]


def test_le_so_as_linhas_do_split_pedido(tmp_path):
    caminho = _escrever(tmp_path / "pp.csv", BASE)
    assert modulo.ler_pseudo_pacientes(caminho, "teste") == {
        ("Bleeding", "1"): ("pp1", "Bleeding"),
        ("Bleeding", "2"): ("pp1", "Bleeding"),
        ("Normal", "3"): ("pp2", "Normal"),
    }
    assert modulo.ler_pseudo_pacientes(caminho, "externo") == {
        ("External_Test", "7"): ("pe1", "externo_positivo")
    }


def test_unidades_na_ordem_das_chaves(tmp_path):
    mapa = modulo.ler_pseudo_pacientes(_escrever(tmp_path / "pp.csv", BASE), "teste")
    grupos, classes = modulo.unidades_das_imagens(
        [("Normal", "3"), ("Bleeding", "2"), ("Bleeding", "1")], mapa
    )
    assert grupos == ["pp2", "pp1", "pp1"]
    assert classes == ["Normal", "Bleeding", "Bleeding"]


def test_chave_ausente_levanta_citando_grupo_e_id(tmp_path):
    mapa = modulo.ler_pseudo_pacientes(_escrever(tmp_path / "pp.csv", BASE), "teste")
    with pytest.raises(ValueError, match=r"\('Normal', '4'\)") as erro:
        modulo.unidades_das_imagens([("Normal", "3"), ("Normal", "4")], mapa)
    assert "grupo unitário implícito" in str(erro.value)


def test_arquivo_ausente_e_recusado(tmp_path):
    with pytest.raises(FileNotFoundError, match="pseudo_pacientes.csv"):
        modulo.ler_pseudo_pacientes(tmp_path / "nao-existe.csv", "teste")


def test_coluna_obrigatoria_ausente_e_recusada(tmp_path):
    colunas = tuple(c for c in COLUNAS if c != "classe_do_grupo")
    caminho = _escrever(tmp_path / "pp.csv", BASE, colunas=colunas)
    with pytest.raises(ValueError, match="classe_do_grupo"):
        modulo.ler_pseudo_pacientes(caminho, "teste")


def test_split_sem_linhas_e_recusado(tmp_path):
    caminho = _escrever(tmp_path / "pp.csv", [BASE[3]])
    with pytest.raises(ValueError, match="nenhuma linha"):
        modulo.ler_pseudo_pacientes(caminho, "teste")


def test_chave_duplicada_no_split_e_recusada(tmp_path):
    caminho = _escrever(tmp_path / "pp.csv", [*BASE, ("1", "Bleeding", "pp7", "Bleeding", "teste")])
    with pytest.raises(ValueError, match="repetidas"):
        modulo.ler_pseudo_pacientes(caminho, "teste")


@pytest.mark.parametrize("posicao", [2, 3])
def test_campo_vazio_e_recusado(tmp_path, posicao):
    linha = list(BASE[0])
    linha[posicao] = " "
    caminho = _escrever(tmp_path / "pp.csv", [tuple(linha), *BASE[1:]])
    with pytest.raises(ValueError, match="vazio"):
        modulo.ler_pseudo_pacientes(caminho, "teste")


def test_classe_variavel_dentro_do_pseudo_paciente_e_recusada(tmp_path):
    caminho = _escrever(
        tmp_path / "pp.csv", [BASE[0], ("2", "Bleeding", "pp1", "Ischemia", "teste")]
    )
    with pytest.raises(ValueError, match="mais de uma classe_do_grupo"):
        modulo.ler_pseudo_pacientes(caminho, "teste")


def test_sha256_do_csv(tmp_path):
    caminho = _escrever(tmp_path / "pp.csv", BASE)
    assert modulo.sha256_do_csv(caminho) == hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_modulo_so_importa_a_stdlib():
    """Sem torch nem `treinamento`: `avaliar_classificacao` não pode herdar `CUBLAS_WORKSPACE_CONFIG`."""
    arvore = ast.parse(Path(modulo.__file__).read_text(encoding="utf-8"))
    importados = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            importados |= {a.name.split(".")[0] for a in no.names}
        elif isinstance(no, ast.ImportFrom) and no.module:
            importados.add(no.module.split(".")[0])
    assert importados <= {"__future__", "csv", "hashlib", "collections", "pathlib"}
