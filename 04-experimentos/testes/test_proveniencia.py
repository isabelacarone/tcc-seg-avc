"""Testes de `treinamento.proveniencia` (D-13, D-17; REPRO-03).

Os testes de estado da árvore usam a fixture `repositorio_git` e passam o
caminho explicitamente pelo parâmetro `repositorio`: rodar com o repositório
real limpo ou sujo não altera o resultado de nenhum teste deste arquivo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from treinamento.proveniencia import (
    ambiente_execucao,
    commit_git,
    estado_da_arvore,
    proveniencia_git,
    serializar,
    versoes_pacotes,
)


def test_arvore_limpa_detectada(repositorio_git):
    estado = estado_da_arvore(repositorio_git)
    assert estado["arvore_suja"] is False
    assert estado["arquivos_sujos"] == []


def test_arvore_suja_detectada(repositorio_git):
    """Arquivo apenas NÃO RASTREADO: o caso que `git describe --dirty` ignora."""
    (repositorio_git / "modulo_novo.py").write_text("# sem git add\n", encoding="utf-8")

    estado = estado_da_arvore(repositorio_git)
    assert estado["arvore_suja"] is True
    assert any("modulo_novo.py" in linha for linha in estado["arquivos_sujos"])


def test_pacote_ausente_vira_none():
    versoes = versoes_pacotes(["pacote-que-nao-existe", "pytest"])
    assert versoes["pacote-que-nao-existe"] is None
    assert versoes["pytest"] is not None


def test_comando_git_invalido_cita_contexto(repositorio_git):
    from treinamento.proveniencia import _git

    with pytest.raises(RuntimeError, match=r"código \d+"):
        _git("rev-parse", "ref-que-nao-existe", repositorio=repositorio_git)


def test_commit_git_traz_commit_e_branch(repositorio_git):
    dados = commit_git(repositorio_git)
    assert len(dados["commit"]) == 40
    assert dados["commit"].startswith(dados["commit_curto"])
    assert dados["branch"] == "principal"


def test_serializacao_mantem_acentos_legiveis(repositorio_git):
    texto = serializar({**proveniencia_git(repositorio_git), "nota": "parênquima"})
    assert "parênquima" in texto
    assert "\\u00" not in texto


def test_ambiente_execucao_funciona_sem_gpu():
    ambiente = ambiente_execucao()
    assert ambiente["python"].startswith("3.12")
    assert isinstance(ambiente["cuda_disponivel"], bool)
    assert isinstance(ambiente["gpus"], list)


def test_commit_git_registra_a_arvore_de_origem(repositorio_git):
    """CR-01: o commit sozinho não prova de qual árvore veio."""
    dados = commit_git(repositorio_git)
    assert Path(dados["raiz_arvore"]).resolve() == repositorio_git.resolve()
