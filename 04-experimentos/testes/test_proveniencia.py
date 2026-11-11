"""Testes de `treinamento.proveniencia` (D-13, D-17; REPRO-03).

Os testes de estado da árvore usam a fixture `repositorio_git` e passam o
caminho explicitamente pelo parâmetro `repositorio`: rodar com o repositório
real limpo ou sujo não altera o resultado de nenhum teste deste arquivo.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from treinamento import proveniencia
from treinamento.proveniencia import (
    TIMEOUT_GIT_SEGUNDOS,
    _git,
    ambiente_execucao,
    commit_git,
    distribuicoes_instaladas,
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
    # WR-11: o teste prova que a coleta FUNCIONA e reporta algo plausivel. A
    # versao pinada e assunto do pyproject.toml/.python-version; acopla-la
    # aqui transformaria uma atualizacao futura em falha que nao indica defeito.
    assert re.fullmatch(r"\d+\.\d+\.\d+", ambiente["python"]), ambiente["python"]
    assert isinstance(ambiente["cuda_disponivel"], bool)
    assert isinstance(ambiente["gpus"], list)


def test_commit_git_registra_a_arvore_de_origem(repositorio_git):
    """CR-01: o commit sozinho não prova de qual árvore veio."""
    dados = commit_git(repositorio_git)
    assert Path(dados["raiz_arvore"]).resolve() == repositorio_git.resolve()


def test_git_ausente_do_path_cita_a_proveniencia(monkeypatch):
    """WR-08: `FileNotFoundError` nu nao diz que o problema e a coleta."""
    import subprocess as sp

    def recusar(*_, **__):
        raise FileNotFoundError(2, "git")

    monkeypatch.setattr(sp, "run", recusar)
    with pytest.raises(RuntimeError, match=r"git não encontrado no PATH"):
        _git("rev-parse", "HEAD")


def test_git_lento_cita_o_timeout(monkeypatch):
    """WR-08: o timeout de 20 s e alcancavel em repositorio grande."""
    import subprocess as sp

    def estourar(*_, **__):
        raise sp.TimeoutExpired(("git",), TIMEOUT_GIT_SEGUNDOS)

    monkeypatch.setattr(sp, "run", estourar)
    with pytest.raises(RuntimeError, match=r"excedeu 20s"):
        _git("rev-parse", "HEAD")


def test_distribuicao_com_metadados_defeituosos_nao_aborta_a_coleta(monkeypatch):
    """WR-09: um `.dist-info` truncado derrubava a proveniencia inteira."""

    class Defeituosa:
        version = "0.0.0"

        @property
        def metadata(self):
            raise FileNotFoundError("dist-info truncado")

    class Boa:
        version = "1.2.3"
        metadata = {"Name": "pacote-bom"}

    monkeypatch.setattr(
        proveniencia.metadata, "distributions", lambda: [Defeituosa(), Boa()]
    )
    assert distribuicoes_instaladas() == {"pacote-bom": "1.2.3"}


def test_versao_duplicada_e_sinalizada(monkeypatch):
    """WR-09: o mesmo nome em dois caminhos era sobrescrito em silencio."""

    class Dist:
        def __init__(self, versao):
            self.version = versao
            self.metadata = {"Name": "duplicado"}

    monkeypatch.setattr(
        proveniencia.metadata, "distributions", lambda: [Dist("1.0"), Dist("2.0")]
    )
    assert "DUPLICADO" in distribuicoes_instaladas()["duplicado"]
