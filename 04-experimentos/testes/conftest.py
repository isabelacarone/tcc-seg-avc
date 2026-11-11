"""Fixtures compartilhadas da suíte (D-17).

Os testes desta fase são puros: só `tmp_path`, sem GPU e sem a base real. Um
teste que falha por falta de GPU seria um teste ruim — as verificações de
ambiente vivem nas tarefas de verificação do plano, não aqui.
"""

from __future__ import annotations

import hashlib
import subprocess

import pytest


@pytest.fixture
def base_minima(tmp_path):
    """Mini-base determinística: 3 arquivos em 2 subpastas, bytes fixos.

    O caminho aninhado `Bleeding/OVERLAY/0003.png` é deliberado: é o caso que
    pega bugs de normalização de separador de caminho no Windows. Os digests
    são calculados aqui, não escritos à mão, para que a fixture não possa
    discordar de si mesma.
    """
    arquivos = {
        "Normal/0001.dcm": b"dicom-falso-0001",
        "Normal/0002.png": b"png-falso-0002",
        "Bleeding/OVERLAY/0003.png": b"overlay-falso-0003",
    }
    for relativo, conteudo in arquivos.items():
        destino = tmp_path / relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(conteudo)
    esperado = {
        relativo: hashlib.sha256(conteudo).hexdigest()
        for relativo, conteudo in arquivos.items()
    }
    return tmp_path, esperado


@pytest.fixture
def repositorio_git(tmp_path_factory):
    """Repositorio git temporario com um arquivo commitado e arvore limpa.

    Existe para que os testes de proveniencia NUNCA leiam o repositorio real:
    o estado da arvore de trabalho do projeto varia conforme o trabalho em
    andamento, e um teste de "arvore suja" que o lesse passaria ou falharia por
    motivo sem relacao com o que ele verifica.

    `user.email`/`user.name` sao gravados no escopo local e `commit.gpgsign` e
    desligado: sem isso o commit depende da configuracao global da maquina e o
    teste falharia em outro ambiente.
    """
    raiz = tmp_path_factory.mktemp("repositorio")

    def git(*argumentos):
        return subprocess.run(
            ("git", *argumentos),
            cwd=raiz,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )

    git("init", "--initial-branch=principal")
    git("config", "user.email", "teste@exemplo.invalid")
    git("config", "user.name", "Teste Automatizado")
    git("config", "commit.gpgsign", "false")
    (raiz / "rastreado.txt").write_text("conteudo inicial\n", encoding="utf-8")
    git("add", "rastreado.txt")
    git("commit", "-m", "chore: commit inicial da fixture")
    return raiz
