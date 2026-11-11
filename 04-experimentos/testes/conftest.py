"""Fixtures compartilhadas da suíte (D-17).

Os testes desta fase são puros: só `tmp_path`, sem GPU e sem a base real. Um
teste que falha por falta de GPU seria um teste ruim — as verificações de
ambiente vivem nas tarefas de verificação do plano, não aqui.
"""

from __future__ import annotations

import hashlib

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
