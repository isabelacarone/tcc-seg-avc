"""Testes de `treinamento.sementes` (D-15, D-17; REPRO-03).

Tudo em CPU: `torch.backends.cudnn.benchmark` é um flag de módulo, legível e
gravável mesmo sem GPU presente, portanto a asserção de D-15 roda em qualquer
máquina.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from treinamento.sementes import (
    LIMITE_SEMENTE,
    SEMENTE_PROTOCOLO,
    fixar_sementes,
    semear_worker,
)

RAIZ_EXPERIMENTOS = Path(__file__).resolve().parents[1]
ATRIBUICAO_SEMENTE = re.compile(r"^SEMENTE_PROTOCOLO\s*=", re.MULTILINE)


def _coletar_sequencia() -> list[float]:
    """Amostra os três RNGs semeados por `fixar_sementes`."""
    return [
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    ]


def test_sequencia_reproduzivel():
    fixar_sementes(42)
    primeira = _coletar_sequencia()
    fixar_sementes(42)
    segunda = _coletar_sequencia()
    assert primeira == segunda


def test_devolve_gerador_semeado():
    gerador = fixar_sementes(42)
    assert isinstance(gerador, torch.Generator)
    primeira = torch.rand(3, generator=gerador)

    gerador = fixar_sementes(42)
    segunda = torch.rand(3, generator=gerador)
    assert torch.equal(primeira, segunda)


def test_semente_negativa_cita_valor():
    with pytest.raises(ValueError, match=r"recebido -1"):
        fixar_sementes(-1)


def test_benchmark_ligado_e_determinismo_estrito_desligado():
    """Prova de comportamento da D-15, substituindo qualquer grep de texto."""
    fixar_sementes(42)
    assert torch.backends.cudnn.benchmark is True
    assert torch.are_deterministic_algorithms_enabled() is False


def test_semente_protocolo_tem_fonte_unica():
    assert SEMENTE_PROTOCOLO == 42

    definidores = [
        fonte.relative_to(RAIZ_EXPERIMENTOS).as_posix()
        for fonte in sorted(RAIZ_EXPERIMENTOS.rglob("*.py"))
        if ATRIBUICAO_SEMENTE.search(fonte.read_text(encoding="utf-8"))
    ]
    assert definidores == ["treinamento/sementes.py"], definidores


def test_semear_worker_propaga_para_numpy_e_random():
    """O par `worker_init_fn` + `generator` é obrigatório (D-15)."""
    torch.manual_seed(123)
    semear_worker(0)
    primeira = (random.random(), float(np.random.rand()))

    torch.manual_seed(123)
    semear_worker(0)
    assert (random.random(), float(np.random.rand())) == primeira


def test_semente_fora_da_faixa_de_numpy_e_recusada():
    """WR-02: numpy exige [0, 2**32); a validação antiga só olhava o sinal."""
    with pytest.raises(ValueError, match=r"\[0, 4294967296\)"):
        fixar_sementes(LIMITE_SEMENTE)
