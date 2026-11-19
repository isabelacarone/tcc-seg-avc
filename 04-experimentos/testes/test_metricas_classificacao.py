"""Testes das métricas de classificação da Trilha A (CLS-02, CLS-04). Valores analíticos."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from treinamento.metricas_classificacao import (
    auc_binaria,
    auc_ovr_macro,
    auc_ovr_por_classe,
    especificidade,
    matriz_de_confusao,
    sensibilidade,
)

MODULO = Path(__file__).resolve().parents[1] / "treinamento" / "metricas_classificacao.py"


def test_matriz_de_confusao_mantem_ordem_com_classe_ausente():
    matriz = matriz_de_confusao([0, 1, 0, 1], [0, 1, 1, 1], 3)
    assert matriz.shape == (3, 3)
    assert matriz.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]


def test_sens_esp_auc_analitico():
    assert auc_binaria([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auc_binaria([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    # [[TN, FP], [FN, TP]] = [[8, 2], [1, 3]]
    matriz = np.array([[8, 2], [1, 3]])
    assert sensibilidade(matriz) == pytest.approx(3 / 4)
    assert especificidade(matriz) == pytest.approx(8 / 10)


def test_sens_esp_ovr_ternaria():
    matriz = np.array([[5, 1, 0], [1, 3, 1], [0, 0, 4]])
    assert sensibilidade(matriz, classe=2) == pytest.approx(4 / 4)
    assert especificidade(matriz, classe=2) == pytest.approx((5 + 1 + 1 + 3) / 11)


def test_auc_ovr_macro_perfeita_e_por_classe():
    verdadeiros = [0, 1, 2, 0, 1, 2]
    probabilidades = np.eye(3)[verdadeiros] * 0.8 + 0.2 / 3
    assert auc_ovr_macro(verdadeiros, probabilidades) == pytest.approx(1.0)
    assert auc_ovr_por_classe(verdadeiros, probabilidades) == pytest.approx([1.0, 1.0, 1.0])


def test_auc_ovr_macro_exige_probabilidades():
    escores = np.array([[2.0, 1.0, 0.5], [0.1, 0.2, 0.3], [1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match=r"recebido soma 3\.5"):
        auc_ovr_macro([0, 1, 2], escores)


def test_modulo_e_puro():
    texto = MODULO.read_text(encoding="utf-8")
    arvore = ast.parse(texto)
    nomes = {
        no.func.id for no in ast.walk(arvore)
        if isinstance(no, ast.Call) and isinstance(no.func, ast.Name)
    }
    assert not nomes & {"open", "Path"}
    assert "avaliacao" not in texto.split('"""', 2)[-1]
