"""Métricas de classificação da Trilha A (CLS-02, CLS-04). Módulo PURO.

Sem I/O e sem configuração, como `metricas.py`: recebe arrays, devolve números.

- A matriz de confusão usa `labels` fixo: um lote sem uma das classes continua
  `n×n` na ordem declarada, em vez de encolher e trocar linhas de lugar.
- A AUC one-vs-rest (`multi_class="ovr"`) exige PROBABILIDADES que somem 1 por
  amostra (saída de `softmax`). Escores crus produziriam um número sem erro.
- Os artefatos de predição guardam **logits**, não classes binarizadas:
  bootstrap e recalibração precisam deles.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

TOLERANCIA_SOMA: float = 1e-4


def matriz_de_confusao(
    verdadeiros: Sequence[int], preditos: Sequence[int], n_classes: int
) -> np.ndarray:
    """Linhas = verdadeiro, colunas = predito, ordem `0..n_classes-1`."""
    return confusion_matrix(verdadeiros, preditos, labels=list(range(n_classes)))


def sensibilidade(matriz: np.ndarray, classe: int = 1) -> float:
    """TP / (TP + FN) da `classe` (one-vs-rest quando há mais de 2 classes)."""
    positivos = matriz[classe, :].sum()
    return float(matriz[classe, classe] / positivos) if positivos else float("nan")


def especificidade(matriz: np.ndarray, classe: int = 1) -> float:
    """TN / (TN + FP) da `classe` (one-vs-rest quando há mais de 2 classes)."""
    resto = [i for i in range(matriz.shape[0]) if i != classe]
    negativos = matriz[resto, :].sum()
    verdadeiros_negativos = matriz[np.ix_(resto, resto)].sum()
    return float(verdadeiros_negativos / negativos) if negativos else float("nan")


def auc_binaria(verdadeiros: Sequence[int], escores_positiva: Sequence[float]) -> float:
    """AUC ROC da classe 1 a partir do escore (probabilidade) da positiva."""
    return float(roc_auc_score(np.asarray(verdadeiros), np.asarray(escores_positiva)))


def _exigir_probabilidades(probabilidades: np.ndarray) -> None:
    somas = probabilidades.sum(axis=1)
    if not np.allclose(somas, 1.0, atol=TOLERANCIA_SOMA):
        pior = float(somas[np.argmax(np.abs(somas - 1.0))])
        raise ValueError(
            "a AUC one-vs-rest exige probabilidades que somem 1 por amostra "
            f"(softmax); recebido soma {pior}"
        )


def auc_ovr_macro(verdadeiros: Sequence[int], probabilidades: np.ndarray) -> float:
    """AUC one-vs-rest com média macro sobre as classes."""
    probabilidades = np.asarray(probabilidades, dtype=np.float64)
    _exigir_probabilidades(probabilidades)
    return float(
        roc_auc_score(
            np.asarray(verdadeiros),
            probabilidades,
            multi_class="ovr",
            average="macro",
            labels=list(range(probabilidades.shape[1])),
        )
    )


def auc_ovr_por_classe(verdadeiros: Sequence[int], probabilidades: np.ndarray) -> list[float]:
    """AUC one-vs-rest por classe (a variante `average=None`), para a tabela do artigo."""
    probabilidades = np.asarray(probabilidades, dtype=np.float64)
    _exigir_probabilidades(probabilidades)
    verdadeiros = np.asarray(verdadeiros)
    return [
        float(roc_auc_score((verdadeiros == classe).astype(int), probabilidades[:, classe]))
        for classe in range(probabilidades.shape[1])
    ]
