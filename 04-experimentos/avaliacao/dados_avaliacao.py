"""Leitura dos splits de avaliação final (Seção 2.8; PREP-06, D-19, D-22).

Este módulo é o **único** ponto de entrada autorizado ao teste congelado e à
validação externa. Ele importa `treinamento.dados` para reusar `RegistroSplit`
e a leitura do CSV — a dependência corre nesta direção, nunca na inversa: o
treino não importa a avaliação, e o teste AST de `test_dados.py` falha se
alguém inverter.

A `External_Test` é reportada em tabela separada do teste interno (D-19);
somá-las destruiria a distinção entre teste primário congelado e validação
externa independente.
"""

from __future__ import annotations

from pathlib import Path

from treinamento.dados import RegistroSplit, ler_registros

SPLITS_DE_AVALIACAO: frozenset[str] = frozenset({"teste", "externo"})


def carregar_split_de_avaliacao(caminho_csv: Path, split: str) -> list[RegistroSplit]:
    """Carrega `teste` ou `externo` para a avaliação final.

    `treino` e `validacao` são recusados aqui de propósito: medir desempenho
    final sobre dados de ajuste é o defeito que esta separação de módulos
    existe para tornar visível.
    """
    if split not in SPLITS_DE_AVALIACAO:
        raise ValueError(
            f"carregar_split_de_avaliacao aceita apenas {sorted(SPLITS_DE_AVALIACAO)}; "
            f"recebido {split!r}."
        )
    return ler_registros(caminho_csv, split)
