"""Testes da perda combinada da Seção 2.7 (D-17).

A perda é o ponto onde um erro silencioso corromperia todos os números do
artigo sem nenhum sintoma visível: o treino convergiria para a coisa errada.
Testes puros, em CPU — nenhum exige GPU.
"""

from __future__ import annotations

import pytest
import torch

from treinamento.perdas import (
    PESO_HEMORRAGIA_MAX,
    PESO_HEMORRAGIA_MIN,
    DiceLossSuave,
    PerdaCombinada,
    calcular_peso_hemorragia,
)

# Logit alto o bastante para que o softmax sature e o Dice chegue a ~1.
LOGIT_CONFIANTE = 20.0


def test_dice_predicao_perfeita():
    dice = DiceLossSuave()

    # Predição perfeita de uma lesão: metade dos pixels é hemorragia.
    alvo = torch.zeros(1, 4, 4, dtype=torch.long)
    alvo[:, :2, :] = 1
    logits = torch.full((1, 2, 4, 4), -LOGIT_CONFIANTE)
    logits[:, 0][alvo == 0] = LOGIT_CONFIANTE
    logits[:, 1][alvo == 1] = LOGIT_CONFIANTE
    assert dice(logits, alvo).item() == pytest.approx(0.0, abs=1e-5)

    # Imagem negativa perfeita (sem hemorragia, predição ~0): o epsilon no
    # numerador e no denominador faz o Dice tender a 1 e a perda a 0.
    alvo_negativo = torch.zeros(1, 4, 4, dtype=torch.long)
    logits_negativo = torch.full((1, 2, 4, 4), -LOGIT_CONFIANTE)
    logits_negativo[:, 0] = LOGIT_CONFIANTE
    assert dice(logits_negativo, alvo_negativo).item() == pytest.approx(0.0, abs=1e-5)


def test_peso_saturado():
    # Satura no limite inferior: mais hemorragia que fundo.
    assert calcular_peso_hemorragia(10.0, 100.0) == PESO_HEMORRAGIA_MIN
    # Satura no limite superior: razão 1000 seria absurda como peso de CE.
    assert calcular_peso_hemorragia(1000.0, 1.0) == PESO_HEMORRAGIA_MAX
    # Zero pixels de hemorragia mantém um valor finito, no limite superior.
    assert calcular_peso_hemorragia(100.0, 0.0) == PESO_HEMORRAGIA_MAX
    # Dentro da faixa, o valor passa intacto.
    assert calcular_peso_hemorragia(50.0, 10.0) == pytest.approx(5.0)


def test_forma_invalida_cita_valor():
    """A mensagem precisa citar o valor recebido (D-18), não só o esperado."""
    criterio = PerdaCombinada()

    logits_sem_canal_de_classe = torch.zeros(1, 3, 4, 4)
    alvo = torch.zeros(1, 4, 4, dtype=torch.long)
    with pytest.raises(ValueError, match=r"recebido \(1, 3, 4, 4\)"):
        criterio(logits_sem_canal_de_classe, alvo)

    logits = torch.zeros(1, 2, 4, 4)
    alvo_incompativel = torch.zeros(1, 8, 8, dtype=torch.long)
    with pytest.raises(ValueError, match=r"recebido \(1, 8, 8\)"):
        criterio(logits, alvo_incompativel)


def test_perda_combinada_detalha_os_dois_termos():
    """As curvas por termo são exigidas pelo CLAIM 2024; `detalhar` as expõe."""
    criterio = PerdaCombinada()
    logits = torch.zeros(2, 2, 4, 4)
    alvo = torch.zeros(2, 4, 4, dtype=torch.long)
    alvo[:, :1, :] = 1

    total, termos = criterio(logits, alvo, detalhar=True)

    assert set(termos) == {"ce", "dice"}
    assert total.item() == pytest.approx(
        0.5 * termos["ce"].item() + 0.5 * termos["dice"].item()
    )
