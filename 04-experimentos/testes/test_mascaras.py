"""Contrato da derivação OVERLAY−PNG (D-25) e das medidas de área (A4).

Tudo aqui é sintético e com resposta conhecida por construção: a prova contra
a referência independente dos autores vive em `test_base_real.py`
(`-k dice_referencia`).
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from treinamento import mascaras
from treinamento.mascaras import (
    LIMIAR_DIFERENCA,
    derivar_mascara,
    mascara_vazia,
    medir_area,
)


def _ler(caminho):
    return np.array(Image.open(caminho))


def _recorte(retangulo):
    return (
        slice(retangulo["linha_inicial"], retangulo["linha_final"]),
        slice(retangulo["coluna_inicial"], retangulo["coluna_final"]),
    )


def test_mascara_corresponde_ao_retangulo_anotado(par_overlay_png_sintetico):
    caminho_png, caminho_overlay, retangulo = par_overlay_png_sintetico
    derivada = derivar_mascara(_ler(caminho_overlay), _ler(caminho_png))

    assert derivada.dtype == bool
    assert derivada.sum() == retangulo["pixels"]
    assert derivada[_recorte(retangulo)].all()


@pytest.mark.parametrize("limiar", [1, 16, 32, 63])
def test_mascara_e_identica_para_qualquer_limiar_em_1_a_63(
    par_overlay_png_sintetico, monkeypatch, limiar
):
    """A invariância medida em 563 pares: magnitude mínima não-nula é 64.

    Se um dia este teste falhar, a base passou a trazer overlay com
    transparência e a derivação precisa ser reexaminada — é exatamente para
    isso que o limiar é explícito em vez de `!= 0`.
    """
    caminho_png, caminho_overlay, _ = par_overlay_png_sintetico
    referencia = derivar_mascara(_ler(caminho_overlay), _ler(caminho_png))

    monkeypatch.setattr(mascaras, "LIMIAR_DIFERENCA", limiar)
    assert np.array_equal(
        mascaras.derivar_mascara(_ler(caminho_overlay), _ler(caminho_png)),
        referencia,
    )


def test_canal_alfa_e_descartado(par_overlay_png_sintetico):
    """Alfa diferente, RGB igual: máscara vazia."""
    caminho_png, _, _ = par_overlay_png_sintetico
    png = _ler(caminho_png)
    overlay = png.copy()
    overlay[..., 3] = 7
    assert not derivar_mascara(overlay, png).any()


def test_diferenca_nao_sofre_underflow_em_uint8():
    """Subtração em `int16`: 10 → 250 é diferença de 240, não de 16."""
    png = np.full((8, 8, 4), 250, dtype=np.uint8)
    png[..., 3] = 255
    overlay = png.copy()
    overlay[2:4, 2:4, 0] = 10
    assert derivar_mascara(overlay, png).sum() == 4


def test_shapes_divergentes_levantam_valueerror():
    """A mensagem cita os dois shapes — comparação por `.shape`, não `Image.size`."""
    overlay = np.zeros((512, 552, 4), dtype=np.uint8)
    png = np.zeros((552, 512, 4), dtype=np.uint8)
    with pytest.raises(ValueError) as erro:
        derivar_mascara(overlay, png)
    mensagem = str(erro.value)
    assert "(512, 552, 4)" in mensagem and "(552, 512, 4)" in mensagem


def test_overlay_identico_ao_png_da_mascara_vazia(par_overlay_png_sintetico):
    """D-26: rótulo positivo com máscara vazia existe e precisa ser detectável.

    São 12 imagens da base. Devolver máscara vazia (e não levantar exceção) é o
    que permite ao plano 02-04 listá-las em `exclusoes.csv` com motivo, em vez
    de a travessia morrer no meio.
    """
    caminho_png, _, _ = par_overlay_png_sintetico
    png = _ler(caminho_png)
    derivada = derivar_mascara(png.copy(), png)
    assert derivada.shape == png.shape[:2]
    assert not derivada.any()


def test_normal_tem_mascara_toda_zero():
    """`Normal` não tem pasta OVERLAY: zeros por construção, sem try/except."""
    vazia = mascara_vazia(512, 574)
    assert vazia.shape == (512, 574)
    assert vazia.dtype == bool
    assert not vazia.any()
    assert medir_area(vazia, 0.5, 0.5) == (0, 0.0, 0.0)


def test_medir_area_em_mm2_usa_o_spacing_nativo():
    """Retângulo de área conhecida com spacing não unitário e anisotrópico."""
    mascara = np.zeros((512, 512), dtype=bool)
    mascara[100:120, 200:250] = True  # 20 x 50 = 1000 px
    area_px, area_mm2, area_fracao = medir_area(mascara, 0.4734, 0.4731)

    assert area_px == 1000
    assert area_mm2 == pytest.approx(1000 * 0.4734 * 0.4731, rel=1e-9)
    assert area_fracao == pytest.approx(1000 / (512 * 512), rel=1e-9)


def test_limiar_padrao_fica_na_lacuna_medida():
    """Guarda de regressão: 32 está dentro de [1, 63], a lacuna sem pixels."""
    assert 1 <= LIMIAR_DIFERENCA <= 63
