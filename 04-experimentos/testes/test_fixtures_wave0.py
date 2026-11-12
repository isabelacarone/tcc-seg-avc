"""Contrato das fixtures sintéticas da Wave 0.

Fixture com defeito é pior que teste ausente: ela faz vários testes passarem
pelo motivo errado. Estes testes verificam o que as duas fixtures sintéticas
prometem, para que os testes de máscara (D-25) e de split (D-21) que vierem a
consumi-las possam confiar no dado de entrada.
"""

from __future__ import annotations

import numpy as np
from collections import Counter
from PIL import Image


def test_par_overlay_png_sintetico_difere_exatamente_no_retangulo(
    par_overlay_png_sintetico,
):
    """A diferença OVERLAY−PNG é o retângulo anunciado, e nada além dele."""
    caminho_png, caminho_overlay, retangulo = par_overlay_png_sintetico
    png = np.asarray(Image.open(caminho_png).convert("RGBA"))
    overlay = np.asarray(Image.open(caminho_overlay).convert("RGBA"))

    assert png.shape == overlay.shape == (512, 512, 4)

    # D-25: qualquer pixel onde OVERLAY difere de PNG, sem casar cor.
    mascara = (overlay != png).any(axis=2)
    assert mascara.sum() == retangulo["pixels"]

    esperada = np.zeros((512, 512), dtype=bool)
    esperada[
        retangulo["linha_inicial"] : retangulo["linha_final"],
        retangulo["coluna_inicial"] : retangulo["coluna_final"],
    ] = True
    assert np.array_equal(mascara, esperada)

    # O fundo precisa ser cinza de verdade: se R, G e B divergissem fora do
    # retangulo, a mascara derivada pegaria ruido e o teste acima passaria por
    # acidente de construcao.
    fora = ~esperada
    assert np.array_equal(png[fora][:, 0], png[fora][:, 1])
    assert np.array_equal(png[fora][:, 1], png[fora][:, 2])


def test_indice_sintetico_tem_estratos_com_resto_nao_trivial(indice_sintetico):
    """As contagens por estrato não dividem redondo por 70/15/15."""
    colunas_exigidas = {
        "id",
        "grupo",
        "area_mm2",
        "spacing_linha",
        "spacing_coluna",
        "linhas",
        "colunas",
    }
    assert all(colunas_exigidas <= set(registro) for registro in indice_sintetico)

    identificadores = [registro["id"] for registro in indice_sintetico]
    assert len(set(identificadores)) == len(identificadores)

    estratos = Counter(
        (registro["grupo"], registro["area_mm2"]) for registro in indice_sintetico
    )
    assert len(estratos) >= 4

    # Pelo menos um estrato precisa ter resto, senao o teste de maior-resto do
    # split passaria mesmo com arredondamento errado.
    com_resto = [
        quantidade
        for quantidade in estratos.values()
        if (quantidade * 15) % 100 != 0 or (quantidade * 70) % 100 != 0
    ]
    assert com_resto, f"nenhum estrato com resto: {dict(estratos)}"
