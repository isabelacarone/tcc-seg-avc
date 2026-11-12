"""Contrato da geometria de D-27: shape único, spacing efetivo e região válida.

Os dois modos de falha que estes testes existem para impedir não quebram nada
e não aparecem em nenhum log: (1) desalinhamento de 1 px entre imagem e
máscara, que derruba o Dice em silêncio; (2) rótulo fracionário inventado pela
interpolação na borda da lesão.
"""

from __future__ import annotations

import numpy as np
import pytest

from treinamento.geometria import (
    LADO_ALVO,
    ResultadoGeometria,
    calcular_shape_alvo,
    redimensionar_par,
)
from treinamento.imagem import HU_MINIMO

# Os 5 shapes (Rows, Columns) efetivamente presentes na base, medidos na
# auditoria: 512x512 (96,3%) e as quatro famílias não-quadradas.
SHAPES_REAIS = [(512, 512), (574, 512), (512, 759), (512, 565), (788, 512)]


def _par_sintetico(linhas: int, colunas: int):
    """Fatia de HU com um retângulo de lesão e a máscara correspondente."""
    hu = np.full((linhas, colunas), -1000.0, dtype=np.float32)
    inicio_linha, fim_linha = linhas // 4, linhas // 2
    inicio_coluna, fim_coluna = colunas // 4, colunas // 2
    hu[inicio_linha:fim_linha, inicio_coluna:fim_coluna] = 60.0
    mascara = np.zeros((linhas, colunas), dtype=bool)
    mascara[inicio_linha:fim_linha, inicio_coluna:fim_coluna] = True
    return hu, mascara


def test_spacing_efetivo_preserva_a_extensao_fisica():
    """O campo de visão em mm não muda com a reamostragem (D-27).

    É esta identidade que mantém HD95 e ASSD em milímetros corretos apesar dos
    114 espaçamentos distintos da base.
    """
    _, fator = calcular_shape_alvo(574, 512)
    assert LADO_ALVO * (0.4734 / fator) == pytest.approx(574 * 0.4734, rel=1e-6)


@pytest.mark.parametrize(("linhas", "colunas"), SHAPES_REAIS)
def test_a_identidade_fisica_vale_nos_cinco_shapes_reais(linhas, colunas):
    """`spacing_efetivo × 512 == spacing_original × max(linhas, colunas)`."""
    hu, mascara = _par_sintetico(linhas, colunas)
    resultado = redimensionar_par(
        hu, mascara, linhas, colunas, spacing_linha=0.4734, spacing_coluna=0.4731
    )
    maior = max(linhas, colunas)
    assert LADO_ALVO * resultado.spacing_efetivo_linha == pytest.approx(
        maior * 0.4734, rel=1e-6
    )
    assert LADO_ALVO * resultado.spacing_efetivo_coluna == pytest.approx(
        maior * 0.4731, rel=1e-6
    )


@pytest.mark.parametrize(("linhas", "colunas"), SHAPES_REAIS)
def test_imagem_e_mascara_saem_com_o_mesmo_shape(linhas, colunas):
    """512×512 nas duas, e região válida coerente com o fator."""
    hu, mascara = _par_sintetico(linhas, colunas)
    resultado = redimensionar_par(hu, mascara, linhas, colunas, spacing_linha=0.4734, spacing_coluna=0.4731)

    assert isinstance(resultado, ResultadoGeometria)
    assert resultado.hu.shape == (LADO_ALVO, LADO_ALVO)
    assert resultado.mascara.shape == resultado.hu.shape
    assert resultado.hu.dtype == np.float32
    assert resultado.mascara.dtype == np.uint8

    assert max(resultado.linhas_validas, resultado.colunas_validas) == LADO_ALVO
    assert resultado.linhas_validas == pytest.approx(linhas * resultado.fator, abs=1)
    assert resultado.colunas_validas == pytest.approx(colunas * resultado.fator, abs=1)
    assert resultado.fator <= 1.0


@pytest.mark.parametrize(("linhas", "colunas"), SHAPES_REAIS)
def test_mascara_reamostrada_contem_apenas_zero_e_um(linhas, colunas):
    """`order=0` + binarização: nenhum rótulo fracionário na borda (D-27)."""
    hu, mascara = _par_sintetico(linhas, colunas)
    resultado = redimensionar_par(hu, mascara, linhas, colunas, spacing_linha=0.4734, spacing_coluna=0.4731)
    assert set(np.unique(resultado.mascara)).issubset({0, 1})
    assert resultado.mascara.sum() > 0, "a lesão sintética desapareceu na reamostragem"


def test_ida_e_volta_preserva_a_posicao_do_retangulo(par_overlay_png_sintetico):
    """O centroide da lesão sobrevive à escala + pad dentro de 1 px.

    Usa o retângulo de posição conhecida da fixture, reamostrado num caso
    não-quadrado (574×512): é onde escala e preenchimento agem ao mesmo tempo
    e onde um erro de meio pixel se revela.
    """
    _, _, retangulo = par_overlay_png_sintetico
    linhas, colunas = 574, 512
    mascara = np.zeros((linhas, colunas), dtype=bool)
    mascara[
        retangulo["linha_inicial"] : retangulo["linha_final"],
        retangulo["coluna_inicial"] : retangulo["coluna_final"],
    ] = True
    hu = np.where(mascara, 60.0, -1000.0).astype(np.float32)

    resultado = redimensionar_par(hu, mascara, linhas, colunas, spacing_linha=0.4734, spacing_coluna=0.4731)
    fator = resultado.fator
    antes_colunas = (LADO_ALVO - resultado.colunas_validas) // 2
    antes_linhas = (LADO_ALVO - resultado.linhas_validas) // 2

    esperado_linha = (
        (retangulo["linha_inicial"] + retangulo["linha_final"] - 1) / 2.0
    ) * fator + antes_linhas
    esperado_coluna = (
        (retangulo["coluna_inicial"] + retangulo["coluna_final"] - 1) / 2.0
    ) * fator + antes_colunas

    indices = np.argwhere(resultado.mascara > 0)
    centroide_linha, centroide_coluna = indices.mean(axis=0)
    assert centroide_linha == pytest.approx(esperado_linha, abs=1.0)
    assert centroide_coluna == pytest.approx(esperado_coluna, abs=1.0)


def test_preenchimento_da_imagem_usa_hu_minimo():
    """Pad em -1024 HU (ar). Pad em 0 HU viraria tecido na janela [0,80]."""
    hu, mascara = _par_sintetico(574, 512)
    resultado = redimensionar_par(hu, mascara, 574, 512, spacing_linha=0.4734, spacing_coluna=0.4731)
    antes = (LADO_ALVO - resultado.colunas_validas) // 2
    assert antes > 0, "o caso escolhido precisa ter faixa de pad"
    assert np.all(resultado.hu[:, :antes] == HU_MINIMO)
    assert np.all(resultado.hu[:, antes + resultado.colunas_validas :] == HU_MINIMO)


def test_preenchimento_da_mascara_usa_zero():
    """O pad é fundo também no alvo — senão o modelo aprenderia a borda."""
    hu, mascara = _par_sintetico(512, 759)
    resultado = redimensionar_par(hu, mascara, 512, 759, spacing_linha=0.4734, spacing_coluna=0.4731)
    antes = (LADO_ALVO - resultado.linhas_validas) // 2
    assert antes > 0, "o caso escolhido precisa ter faixa de pad"
    assert not resultado.mascara[:antes, :].any()
    assert not resultado.mascara[antes + resultado.linhas_validas :, :].any()


def test_imagem_512_nao_e_alterada():
    """Fator 1,0: nenhuma interpolação em 96,3% da base."""
    hu, mascara = _par_sintetico(512, 512)
    resultado = redimensionar_par(hu, mascara, 512, 512, spacing_linha=0.4734, spacing_coluna=0.4731)
    assert resultado.fator == 1.0
    assert np.array_equal(resultado.hu, hu)
    assert np.array_equal(resultado.mascara.astype(bool), mascara)
    assert (resultado.linhas_validas, resultado.colunas_validas) == (512, 512)


def test_shape_discordante_dos_metadados_levanta_valueerror():
    """Metadado e pixel data discordando é falha fechada, por D-18."""
    hu, mascara = _par_sintetico(512, 512)
    with pytest.raises(ValueError, match="Rows"):
        redimensionar_par(hu, mascara, 574, 512, spacing_linha=0.4734, spacing_coluna=0.4731)


def test_mascara_com_shape_diferente_da_imagem_levanta_valueerror():
    hu, _ = _par_sintetico(512, 512)
    with pytest.raises(ValueError, match="mesmo shape"):
        redimensionar_par(
            hu,
            np.zeros((256, 256), dtype=bool),
            512,
            512,
            spacing_linha=0.4734,
            spacing_coluna=0.4731,
        )
