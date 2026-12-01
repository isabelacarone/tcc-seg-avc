"""Testes das distâncias de superfície da Trilha B (AVAL-03, D-65, D-18).

Todos os casos têm resultado **analítico**, conferido à mão ou executando
scipy.ndimage antes de escrever o código: um teste que só comparasse a função
consigo mesma não travaria nem a convenção de borda nem a de agregação.

O caso decisivo é `test_convencao_de_agregacao_com_bordas_assimetricas`. Nos
outros, as convenções concorrentes de HD95 e de ASSD dão o mesmo número; só
com bordas de tamanhos diferentes a convenção escolhida fica provada.
"""

from __future__ import annotations

import numpy as np
import pytest

from avaliacao.distancias import (
    CONVENCAO_ASSD,
    CONVENCAO_HD95,
    ResultadoDistancia,
    agregar_distancias,
    assd,
    borda,
    distancias_de_superficie,
    hd95,
)

UNITARIO = {"spacing_linha": 1.0, "spacing_coluna": 1.0}


def _quadrado(lado_grade: int, linhas: slice, colunas: slice) -> np.ndarray:
    mascara = np.zeros((lado_grade, lado_grade), dtype=bool)
    mascara[linhas, colunas] = True
    return mascara


def _par_deslocado() -> tuple[np.ndarray, np.ndarray]:
    """Quadrados 3×3 nas colunas 2:5 e 3:6 de uma grade 9×9."""
    predita = _quadrado(9, slice(3, 6), slice(2, 5))
    referencia = _quadrado(9, slice(3, 6), slice(3, 6))
    return predita, referencia


def test_borda_de_bloco_cheio():
    # Conectividade 1 (cruz) com border_value=0: a margem conta como borda e
    # só o miolo sobrevive à erosão — 9 - 1 = 8 e 25 - 9 = 16.
    assert int(borda(np.ones((3, 3), dtype=bool)).sum()) == 8
    assert int(borda(np.ones((5, 5), dtype=bool)).sum()) == 16


def test_borda_aceita_mascara_inteira():
    # Máscaras gravadas em disco são uint8; a borda não pode depender do dtype.
    mascara = np.zeros((7, 7), dtype=np.uint8)
    mascara[1:6, 1:6] = 1
    assert int(borda(mascara).sum()) == 16


def test_mascaras_identicas():
    mascara = _quadrado(9, slice(3, 6), slice(3, 6))
    assert hd95(mascara, mascara, **UNITARIO) == 0.0
    assert assd(mascara, mascara, **UNITARIO) == 0.0


def test_deslocamento_de_um_pixel():
    predita, referencia = _par_deslocado()
    d_pr, d_rp = distancias_de_superficie(predita, referencia, **UNITARIO)
    assert sorted(d_pr.tolist()) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert sorted(d_rp.tolist()) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert hd95(predita, referencia, **UNITARIO) == pytest.approx(1.0)
    assert assd(predita, referencia, **UNITARIO) == pytest.approx(0.5)


def test_sampling_nao_e_fator_escalar():
    # Com eixos de escalas diferentes o pixel vizinho mais próximo MUDA:
    # nenhum fator escalar aplicado a uma EDT isotrópica produz {0; 0,5; 2,0}.
    predita, referencia = _par_deslocado()
    d_pr, d_rp = distancias_de_superficie(
        predita, referencia, spacing_linha=0.5, spacing_coluna=2.0
    )
    valores = {round(float(v), 6) for v in np.hstack([d_pr, d_rp])}
    assert valores == {0.0, 0.5, 2.0}


def test_distancias_em_milimetros_escalam_com_spacing_isotropico():
    predita, referencia = _par_deslocado()
    assert hd95(
        predita, referencia, spacing_linha=0.565, spacing_coluna=0.565
    ) == pytest.approx(0.565)


def test_convencao_de_agregacao_com_bordas_assimetricas(
    par_mascaras_bordas_assimetricas,
):
    pequena, grande, esperado = par_mascaras_bordas_assimetricas
    assert int(borda(pequena).sum()) == esperado["n_borda_pequena"]
    assert int(borda(grande).sum()) == esperado["n_borda_grande"]

    valor_hd95 = hd95(pequena, grande, **UNITARIO)
    valor_assd = assd(pequena, grande, **UNITARIO)

    # A convenção implementada...
    assert valor_hd95 == pytest.approx(esperado["hd95_concatenado"], abs=1e-6)
    assert valor_assd == pytest.approx(esperado["assd_media_das_medias"], abs=1e-6)
    # ...e a prova de que ela NÃO é a concorrente: sem esta divergência o teste
    # acima seria verde para as duas, e a docstring ficaria sem prova.
    assert valor_hd95 != pytest.approx(esperado["hd95_maximo_por_sentido"], abs=1e-3)
    assert valor_assd != pytest.approx(esperado["assd_agrupada"], abs=1e-3)

    # As duas convenções implementadas são simétricas por construção: trocar
    # predita e referência não muda o número.
    assert hd95(grande, pequena, **UNITARIO) == pytest.approx(valor_hd95)
    assert assd(grande, pequena, **UNITARIO) == pytest.approx(valor_assd)


def test_convencoes_declaradas_em_constantes():
    assert "concatenado" in CONVENCAO_HD95
    assert "percentil 95" in CONVENCAO_HD95
    assert "média das duas médias" in CONVENCAO_ASSD


def test_degenerado_levanta():
    vazia = np.zeros((9, 9), dtype=bool)
    cheia = _quadrado(9, slice(3, 6), slice(3, 6))
    for funcao in (hd95, assd, distancias_de_superficie):
        with pytest.raises(ValueError, match="predita.*vazia"):
            funcao(vazia, cheia, **UNITARIO)
        with pytest.raises(ValueError, match="referência.*vazia"):
            funcao(cheia, vazia, **UNITARIO)


def test_formas_e_spacing_invalidos_levantam():
    mascara = _quadrado(9, slice(3, 6), slice(3, 6))
    with pytest.raises(ValueError, match="forma"):
        hd95(mascara, np.zeros((8, 8), dtype=bool), **UNITARIO)
    with pytest.raises(ValueError, match="2D"):
        hd95(mascara[None], mascara[None], **UNITARIO)
    with pytest.raises(ValueError, match="spacing"):
        hd95(mascara, mascara, spacing_linha=0.0, spacing_coluna=1.0)
    with pytest.raises(ValueError, match="spacing"):
        hd95(mascara, mascara, spacing_linha=1.0, spacing_coluna=float("nan"))


def test_resultado_carrega_o_n():
    vazia = np.zeros((9, 9), dtype=bool)
    predita, referencia = _par_deslocado()
    preditas = [predita, vazia, referencia, predita, vazia]
    referencias = [referencia, referencia, referencia, vazia, vazia]
    spacings = [(1.0, 1.0)] * len(preditas)

    resultado = agregar_distancias(preditas, referencias, spacings)

    assert isinstance(resultado, ResultadoDistancia)
    assert resultado.n_avaliado == 2
    assert resultado.n_excluido == 3
    assert resultado.n_avaliado + resultado.n_excluido == len(preditas)
    assert resultado.indices_avaliados == (0, 2)
    assert resultado.hd95_por_imagem == pytest.approx((1.0, 0.0))
    assert resultado.assd_por_imagem == pytest.approx((0.5, 0.0))
    assert resultado.hd95_medio == pytest.approx(0.5)
    assert resultado.assd_medio == pytest.approx(0.25)
    assert resultado.convencao_hd95 == CONVENCAO_HD95
    assert resultado.convencao_assd == CONVENCAO_ASSD

    dicionario = resultado.como_dicionario()
    assert dicionario["n_avaliado"] == 2
    assert dicionario["hd95_por_imagem"] == [1.0, 0.0]
    assert dicionario["indices_avaliados"] == [0, 2]


def test_agregacao_sem_caso_avaliavel_levanta():
    vazia = np.zeros((9, 9), dtype=bool)
    with pytest.raises(ValueError, match="nenhum"):
        agregar_distancias([vazia], [vazia], [(1.0, 1.0)])


def test_agregacao_com_sequencias_desalinhadas_levanta():
    predita, referencia = _par_deslocado()
    with pytest.raises(ValueError, match="2 e 1"):
        agregar_distancias([predita, predita], [referencia], [(1.0, 1.0)] * 2)
    with pytest.raises(ValueError, match="spacings"):
        agregar_distancias([predita], [referencia], [])
