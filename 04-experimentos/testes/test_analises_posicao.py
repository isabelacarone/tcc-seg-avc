"""Testes das funções puras de posição da lesão (`analises.posicao_lesao`; D-95, D-96).

O esperado é sempre calculado a partir da construção da máscara, com um oráculo
independente do módulo: aritmética exata com `Fraction`, no lugar do inteiro e do
arredondamento que o módulo usa. Máscaras sintéticas em memória: nenhum dado real.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from analises import posicao_lesao as modulo

DEFINICAO = Path(__file__).resolve().parents[1] / "analises" / "DEFINICAO-POSICAO.md"
LADO = modulo.LADO_ALVO
FAIXA = Fraction(1, 10)  # metade de FRACAO_FAIXA_CENTRAL = 0,20 (R2)


def _mascara(*retangulos: tuple[int, int, int, int]) -> np.ndarray:
    """Cada retângulo é `(linha_ini, linha_fim, coluna_ini, coluna_fim)`, fim exclusivo."""
    mascara = np.zeros((LADO, LADO), dtype=np.uint8)
    for linha_ini, linha_fim, coluna_ini, coluna_fim in retangulos:
        mascara[linha_ini:linha_fim, coluna_ini:coluna_fim] = 1
    return mascara


def _x_exato(coluna: int, colunas_validas: int) -> Fraction:
    """`x` de R1 sem ponto flutuante."""
    c0 = (LADO - colunas_validas) // 2
    return (Fraction(coluna) + Fraction(1, 2) - c0 - Fraction(colunas_validas, 2)) / colunas_validas


def _categoria_esperada(colunas: list[int], colunas_validas: int) -> str:
    xs = [_x_exato(c, colunas_validas) for c in colunas]
    esquerda = any(x < -FAIXA for x in xs)
    direita = any(x > FAIXA for x in xs)
    if esquerda and direita:
        return "bilateral"
    if esquerda:
        return "esquerda"
    if direita:
        return "direita"
    return "central"


def _ultima_coluna_central(colunas_validas: int) -> int:
    """Maior coluna válida com `|x| <= 0,10`, achada por varredura exata."""
    c0 = (LADO - colunas_validas) // 2
    dentro = [c for c in range(c0, c0 + colunas_validas) if abs(_x_exato(c, colunas_validas)) <= FAIXA]
    return max(dentro)


@pytest.mark.parametrize(
    ("retangulos", "esperado"),
    [
        ([(100, 140, 60, 140)], "esquerda"),
        ([(100, 140, 380, 450)], "direita"),
        ([(200, 260, 250, 262)], "central"),
    ],
)
def test_categorias_simples_em_imagem_cheia(retangulos, esperado):
    mascara = _mascara(*retangulos)
    colunas = sorted(set(np.nonzero(mascara)[1].tolist()))
    assert _categoria_esperada(colunas, LADO) == esperado
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == esperado


def test_lesao_que_cruza_a_faixa_e_sai_para_um_lado_so_recebe_esse_lado():
    mascara = _mascara((200, 240, 250, 340))
    colunas = sorted(set(np.nonzero(mascara)[1].tolist()))
    assert _categoria_esperada(colunas, LADO) == "direita"
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == "direita"
    espelhada = _mascara((200, 240, 170, 262))
    assert modulo.categoria_de_posicao(espelhada, linhas_validas=LADO, colunas_validas=LADO) == "esquerda"


def test_componente_unica_que_sai_dos_dois_lados_e_bilateral():
    mascara = _mascara((200, 240, 100, 400))
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == "bilateral"


def test_duas_componentes_em_lados_opostos_sao_bilaterais():
    mascara = _mascara((100, 130, 60, 100), (300, 330, 400, 440))
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == "bilateral"


@pytest.mark.parametrize("colunas_validas", [512, 300, 301, 256])
def test_borda_da_faixa_o_ultimo_pixel_dentro_e_central_e_o_seguinte_vira_lado(colunas_validas):
    ultima = _ultima_coluna_central(colunas_validas)
    c0 = (LADO - colunas_validas) // 2
    primeira = c0 + (c0 + colunas_validas - 1 - ultima)  # simétrica em relação ao centro
    linha = LADO // 2
    kwargs = {"linhas_validas": LADO, "colunas_validas": colunas_validas}

    dentro_direita = _mascara((linha, linha + 1, ultima, ultima + 1))
    assert modulo.categoria_de_posicao(dentro_direita, **kwargs) == "central"
    fora_direita = _mascara((linha, linha + 1, ultima + 1, ultima + 2))
    assert abs(_x_exato(ultima + 1, colunas_validas)) > FAIXA
    assert modulo.categoria_de_posicao(fora_direita, **kwargs) == "direita"

    dentro_esquerda = _mascara((linha, linha + 1, primeira, primeira + 1))
    assert abs(_x_exato(primeira, colunas_validas)) <= FAIXA
    assert modulo.categoria_de_posicao(dentro_esquerda, **kwargs) == "central"
    fora_esquerda = _mascara((linha, linha + 1, primeira - 1, primeira))
    assert modulo.categoria_de_posicao(fora_esquerda, **kwargs) == "esquerda"


def test_um_unico_pixel_alem_da_faixa_ja_conta():
    ultima = _ultima_coluna_central(LADO)
    mascara = _mascara((200, 260, 250, ultima + 1))
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == "central"
    mascara[230, ultima + 1] = 1
    assert modulo.categoria_de_posicao(mascara, linhas_validas=LADO, colunas_validas=LADO) == "direita"


def test_mascara_vazia_nao_tem_categoria():
    vazia = np.zeros((LADO, LADO), dtype=np.uint8)
    kwargs = {"linhas_validas": LADO, "colunas_validas": LADO}
    assert modulo.categoria_de_posicao(vazia, **kwargs) == modulo.SEM_MASCARA
    assert modulo.SEM_MASCARA not in modulo.CATEGORIAS_POSICAO
    assert modulo.centroide_normalizado(vazia, **kwargs) is None
    assert not modulo.celulas_do_mapa(vazia, **kwargs).any()


@pytest.mark.parametrize(
    ("retangulo", "mensagem"),
    [
        ((100, 140, 10, 30), "fora da área válida"),   # colunas do pad (área tem 300 colunas)
        ((10, 30, 200, 240), "fora da área válida"),   # linhas do pad (área tem 300 linhas)
    ],
)
def test_pixel_no_pad_e_erro_e_nao_e_reclassificado(retangulo, mensagem):
    mascara = _mascara(retangulo)
    for funcao in (modulo.categoria_de_posicao, modulo.centroide_normalizado, modulo.celulas_do_mapa):
        with pytest.raises(ValueError, match=mensagem):
            funcao(mascara, linhas_validas=300, colunas_validas=300)


def test_erro_de_pad_cita_o_primeiro_pixel():
    mascara = _mascara((100, 101, 10, 11))
    with pytest.raises(ValueError, match=r"\(linha, coluna\) = \(100, 10\)"):
        modulo.categoria_de_posicao(mascara, linhas_validas=300, colunas_validas=300)


def test_mascara_3d_e_recusada_com_o_shape_recebido():
    with pytest.raises(ValueError, match=r"2D.*\(1, 512, 512\)"):
        modulo.categoria_de_posicao(
            np.zeros((1, LADO, LADO), dtype=np.uint8), linhas_validas=LADO, colunas_validas=LADO
        )


def test_shape_diferente_do_quadro_e_recusado():
    with pytest.raises(ValueError, match=r"\(64, 64\)"):
        modulo.categoria_de_posicao(
            np.zeros((64, 64), dtype=np.uint8), linhas_validas=64, colunas_validas=64
        )


@pytest.mark.parametrize(("linhas", "colunas"), [(0, 300), (300, 0), (513, 300), (300, 600)])
def test_area_valida_fora_de_1_a_lado_e_recusada(linhas, colunas):
    with pytest.raises(ValueError, match="deve estar em"):
        modulo.categoria_de_posicao(_mascara(), linhas_validas=linhas, colunas_validas=colunas)


def test_pad_assimetrico_usa_o_centro_da_area_valida_e_nao_o_da_matriz():
    colunas_validas = 101  # falta 411 (ímpar): 205 antes, 206 depois
    c0 = (LADO - colunas_validas) // 2
    assert c0 == 205 and (LADO - colunas_validas) % 2 == 1
    # Coluna central válida: c0 + 50. A coluna `c0 + 40` fica a 10 pixels do centro válido
    # (|x| = 10,5 / 101 ≈ 0,104, fora) e a coluna `c0 + 41` dentro; escolhemos a primeira
    # coluna que o centro da matriz (256) classificaria diferente do centro válido (255,5).
    coluna = next(
        c
        for c in range(c0, c0 + colunas_validas)
        if (abs(_x_exato(c, colunas_validas)) <= FAIXA)
        != (abs((Fraction(c) + Fraction(1, 2) - LADO / 2) / colunas_validas) <= FAIXA)
    )
    mascara = _mascara((200, 210, coluna, coluna + 1))
    kwargs = {"linhas_validas": LADO, "colunas_validas": colunas_validas}
    esperado = _categoria_esperada([coluna], colunas_validas)
    assert modulo.categoria_de_posicao(mascara, **kwargs) == esperado
    # Se o centro fosse o da matriz 512, a categoria seria outra: o caso discrimina o erro.
    x_matriz = (Fraction(coluna) + Fraction(1, 2) - Fraction(LADO, 2)) / colunas_validas
    categoria_do_centro_errado = (
        "esquerda" if x_matriz < -FAIXA else "direita" if x_matriz > FAIXA else "central"
    )
    assert categoria_do_centro_errado != esperado


def test_coordenadas_ficam_em_menos_meio_a_meio_e_sao_simetricas_com_pad_assimetrico():
    colunas_validas, linhas_validas = 101, 77
    c0, r0 = (LADO - colunas_validas) // 2, (LADO - linhas_validas) // 2
    colunas = np.arange(c0, c0 + colunas_validas)
    linhas = np.arange(r0, r0 + linhas_validas)
    x, _ = modulo.coordenadas_normalizadas(
        np.zeros_like(colunas), colunas, linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    _, y = modulo.coordenadas_normalizadas(
        linhas, np.zeros_like(linhas), linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    for eixo in (x, y):
        assert -0.5 <= eixo.min() and eixo.max() < 0.5
        np.testing.assert_allclose(eixo, -eixo[::-1], atol=1e-12)
    np.testing.assert_allclose(x[0], (0.5 - colunas_validas / 2) / colunas_validas)


def test_categoria_concorda_com_as_coordenadas_normalizadas_em_mascaras_aleatorias():
    rng = np.random.default_rng(42)
    for colunas_validas, linhas_validas in ((512, 512), (301, 257), (101, 380), (250, 250)):
        c0, r0 = (LADO - colunas_validas) // 2, (LADO - linhas_validas) // 2
        for _ in range(25):
            mascara = np.zeros((LADO, LADO), dtype=np.uint8)
            n = int(rng.integers(1, 6))
            mascara[
                r0 + rng.integers(0, linhas_validas, n), c0 + rng.integers(0, colunas_validas, n)
            ] = 1
            linhas, colunas = np.nonzero(mascara)
            esperado = _categoria_esperada(colunas.tolist(), colunas_validas)
            x, _ = modulo.coordenadas_normalizadas(
                linhas, colunas, linhas_validas=linhas_validas, colunas_validas=colunas_validas
            )
            # O caminho de ponto flutuante só difere do exato em empates impossíveis aqui.
            assert (x < -0.1).any() == (esperado in ("esquerda", "bilateral"))
            assert (x > 0.1).any() == (esperado in ("direita", "bilateral"))
            assert modulo.categoria_de_posicao(
                mascara, linhas_validas=linhas_validas, colunas_validas=colunas_validas
            ) == esperado


def test_centroide_de_um_retangulo_e_o_centro_dele_nas_coordenadas_normalizadas():
    linha_ini, linha_fim, coluna_ini, coluna_fim = 100, 140, 300, 360
    mascara = _mascara((linha_ini, linha_fim, coluna_ini, coluna_fim))
    x, y = modulo.centroide_normalizado(mascara, linhas_validas=LADO, colunas_validas=LADO)
    # Centro contínuo do retângulo: média dos centros de pixel, e o pixel j ocupa [j, j+1).
    coluna_media = (coluna_ini + coluna_fim - 1) / 2
    linha_media = (linha_ini + linha_fim - 1) / 2
    assert x == pytest.approx((coluna_media + 0.5 - LADO / 2) / LADO)
    assert y == pytest.approx((linha_media + 0.5 - LADO / 2) / LADO)
    assert x > 0 and y < 0


def test_centroide_usa_a_area_valida_com_pad():
    colunas_validas, linhas_validas = 301, 257
    c0, r0 = (LADO - colunas_validas) // 2, (LADO - linhas_validas) // 2
    # Pixel único no centro da área válida: centroide (0, 0).
    coluna, linha = c0 + colunas_validas // 2, r0 + linhas_validas // 2
    mascara = _mascara((linha, linha + 1, coluna, coluna + 1))
    x, y = modulo.centroide_normalizado(
        mascara, linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    assert x == pytest.approx(0.0, abs=1e-12) and y == pytest.approx(0.0, abs=1e-12)


def test_celulas_do_mapa_de_um_retangulo():
    resolucao = modulo.RESOLUCAO_MAPA
    passo = LADO // resolucao  # 8 pixels por célula em imagem cheia
    assert LADO % resolucao == 0
    # Retângulo alinhado às células: linhas 16..39 (células 2..4) e colunas 40..71 (células 5..8).
    mascara = _mascara((16, 40, 40, 72))
    celulas = modulo.celulas_do_mapa(mascara, linhas_validas=LADO, colunas_validas=LADO)
    esperado = np.zeros((resolucao, resolucao), dtype=bool)
    esperado[16 // passo : 40 // passo, 40 // passo : 72 // passo] = True
    assert celulas.shape == (resolucao, resolucao) and celulas.dtype == bool
    np.testing.assert_array_equal(celulas, esperado)


def test_celulas_do_mapa_na_borda_direita_caem_na_ultima_celula():
    resolucao = modulo.RESOLUCAO_MAPA
    mascara = _mascara((LADO // 2, LADO // 2 + 1, LADO - 1, LADO))
    celulas = modulo.celulas_do_mapa(mascara, linhas_validas=LADO, colunas_validas=LADO)
    assert celulas.sum() == 1
    assert celulas[resolucao // 2, resolucao - 1]
    # Com pad: o último pixel válido também cai na última célula (nunca além da grade).
    colunas_validas = 301
    ultima = (LADO - colunas_validas) // 2 + colunas_validas - 1
    mascara = _mascara((LADO // 2, LADO // 2 + 1, ultima, ultima + 1))
    celulas = modulo.celulas_do_mapa(mascara, linhas_validas=LADO, colunas_validas=colunas_validas)
    assert celulas.sum() == 1 and celulas[:, resolucao - 1].any()


def test_celulas_do_mapa_marcam_cada_celula_tocada_uma_vez():
    mascara = _mascara((16, 17, 40, 41), (16, 17, 41, 42), (300, 301, 300, 301))
    celulas = modulo.celulas_do_mapa(mascara, linhas_validas=LADO, colunas_validas=LADO)
    assert celulas.sum() == 2  # os dois primeiros pixels caem na mesma célula


def test_parametros_iguais_ao_preregistro():
    """O módulo não pode divergir do bloco de parâmetros commitado antes do código (T-07-01)."""
    from avaliacao import bootstrap

    parametros: dict[str, str] = {}
    for linha in DEFINICAO.read_text(encoding="utf-8").splitlines():
        if linha.startswith("- `") and "`: " in linha:
            nome, valor = linha[3:].split("`: ", 1)
            parametros[nome] = valor.strip()
    assert set(parametros) >= {
        "FRACAO_FAIXA_CENTRAL", "RESOLUCAO_MAPA", "SEMENTE", "N_REAMOSTRAGENS", "CATEGORIAS_POSICAO",
    }
    assert modulo.FRACAO_FAIXA_CENTRAL == float(parametros["FRACAO_FAIXA_CENTRAL"])
    assert modulo.RESOLUCAO_MAPA == int(parametros["RESOLUCAO_MAPA"])
    assert modulo.CATEGORIAS_POSICAO == tuple(parametros["CATEGORIAS_POSICAO"].split(", "))
    assert bootstrap.SEMENTE_PADRAO == int(parametros["SEMENTE"])
    assert bootstrap.N_REAMOSTRAGENS == int(parametros["N_REAMOSTRAGENS"])


def test_lado_alvo_redeclarado_e_igual_ao_da_geometria():
    # `treinamento.configuracao` primeiro: importar `geometria` num processo novo dá
    # ImportError circular (HU_MAXIMO), que é justamente o motivo de `LADO_ALVO` ser
    # redeclarado no módulo de análise.
    import treinamento.configuracao  # noqa: F401
    from treinamento import geometria

    assert modulo.LADO_ALVO == geometria.LADO_ALVO
