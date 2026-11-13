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


# --- cache_sintetico (Wave 0 da Phase 3, D-46) -------------------------------
#
# Razao de estes testes existirem: `pytest --collect-only` NAO executa fixture
# nenhuma. Sem um teste que a consuma, um defeito em `cache_sintetico` so
# apareceria nas waves 2 e 3, disfarcado de falha do 03-03 ou do 03-07 — e o
# executor daquele plano perderia tempo depurando codigo correto. O ultimo
# teste da lista e o que impede a fixture de discordar de si mesma.


def test_cache_sintetico_tem_o_layout_da_cli(cache_sintetico):
    """O cache fica onde `raiz_do_cache` o poria, e nao num layout inventado."""
    from preprocessamento.materializar import raiz_do_cache

    esperada = raiz_do_cache(cache_sintetico.raiz_saida, cache_sintetico.versao)
    assert cache_sintetico.raiz_cache == esperada
    assert cache_sintetico.raiz_cache.is_dir()

    # D-12: `resolver_raiz_saida` recusa caminho dentro do OneDrive. Se a
    # fixture caisse la, o smoke test do 03-07 morreria no setup.
    assert "onedrive" not in str(cache_sintetico.raiz_saida).lower()


def test_cache_sintetico_e_legivel_por_carregar_split(cache_sintetico):
    """`carregar_split` le o CSV e todo caminho que ele aponta existe."""
    import numpy as np

    from treinamento.dados import carregar_split

    for split in ("treino", "validacao"):
        registros = carregar_split(cache_sintetico.caminho_csv, split)
        assert registros
        for registro in registros:
            hu = np.load(cache_sintetico.raiz_cache / registro.caminho_hu)
            mascara = np.load(cache_sintetico.raiz_cache / registro.caminho_mascara)
            lado = cache_sintetico.esperado["lado"]
            assert hu.dtype == np.int16
            assert mascara.dtype == np.uint8
            assert hu.shape == mascara.shape == (lado, lado)
            assert set(np.unique(mascara)) <= {0, 1}
            # 1 px != 1 mm2 e contrato (D-27): spacing 1,0 deixaria passar
            # codigo que confunde as duas unidades.
            assert registro.spacing_efetivo_linha != 1.0
            assert registro.spacing_efetivo_coluna != 1.0


def test_cache_sintetico_preserva_a_guarda_do_teste(cache_sintetico):
    """A fixture nao abre a porta que o CSV real mantem fechada (D-22)."""
    import pytest

    from treinamento.dados import carregar_split

    with pytest.raises(ValueError):
        carregar_split(cache_sintetico.caminho_csv, "teste")


def test_cache_sintetico_tem_bleeding_e_ischemia_separaveis(cache_sintetico):
    """Existe `Ischemia` com `alvo_trilha_b`, senao o teste da D-35 passa vazio."""
    from treinamento.dados import carregar_split

    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    isquemicas_alvo = [
        registro
        for registro in registros
        if registro.classe == "Ischemia" and registro.alvo_trilha_b is True
    ]
    assert isquemicas_alvo, (
        "sem Ischemia com alvo_trilha_b=true a armadilha da D-35 nao e testavel: "
        "filtrar por alvo_trilha_b em vez de classe == 'Bleeding' passaria"
    )
    assert any(registro.classe == "Bleeding" for registro in registros)
    assert any(registro.classe == "Normal" for registro in registros)


def test_cache_sintetico_esperado_bate_com_a_mascara(cache_sintetico):
    """A resposta certa anunciada e a soma das mascaras lidas do disco."""
    import numpy as np

    from treinamento.dados import ler_registros

    soma = 0
    for split in ("treino", "validacao"):
        for registro in ler_registros(cache_sintetico.caminho_csv, split):
            mascara = np.load(cache_sintetico.raiz_cache / registro.caminho_mascara)
            pixels = int(mascara.sum())
            assert pixels == registro.area_px
            assert pixels == cache_sintetico.esperado["pixels_por_id"][registro.id]
            soma += pixels

    assert soma == cache_sintetico.esperado["pixels_lesao"]
    assert cache_sintetico.esperado["pixels_lesao"] > 0
