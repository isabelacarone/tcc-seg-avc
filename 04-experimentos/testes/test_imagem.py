"""Testes da conversão DICOM→HU e do janelamento (PREP-01, PREP-02).

Puros e determinísticos: não tocam a base real nem o disco. A tabela de
parametrização da conversão são as **7 combinações reais** de
`(RescaleIntercept, BitsStored, PixelRepresentation)` medidas nos 6.850 DICOMs
da base — cada caso usa o dtype que o `pixel_array` entrega naquela combinação,
porque é justamente onde um erro de signedness apareceria.

A verificação dos âncoras físicos na base real vive em `test_base_real.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from treinamento.configuracao import ConfiguracaoJanelas, Janela
from treinamento.imagem import (
    HU_MAXIMO,
    HU_MINIMO,
    aplicar_janela,
    converter_para_hu,
    montar_canais,
)

# Janelas do protocolo (Seção 2.4), iguais às do `unet-base.yaml`. Montadas aqui
# como objeto de configuração, e não como constantes do módulo sob teste, para
# que o teste falhe se `montar_canais` passar a embutir janela própria.
JANELAS_DO_PROTOCOLO = ConfiguracaoJanelas(
    parenquima=Janela(centro=40, largura=80),
    ampla=Janela(centro=80, largura=200),
)


@pytest.mark.parametrize(
    ("bruto", "inclinacao", "intercepto", "esperado", "combinacao"),
    [
        (np.int16(24), 1.0, -1024.0, -1000.0, "(-1024, 16, 1) n=2579: ar"),
        (np.uint16(26), 1.0, -1024.0, -998.0, "(-1024, 12, 0) n=1963: ar"),
        (np.int16(-1000), 1.0, 0.0, -1000.0, "(0, 16, 1) n=1666: já em HU"),
        (np.uint16(7192), 1.0, -8192.0, -1000.0, "(-8192, 16, 0) n=407: ar"),
        (np.uint16(8192), 1.0, -8192.0, 0.0, "(-8192, 16, 0) n=407: água"),
        (np.int16(40), 1.0, 0.0, 40.0, "(0, 13, 1) n=186: parênquima"),
        (np.uint16(196), 1.0, -1200.0, -1004.0, "(-1200, 12, 0) n=34: ar"),
        (np.int16(33), 1.0, 0.0, 33.0, "(0, 12, 1) n=15: JPEG-LS P14"),
    ],
)
def test_conversao_hu_cobre_as_combinacoes_da_base(
    bruto, inclinacao, intercepto, esperado, combinacao
):
    """A fórmula linear vale para todas as combinações, inclusive -8192.

    O caso `uint16` com intercepto -8192 é o suspeito: é um scanner gravando com
    offset em inteiro sem sinal. 7192 → -1000 HU (ar) e 8192 → 0 HU (água)
    provam que nenhuma reinterpretação de sinal é necessária.
    """
    entrada = np.full((4, 4), bruto, dtype=bruto.dtype)
    convertido = converter_para_hu(entrada, inclinacao, intercepto)
    assert convertido.dtype == np.float32, combinacao
    assert convertido[0, 0] == pytest.approx(esperado), combinacao


@pytest.mark.parametrize("sentinela", [-3024.0, -2048.0, -2000.0])
def test_clamp_elimina_sentinelas_de_fora_do_fov(sentinela):
    """As três sentinelas observadas na base caem em HU_MINIMO.

    Elas variam por arquivo e chegam a 40% dos pixels de uma imagem. O clamp
    vive dentro de `converter_para_hu`: esta chamada não faz nenhuma outra
    operação e já devolve o valor colapsado.
    """
    bruto = np.full((4, 4), sentinela, dtype=np.float32)
    assert (converter_para_hu(bruto, 1.0, 0.0) == HU_MINIMO).all()


def test_clamp_superior_em_3071():
    """O teto do intervalo CT de 12 bits também é clampado (metal, contraste)."""
    bruto = np.full((4, 4), 9000.0, dtype=np.float32)
    assert (converter_para_hu(bruto, 1.0, 0.0) == HU_MAXIMO).all()


def test_clamp_nao_altera_valores_dentro_da_faixa():
    """Guarda contra um clamp "largo demais" que amassasse tecido real."""
    bruto = np.array([[-1000, -50, 0, 40], [80, 400, 1500, 3000]], dtype=np.int16)
    convertido = converter_para_hu(bruto, 1.0, 0.0)
    assert np.array_equal(convertido, bruto.astype(np.float32))


def test_rejeita_array_nao_2d():
    """Pré-condição com o valor recebido na mensagem (D-18)."""
    with pytest.raises(ValueError) as erro:
        converter_para_hu(np.zeros((2, 4, 4), dtype=np.int16), 1.0, 0.0)
    assert "(2, 4, 4)" in str(erro.value)


@pytest.mark.parametrize("largura", [0, -80])
def test_rejeita_largura_de_janela_nao_positiva(largura):
    with pytest.raises(ValueError) as erro:
        aplicar_janela(np.zeros((4, 4), dtype=np.float32), 40, largura)
    assert str(largura) in str(erro.value)


@pytest.mark.parametrize(
    ("centro", "largura", "hu", "esperado", "nome"),
    [
        (40, 80, -1024.0, 0.0, "parenquima: abaixo do piso satura em 0"),
        (40, 80, 0.0, 0.0, "parenquima: piso da janela é 0 HU"),
        (40, 80, 40.0, 0.5, "parenquima: centro da janela é 0,5"),
        (40, 80, 80.0, 1.0, "parenquima: teto da janela é 80 HU"),
        (40, 80, 3071.0, 1.0, "parenquima: acima do teto satura em 1"),
        (80, 200, -20.0, 0.0, "ampla: piso da janela é -20 HU"),
        (80, 200, 80.0, 0.5, "ampla: centro da janela é 0,5"),
        (80, 200, 180.0, 1.0, "ampla: teto da janela é 180 HU"),
    ],
)
def test_janela_mapeia_os_limites_do_protocolo(centro, largura, hu, esperado, nome):
    """Os limites saem do par WL/WW, não de constantes escritas à mão."""
    entrada = np.full((4, 4), hu, dtype=np.float32)
    saida = aplicar_janela(entrada, centro, largura)
    assert saida.dtype == np.float32, nome
    assert saida[0, 0] == pytest.approx(esperado), nome


def test_janela_mantem_saida_dentro_de_zero_e_um():
    entrada = np.linspace(HU_MINIMO, HU_MAXIMO, 64, dtype=np.float32).reshape(8, 8)
    saida = aplicar_janela(entrada, 80, 200)
    assert float(saida.min()) >= 0.0 and float(saida.max()) <= 1.0


def test_montar_canais_devolve_dois_canais_na_ordem_fixa():
    """Canal 0 = parênquima, canal 1 = ampla — ordem é contrato (D-28)."""
    hu = np.full((16, 24), 40.0, dtype=np.float32)
    canais = montar_canais(hu, JANELAS_DO_PROTOCOLO)
    assert canais.shape == (2, 16, 24)
    assert canais.dtype == np.float32
    # 40 HU: centro da janela de parênquima (0,5) e ponto 0,3 da ampla.
    assert canais[0, 0, 0] == pytest.approx(0.5)
    assert canais[1, 0, 0] == pytest.approx(0.3)


def test_montar_canais_respeita_janelas_da_configuracao():
    """Trocar a configuração muda a saída: não há janela embutida no módulo."""
    hu = np.full((4, 4), 40.0, dtype=np.float32)
    outras = ConfiguracaoJanelas(
        parenquima=Janela(centro=40, largura=400),
        ampla=Janela(centro=80, largura=200),
    )
    assert montar_canais(hu, outras)[0, 0, 0] == pytest.approx(0.5)
    assert montar_canais(hu, outras)[0].std() == pytest.approx(0.0)
    diferente = ConfiguracaoJanelas(
        parenquima=Janela(centro=140, largura=80),
        ampla=Janela(centro=80, largura=200),
    )
    assert montar_canais(hu, diferente)[0, 0, 0] == pytest.approx(0.0)


def test_preenchimento_em_hu_minimo_nao_vira_tecido():
    """Prova por que o pad é HU_MINIMO e não 0.

    0 HU é água/líquor: na janela de parênquima ([0, 80] HU) um pad em 0 ficaria
    no limiar visível e o modelo aprenderia a moldura retangular como tecido.
    Preenchido com HU_MINIMO, o pad é 0,0 em todos os pixels, nas duas janelas.
    """
    pad = np.full((8, 8), float(HU_MINIMO), dtype=np.float32)
    canais = montar_canais(pad, JANELAS_DO_PROTOCOLO)
    assert float(canais.max()) == 0.0

    # O contraste: pad em 0 HU acende a janela de parênquima.
    pad_em_zero = np.zeros((8, 8), dtype=np.float32)
    ampla_com_zero = aplicar_janela(pad_em_zero, 80, 200)
    assert float(ampla_com_zero.max()) > 0.0


def test_canais_regressao_trilha_b():
    """A Trilha B continua em 2 canais, com os mesmos números (D-28)."""
    from pathlib import Path

    from treinamento.configuracao import carregar_configuracao

    yaml_unet = Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
    janelas = carregar_configuracao(yaml_unet).janela
    hu = np.linspace(-200, 300, 64, dtype=np.float32).reshape(8, 8)
    canais = montar_canais(hu, janelas)
    assert canais.shape == (2, 8, 8)
    np.testing.assert_array_equal(canais[0], aplicar_janela(hu, 40, 80))


def test_canais_tres_janelas():
    """Ordem `[parenquima, ampla, terceira]` é contrato (D-62)."""
    terceira = Janela(centro=100, largura=50)
    janelas = ConfiguracaoJanelas(
        parenquima=JANELAS_DO_PROTOCOLO.parenquima,
        ampla=JANELAS_DO_PROTOCOLO.ampla,
        terceira=terceira,
    )
    hu = np.linspace(-200, 300, 64, dtype=np.float32).reshape(8, 8)
    tres = montar_canais(hu, janelas)
    dois = montar_canais(hu, JANELAS_DO_PROTOCOLO)
    assert tres.shape == (3, 8, 8)
    assert tres.dtype == np.float32
    np.testing.assert_array_equal(tres[:2], dois)
    np.testing.assert_array_equal(tres[2], aplicar_janela(hu, 100, 50))
