"""Testes que leem a base real: decodificação e equivalência de plugins (D-29).

Estes dois testes existem porque o bloqueador da Phase 2 passou despercebido
pela Phase 1 inteira: 15 DICOMs em `JPEG Lossless, Non-Hierarchical,
First-Order Prediction (Process 14 SV1)` levantavam `RuntimeError` em
`pixel_array`, e nada na suíte tocava a base real para perceber.

Nenhum `try/except` largo aqui, por D-18: engolir erro de decodificação é
exatamente o modo de falha que estes testes existem para prevenir.
"""

from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
import pydicom
import pytest
from pydicom.pixels import get_decoder, pixel_array

# Sintaxes de transferencia conhecidas da base, medidas na auditoria de
# 2026-11-11: 6.835 arquivos em J2K Lossless e 15 em P14 SV1.
JPEG_2000_LOSSLESS = "1.2.840.10008.1.2.4.90"
JPEG_LOSSLESS_P14_SV1 = "1.2.840.10008.1.2.4.70"

# Minimo de arquivos da amostra que precisam ser efetivamente comparados entre
# os dois decodificadores. Abaixo disso o teste estaria passando por nao ter
# comparado nada, que e o jeito mais facil de um teste de equivalencia mentir.
FRACAO_MINIMA_COMPARADA = 0.8


def _dicoms_da_base(raiz_base):
    """Todos os DICOM da base em ordem determinística de caminho relativo."""
    arquivos = [
        caminho
        for caminho in raiz_base.rglob("*.dcm")
        if caminho.is_file() and not caminho.is_symlink()
    ]
    arquivos.sort(key=lambda caminho: caminho.relative_to(raiz_base).as_posix())
    if not arquivos:
        raise ValueError(f"nenhum DICOM encontrado sob {raiz_base}")
    return arquivos


@pytest.mark.base
def test_toda_sintaxe_de_transferencia_da_base_e_decodificavel(raiz_base):
    """Cada sintaxe presente na base tem decodificador que funciona de fato.

    Varre a base lendo só metadados (barato), agrupa por sintaxe e decoda um
    exemplar de **cada** sintaxe distinta encontrada. É o teste que teria
    pegado o bloqueador de D-29 antes de ele custar uma fase.
    """
    exemplares: dict[str, list] = defaultdict(list)
    for caminho in _dicoms_da_base(raiz_base):
        conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
        exemplares[str(conjunto.file_meta.TransferSyntaxUID)].append(caminho)

    encontradas = set(exemplares)
    assert JPEG_2000_LOSSLESS in encontradas, (
        f"sintaxe JPEG 2000 Lossless ausente; encontradas: {sorted(encontradas)}"
    )
    assert JPEG_LOSSLESS_P14_SV1 in encontradas, (
        "sintaxe JPEG Lossless P14 SV1 ausente, mas a auditoria contou 15 "
        f"arquivos nela; encontradas: {sorted(encontradas)}"
    )

    for sintaxe, caminhos in sorted(exemplares.items()):
        decodificador = get_decoder(sintaxe)
        assert decodificador.available_plugins, (
            f"sintaxe {sintaxe} ({len(caminhos)} arquivos) sem nenhum plugin "
            "de decodificacao disponivel no ambiente"
        )
        vetor = pixel_array(str(caminhos[0]))
        assert vetor.ndim >= 2 and vetor.size > 0, (
            f"decodificacao de {caminhos[0]} em {sintaxe} devolveu array vazio"
        )

    # Todos os 15 de P14 SV1 decodificam, nao so o primeiro: sao poucos e sao
    # justamente os que falhavam.
    for caminho in exemplares[JPEG_LOSSLESS_P14_SV1]:
        assert pixel_array(str(caminho)).size > 0, f"falha em {caminho}"


@pytest.mark.base
def test_plugins_de_decodificacao_sao_equivalentes(amostra_deterministica):
    """Pillow e pylibjpeg devolvem o mesmo pixel data, bit a bit.

    O cache de pré-processamento dos planos seguintes é materializado uma vez
    e alimenta todo número do artigo. Se os dois decodificadores divergissem,
    o resultado dependeria de qual plugin estava instalado no dia — defeito
    silencioso e irrecuperável depois do congelamento.

    Arquivos cuja sintaxe o Pillow não suporta (os de P14 SV1) são contados e
    seguidos com `continue`, nunca com `pytest.skip`: `skip` dentro do laço
    encerraria o teste inteiro na primeira ocorrência e a comparação pararia
    antes de olhar o resto da amostra.
    """
    amostra = amostra_deterministica(n_por_grupo=25)
    assert len(amostra) >= 100, f"amostra pequena demais: {len(amostra)} arquivos"

    comparados = 0
    sem_suporte_no_pillow: list[str] = []

    with warnings.catch_warnings():
        # UserWarning do pydicom durante decodificacao vira falha: e assim que
        # ele avisa de pixel data suspeito, e aviso ignorado aqui viraria
        # numero errado no artigo.
        warnings.simplefilter("error", UserWarning)
        for caminho in amostra:
            conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
            sintaxe = str(conjunto.file_meta.TransferSyntaxUID)
            if "pillow" not in get_decoder(sintaxe).available_plugins:
                sem_suporte_no_pillow.append(caminho.name)
                continue
            por_pillow = pixel_array(str(caminho), decoding_plugin="pillow")
            por_pylibjpeg = pixel_array(str(caminho), decoding_plugin="pylibjpeg")
            assert np.array_equal(por_pillow, por_pylibjpeg), (
                f"pillow e pylibjpeg divergem em {caminho} (sintaxe {sintaxe})"
            )
            comparados += 1

    minimo = int(len(amostra) * FRACAO_MINIMA_COMPARADA)
    assert comparados >= minimo, (
        f"so {comparados} de {len(amostra)} arquivos foram comparados "
        f"(minimo {minimo}); sem suporte no pillow: {sem_suporte_no_pillow}"
    )
