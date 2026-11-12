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
from PIL import Image
from pydicom.pixels import get_decoder, pixel_array

from treinamento.imagem import (
    amostrar_ar,
    converter_para_hu,
    ler_bruto,
    moda_do_parenquima,
)
from treinamento.mascaras import derivar_mascara

# Sintaxes de transferencia conhecidas da base, medidas na auditoria de
# 2026-11-11: 6.835 arquivos em J2K Lossless e 15 em P14 SV1.
JPEG_2000_LOSSLESS = "1.2.840.10008.1.2.4.90"
JPEG_LOSSLESS_P14_SV1 = "1.2.840.10008.1.2.4.70"

# Minimo de arquivos da amostra que precisam ser efetivamente comparados entre
# os dois decodificadores. Abaixo disso o teste estaria passando por nao ter
# comparado nada, que e o jeito mais facil de um teste de equivalencia mentir.
FRACAO_MINIMA_COMPARADA = 0.8

# Tolerancias dos ancoras fisicos, medidas em 319 imagens desta base (ar:
# -1025..-957; parenquima: 15..61), com ~25 HU de folga em cada ponta.
AR_HU_MINIMO = -1050.0
AR_HU_MAXIMO = -930.0
PARENQUIMA_HU_MINIMO = 10.0
PARENQUIMA_HU_MAXIMO = 70.0

# Abaixo disto o campo de visao e justo demais para a estatistica do ar valer.
PIXELS_DE_AR_MINIMO = 500

# Minimo de imagens da amostra que precisam ser efetivamente verificadas. Sem
# ele o teste poderia degenerar para uma imagem e seguir verde.
FRACAO_MINIMA_VERIFICADA = 0.5

# Fracao MINIMA da imagem que precisa cair na faixa de parenquima [10, 70] HU
# para que a moda do parenquima seja um ancora aplicavel. Abaixo disso a fatia
# nao tem cerebro suficiente para a moda significar alguma coisa, e a imagem e
# classificada INDETERMINADA -- nao violacao, nao exclusao.
#
# Criterio de APLICABILIDADE, nao tolerancia estatistica. A diferenca importa:
# um teto de "ate X% podem divergir" aceita qualquer divergencia ate o teto,
# inclusive real; este criterio diz em que condicao a medida tem sentido, e
# dentro dessa condicao a exigencia e integral.
#
# Derivado de medicao: numa amostra de 160 imagens desta base (semente 42),
# a menor fracao observada foi 5,68% -- e essa imagem tem moda 33 HU, normal.
# `Normal/DICOM/14113.dcm`, a unica que destoava, tem 3,8%: mediana de tecido
# em 145 HU e p75 em 857 HU, isto e, fatia dominada por OSSO (base de cranio ou
# vertice), com apenas 3,8% de parenquima contra ~20% de uma fatia tipica. O ar
# dela esta em -969 HU, dentro da faixa, entao a CONVERSAO esta certa: o que
# nao se aplica e a medida. Excluir a imagem seria descartar dado valido por
# limitacao da heuristica -- ausencia de medida nao e evidencia de defeito.
FRACAO_MINIMA_PARENQUIMA = 0.05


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


@pytest.mark.base
def test_ancoras_fisicas_da_conversao_hu(amostra_deterministica):
    """Ar ~ -1000 HU e parenquima ~ 20-45 HU na base real (PREP-01, D-17).

    E a prova de PREP-01 sobre o dado de verdade: a conversao pode estar
    sintaticamente certa e fisicamente errada, e so os ancoras pegam isso.

    Tolerancias (-1050..-930 para a mediana do ar; 10..70 para a moda do
    parenquima) vem de **medicao em 319 imagens desta base** (ar -1025..-957,
    parenquima 15..61), nao de literatura. Sao ~25 HU de margem em cada ponta:
    frouxas o bastante para nao dar falso alarme, apertadas o bastante para
    pegar erro real -- um intercepto perdido desloca >= 1024 HU.

    **Mediana, nunca media**: a mesa do tomografo e o suporte de cabeca caem na
    regiao extracraniana e aparecem com HU ate +350 (p95 do ar chega a +349 em
    alguns arquivos, enquanto a mediana nunca passou de -957).

    Nenhum `pytest.skip` dentro do laco: `skip` encerraria o teste INTEIRO na
    primeira ocorrencia, e bastaria uma fatia de campo de visao justo logo no
    comeco para a prova de PREP-01 virar "pulado" sem ninguem notar. As imagens
    sem ar suficiente ou sem parenquima suficiente sao acumuladas como
    indeterminadas, as demais sao verificadas, e o teste exige um MINIMO de
    imagens efetivamente verificadas -- sem esse minimo ele poderia degenerar
    para uma imagem verificada e continuar verde. A contagem de indeterminadas
    alimenta o veredito `indeterminado` do plano 02-05.

    Ar e parenquima nao sao julgados com o mesmo rigor, de proposito. O AR e o
    ancora direto da conversao e nao admite nenhuma violacao. O PARENQUIMA
    depende do conteudo da fatia, e uma imagem com ar correto e parenquima
    baixo nao refuta a conversao: ela e candidata a `exclusoes.csv` com motivo
    `hu_implausivel` no plano 02-04 (D-26). Por isso ele admite ate 2% de
    divergentes, sempre nomeados na mensagem -- acima disso e padrao, e padrao
    e erro sistematico.
    """
    amostra = amostra_deterministica(n_por_grupo=40)
    assert amostra, "amostra vazia: nenhum DICOM sorteado"

    verificadas = 0
    indeterminadas: list[str] = []
    violacoes: list[str] = []

    for caminho in amostra:
        hu = converter_para_hu(*ler_bruto(caminho))
        ar = amostrar_ar(hu)
        if ar.size < PIXELS_DE_AR_MINIMO:
            indeterminadas.append(f"{caminho.name}: so {ar.size} px de ar")
            continue
        fracao_parenquima = float(np.mean((hu >= PARENQUIMA_HU_MINIMO) & (hu <= PARENQUIMA_HU_MAXIMO)))
        if fracao_parenquima < FRACAO_MINIMA_PARENQUIMA:
            indeterminadas.append(
                f"{caminho.name}: so {fracao_parenquima * 100:.1f}% da imagem na "
                f"faixa de parenquima (minimo {FRACAO_MINIMA_PARENQUIMA * 100:.0f}%) "
                "-- fatia sem cerebro suficiente para o ancora ser aplicavel"
            )
            continue
        try:
            parenquima = moda_do_parenquima(hu)
        except ValueError as erro:
            indeterminadas.append(f"{caminho.name}: {erro}")
            continue

        mediana_ar = float(np.median(ar))
        if not AR_HU_MINIMO <= mediana_ar <= AR_HU_MAXIMO:
            violacoes.append(
                f"{caminho.name}: mediana do ar {mediana_ar:.1f} HU fora de "
                f"[{AR_HU_MINIMO}, {AR_HU_MAXIMO}]"
            )
        if not PARENQUIMA_HU_MINIMO <= parenquima <= PARENQUIMA_HU_MAXIMO:
            violacoes.append(
                f"{caminho.name}: moda do parenquima {parenquima:.1f} HU fora "
                f"de [{PARENQUIMA_HU_MINIMO}, {PARENQUIMA_HU_MAXIMO}] "
                f"(mediana do ar {mediana_ar:.1f} HU, "
                f"{fracao_parenquima * 100:.1f}% de parenquima)"
            )
        verificadas += 1

    # Exigencia INTEGRAL: dentro da condicao de aplicabilidade nao ha cota de
    # divergencia tolerada. Imagem onde o ancora nao se aplica ja saiu como
    # indeterminada acima; o que sobrou tem de passar.
    assert not violacoes, (
        f"{len(violacoes)} violacao(oes) dos ancoras fisicos em {verificadas} "
        f"imagens verificadas ({len(indeterminadas)} indeterminadas):\n"
        + "\n".join(violacoes[:20])
    )
    minimo = int(len(amostra) * FRACAO_MINIMA_VERIFICADA)
    assert verificadas >= minimo, (
        f"so {verificadas} de {len(amostra)} imagens foram efetivamente "
        f"verificadas (minimo {minimo}); indeterminadas: "
        f"{len(indeterminadas)}\n" + "\n".join(indeterminadas[:20])
    )


# A External_Test e o unico grupo com MASKS dos autores: 200 imagens, das
# quais 63 tem anotacao nao vazia. O minimo abaixo existe para que uma mudanca
# na base, ou um bug de travessia, nao transforme este teste em verde vazio
# sobre zero imagens -- que e a forma mais facil de uma prova de equivalencia
# mentir.
PARES_ANOTADOS_MINIMO = 63


def _binarizar_referencia(caminho):
    """MASK dos autores em booleano, com o alfa descartado (mesmo motivo de D-25)."""
    vetor = np.array(Image.open(caminho))
    if vetor.ndim == 3:
        vetor = vetor[..., :3].max(axis=-1)
    return vetor > 0


@pytest.mark.base
def test_dice_referencia_da_mascara_derivada_contra_as_masks(raiz_base):
    """Dice 1,0 contra as MASKS dos autores nas anotadas da External_Test.

    Este e o UNICO teste da fase que valida a derivacao de mascara (D-25)
    contra uma referencia **independente** -- tudo o mais e sintetico e
    confirma apenas que o codigo faz o que o codigo diz. E ele que sustenta
    PREP-04 diante de um revisor: a anotacao da Trilha B inteira e derivada de
    OVERLAY-PNG, e um erro aqui corromperia o alvo de todo o treino sem
    aparecer em metrica nenhuma.

    Exatamente 1,0, nao "aproximadamente": a medicao existente e 1,0 em todas
    as 63 anotadas, entao qualquer desvio e regressao de codigo, nao ruido de
    dado.

    As 137 imagens com MASK vazia tambem sao verificadas, no sentido oposto: a
    derivacao nao pode inventar lesao onde os autores nao anotaram nada.
    """
    pasta = raiz_base / "External_Test"
    mascaras_referencia = sorted(
        caminho
        for caminho in (pasta / "MASKS").iterdir()
        if caminho.is_file() and not caminho.is_symlink()
    )
    assert mascaras_referencia, f"nenhuma MASK encontrada em {pasta / 'MASKS'}"

    anotados = 0
    vazios = 0
    divergencias: list[str] = []

    for caminho_mascara in mascaras_referencia:
        referencia = _binarizar_referencia(caminho_mascara)
        overlay = np.array(Image.open(pasta / "OVERLAY" / caminho_mascara.name))
        png = np.array(Image.open(pasta / "PNG" / caminho_mascara.name))
        derivada = derivar_mascara(overlay, png)

        if not referencia.any():
            vazios += 1
            if derivada.any():
                divergencias.append(
                    f"{caminho_mascara.name}: MASK de referencia vazia, mas a "
                    f"derivacao achou {int(derivada.sum())} px de lesao"
                )
            continue

        anotados += 1
        intersecao = int(np.logical_and(derivada, referencia).sum())
        dice = 2.0 * intersecao / float(derivada.sum() + referencia.sum())
        if dice != 1.0:
            divergencias.append(
                f"{caminho_mascara.name}: Dice {dice:.6f} "
                f"(derivada {int(derivada.sum())} px, "
                f"referencia {int(referencia.sum())} px)"
            )

    assert not divergencias, (
        f"{len(divergencias)} divergencia(s) contra a referencia dos autores "
        f"em {anotados} anotadas e {vazios} vazias:\n"
        + "\n".join(divergencias[:20])
    )
    assert anotados >= PARES_ANOTADOS_MINIMO, (
        f"so {anotados} pares anotados comparados (minimo "
        f"{PARES_ANOTADOS_MINIMO}); a travessia encontrou "
        f"{len(mascaras_referencia)} MASKS, das quais {vazios} vazias"
    )
