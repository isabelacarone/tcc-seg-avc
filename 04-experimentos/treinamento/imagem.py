"""Conversão DICOM→HU e janelamento de 2 canais (Seções 2.3 e 2.4; PREP-01, PREP-02).

Módulo puro do pré-processamento de imagem: dado o pixel data bruto e o par
Slope/Intercept, produz unidades Hounsfield clampadas à faixa física da TC e,
a partir delas, o tensor de entrada de 2 canais do protocolo.

Convenções de arrays
--------------------
- `bruto`: pixel data entregue por `pydicom`, forma (H, W), dtype inteiro
  (`int16` quando `PixelRepresentation = 1`, `uint16` quando 0).
- `hu`:    forma (H, W), `float32`, já clampado em [HU_MINIMO, HU_MAXIMO].
- `canais`: forma (2, H, W), `float32`, valores em [0, 1].

Regras do protocolo refletidas aqui
-----------------------------------
- LUT de modalidade linear: `HU = bruto × Slope + Intercept` (DICOM PS3.3
  C.11.1.1.2). Nenhum deslocamento de bits, nenhuma reinterpretação de sinal.
- Clamp `[-1024, 3071]` DENTRO da conversão, antes de qualquer outra operação.
- Janelas vêm da `ConfiguracaoJanelas` do YAML versionado (D-11), nunca de
  constantes locais.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import binary_dilation, binary_fill_holes, label

from treinamento.configuracao import ConfiguracaoJanelas

# Faixa física da tomografia de crânio: piso do ar e teto do intervalo CT de
# 12 bits. É também o intervalo do clamp de PREP-01.
HU_MINIMO: int = -1024
HU_MAXIMO: int = 3071

# Limiar que separa a cabeça do ar extracraniano. Folgado de propósito: a
# gordura subcutânea fica em torno de -100 HU, muito acima disto.
LIMIAR_CABECA_HU: float = -300.0

# Margem de dilatação da máscara de cabeça antes de amostrar o ar, em pixels.
# ~3,5 mm no spacing mediano da base (0,488 mm).
DILATACAO_PELE_PX: int = 8

# Limiar de osso e a dilatação que remove sua zona de volume parcial.
LIMIAR_OSSO_HU: float = 400.0
DILATACAO_OSSO_PX: int = 3

# Faixa e passo do histograma usado para a moda do parênquima.
PARENQUIMA_HU_MINIMO: float = -50.0
PARENQUIMA_HU_MAXIMO: float = 100.0
PARENQUIMA_PASSO_HU: float = 2.0
PARENQUIMA_PIXELS_MINIMO: int = 2000


def converter_para_hu(
    bruto: np.ndarray, inclinacao: float, intercepto: float
) -> np.ndarray:
    """Aplica a LUT de modalidade e clampa em [HU_MINIMO, HU_MAXIMO] (PREP-01).

    `HU = bruto × RescaleSlope + RescaleIntercept` (DICOM PS3.3 C.11.1.1.2).

    Por que a fórmula simples basta
    -------------------------------
    Medido nas 6.850 imagens da base: ela é correta para todas as 7 combinações
    de `(RescaleIntercept, BitsStored, PixelRepresentation)` presentes,
    **inclusive** `Intercept = -8192` com `PixelRepresentation = 0`, que é apenas
    um scanner gravando com offset em inteiro sem sinal — e que, de passagem, dá
    os melhores âncoras de todos os grupos (ar -1001 HU, parênquima 38 HU).
    `BitsStored` e `PixelRepresentation` descrevem o empacotamento do valor
    armazenado e já foram consumidos pelo decodificador do `pixel_array`.

    `RescaleType` não ramifica o código
    -----------------------------------
    `US` é o termo DICOM para "Unspecified", `HU` para Hounsfield Units, e `H`
    sequer é termo definido pelo padrão. É rotulagem descritiva, não matemática:
    medido, as imagens rotuladas `US` dão ar a -996 HU e as rotuladas `HU` a
    -993 HU. O único uso legítimo do campo é documental.

    O atributo Pixel Padding Value (0028,0120) NÃO é usado
    ------------------------------------------------------
    Esta base o codifica errado — aparecem valores como `63536` (que é -2000 num
    campo sem sinal), `-17116` e `24100`, e o grupo `Ischemia` traz 20 valores
    distintos, alguns plausíveis de tecido real. Mascarar por ele apagaria
    tecido. O clamp resolve o problema que ele deveria resolver, sem esse risco.

    Por que o clamp não é cosmético
    -------------------------------
    As sentinelas de fora-do-campo-de-visão variam POR ARQUIVO entre -3024,
    -2048 e -2000 HU e chegam a 40% dos pixels de uma imagem. Sem o clamp elas
    contaminam qualquer normalização por estatística de imagem, as augmentações
    que borram ou rotacionam, e o cálculo de estatísticas de intensidade do
    nnU-Net na Phase 4. Por isso o clamp vive aqui dentro, antes de qualquer
    outra operação: um caminho que converta sem clampar deixaria as sentinelas
    vivas e o erro seria silencioso.
    """
    if bruto.ndim != 2:
        raise ValueError(
            "o pixel data deve ser 2D (uma fatia axial); recebido shape "
            f"{bruto.shape} com ndim {bruto.ndim}"
        )
    hu = bruto.astype(np.float32) * np.float32(inclinacao) + np.float32(intercepto)
    return np.clip(hu, HU_MINIMO, HU_MAXIMO).astype(np.float32)


def aplicar_janela(hu: np.ndarray, centro: int, largura: int) -> np.ndarray:
    """Normaliza HU para [0, 1] na janela (centro, largura) — Seção 2.4, PREP-02.

    Os limites são derivados do par WL/WW, nunca escritos à mão:
    `inferior = centro - largura/2`. Com as janelas do protocolo isso dá
    parênquima (WL 40 / WW 80) → [0, 80] HU e ampla (WL 80 / WW 200) →
    [-20, 180] HU.
    """
    if largura <= 0:
        raise ValueError(f"largura de janela deve ser > 0; recebido {largura}")
    inferior = centro - largura / 2.0
    normalizado = (hu.astype(np.float32) - np.float32(inferior)) / np.float32(largura)
    return np.clip(normalizado, 0.0, 1.0).astype(np.float32)


def montar_canais(hu: np.ndarray, janelas: ConfiguracaoJanelas) -> np.ndarray:
    """Empilha as duas janelas do protocolo em (2, H, W) float32 (D-28, PREP-02).

    Ordem fixa: canal 0 = parênquima, canal 1 = ampla. A ordem é parte do
    contrato — trocá-la depois do cache materializado inverteria os canais sem
    quebrar nada.

    As janelas chegam pela `ConfiguracaoJanelas` carregada do YAML versionado
    (D-11). Não há constante de janela neste módulo de propósito: janela é
    parâmetro de experimento, não detalhe de implementação.

    Pendência declarada para a Phase 6: 2 canais vs. ResNet-50
    ----------------------------------------------------------
    D-28 produz 2 canais e os pesos pré-treinados do ResNet-50 da Trilha A
    esperam 3. A decisão de planejamento desta fase é **não** acrescentar uma
    terceira janela aqui: isso seria mudança de protocolo disfarçada de detalhe
    de implementação. A adaptação (replicar um canal, somar os pesos de `conv1`,
    ou acrescentar uma janela ao protocolo) é assunto da Phase 6. A U-Net da
    Trilha B não é afetada: `ConfiguracaoModelo.canais_entrada` já é parâmetro.
    """
    parenquima = aplicar_janela(
        hu, janelas.parenquima.centro, janelas.parenquima.largura
    )
    ampla = aplicar_janela(hu, janelas.ampla.centro, janelas.ampla.largura)
    return np.stack([parenquima, ampla]).astype(np.float32)


def ler_bruto(caminho: Path) -> tuple[np.ndarray, float, float]:
    """Lê um DICOM e devolve `(pixel data, RescaleSlope, RescaleIntercept)`.

    Falha fechada, por D-18: sem `try/except` largo. Engolir erro de
    decodificação ou de metadado ausente é exatamente o modo de falha que
    custou uma fase na Phase 1 — o pipeline seguiria com menos imagens do que
    pensa, sem ninguém notar.

    Não interpretamos `BitsStored`, `HighBit` nem `PixelRepresentation` à mão:
    o `pixel_array` do pydicom já aplicou signedness e desempacotamento
    (verificado na base: PR=1 devolve `int16`, PR=0 devolve `uint16`, ambos
    corretos).
    """
    conjunto = pydicom.dcmread(caminho)
    bruto = conjunto.pixel_array
    if bruto.ndim != 2 or bruto.size == 0:
        raise ValueError(
            f"{caminho}: esperado pixel data 2D não vazio; recebido shape "
            f"{bruto.shape}"
        )
    return bruto, float(conjunto.RescaleSlope), float(conjunto.RescaleIntercept)


def _mascara_da_cabeca(hu: np.ndarray) -> np.ndarray:
    """Maior componente conexa de tecido, com buracos preenchidos.

    Dois preenchimentos de buraco: o primeiro fecha cavidades internas antes da
    rotulagem (senão o ar nos seios paranasais vira componente própria), o
    segundo fecha o que a seleção da maior componente tenha reaberto.
    """
    candidata = binary_fill_holes(hu > LIMIAR_CABECA_HU)
    rotulos, n_componentes = label(candidata)
    if n_componentes == 0:
        return np.zeros_like(candidata, dtype=bool)
    contagens = np.bincount(rotulos.ravel())
    contagens[0] = 0  # o rótulo 0 é o fundo
    maior = int(np.argmax(contagens))
    return binary_fill_holes(rotulos == maior)


def amostrar_ar(hu: np.ndarray) -> np.ndarray:
    """Pixels de ar extracraniano dentro do campo de visão válido (PREP-01).

    Procedimento, nesta ordem: (1) descartar o que o clamp colapsou em
    `HU_MINIMO`, que são as sentinelas de fora-do-campo-de-visão; (2) isolar a
    cabeça como a maior componente conexa de `hu > -300 HU`, com buracos
    preenchidos; (3) devolver o que sobra fora da cabeça dilatada em
    `DILATACAO_PELE_PX` pixels.

    A dilatação é a margem contra volume parcial na pele. **As tolerâncias de
    ar usadas nos testes foram medidas COM esse valor** (8 px, ~3,5 mm no
    spacing mediano de 0,488 mm) em 319 imagens da base — não vêm de
    literatura. Mudar `DILATACAO_PELE_PX` exige remedir as tolerâncias.

    Amostrar o ar pelos cantos da imagem seria errado: os cantos são justamente
    onde ficam as sentinelas de fora-do-campo-de-visão.

    A estatística a aplicar sobre o retorno é a **mediana**, nunca a média: a
    mesa do tomógrafo e o suporte de cabeça caem nesta região e aparecem com HU
    até +350 (o p95 do ar chega a +349 em alguns arquivos, enquanto a mediana
    nunca passou de -957).
    """
    if hu.ndim != 2:
        raise ValueError(f"esperado array 2D de HU; recebido shape {hu.shape}")
    valido = hu > HU_MINIMO
    cabeca = _mascara_da_cabeca(hu)
    margem = binary_dilation(cabeca, iterations=DILATACAO_PELE_PX)
    return hu[valido & ~margem]


def moda_do_parenquima(hu: np.ndarray) -> float:
    """Moda do parênquima cerebral, em HU, com histograma de passo 2 HU.

    Por que o parênquima substitui a água
    -------------------------------------
    O alvo clássico é "ar ≈ -1000 HU e água ≈ 0 HU", mas **não existe água numa
    TC de crânio**: não há phantom na imagem. O substituto óbvio — líquor nos
    ventrículos — foi medido e descartado, porque o percentil 2 do tecido
    intracraniano variou de -48 a +12 HU entre imagens (volume parcial com
    sulcos e gordura orbitária), largura que torna qualquer tolerância ou
    inútil ou falsamente aprovadora.

    A moda do parênquima (substância branca/cinzenta) ancora a **escala** da
    conversão, que é o que um erro de Slope distorceria; junto com o ar, os dois
    fixam os dois graus de liberdade da transformação linear. Essa substituição
    vai declarada no artigo: *"a calibração foi verificada por ar e por
    parênquima; não há referência de água na imagem."*

    Tolerâncias associadas (10..70 HU) foram **medidas em 319 imagens da base**
    (mínimo 15, máximo 61), não tiradas de literatura.
    """
    if hu.ndim != 2:
        raise ValueError(f"esperado array 2D de HU; recebido shape {hu.shape}")
    cabeca = _mascara_da_cabeca(hu)
    # Remove o crânio e a zona de volume parcial do osso, que puxariam a moda.
    osso = binary_dilation(hu > LIMIAR_OSSO_HU, iterations=DILATACAO_OSSO_PX)
    elegiveis = (
        cabeca
        & ~osso
        & (hu > PARENQUIMA_HU_MINIMO)
        & (hu < PARENQUIMA_HU_MAXIMO)
    )
    valores = hu[elegiveis]
    if valores.size < PARENQUIMA_PIXELS_MINIMO:
        raise ValueError(
            "pixels de parênquima insuficientes para estimar a moda: "
            f"{valores.size} elegíveis, mínimo {PARENQUIMA_PIXELS_MINIMO}"
        )
    arestas = np.arange(
        PARENQUIMA_HU_MINIMO,
        PARENQUIMA_HU_MAXIMO + PARENQUIMA_PASSO_HU,
        PARENQUIMA_PASSO_HU,
        dtype=np.float64,
    )
    contagens, _ = np.histogram(valores, bins=arestas)
    indice = int(np.argmax(contagens))
    return float((arestas[indice] + arestas[indice + 1]) / 2.0)
