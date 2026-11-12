"""Geometria da reamostragem: escala isotrópica para 512 + pad (D-27, PREP-04).

Módulo puro: dada uma fatia em HU e sua máscara nativas, produz o par
reamostrado para 512×512 **com o mesmo shape e o mesmo fator**, e devolve o
que a Phase 5 precisa para manter HD95/ASSD em milímetros — o espaçamento
efetivo (linha e coluna, separados) e a região válida pré-pad.

Convenções de arrays
--------------------
- `hu`:      (H, W) `float32`, já clampado por `imagem.converter_para_hu`.
- `mascara`: (H, W) booleana ou {0,1}, nativa (antes de qualquer resize).
- saída:     `hu` (512, 512) `float32`, `mascara` (512, 512) `uint8` em {0,1}.

Regras do protocolo refletidas aqui
-----------------------------------
- D-27: escala isotrópica do **maior lado** para 512 e preenchimento
  centralizado; a máscara passa pela mesma transformação com vizinho mais
  próximo, para não inventar rótulo.
- O espaçamento permanece isotrópico e calculável, então a extensão física em
  milímetros é preservada: `spacing_efetivo × 512 == spacing_original ×
  max(linhas, colunas)`.

Por que `skimage.transform.resize` e não `scipy.ndimage.zoom`
--------------------------------------------------------------
`zoom` calcula o shape de saída por arredondamento interno e pode divergir em
1 px entre duas chamadas. Aqui o shape alvo é explícito e calculado **uma
única vez**, e a mesma tupla é usada na imagem e na máscara.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.transform import resize

from treinamento.imagem import HU_MINIMO

# Lado da imagem de entrada do modelo (D-27). Não é parâmetro de experimento:
# muda o cache materializado e o split congelado junto.
LADO_ALVO: int = 512


@dataclass(frozen=True)
class ResultadoGeometria:
    """Par reamostrado e a contabilidade física que a Phase 5 consome.

    `linhas_validas`/`colunas_validas` são o shape **pós-escala, pré-pad**.
    Sem eles não há como reconstruir a região válida para mascarar HD95/ASSD,
    e essa é informação que não dá para recuperar depois de o split estar
    congelado.
    """

    hu: np.ndarray
    mascara: np.ndarray
    fator: float
    linhas_validas: int
    colunas_validas: int
    spacing_efetivo_linha: float
    spacing_efetivo_coluna: float


def spacing_efetivo(spacing_original: float, fator: float) -> float:
    """Espaçamento de pixel depois da reamostragem: `spacing_original / fator`.

    Função pura para quem só tem os números (o CSV de split, por exemplo). É a
    **mesma** implementação usada para preencher os campos de
    `ResultadoGeometria` — há duas formas de obter o valor, nunca duas contas.

    Linha e coluna são calculadas separadamente de propósito. Medido na base:
    242 imagens têm `PixelSpacing` linha ≠ coluna, e são exatamente as 256
    não-quadradas; as razões são 1,000 (206 casos), 1,001 (24) e 0,999 (12).
    É arredondamento de string DICOM (ex.: `0.3984 × 0.3982`), não anisotropia
    física — erro máximo de 0,1%, três ordens de grandeza abaixo da resolução
    de HD95/ASSD. Gravar as duas colunas custa quase nada e preserva esse 0,1%
    caso a Phase 5 queira ser rigorosa.
    """
    if fator <= 0.0:
        raise ValueError(f"fator de escala deve ser > 0; recebido {fator}")
    if spacing_original <= 0.0:
        raise ValueError(
            f"spacing original deve ser > 0; recebido {spacing_original}"
        )
    return float(spacing_original) / float(fator)


def calcular_shape_alvo(linhas: int, colunas: int) -> tuple[tuple[int, int], float]:
    """Shape pós-escala e fator `LADO_ALVO / max(linhas, colunas)` (D-27).

    O maior lado cai **exatamente** em `LADO_ALVO` (não por arredondamento do
    produto, que erraria 1 px em alguns tamanhos); o menor é arredondado pelo
    mesmo fator, preservando a razão de aspecto.

    Medido nos 6.850 DICOMs da base: as 256 imagens não-quadradas são **todas
    maiores** que 512 no maior lado (`Rows` até 788, `Columns` até 565), logo
    o fator é sempre ≤ 1 — é sempre *downscale*. É por isso que
    `anti_aliasing=True` é obrigatório na imagem: sem ele haveria aliasing de
    subamostragem em 3,7% da base.
    """
    if linhas < 1 or colunas < 1:
        raise ValueError(
            f"dimensões devem ser >= 1; recebido linhas={linhas}, colunas={colunas}"
        )
    maior = max(linhas, colunas)
    fator = LADO_ALVO / float(maior)
    if linhas >= colunas:
        alvo = (LADO_ALVO, max(1, int(round(colunas * fator))))
    else:
        alvo = (max(1, int(round(linhas * fator))), LADO_ALVO)
    return alvo, fator


def _pad_centralizado(vetor: np.ndarray, valor) -> np.ndarray:
    """Preenche até `LADO_ALVO × LADO_ALVO` com a faixa dividida nos dois lados."""
    linhas, colunas = vetor.shape
    falta_linhas = LADO_ALVO - linhas
    falta_colunas = LADO_ALVO - colunas
    if falta_linhas < 0 or falta_colunas < 0:
        raise ValueError(
            f"shape {vetor.shape} excede o lado alvo {LADO_ALVO}; o resize "
            "deveria ter ocorrido antes do preenchimento"
        )
    antes_linhas = falta_linhas // 2
    antes_colunas = falta_colunas // 2
    return np.pad(
        vetor,
        (
            (antes_linhas, falta_linhas - antes_linhas),
            (antes_colunas, falta_colunas - antes_colunas),
        ),
        mode="constant",
        constant_values=valor,
    )


def redimensionar_par(
    hu: np.ndarray,
    mascara: np.ndarray,
    linhas: int,
    colunas: int,
    spacing_linha: float = 1.0,
    spacing_coluna: float = 1.0,
) -> ResultadoGeometria:
    """Reamostra imagem e máscara para 512×512 com o MESMO shape e fator (D-27).

    A assinatura conjunta é deliberada e é o ponto central deste módulo:
    calcular o shape duas vezes, ou chamar `resize` em funções separadas para
    imagem e máscara, é a fonte número um de desalinhamento de 1 px entre
    imagem e alvo — erro que não quebra nada, não aparece em nenhuma asserção
    de shape e derruba o Dice de forma invisível. Por isso **não existe** neste
    módulo uma função pública que redimensione a máscara isoladamente, e não se
    deve criar uma.

    `linhas`/`colunas` são os `Rows`/`Columns` do DICOM e servem de conferência
    cruzada contra o shape do array: divergência aqui significa metadado e
    pixel data discordando, e seguir em frente seria gravar no cache uma imagem
    cuja geometria ninguém sabe qual é.

    Interpolação
    ------------
    - Imagem: `order=1`, `anti_aliasing=True` (sempre downscale, ver
      `calcular_shape_alvo`), `preserve_range=True` — os valores são HU, não
      intensidade normalizada, e deixar o skimage reescalar para [0,1]
      destruiria a calibração física.
    - Máscara: `order=0` e `anti_aliasing=False`, binarizando com `> 0`.
      `anti_aliasing=True` na máscara é **proibido** por D-27: inventa rótulo
      fracionário na borda da lesão, que depois vira alvo de treino meio
      verdadeiro.

    Preenchimento
    -------------
    `HU_MINIMO` (-1024, ar) na imagem e 0 na máscara. Preencher a imagem com
    0 HU seria errado: 0 HU é água/líquor e, na janela de parênquima
    ([0, 80] HU), o pad viraria uma borda cinza que o modelo aprende como
    tecido.
    """
    if hu.ndim != 2 or mascara.ndim != 2:
        raise ValueError(
            "imagem e máscara devem ser 2D; recebido hu com shape "
            f"{hu.shape} e máscara com shape {mascara.shape}"
        )
    if hu.shape != mascara.shape:
        raise ValueError(
            f"imagem e máscara devem ter o mesmo shape nativo; recebido "
            f"hu {hu.shape} e máscara {mascara.shape}"
        )
    if hu.shape != (linhas, colunas):
        raise ValueError(
            f"o shape do pixel data {hu.shape} não confere com os metadados "
            f"(Rows={linhas}, Columns={colunas})"
        )

    alvo, fator = calcular_shape_alvo(linhas, colunas)

    if alvo == (linhas, colunas):
        # Fator 1,0: nenhuma interpolação. Reamostrar "por simetria" uma imagem
        # que já está no shape alvo introduziria erro numérico em 96% da base.
        hu_escalado = hu.astype(np.float32, copy=True)
        mascara_escalada = np.asarray(mascara).astype(bool)
    else:
        hu_escalado = resize(
            hu.astype(np.float32),
            alvo,
            order=1,
            anti_aliasing=True,
            preserve_range=True,
            mode="constant",
            cval=HU_MINIMO,
        ).astype(np.float32)
        mascara_escalada = (
            resize(
                np.asarray(mascara).astype(np.float32),
                alvo,
                order=0,
                anti_aliasing=False,
                preserve_range=True,
                mode="constant",
                cval=0.0,
            )
            > 0
        )

    return ResultadoGeometria(
        hu=_pad_centralizado(hu_escalado, HU_MINIMO).astype(np.float32),
        mascara=_pad_centralizado(mascara_escalada, False).astype(np.uint8),
        fator=float(fator),
        linhas_validas=int(alvo[0]),
        colunas_validas=int(alvo[1]),
        spacing_efetivo_linha=spacing_efetivo(spacing_linha, fator),
        spacing_efetivo_coluna=spacing_efetivo(spacing_coluna, fator),
    )
