"""Derivação da máscara de hemorragia a partir de OVERLAY−PNG (D-25, PREP-04).

A base não distribui máscara para a maior parte das imagens: distribui o PNG
em tons de cinza e o OVERLAY, que é o mesmo PNG com a anotação pintada por
cima. A máscara é, portanto, **a diferença entre os dois**, sem casar cor.

Por que sem casar cor
---------------------
Casar o canal vermelho exigiria uma lista de exceções versionada (há 1 overlay
`RB` em Ischemia e 5 `outro` em Bleeding) — lista que falha em silêncio quando
a base é atualizada. A diferença resolve os seis casos sem regra especial, e é
exatamente o procedimento que produziu Dice 1,0 contra as MASKS dos autores.

Convenções de arrays
--------------------
- `overlay_rgba` / `png_rgba`: (H, W, 3 ou 4) `uint8`, como o PIL entrega.
- saída de `derivar_mascara`: (H, W) booleana.

O PNG base é RGBA mas **cinza** (R=G=B verificado na auditoria) e serve apenas
como referência para a diferença: a imagem de treino vem do DICOM, nunca do
PNG — o PNG já passou por janelamento desconhecido e perdeu as HU.
"""

from __future__ import annotations

import numpy as np

# Guarda de regressão, não ajuste de sensibilidade. Medido em 563 pares (250
# de Ischemia, 250 de Bleeding, 63 da External_Test): a magnitude mínima
# não-nula da diferença por canal é **64** e **zero** pixels caem em [1, 31] —
# a anotação é opaca, com salto limpo, e qualquer limiar em [1, 63] produz a
# máscara idêntica.
#
# O valor 32 fica no meio da lacuna de propósito: se uma versão futura da base
# trouxer overlay com transparência, o limiar e o teste de invariância quebram
# em vez de degradar em silêncio, produzindo bordas meio anotadas que ninguém
# veria.
LIMIAR_DIFERENCA: int = 32


def derivar_mascara(overlay_rgba: np.ndarray, png_rgba: np.ndarray) -> np.ndarray:
    """Máscara booleana dos pixels onde o OVERLAY difere do PNG (D-25).

    Detalhes que a medição da base impõe:

    - **Canal alfa descartado** (`[..., :3]`). Verificado em 12 arquivos de
      todos os grupos: o único valor de alfa presente é 255, em OVERLAY e em
      PNG. Incluí-lo seria inofensivo hoje e uma bomba silenciosa amanhã.
    - **`int16` antes de subtrair**: em `uint8` a diferença sofre underflow e
      um pixel 10 → 250 viraria 16 em vez de 240.
    - **Shapes comparados por `np.ndarray.shape`**, nunca por `Image.size`: a
      auditoria encontrou pares reportados como `(512, 552)` e `(552, 512)`
      apenas por ordem de eixos do PIL, que são o mesmo arquivo.

    Overlay idêntico ao PNG devolve máscara **vazia**, sem exceção: é o caso de
    D-26 (rótulo positivo com máscara vazia, 12 imagens) e ele precisa ser
    detectável pelo chamador, não mascarado por um erro.
    """
    if overlay_rgba.ndim != 3 or png_rgba.ndim != 3:
        raise ValueError(
            "esperados arrays (H, W, C); recebido overlay com shape "
            f"{overlay_rgba.shape} e png com shape {png_rgba.shape}"
        )
    if overlay_rgba.shape[:2] != png_rgba.shape[:2]:
        raise ValueError(
            "overlay e png têm shapes incompatíveis: overlay "
            f"{overlay_rgba.shape} e png {png_rgba.shape}"
        )
    if overlay_rgba.shape[2] < 3 or png_rgba.shape[2] < 3:
        raise ValueError(
            "esperados ao menos 3 canais (RGB); recebido overlay com shape "
            f"{overlay_rgba.shape} e png com shape {png_rgba.shape}"
        )

    diferenca = np.abs(
        overlay_rgba[..., :3].astype(np.int16) - png_rgba[..., :3].astype(np.int16)
    )
    return diferenca.max(axis=-1) > LIMIAR_DIFERENCA


def mascara_vazia(linhas: int, colunas: int) -> np.ndarray:
    """Máscara toda zero, do tamanho da imagem — o caminho do grupo `Normal`.

    `Normal` **não tem pasta OVERLAY**: a ausência de hemorragia é a verdade do
    grupo, não um arquivo faltando. O caminho é explícito de propósito, para
    que ninguém tente abrir o arquivo inexistente e deduzir "sem lesão" de um
    `try/except` — que engoliria também um OVERLAY genuinamente perdido nos
    grupos que o têm.
    """
    if linhas < 1 or colunas < 1:
        raise ValueError(
            f"dimensões devem ser >= 1; recebido linhas={linhas}, colunas={colunas}"
        )
    return np.zeros((linhas, colunas), dtype=bool)


def medir_area(
    mascara: np.ndarray, spacing_linha: float, spacing_coluna: float
) -> tuple[int, float, float]:
    """Área da lesão em `(pixels, mm², fração da imagem)` (A4, PREP-05).

    Calculada na máscara **nativa**, antes da reamostragem: depois do resize o
    pixel já não vale o `PixelSpacing` do DICOM, e a área em mm² dependeria de
    uma conta a mais que a planilha de split não registra.

    As três grandezas são gravadas no CSV para que a escolha da unidade do
    tercil de estratificação (px, mm² ou fração) fique auditável e reversível
    **antes** do congelamento — depois dele, trocar a unidade significa refazer
    o split.
    """
    if mascara.ndim != 2:
        raise ValueError(f"esperada máscara 2D; recebido shape {mascara.shape}")
    if spacing_linha <= 0.0 or spacing_coluna <= 0.0:
        raise ValueError(
            "espaçamentos devem ser > 0; recebido "
            f"linha={spacing_linha}, coluna={spacing_coluna}"
        )
    area_px = int(np.count_nonzero(mascara))
    area_mm2 = float(area_px) * float(spacing_linha) * float(spacing_coluna)
    area_fracao = float(area_px) / float(mascara.shape[0] * mascara.shape[1])
    return area_px, area_mm2, area_fracao
