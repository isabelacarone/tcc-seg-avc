"""Posição da lesão na matriz da imagem (EXP-02; protocolo seções 1, 9.3 e 10; D-95, D-96).

Módulo **puro**: numpy e scipy, sem I/O e sem leitura do teste. Implementa as
regras R1 a R7 de `DEFINICAO-POSICAO.md`, pré-registrado e commitado antes deste
código (D-96). Qualquer mudança aqui que altere uma categoria exige mudar o
pré-registro antes, e o teste `test_parametros_iguais_ao_preregistro` falha se as
constantes divergirem do bloco de parâmetros daquele arquivo.

Vocabulário (D-95, protocolo seção 10)
--------------------------------------
Nenhum dos 6.850 DICOM da base traz `ImageOrientationPatient` nem
`PatientPosition`. A orientação anatômica não é confirmável, então tudo aqui é
"metade esquerda da imagem" (menores índices de coluna, como a imagem é exibida)
ou "metade direita da imagem". Nunca lado do paciente, nunca hemisfério.

O centro é o da área válida, não o da matriz 512
------------------------------------------------
O pré-processamento centraliza a imagem num quadro `LADO_ALVO` x `LADO_ALVO` com
pad constante, e o lado menor do pad recebe `falta // 2`. Com número ímpar a
preencher, o centro da área válida fica meio pixel antes do centro da matriz.
Medir contra o centro da matriz moveria a faixa central e mudaria categorias.

Por que as comparações da faixa usam aritmética inteira
-------------------------------------------------------
`x = (j + 0,5 - centro) / colunas_validas` com `centro = c0 + colunas_validas / 2`
equivale a `x = d2 / (2 * colunas_validas)` com `d2 = 2j + 1 - 2*c0 - colunas_validas`
inteiro. A comparação `|x| <= FRACAO_FAIXA_CENTRAL / 2` vira `|d2| <= fração *
colunas_validas`, sem o ruído de ponto flutuante de dividir antes de comparar. Como
`d2` tem a paridade de `1 - colunas_validas`, um centro de pixel nunca cai
exatamente sobre `|x| = 0,10` com a faixa de 20%; o `<=` do pré-registro vale como
regra, mas na prática o pixel mais próximo da borda está dentro ou fora.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# Faixa vertical central, em fração da largura válida (D-96, R2).
FRACAO_FAIXA_CENTRAL: float = 0.20

# Grade do mapa de frequência (D-96, R7).
RESOLUCAO_MAPA: int = 64

CATEGORIAS_POSICAO: tuple[str, ...] = ("esquerda", "direita", "bilateral", "central")

# Rótulo de R4: positivo sem máscara (D-26). Não é uma categoria de posição.
SEM_MASCARA: str = "sem_mascara"

# Redeclarado de `treinamento.geometria.LADO_ALVO`: importar aquele módulo puxa
# `treinamento.imagem` -> `treinamento.configuracao` -> `treinamento.sementes`,
# que faz `import torch` (e, num processo novo, ainda dá ImportError circular). Um
# teste confere a igualdade com o valor original.
LADO_ALVO: int = 512

# Ruído de ponto flutuante de `fração * colunas_validas` (ex.: 0,2 * 35). Não é
# tolerância em pixels: `d2` é inteiro, e o arredondamento só recupera o inteiro.
_CASAS_DO_LIMITE: int = 9


def _validar_area_valida(linhas_validas: int, colunas_validas: int) -> None:
    for nome, valor in (("linhas_validas", linhas_validas), ("colunas_validas", colunas_validas)):
        if not 1 <= int(valor) <= LADO_ALVO:
            raise ValueError(f"{nome} deve estar em [1, {LADO_ALVO}]; recebido {valor!r}")


def _origem_do_pad(n_validas: int) -> int:
    """Primeiro índice válido no quadro: `(LADO_ALVO - n_validas) // 2` (R1)."""
    return (LADO_ALVO - int(n_validas)) // 2


def coordenadas_normalizadas(
    linhas: np.ndarray,
    colunas: np.ndarray,
    *,
    linhas_validas: int,
    colunas_validas: int,
) -> tuple[np.ndarray, np.ndarray]:
    """`(x, y)` normalizados pelo centro e pelo tamanho da área válida (R1).

    `linhas` e `colunas` são índices de pixel (ou posições contínuas, como a de um
    centroide) no quadro `LADO_ALVO`. `x` vem de `colunas` e `y` de `linhas`; ambos
    ficam em `[-0,5; 0,5)` dentro da área válida. Não valida se o pixel está na
    área válida: quem classifica (`categoria_de_posicao`) faz isso (R5).
    """
    _validar_area_valida(linhas_validas, colunas_validas)
    linhas = np.asarray(linhas, dtype=np.float64)
    colunas = np.asarray(colunas, dtype=np.float64)
    if linhas.shape != colunas.shape:
        raise ValueError(
            f"linhas e colunas devem ter o mesmo shape; recebido {linhas.shape} e {colunas.shape}"
        )
    r0 = _origem_do_pad(linhas_validas)
    c0 = _origem_do_pad(colunas_validas)
    centro_linha = r0 + linhas_validas / 2
    centro_coluna = c0 + colunas_validas / 2
    x = (colunas + 0.5 - centro_coluna) / colunas_validas
    y = (linhas + 0.5 - centro_linha) / linhas_validas
    return x, y


def _pixels_de_lesao(
    mascara: np.ndarray, *, linhas_validas: int, colunas_validas: int
) -> tuple[np.ndarray, np.ndarray]:
    """Índices `(linha, coluna)` dos pixels de lesão, com as recusas de R5."""
    _validar_area_valida(linhas_validas, colunas_validas)
    mascara = np.asarray(mascara)
    if mascara.ndim != 2:
        raise ValueError(f"esperada máscara 2D; recebido shape {mascara.shape}")
    if mascara.shape != (LADO_ALVO, LADO_ALVO):
        raise ValueError(
            f"esperada máscara {LADO_ALVO}x{LADO_ALVO} (quadro do pré-processamento); "
            f"recebido shape {mascara.shape}"
        )
    linhas, colunas = np.nonzero(mascara)
    if linhas.size == 0:
        return linhas, colunas
    r0, c0 = _origem_do_pad(linhas_validas), _origem_do_pad(colunas_validas)
    fora = (
        (linhas < r0) | (linhas >= r0 + linhas_validas)
        | (colunas < c0) | (colunas >= c0 + colunas_validas)
    )
    if fora.any():
        exemplo = (int(linhas[fora][0]), int(colunas[fora][0]))
        raise ValueError(
            f"{int(fora.sum())} pixel(s) de lesão fora da área válida "
            f"(linhas [{r0}, {r0 + linhas_validas}), colunas [{c0}, {c0 + colunas_validas})); "
            f"primeiro em (linha, coluna) = {exemplo}"
        )
    return linhas, colunas


def categoria_de_posicao(
    mascara: np.ndarray, *, linhas_validas: int, colunas_validas: int
) -> str:
    """Categoria de posição da máscara (R2 a R5).

    Sobre a união de todos os pixels de lesão: `central` se todos estão na faixa de
    `|x| <= FRACAO_FAIXA_CENTRAL / 2`; `esquerda`/`direita` se há pixel além da
    faixa só de um lado; `bilateral` se há pixel além da faixa dos dois lados. Um
    único pixel além da faixa conta. Máscara vazia devolve `SEM_MASCARA` (R4).
    """
    linhas, colunas = _pixels_de_lesao(
        mascara, linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    if linhas.size == 0:
        return SEM_MASCARA
    c0 = _origem_do_pad(colunas_validas)
    d2 = 2 * colunas.astype(np.int64) + 1 - 2 * c0 - colunas_validas
    limite = round(FRACAO_FAIXA_CENTRAL * colunas_validas, _CASAS_DO_LIMITE)
    tem_esquerda = bool((d2 < -limite).any())
    tem_direita = bool((d2 > limite).any())
    if tem_esquerda and tem_direita:
        return "bilateral"
    if tem_esquerda:
        return "esquerda"
    if tem_direita:
        return "direita"
    return "central"


def centroide_normalizado(
    mascara: np.ndarray, *, linhas_validas: int, colunas_validas: int
) -> tuple[float, float] | None:
    """Centroide `(x, y)` da lesão nas coordenadas de R1 (R6); `None` se vazia."""
    linhas, colunas = _pixels_de_lesao(
        mascara, linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    if linhas.size == 0:
        return None
    linha_c, coluna_c = ndimage.center_of_mass(np.asarray(mascara) != 0)
    x, y = coordenadas_normalizadas(
        np.array([linha_c]), np.array([coluna_c]),
        linhas_validas=linhas_validas, colunas_validas=colunas_validas,
    )
    return float(x[0]), float(y[0])


def celulas_do_mapa(
    mascara: np.ndarray, *, linhas_validas: int, colunas_validas: int
) -> np.ndarray:
    """Células tocadas por ao menos um pixel de lesão (R7).

    Matriz booleana `RESOLUCAO_MAPA` x `RESOLUCAO_MAPA`, indexada `[y, x]`, sobre
    `[-0,5; 0,5)` em cada eixo. O índice da célula é o piso de `(x + 0,5) * R`,
    calculado em inteiros: `((2 * (j - c0) + 1) * R) // (2 * colunas_validas)`.
    """
    linhas, colunas = _pixels_de_lesao(
        mascara, linhas_validas=linhas_validas, colunas_validas=colunas_validas
    )
    celulas = np.zeros((RESOLUCAO_MAPA, RESOLUCAO_MAPA), dtype=bool)
    if linhas.size == 0:
        return celulas
    r0, c0 = _origem_do_pad(linhas_validas), _origem_do_pad(colunas_validas)
    indice_x = ((2 * (colunas.astype(np.int64) - c0) + 1) * RESOLUCAO_MAPA) // (2 * colunas_validas)
    indice_y = ((2 * (linhas.astype(np.int64) - r0) + 1) * RESOLUCAO_MAPA) // (2 * linhas_validas)
    celulas[indice_y, indice_x] = True
    return celulas
