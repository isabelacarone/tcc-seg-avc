"""Camada de dados do treino da Trilha B (Seção 2.7; D-35, D-36, D-37, D-39).

Entrega o que o laço de treino consome: a augmentação geométrica do par
imagem+máscara, o `Dataset` sobre o cache materializado pela Phase 2 e o
`Sampler` que monta cada época com proporção controlada entre imagens com e sem
hemorragia. As três peças moram no mesmo módulo porque compartilham a mesma
regra: nada que separe imagem de máscara, e nada que leia o CSV por conta
própria.

Convenções de arrays
--------------------
- `hu`:      (H, W) `float32`, em unidades Hounsfield, como gravado no cache.
- `mascara`: (H, W) `uint8` em {0,1}.
- amostra devolvida pelo `Dataset`: `(2, H, W) float32` (canal 0 = parênquima,
  canal 1 = ampla, contrato de `imagem.montar_canais`) e `(H, W) int64`.

Regras do protocolo refletidas aqui
-----------------------------------
- D-35: positiva da Trilha B é `classe == "Bleeding"`, **nunca**
  `alvo_trilha_b` — essa coluna marca "tem máscara anotada", o que também vale
  para as isquêmicas.
- D-36/D-37: todas as positivas em toda época; negativas sorteadas sem
  reposição e **resorteadas a cada época**, por semente derivada da época.
- D-39: uma probabilidade por transformação; rotação e escala compostas numa
  única matriz afim, com uma única interpolação (D-27).
- D-22: o módulo nunca lê o CSV. Recebe os `RegistroSplit` já filtrados por
  `dados.carregar_split`, que recusa `"teste"` por construção.
- D-48: nenhuma contagem de imagem literal; tudo derivado dos registros.

Por que `scipy.ndimage.affine_transform` aqui não contradiz `geometria.py`
--------------------------------------------------------------------------
`geometria.py` rejeita `scipy.ndimage.zoom` e usa `skimage.transform.resize`
por um defeito específico: `zoom` calcula o shape de saída por arredondamento
interno e pode divergir em 1 px entre duas chamadas. `affine_transform` recebe
o shape de saída **explicitamente** (aqui, o mesmo da entrada), então o defeito
que motivou aquela rejeição simplesmente não se aplica. A regra que vale nos
dois módulos é a mesma e continua valendo: `order=1` para a imagem, `order=0`
para a máscara, uma matriz só para o par.

Falha fechada (D-18)
--------------------
Sem `try/except` largo. Shape inesperado, máscara fora de {0,1} ou negativas
insuficientes para a proporção pedida levantam `ValueError` citando o valor
recebido. Um `.npy` de outra versão de cache ou um split com menos negativas do
que a D-36 exige entrariam em silêncio e só apareceriam como um número pior no
artigo.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform

from treinamento.imagem import HU_MINIMO


def _validar_par(hu: np.ndarray, mascara: np.ndarray) -> None:
    if hu.ndim != 2 or mascara.ndim != 2:
        raise ValueError(
            "imagem e máscara devem ser 2D; recebido hu com shape "
            f"{hu.shape} e máscara com shape {mascara.shape}"
        )
    if hu.shape != mascara.shape:
        raise ValueError(
            "imagem e máscara devem ter o mesmo shape; recebido hu com shape "
            f"{hu.shape} e máscara com shape {mascara.shape}"
        )
    valores = np.unique(mascara)
    if not set(valores.tolist()).issubset({0, 1}):
        raise ValueError(
            f"máscara deve ser binária em {{0, 1}}; valores recebidos {valores.tolist()}"
        )


def aumentar_par(
    hu: np.ndarray,
    mascara: np.ndarray,
    *,
    gerador: np.random.Generator,
    p_flip: float,
    p_rotacao: float,
    graus_max: float,
    p_escala: float,
    escala_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip, rotação e escala aplicados ao PAR pela MESMA matriz (D-39, D-27).

    Os argumentos são keyword-only pelo mesmo motivo escrito em
    `geometria.redimensionar_par`: não existe — e não se deve criar — função
    pública que transforme a máscara isoladamente. Duas matrizes diferentes
    desalinham o par em 1 px sem quebrar shape nenhum, sem disparar asserção
    alguma, e derrubam o Dice de forma invisível.

    Uma probabilidade POR transformação (D-39)
    ------------------------------------------
    `p_rotacao` e `p_escala` são sorteadas **independentemente**, mas a rotação
    e a escala continuam compostas numa ÚNICA matriz afim, aplicada com UMA
    única interpolação. A componente não sorteada entra na matriz como 0° ou
    fator 1,0. Reamostrar duas vezes degradaria a imagem e mudaria a geometria
    de que HD95 e ASSD dependem — é o que a docstring de
    `ConfiguracaoAugmentacao` proíbe em voz alta.

    Interpolação e preenchimento
    ----------------------------
    - Imagem: `order=1`, `cval=HU_MINIMO` (-1024, ar).
    - Máscara: `order=0`, `cval=0`. Interpolar rótulo inventaria anotação
      fracionária na borda da lesão (mesma regra da D-27).
    Preencher a imagem com 0 HU seria errado pelo argumento físico já escrito
    em `geometria.redimensionar_par`: 0 HU é água/líquor e, na janela de
    parênquima ([0, 80] HU), o pad viraria uma borda cinza que o modelo aprende
    como tecido.

    O `gerador` é injetado (nunca `np.random` global) para que o sorteio seja o
    mesmo independente de quanto do RNG global já foi consumido — o idioma de
    `conftest.amostra_deterministica`.

    Os arrays devolvidos são contíguos: `np.flip` devolve uma view com stride
    negativo, que `torch.from_numpy` recusa.
    """
    _validar_par(hu, mascara)
    hu_saida = np.ascontiguousarray(hu, dtype=np.float32)
    mascara_saida = np.ascontiguousarray(mascara, dtype=np.uint8)

    if gerador.random() < p_flip:
        hu_saida = np.ascontiguousarray(np.flip(hu_saida, axis=1))
        mascara_saida = np.ascontiguousarray(np.flip(mascara_saida, axis=1))

    graus = (
        float(gerador.uniform(-graus_max, graus_max))
        if gerador.random() < p_rotacao
        else 0.0
    )
    fator = (
        float(gerador.uniform(1.0 - escala_max, 1.0 + escala_max))
        if gerador.random() < p_escala
        else 1.0
    )
    if graus == 0.0 and fator == 1.0:
        return hu_saida, mascara_saida

    # `affine_transform` mapeia coordenada de SAÍDA para coordenada de ENTRADA,
    # então a matriz é a inversa da transformação desejada: girar o objeto em
    # +graus e escalá-lo por `fator` equivale a amostrar a entrada com
    # R(-graus)/fator. Uma matriz, duas chamadas.
    radianos = np.deg2rad(graus)
    cosseno, seno = np.cos(-radianos), np.sin(-radianos)
    matriz = np.array([[cosseno, -seno], [seno, cosseno]], dtype=np.float64) / fator
    centro = (np.asarray(hu_saida.shape, dtype=np.float64) - 1.0) / 2.0
    deslocamento = centro - matriz @ centro

    hu_saida = affine_transform(
        hu_saida,
        matriz,
        offset=deslocamento,
        output_shape=hu_saida.shape,
        order=1,
        mode="constant",
        cval=float(HU_MINIMO),
    ).astype(np.float32)
    mascara_saida = affine_transform(
        mascara_saida,
        matriz,
        offset=deslocamento,
        output_shape=mascara_saida.shape,
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.uint8)
    return np.ascontiguousarray(hu_saida), np.ascontiguousarray(mascara_saida)
