"""Distâncias de superfície da Trilha B: HD95 e ASSD (Seção 2.8; AVAL-03, D-65, D-18).

Módulo **puro**: numpy + scipy.ndimage, sem I/O, sem configuração — a mesma
regra que `treinamento/metricas.py` enuncia. Recebe máscaras binárias já
limiarizadas e o espaçamento físico, devolve milímetros.

O espaçamento vem de `RegistroSplit.spacing_efetivo_linha/coluna`, gravado no
CSV de split congelado em `6c8aa4b`. Quem chama lê a coluna; este módulo não
recalcula nada (`geometria.spacing_efetivo` proíbe a "segunda conta").

Convenções que mudam o número e por isso estão escritas
-------------------------------------------------------
Duas máscaras A e B têm bordas S(A) e S(B), em geral de tamanhos diferentes.
Para cada pixel de S(A) mede-se a distância euclidiana ao pixel mais próximo de
S(B), o que dá o vetor d(A→B); idem d(B→A). Há duas formas concorrentes de
agregar cada métrica, e elas só coincidem quando |S(A)| = |S(B)|:

- **HD95**: (a) percentil 95 do vetor **concatenado** d(A→B) ∪ d(B→A) —
  convenção do medpy e do nnU-Net, **a adotada**; (b) máximo dos percentis 95
  de cada sentido (forma "simétrica" de alguns pacotes).
- **ASSD**: (a) **média das duas médias**, (mean d(A→B) + mean d(B→A)) / 2 —
  convenção do medpy, **a adotada**; (b) média agrupada dos |S(A)| + |S(B)|
  valores, que pesa mais a borda maior.

Critério da escolha: comparabilidade do número do artigo com a literatura que
o leitor conhece, que reporta medpy/nnU-Net. Não é argumento de que (a) seja
"mais correta". O teste `test_convencao_de_agregacao_com_bordas_assimetricas`
usa um par de bordas 8 vs. 40 pixels em que as duas convenções divergem —
sem ele, um teste verde não distinguiria a convenção de um bug.

O percentil usa `np.percentile` com interpolação linear (o default), que é a do
medpy; outro método move a terceira casa.

Caso degenerado (D-65 + D-18)
-----------------------------
Sem contorno de um dos lados a distância **não existe**. `hd95`, `assd` e
`distancias_de_superficie` levantam `ValueError` citando qual máscara está
vazia — nunca a diagonal da imagem, nunca um número inventado.
`agregar_distancias` exclui esses casos e **conta** a exclusão: o N avaliado e
o N excluído viajam dentro de `ResultadoDistancia`, porque um modelo que prediz
vazio com frequência é avaliado em menos casos e tende a parecer melhor em
distância. Métrica de distância sem N ao lado é número incompleto.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    generate_binary_structure,
)

# Fórmulas por extenso, para o relatório citar a convenção sem ninguém a
# redigitar (e sem que a redação divirja do código).
CONVENCAO_HD95: str = (
    "HD95 = percentil 95 (interpolação linear) do vetor concatenado "
    "d(P→R) ∪ d(R→P) das distâncias euclidianas, em mm, entre as bordas "
    "internas de conectividade 1 (convenção medpy/nnU-Net)"
)
CONVENCAO_ASSD: str = (
    "ASSD = média das duas médias, (média de d(P→R) + média de d(R→P)) / 2, "
    "das distâncias euclidianas, em mm, entre as bordas internas de "
    "conectividade 1 (convenção medpy)"
)


def _binaria(mascara: np.ndarray) -> np.ndarray:
    arranjo = np.asarray(mascara)
    if arranjo.dtype == bool:
        return arranjo
    return arranjo.astype(bool)


def borda(mascara: np.ndarray) -> np.ndarray:
    """Borda **interna** da máscara: pixels do objeto com vizinho de fundo.

    `m XOR erosão(m)`, com elemento estruturante de conectividade 1 (cruz) e
    uma única iteração. Consequências numéricas da escolha:

    1. Borda interna: os pixels de borda pertencem ao objeto, então duas
       máscaras idênticas têm distância 0 (com borda externa também teriam,
       mas a borda de um objeto de 1 px seria de 4 px fora dele).
    2. Conectividade 1 na erosão: um pixel só sai do miolo se tiver vizinho de
       fundo em cruz, o que dá bordas de 8 conectividade (sem buracos nos
       cantos). `ones((3,3))` tem 8 pixels de borda e `ones((5,5))`, 16.
    3. `border_value=0`: fora da matriz é fundo, logo um objeto encostado na
       margem conta a linha da margem como borda. Isso torna o resultado
       igual com ou sem pad de fundo em volta da imagem.
    4. Objeto de 1 pixel (ou linha de 1 pixel de espessura) é inteiramente
       borda: a erosão o apaga e o XOR devolve o objeto todo.
    """
    m = _binaria(mascara)
    estrutura = generate_binary_structure(m.ndim, 1)
    erodida = binary_erosion(m, structure=estrutura, iterations=1, border_value=0)
    return m ^ erodida


def _validar_spacing(spacing_linha: float, spacing_coluna: float) -> None:
    for nome, valor in (
        ("spacing_linha", spacing_linha),
        ("spacing_coluna", spacing_coluna),
    ):
        if not (isinstance(valor, (int, float, np.floating)) and math.isfinite(valor)):
            raise ValueError(f"{nome} deve ser um número finito; recebido {valor!r}")
        if valor <= 0:
            raise ValueError(f"{nome} deve ser positivo (mm/pixel); recebido {valor!r}")


def distancias_de_superficie(
    predita: np.ndarray,
    referencia: np.ndarray,
    *,
    spacing_linha: float,
    spacing_coluna: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vetores d(P→R) e d(R→P), em milímetros.

    O espaçamento entra **na** transformada de distância (`sampling`), não como
    fator multiplicado depois: com eixos de escalas diferentes, o pixel mais
    próximo muda, e nenhum fator escalar reproduz isso.

    Levanta `ValueError` se as formas divergem, se não são 2D, se o espaçamento
    é inválido ou se qualquer das bordas é vazia (D-65), citando qual.
    """
    p = _binaria(predita)
    r = _binaria(referencia)
    if p.shape != r.shape:
        raise ValueError(
            f"predita e referência devem ter a mesma forma; recebido {p.shape} e {r.shape}"
        )
    if p.ndim != 2:
        raise ValueError(f"as máscaras devem ser 2D; recebido ndim={p.ndim}")
    _validar_spacing(spacing_linha, spacing_coluna)

    borda_p = borda(p)
    borda_r = borda(r)
    if not borda_p.any():
        raise ValueError(
            "a máscara predita está vazia: HD95/ASSD não existem sem contorno "
            "(D-65); exclua o caso e conte-o no N excluído"
        )
    if not borda_r.any():
        raise ValueError(
            "a máscara de referência está vazia: HD95/ASSD não existem sem "
            "contorno (D-65); exclua o caso e conte-o no N excluído"
        )

    sampling = (float(spacing_linha), float(spacing_coluna))
    # A inversão `~` é obrigatória: a EDT mede a distância de cada pixel NÃO
    # NULO ao zero mais próximo. Para medir a distância até a borda de destino,
    # a borda tem de ser o zero. Sem a inversão o número sai pequeno e
    # plausível — o bug clássico desta métrica.
    mapa_ate_r = distance_transform_edt(~borda_r, sampling=sampling)
    mapa_ate_p = distance_transform_edt(~borda_p, sampling=sampling)
    d_pr = np.asarray(mapa_ate_r[borda_p], dtype=np.float64)
    d_rp = np.asarray(mapa_ate_p[borda_r], dtype=np.float64)
    return d_pr, d_rp


# As duas convenções moram num lugar só: `hd95`/`assd` e `agregar_distancias`
# chamam estas funções, para que a agregação nunca seja uma segunda conta.
def _hd95_dos_vetores(d_pr: np.ndarray, d_rp: np.ndarray) -> float:
    return float(np.percentile(np.hstack([d_pr, d_rp]), 95))


def _assd_dos_vetores(d_pr: np.ndarray, d_rp: np.ndarray) -> float:
    return float((d_pr.mean() + d_rp.mean()) / 2.0)


def hd95(
    predita: np.ndarray,
    referencia: np.ndarray,
    *,
    spacing_linha: float,
    spacing_coluna: float,
) -> float:
    """HD95 em mm: percentil 95 do vetor concatenado (ver `CONVENCAO_HD95`)."""
    d_pr, d_rp = distancias_de_superficie(
        predita, referencia, spacing_linha=spacing_linha, spacing_coluna=spacing_coluna
    )
    return _hd95_dos_vetores(d_pr, d_rp)


def assd(
    predita: np.ndarray,
    referencia: np.ndarray,
    *,
    spacing_linha: float,
    spacing_coluna: float,
) -> float:
    """ASSD em mm: média das duas médias (ver `CONVENCAO_ASSD`)."""
    d_pr, d_rp = distancias_de_superficie(
        predita, referencia, spacing_linha=spacing_linha, spacing_coluna=spacing_coluna
    )
    return _assd_dos_vetores(d_pr, d_rp)


@dataclass(frozen=True)
class ResultadoDistancia:
    """Média das distâncias **e o N** sobre o qual ela foi calculada (D-65).

    O N viaja dentro do resultado porque é a forma estrutural de obedecer à
    D-65: quem tem a média na mão tem o N na mão. `indices_avaliados` são as
    posições, na sequência de entrada, dos casos avaliáveis — é o que permite
    alinhar os valores por imagem de dois modelos antes de um bootstrap
    pareado, já que cada modelo exclui um conjunto diferente.
    """

    hd95_medio: float
    assd_medio: float
    hd95_por_imagem: tuple[float, ...]
    assd_por_imagem: tuple[float, ...]
    indices_avaliados: tuple[int, ...]
    n_avaliado: int
    n_excluido: int
    convencao_hd95: str
    convencao_assd: str

    def como_dicionario(self) -> dict[str, Any]:
        """Dicionário com tipos primitivos, serializável em JSON puro."""
        bruto = asdict(self)
        return {
            chave: (list(valor) if isinstance(valor, tuple) else valor)
            for chave, valor in bruto.items()
        }


def agregar_distancias(
    preditas: Sequence[np.ndarray],
    referencias: Sequence[np.ndarray],
    spacings: Sequence[tuple[float, float]],
) -> ResultadoDistancia:
    """HD95 e ASSD por imagem e suas médias, excluindo e contando os degenerados.

    `spacings[i]` é `(spacing_linha, spacing_coluna)` da imagem `i`, lido do
    CSV de split. Um caso é excluído quando a predita **ou** a referência é
    vazia (inclusive as duas): a distância não existe (D-65). Levanta
    `ValueError` se as sequências têm comprimentos diferentes ou se nenhum caso
    é avaliável — uma média sobre zero casos não é um número.
    """
    if len(preditas) != len(referencias):
        raise ValueError(
            "preditas e referências devem ter o mesmo comprimento; recebido "
            f"{len(preditas)} e {len(referencias)}"
        )
    if len(spacings) != len(preditas):
        raise ValueError(
            "spacings deve ter um par (linha, coluna) por imagem; recebido "
            f"{len(spacings)} spacings para {len(preditas)} imagens"
        )

    valores_hd95: list[float] = []
    valores_assd: list[float] = []
    indices: list[int] = []
    for indice, (predita, referencia, (sp_linha, sp_coluna)) in enumerate(
        zip(preditas, referencias, spacings, strict=True)
    ):
        if not _binaria(predita).any() or not _binaria(referencia).any():
            continue
        d_pr, d_rp = distancias_de_superficie(
            predita, referencia, spacing_linha=sp_linha, spacing_coluna=sp_coluna
        )
        valores_hd95.append(_hd95_dos_vetores(d_pr, d_rp))
        valores_assd.append(_assd_dos_vetores(d_pr, d_rp))
        indices.append(indice)

    if not indices:
        raise ValueError(
            f"nenhum dos {len(preditas)} casos é avaliável: todos têm predita ou "
            "referência vazia (D-65)"
        )

    return ResultadoDistancia(
        hd95_medio=float(np.mean(valores_hd95)),
        assd_medio=float(np.mean(valores_assd)),
        hd95_por_imagem=tuple(valores_hd95),
        assd_por_imagem=tuple(valores_assd),
        indices_avaliados=tuple(indices),
        n_avaliado=len(indices),
        n_excluido=len(preditas) - len(indices),
        convencao_hd95=CONVENCAO_HD95,
        convencao_assd=CONVENCAO_ASSD,
    )
