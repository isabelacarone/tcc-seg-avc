"""Intervalos de confiança por bootstrap percentil (Seção 2.8; AVAL-04, D-66, D-67).

Módulo **puro**: numpy, sem I/O, sem configuração. Recebe valores por imagem
(ou unidades opacas e uma métrica) e devolve um `ResultadoIC` que carrega a
semente — sem ela o IC do artigo não é reproduzível.

Protocolo (D-67): 2.000 reamostragens, método percentil, IC de 95%, unidade de
reamostragem = imagem. Três consequências que o relatório precisa declarar:

1. **Unidade = imagem porque a base não tem PatientID.** Não é escolha
   estatística; é a única unidade que os metadados permitem (AVAL-05).
2. **Isso subestima a largura do IC.** Fatias do mesmo paciente são
   correlacionadas e entram na reamostragem como se fossem independentes, então
   a variabilidade entre pacientes fica subrepresentada. Não é corrigível com
   estes metadados; é declarável.
3. **Razões de somas não entram como médias.** O Dice agregado é
   soma(2|P∩R|) / soma(|P| + |R|), não a média dos Dices por imagem; o IC dele
   sai de `ic_de_razao`, que recalcula a razão em cada réplica. Passar os Dices
   por imagem para `ic_percentil` daria o IC de **outra** métrica, em silêncio.

Comparação entre modelos (D-66): `ic_percentil_pareado` sorteia **um** vetor de
índices por réplica e o aplica aos dois modelos, e o IC é o da **diferença**
(b − a). O objeto compartilhado é o vetor de índices, não um vetor de
diferenças pré-calculado: é essa forma que generaliza para métricas que não são
médias. Limite de interpretação: o IC da diferença diz se ela é consistente sob
reamostragem **deste** teste, não que uma arquitetura é superior em geral.

Gerador: `np.random.default_rng(semente)` próprio em cada chamada, nunca o
estado global, que pertence a `treinamento/sementes.py` e ao treino. Com o
estado global o IC passaria a depender da ordem em que as chamadas acontecem.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Constantes do protocolo (D-67). 10.000 reamostragens mudariam a terceira casa
# decimal sem efeito em nenhuma conclusão; BCa foi recusado por acrescentar
# código e explicação sem mudar o que o artigo afirma.
N_REAMOSTRAGENS: int = 2000
NIVEL_CONFIANCA: float = 0.95
METODO: str = "percentil"
UNIDADE_DE_REAMOSTRAGEM: str = "imagem"
SEMENTE_PADRAO: int = 42

# 2,5 e 97,5 para o nível de 95%. O arredondamento tira o resíduo de ponto
# flutuante de 1 - 0,95, que de outro modo pediria o percentil 2,5000000000000022.
_PERCENTIS: tuple[float, float] = (
    round(50.0 * (1.0 - NIVEL_CONFIANCA), 10),
    round(100.0 - 50.0 * (1.0 - NIVEL_CONFIANCA), 10),
)

# Falhas de métrica que significam "indefinida nesta réplica" (AUC sem uma das
# classes, divisão por zero). Qualquer outra exceção é defeito e propaga.
_FALHAS_DE_METRICA: tuple[type[BaseException], ...] = (ValueError, ArithmeticError)


@dataclass(frozen=True)
class ResultadoIC:
    """Estimativa pontual, limites do IC e tudo o que é preciso para refazê-lo.

    `n_reamostragens` é o número **pedido**; os limites saem das
    `n_reamostragens - n_descartes` réplicas válidas. `n_descartes` é 0 nos
    caminhos que não descartam nada (média, diferença pareada).
    """

    estimativa: float
    inferior: float
    superior: float
    n: int
    n_reamostragens: int
    semente: int
    metodo: str
    nivel_confianca: float
    n_descartes: int

    def como_dicionario(self) -> dict[str, Any]:
        """Dicionário com tipos primitivos, serializável em JSON puro."""
        return asdict(self)


def _vetor(valores: Sequence[float] | np.ndarray, nome: str) -> np.ndarray:
    arranjo = np.asarray(valores, dtype=np.float64)
    if arranjo.ndim != 1:
        raise ValueError(f"{nome} deve ser 1D (um valor por imagem); recebido ndim={arranjo.ndim}")
    if arranjo.size == 0:
        raise ValueError(f"{nome} está vazio: não há IC sobre zero imagens")
    if not np.isfinite(arranjo).all():
        raise ValueError(
            f"{nome} contém valores não finitos ({int((~np.isfinite(arranjo)).sum())} "
            f"de {arranjo.size}); o caso indefinido tem de ser excluído e contado antes"
        )
    return arranjo


def _validar_n_reamostragens(n_reamostragens: int) -> None:
    if not isinstance(n_reamostragens, (int, np.integer)) or n_reamostragens < 1:
        raise ValueError(f"n_reamostragens deve ser inteiro >= 1; recebido {n_reamostragens!r}")


def _validar_alinhados(tamanho_a: int, tamanho_b: int, nomes: str) -> None:
    if tamanho_a != tamanho_b:
        raise ValueError(
            f"{nomes} devem ter um valor por imagem, nas mesmas imagens; recebido "
            f"tamanhos {tamanho_a} e {tamanho_b}"
        )


def _indices(rng: np.random.Generator, n: int, n_reamostragens: int) -> np.ndarray:
    # Um único sorteio (B, n), com reposição, por imagem. Todos os caminhos não
    # estratificados passam por aqui, e é por isso que `ic_de_metrica(np.mean)`
    # reproduz `ic_percentil` exatamente com a mesma semente.
    return rng.integers(0, n, size=(n_reamostragens, n))


def _resultado(
    estimativa: float,
    replicas: np.ndarray,
    *,
    n: int,
    n_reamostragens: int,
    semente: int,
    n_descartes: int = 0,
) -> ResultadoIC:
    inferior, superior = np.percentile(replicas, _PERCENTIS)
    return ResultadoIC(
        estimativa=float(estimativa),
        inferior=float(inferior),
        superior=float(superior),
        n=int(n),
        n_reamostragens=int(n_reamostragens),
        semente=int(semente),
        metodo=METODO,
        nivel_confianca=NIVEL_CONFIANCA,
        n_descartes=int(n_descartes),
    )


def ic_percentil(
    valores_por_imagem: Sequence[float] | np.ndarray,
    *,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
) -> ResultadoIC:
    """IC percentil da **média** de um valor por imagem (Dice médio, HD95, ASSD)."""
    valores = _vetor(valores_por_imagem, "valores_por_imagem")
    _validar_n_reamostragens(n_reamostragens)
    rng = np.random.default_rng(semente)
    indices = _indices(rng, valores.size, n_reamostragens)
    replicas = valores[indices].mean(axis=1)
    return _resultado(
        valores.mean(), replicas, n=valores.size,
        n_reamostragens=n_reamostragens, semente=semente,
    )


def ic_percentil_pareado(
    valores_a: Sequence[float] | np.ndarray,
    valores_b: Sequence[float] | np.ndarray,
    *,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
) -> ResultadoIC:
    """IC percentil pareado da diferença de médias **b − a** (D-66).

    `valores_a[i]` e `valores_b[i]` são a mesma imagem avaliada pelos dois
    modelos. Cada réplica usa **um** vetor de índices para os dois — sortear
    índices separados por modelo seria o bootstrap independente, que desperdiça
    o pareamento e alarga o IC.
    """
    a = _vetor(valores_a, "valores_a")
    b = _vetor(valores_b, "valores_b")
    _validar_alinhados(a.size, b.size, "valores_a e valores_b")
    _validar_n_reamostragens(n_reamostragens)
    rng = np.random.default_rng(semente)
    indices = _indices(rng, a.size, n_reamostragens)
    replicas = b[indices].mean(axis=1) - a[indices].mean(axis=1)
    return _resultado(
        b.mean() - a.mean(), replicas, n=a.size,
        n_reamostragens=n_reamostragens, semente=semente,
    )


def ic_de_razao(
    numeradores_por_imagem: Sequence[float] | np.ndarray,
    denominadores_por_imagem: Sequence[float] | np.ndarray,
    *,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
) -> ResultadoIC:
    """IC percentil de uma **razão de somas**, recalculada em cada réplica.

    É o caso do Dice agregado: numerador 2|P∩R| e denominador |P| + |R| por
    imagem. Tratar o Dice agregado como média dos Dices por imagem é erro
    silencioso — o número sai plausível e é de outra métrica. Uma réplica cujo
    denominador somado é zero (só imagens sem predição nem referência) não tem
    razão definida: é descartada e contada em `n_descartes`.
    """
    numeradores = _vetor(numeradores_por_imagem, "numeradores_por_imagem")
    denominadores = _vetor(denominadores_por_imagem, "denominadores_por_imagem")
    _validar_alinhados(
        numeradores.size, denominadores.size,
        "numeradores_por_imagem e denominadores_por_imagem",
    )
    _validar_n_reamostragens(n_reamostragens)
    if denominadores.sum() == 0:
        raise ValueError("a soma dos denominadores é zero: a razão não está definida")
    rng = np.random.default_rng(semente)
    indices = _indices(rng, numeradores.size, n_reamostragens)
    somas_num = numeradores[indices].sum(axis=1)
    somas_den = denominadores[indices].sum(axis=1)
    validas = somas_den != 0
    replicas = somas_num[validas] / somas_den[validas]
    return _resultado(
        numeradores.sum() / denominadores.sum(), replicas, n=numeradores.size,
        n_reamostragens=n_reamostragens, semente=semente,
        n_descartes=int((~validas).sum()),
    )


def _subconjunto(unidades: Sequence[Any] | np.ndarray, indices: np.ndarray) -> Any:
    if isinstance(unidades, np.ndarray):
        return unidades[indices]
    return [unidades[int(i)] for i in indices]


def _avaliar(metrica: Callable[[Any], float], subconjunto: Any) -> float | None:
    try:
        valor = float(metrica(subconjunto))
    except _FALHAS_DE_METRICA:
        return None
    return valor if math.isfinite(valor) else None


def ic_de_metrica(
    unidades: Sequence[Any] | np.ndarray,
    metrica: Callable[[Any], float],
    *,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
    estratificar_por: Sequence[Any] | np.ndarray | None = None,
) -> ResultadoIC:
    """IC percentil de uma métrica qualquer sobre unidades reamostradas.

    Forma **genérica** para métricas que não são média de um vetor por imagem —
    sensibilidade, especificidade e AUC da Trilha A (Phase 6, CLS-04) caem aqui.
    `unidades` tem uma entrada por imagem e é opaca para este módulo; `metrica`
    recebe o subconjunto reamostrado (array indexado, se `unidades` for array;
    lista, caso contrário) e devolve um escalar. É a generalização de
    `ic_percentil`, não uma segunda conta: com `metrica=np.mean` e a mesma
    semente, os limites são idênticos.

    `estratificar_por` (um rótulo por unidade) reamostra **dentro de cada
    estrato**, em ordem crescente de rótulo, preservando o tamanho de cada um:
    nenhuma réplica fica sem uma classe, e a métrica indefinida por classe
    ausente deixa de ser possível por construção.

    Uma réplica em que a métrica levanta `ValueError`/`ArithmeticError` ou
    devolve valor não finito é **descartada e contada** em `n_descartes` —
    nunca absorvida em silêncio (mesma filosofia da D-65). Se a métrica falha na
    amostra inteira, ou em todas as réplicas, levanta `ValueError`.
    """
    _validar_n_reamostragens(n_reamostragens)
    n = len(unidades)
    if n == 0:
        raise ValueError("unidades está vazio: não há IC sobre zero imagens")

    estimativa = _avaliar(metrica, unidades)
    if estimativa is None:
        raise ValueError(
            "a métrica não está definida na amostra inteira (levantou ou devolveu "
            "valor não finito): não há estimativa pontual para cercar com um IC"
        )

    rng = np.random.default_rng(semente)
    if estratificar_por is None:
        indices = _indices(rng, n, n_reamostragens)
    else:
        rotulos = np.asarray(estratificar_por)
        _validar_alinhados(n, rotulos.size, "unidades e estratificar_por")
        blocos = []
        for rotulo in np.unique(rotulos):
            membros = np.flatnonzero(rotulos == rotulo)
            sorteio = rng.integers(0, membros.size, size=(n_reamostragens, membros.size))
            blocos.append(membros[sorteio])
        indices = np.concatenate(blocos, axis=1)

    valores = [_avaliar(metrica, _subconjunto(unidades, linha)) for linha in indices]
    replicas = np.array([v for v in valores if v is not None], dtype=np.float64)
    n_descartes = n_reamostragens - replicas.size
    if replicas.size == 0:
        raise ValueError(
            f"a métrica falhou nas {n_reamostragens} réplicas: o IC não está definido"
        )
    return _resultado(
        estimativa, replicas, n=n, n_reamostragens=n_reamostragens,
        semente=semente, n_descartes=n_descartes,
    )
