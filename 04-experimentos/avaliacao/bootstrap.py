"""Intervalos de confiança por bootstrap percentil (Seção 2.8; AVAL-04, D-66, D-67).

Módulo **puro**: numpy, sem I/O, sem configuração. Recebe valores por imagem
(ou unidades opacas e uma métrica) e devolve um `ResultadoIC` que carrega a
semente — sem ela o IC do artigo não é reproduzível.

Protocolo (D-67): 2.000 reamostragens, método percentil, IC de 95%, unidade de
reamostragem = imagem. Três consequências que o relatório precisa declarar:

1. **Unidade = imagem porque a base não tem PatientID.** Não é escolha
   estatística; é a única unidade que os metadados permitem (AVAL-05). Vale para
   o IC **principal**; o IC por pseudo-paciente (item abaixo) é sensibilidade.
2. **Isso subestima a largura do IC.** Fatias do mesmo paciente são
   correlacionadas e entram na reamostragem como se fossem independentes, então
   a variabilidade entre pacientes fica subrepresentada. Não é corrigível com
   estes metadados, mas é **estimável** por sensibilidade: com `grupos=` (D-79) a
   reamostragem sorteia pseudo-pacientes com reposição, e a largura por grupo diz
   quanto o IC por imagem foi otimista.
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

Pseudo-pacientes (D-79): `grupos=` (um rótulo por unidade) troca a imagem pelo
grupo como unidade de reamostragem, no **mesmo** módulo — uma segunda
implementação tornaria os ICs incomparáveis. Sorteia-se o número de vezes que cada
grupo entra na réplica; a média, a diferença pareada e a razão de somas saem de
somas por grupo ponderadas por essas contagens, e réplicas de tamanho variável são
esperadas (grupos têm números diferentes de imagens). `estratificar_por`, com
grupos, é a classe do grupo (D-74) e tem de ser constante dentro dele: a
reamostragem sorteia dentro de cada classe e preserva quantos grupos ela tem. Com
`grupos=None` nada disto roda e a saída é idêntica, bit a bit, à anterior (D-67).

Gerador: `np.random.default_rng(semente)` próprio em cada chamada, nunca o
estado global, que pertence a `treinamento/sementes.py` e ao treino. Com o
estado global o IC passaria a depender da ordem em que as chamadas acontecem.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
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
# Unidade da análise de sensibilidade (D-79, D-74): o IC por pseudo-paciente
# reamostra grupos de imagens; o IC principal continua por imagem.
UNIDADE_DE_REAMOSTRAGEM_GRUPO: str = "pseudo_paciente"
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

    `n_grupos` só existe no IC por pseudo-paciente (D-79): é o número de grupos
    distintos reamostrados, e `n` continua sendo o de imagens. `None` no IC por
    imagem, e então `como_dicionario()` **omite** a chave, para o JSON do IC
    principal permanecer idêntico ao anterior.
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
    n_grupos: int | None = None

    def como_dicionario(self) -> dict[str, Any]:
        """Dicionário com tipos primitivos, serializável em JSON puro."""
        dicionario = asdict(self)
        if self.n_grupos is None:
            del dicionario["n_grupos"]
        return dicionario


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


def _recusar_estratificacao_sem_grupos(estratificar_por: Any) -> None:
    # A estratificação por classe existe só para a reamostragem de grupos (D-74).
    # Aceitá-la por imagem criaria um segundo modo de IC, sem previsão no protocolo.
    if estratificar_por is not None:
        raise ValueError(
            "estratificar_por exige grupos: a estratificação por classe é a do "
            "grupo (D-74); por imagem não há modo estratificado nesta função"
        )


def _codificar_grupos(
    grupos: Sequence[Any] | np.ndarray, n: int, nome: str
) -> tuple[np.ndarray, np.ndarray]:
    """Códigos 0..G-1 por unidade e os rótulos dos G grupos, em ordem crescente."""
    rotulos = np.asarray(grupos)
    if rotulos.ndim != 1:
        raise ValueError(
            f"grupos deve ser 1D (um rótulo por imagem); recebido ndim={rotulos.ndim}"
        )
    _validar_alinhados(n, rotulos.size, f"{nome} e grupos")
    rotulos_dos_grupos, codigos = np.unique(rotulos, return_inverse=True)
    return codigos.reshape(-1), rotulos_dos_grupos


def _estrato_por_grupo(
    codigos: np.ndarray,
    rotulos_dos_grupos: np.ndarray,
    estratificar_por: Sequence[Any] | np.ndarray,
) -> np.ndarray:
    """Estrato (classe) de cada grupo, validado como constante dentro dele (D-74).

    `estratificar_por` tem um rótulo por unidade. O estrato do pseudo-paciente é a
    classe do grupo; um rótulo que varia dentro dele é erro de quem chamou (a
    classe por imagem, p. ex., não serve), nunca resolvido em silêncio.
    """
    estratos = np.asarray(estratificar_por)
    if estratos.ndim != 1:
        raise ValueError(
            f"estratificar_por deve ser 1D (um rótulo por imagem); recebido ndim={estratos.ndim}"
        )
    _validar_alinhados(codigos.size, estratos.size, "unidades e estratificar_por")
    # `np.unique` devolve a primeira ocorrência de cada código em ordem de código.
    primeira = np.unique(codigos, return_index=True)[1]
    estrato_do_grupo = estratos[primeira]
    divergentes = np.flatnonzero(estratos != estrato_do_grupo[codigos])
    if divergentes.size:
        codigo = codigos[divergentes[0]]
        achados = np.unique(estratos[codigos == codigo]).tolist()
        raise ValueError(
            "com grupos, o estrato é a classe do grupo e tem de ser constante dentro "
            f"dele; o grupo {rotulos_dos_grupos[codigo].item()!r} tem os rótulos {achados}"
        )
    return estrato_do_grupo


def _contar_sorteio(sorteio: np.ndarray, n_categorias: int) -> np.ndarray:
    # (B, m) de índices sorteados -> (B, n_categorias) de contagens por linha.
    b = sorteio.shape[0]
    deslocado = sorteio + (np.arange(b) * n_categorias)[:, None]
    contagens = np.bincount(deslocado.ravel(), minlength=b * n_categorias)
    return contagens.reshape(b, n_categorias)


def _contagens_de_grupos(
    rng: np.random.Generator,
    n_grupos: int,
    estratos_dos_grupos: np.ndarray | None,
    n_reamostragens: int,
) -> np.ndarray:
    """Quantas vezes cada grupo entra em cada réplica: `(B, G)` de inteiros.

    Sem estratos é o MESMO sorteio de `_indices` com `n = G` — por isso, com um
    grupo por imagem, o IC por grupo reproduz o IC por imagem. Com estratos o
    sorteio é feito dentro de cada um, em ordem crescente de rótulo, preservando
    quantos grupos ele tem (a mesma lógica da estratificação de `ic_de_metrica`).
    """
    if estratos_dos_grupos is None:
        sorteio = rng.integers(0, n_grupos, size=(n_reamostragens, n_grupos))
        return _contar_sorteio(sorteio, n_grupos)
    contagens = np.zeros((n_reamostragens, n_grupos), dtype=np.int64)
    for rotulo in np.unique(estratos_dos_grupos):
        membros = np.flatnonzero(estratos_dos_grupos == rotulo)
        sorteio = rng.integers(0, membros.size, size=(n_reamostragens, membros.size))
        contagens[:, membros] = _contar_sorteio(sorteio, membros.size)
    return contagens


def _preparar_grupos(
    grupos: Sequence[Any] | np.ndarray,
    estratificar_por: Sequence[Any] | np.ndarray | None,
    *,
    n: int,
    nome: str,
    rng: np.random.Generator,
    n_reamostragens: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Códigos por unidade, número de grupos e contagens `(B, G)` por réplica."""
    codigos, rotulos_dos_grupos = _codificar_grupos(grupos, n, nome)
    n_grupos = int(rotulos_dos_grupos.size)
    estratos = (
        None
        if estratificar_por is None
        else _estrato_por_grupo(codigos, rotulos_dos_grupos, estratificar_por)
    )
    contagens = _contagens_de_grupos(rng, n_grupos, estratos, n_reamostragens)
    return codigos, n_grupos, contagens


def _indices_de_grupos(contagens: np.ndarray, codigos: np.ndarray) -> Iterator[np.ndarray]:
    """Índices das unidades de cada réplica: os membros dos grupos sorteados.

    O comprimento varia de réplica para réplica, porque os grupos têm números
    diferentes de imagens. Cada grupo entra inteiro, tantas vezes quanto foi
    sorteado; dentro do bloco, os membros ficam na ordem original.
    """
    n_grupos = contagens.shape[1]
    ordem = np.argsort(codigos, kind="stable")
    tamanhos = np.bincount(codigos, minlength=n_grupos)
    inicios = np.cumsum(tamanhos) - tamanhos
    for linha in contagens:
        sorteados = np.repeat(np.arange(n_grupos), linha)
        comprimentos = tamanhos[sorteados]
        inicio_do_bloco = np.cumsum(comprimentos) - comprimentos
        posicao = np.arange(int(comprimentos.sum())) - np.repeat(inicio_do_bloco, comprimentos)
        yield ordem[np.repeat(inicios[sorteados], comprimentos) + posicao]


def _resultado(
    estimativa: float,
    replicas: np.ndarray,
    *,
    n: int,
    n_reamostragens: int,
    semente: int,
    n_descartes: int = 0,
    n_grupos: int | None = None,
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
        n_grupos=None if n_grupos is None else int(n_grupos),
    )


def ic_percentil(
    valores_por_imagem: Sequence[float] | np.ndarray,
    *,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
    grupos: Sequence[Any] | np.ndarray | None = None,
    estratificar_por: Sequence[Any] | np.ndarray | None = None,
) -> ResultadoIC:
    """IC percentil da **média** de um valor por imagem (Dice médio, HD95, ASSD).

    Com `grupos` (um rótulo de pseudo-paciente por imagem, D-79), a unidade
    reamostrada é o grupo e a réplica é a média de todas as imagens dos grupos
    sorteados. `estratificar_por` (a classe de cada imagem, constante dentro do
    grupo) reamostra dentro de cada classe, preservando quantos grupos ela tem.
    """
    valores = _vetor(valores_por_imagem, "valores_por_imagem")
    _validar_n_reamostragens(n_reamostragens)
    if grupos is not None:
        codigos, n_grupos, contagens = _preparar_grupos(
            grupos, estratificar_por, n=valores.size, nome="valores_por_imagem",
            rng=np.random.default_rng(semente), n_reamostragens=n_reamostragens,
        )
        soma_por_grupo = np.bincount(codigos, weights=valores, minlength=n_grupos)
        n_por_grupo = np.bincount(codigos, minlength=n_grupos)
        replicas = (contagens @ soma_por_grupo) / (contagens @ n_por_grupo)
        return _resultado(
            valores.mean(), replicas, n=valores.size,
            n_reamostragens=n_reamostragens, semente=semente, n_grupos=n_grupos,
        )
    _recusar_estratificacao_sem_grupos(estratificar_por)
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
    grupos: Sequence[Any] | np.ndarray | None = None,
    estratificar_por: Sequence[Any] | np.ndarray | None = None,
) -> ResultadoIC:
    """IC percentil pareado da diferença de médias **b − a** (D-66).

    `valores_a[i]` e `valores_b[i]` são a mesma imagem avaliada pelos dois
    modelos. Cada réplica usa **um** vetor de índices para os dois — sortear
    índices separados por modelo seria o bootstrap independente, que desperdiça
    o pareamento e alarga o IC.

    Com `grupos` (D-79), o objeto compartilhado é o vetor de contagens por grupo:
    os dois modelos veem exatamente os mesmos grupos em cada réplica.
    """
    a = _vetor(valores_a, "valores_a")
    b = _vetor(valores_b, "valores_b")
    _validar_alinhados(a.size, b.size, "valores_a e valores_b")
    _validar_n_reamostragens(n_reamostragens)
    if grupos is not None:
        codigos, n_grupos, contagens = _preparar_grupos(
            grupos, estratificar_por, n=a.size, nome="valores_a e valores_b",
            rng=np.random.default_rng(semente), n_reamostragens=n_reamostragens,
        )
        soma_a = np.bincount(codigos, weights=a, minlength=n_grupos)
        soma_b = np.bincount(codigos, weights=b, minlength=n_grupos)
        n_por_grupo = np.bincount(codigos, minlength=n_grupos)
        tamanho_da_replica = contagens @ n_por_grupo
        replicas = (contagens @ soma_b) / tamanho_da_replica - (
            contagens @ soma_a
        ) / tamanho_da_replica
        return _resultado(
            b.mean() - a.mean(), replicas, n=a.size,
            n_reamostragens=n_reamostragens, semente=semente, n_grupos=n_grupos,
        )
    _recusar_estratificacao_sem_grupos(estratificar_por)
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
    grupos: Sequence[Any] | np.ndarray | None = None,
    estratificar_por: Sequence[Any] | np.ndarray | None = None,
) -> ResultadoIC:
    """IC percentil de uma **razão de somas**, recalculada em cada réplica.

    É o caso do Dice agregado: numerador 2|P∩R| e denominador |P| + |R| por
    imagem. Tratar o Dice agregado como média dos Dices por imagem é erro
    silencioso — o número sai plausível e é de outra métrica. Uma réplica cujo
    denominador somado é zero (só imagens sem predição nem referência) não tem
    razão definida: é descartada e contada em `n_descartes`.

    Com `grupos` (D-79), cada réplica soma os numeradores e os denominadores dos
    grupos sorteados (contagens por grupo vezes a soma de cada grupo) e divide uma
    soma pela outra: continua razão de somas, nunca média de razões.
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
    if grupos is not None:
        codigos, n_grupos, contagens = _preparar_grupos(
            grupos, estratificar_por, n=numeradores.size,
            nome="numeradores_por_imagem e denominadores_por_imagem",
            rng=np.random.default_rng(semente), n_reamostragens=n_reamostragens,
        )
        soma_num = np.bincount(codigos, weights=numeradores, minlength=n_grupos)
        soma_den = np.bincount(codigos, weights=denominadores, minlength=n_grupos)
        somas_num = contagens @ soma_num
        somas_den = contagens @ soma_den
        validas = somas_den != 0
        replicas = somas_num[validas] / somas_den[validas]
        return _resultado(
            numeradores.sum() / denominadores.sum(), replicas, n=numeradores.size,
            n_reamostragens=n_reamostragens, semente=semente,
            n_descartes=int((~validas).sum()), n_grupos=n_grupos,
        )
    _recusar_estratificacao_sem_grupos(estratificar_por)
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
    grupos: Sequence[Any] | np.ndarray | None = None,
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

    `grupos` (um rótulo de pseudo-paciente por unidade, D-79) troca a unidade
    reamostrada: sorteiam-se grupos com reposição e a réplica é a concatenação dos
    membros dos grupos sorteados — uma lista de **tamanho variável**, que a métrica
    recebe como recebe qualquer subconjunto. Com grupos, `estratificar_por` continua
    sendo um rótulo por unidade, mas é a **classe do grupo** (D-74) e tem de ser
    constante dentro dele; a reamostragem sorteia grupos dentro de cada classe.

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

    n_grupos = None
    rng = np.random.default_rng(semente)
    if grupos is not None:
        codigos, n_grupos, contagens = _preparar_grupos(
            grupos, estratificar_por, n=n, nome="unidades",
            rng=rng, n_reamostragens=n_reamostragens,
        )
        indices = _indices_de_grupos(contagens, codigos)
    elif estratificar_por is None:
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
        semente=semente, n_descartes=n_descartes, n_grupos=n_grupos,
    )
