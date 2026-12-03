"""Avaliação dos dois modelos da Trilha B no teste congelado (Seção 2.8; AVAL-01 a AVAL-04).

Lê as máscaras do teste que o 05-01 congelou em disco — uma leitura por modelo,
já feita — e as compara com a referência do cache. **Não toca pixel de
imagem**: só máscaras binárias. Mas LÊ a referência do teste, então desde a
Phase 06.1 passa pelo registro global como as outras portas de leitura (ver
"Registro global", abaixo), e deixou de ser reexecutável (ver "Escrita"). Os
números do artigo saem todos daqui (regra P5 do `04-VALIDATION.md`), e a
pergunta que eles respondem é "está na faixa?", não "qual ganhou?".

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/avaliar.py \\
        --predicoes-a <execucao_unet>/predicoes/teste --rotulo-a U-Net \\
        --predicoes-b <execucao_nnunet>/predicoes/teste --rotulo-b nnU-Net \\
        --config 04-experimentos/configuracoes/unet-base.yaml \\
        --destino <pasta-nova>

`--config` é OBRIGATÓRIO e não tem padrão (D-92): o YAML decide qual split é
lido, e um padrão silencioso em `unet-base.yaml` (v1) lia o teste v1 sempre que
o argumento era esquecido.

IC por imagem e IC por pseudo-paciente (Phase 06.1-13: D-67, D-79)
------------------------------------------------------------------
O IC PRINCIPAL é por imagem (D-67) e não muda. Com
`--pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`, cada modelo e a
comparação ganham, ao lado, o bloco `sensibilidade_por_pseudo_paciente`: o mesmo
bootstrap (`bootstrap.py`, só com `grupos=`), reamostrando pseudo-pacientes
estratificados pela classe do grupo. Estima o quanto o IC por imagem foi otimista
por tratar como independentes imagens que podem ser do mesmo paciente. Cada
métrica usa os grupos da sua população (positivas, negativas, isquemias; HD95 e
ASSD só nas imagens com distância definida). Toda imagem avaliada precisa de
pseudo-paciente: faltar uma é erro, conferido contra o índice das predições antes
de reservar a leitura. Sem o argumento, a saída é a de antes, linha a linha.

O que é medido, e sobre quais imagens
-------------------------------------
- **AVAL-01**: Dice por imagem nas `Bleeding` (as 162 do teste), média e IC.
  **Positivas = `classe == "Bleeding"`, nunca `alvo_trilha_b`** (D-35): essa
  coluna é `true` em toda `Ischemia` com lesão, e filtrar por ela misturaria
  isquemia no Dice de hemorragia. O Dice agregado (razão de somas) vai ao lado,
  com IC por `bootstrap.ic_de_razao`, nunca como média de Dices.
- **AVAL-02**: taxa de falso positivo ("≥ 1 pixel predito") e área média
  predita nas `Normal` (as 664), pelo precedente de `calibracao_limiar.json`.
  As 168 `Ischemia` entram como linha **descritiva** separada (D-68), nunca no
  denominador da AVAL-02.
- Erro de área em mm² (com sinal, e o absoluto) nas `Bleeding`.
- **AVAL-03**: HD95 e ASSD nas `Bleeding` em que predição e referência são
  ambas não vazias (D-65). O N avaliado e o N excluído viajam com a métrica; a
  guarda `validar_esquema` recusa gravar uma distância sem eles.
- **AVAL-04**: IC percentil (D-67: 2.000 réplicas, unidade imagem, semente
  42) para cada métrica; IC **pareado** sobre a diferença `b − a` para cada
  comparação (D-66). Os ICs individuais de distância usam o subconjunto
  avaliável de cada modelo; o pareado, a interseção dos dois (D-69).

Toda métrica vem de **importação** de `treinamento.metricas` e
`avaliacao.distancias`; nada aqui recalcula Dice, FP, área ou distância. A
região de pad não é mascarada em nenhuma métrica (D-70); as imagens com região
válida menor que a matriz são apenas contadas e declaradas.

Pareamento por `(grupo, id)` (T-05-08)
--------------------------------------
Os dois `predicoes.csv` são juntados pela chave `(grupo, id)` com asserção de
igualdade de conjuntos contra os registros do teste vindos de
`dados_avaliacao.carregar_split_de_avaliacao`. A ordem de diretório não é
contrato: comparar a imagem *i* de um modelo com a *j* do outro alarga o IC
pareado e transforma a conclusão em "nenhuma diferença", em silêncio.

Registro global e guarda de split (Phase 06.1: D-80, D-91, D-92)
----------------------------------------------------------------
A referência do teste é lida aqui, e a trava por diretório não a protegia: uma
avaliação com outro `--destino` relia o teste (WR-01 do 05-REVIEW). Antes de
`carregar_split_de_avaliacao`, na ordem: (1) destino sem resultados; (2) para cada
lado, `exigir_checkpoint_treinado_neste_split` — as predições foram inferidas
sobre o split que o `predicoes.json` grava em `caminho_split_interno`, e ele tem
de ser o do `--config`; (3) sha256 do `checkpoint` de cada `predicoes.json`;
(4) `consultar_leitura` das DUAS chaves (etapa `avaliacao`) e só então
`reservar_leitura` das duas, para que uma recusa de um lado não deixe a reserva
do outro órfã. Recusa de (1) a (4) não consome reserva; uma falha DEPOIS dela a
mantém. Os caminhos das duas reservas vão em `proveniencia.reservas_leitura`.

Escrita
-------
`resultados.json` e `resultados.csv` NUNCA são sobrescritos: um destino que já
tem qualquer dos dois é recusado antes do registro (`_exigir_resultados_ausentes`).
Era diferente até a Phase 05 (a CLI era reexecutável e sobrescrevia por
inteiro); o v1 em `avaliacao/resultados/` é citado no artigo e fica byte a byte.
Refazer os números num destino ocupado é apagar os arquivos à mão, decisão da
pesquisadora, e ainda assim o registro recusa a segunda leitura dos mesmos
checkpoints.

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote; rodado
# como script, o diretório pai precisa entrar no sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao import bootstrap, distancias  # noqa: E402
from avaliacao.dados_avaliacao import carregar_split_de_avaliacao  # noqa: E402
from avaliacao.mapa_pseudo_pacientes import (  # noqa: E402
    ler_pseudo_pacientes,
    sha256_do_csv,
    unidades_das_imagens,
)
from avaliacao.registro_leituras import (  # noqa: E402
    LeituraJaRegistrada,
    chave_de_leitura,
    consultar_leitura,
    exigir_checkpoint_treinado_neste_split,
    raiz_do_registro,
    reservar_leitura,
    sha256_de_arquivo,
)
from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento import metricas  # noqa: E402
from treinamento.configuracao import carregar_configuracao, resolver_raiz_saida  # noqa: E402
from treinamento.dados import RegistroSplit  # noqa: E402
from treinamento.inferencia import (  # noqa: E402
    ARQUIVO_INDICE_PREDICOES,
    ARQUIVO_METADADOS_PREDICOES,
    COLUNAS_PREDICOES,
)
from treinamento.proveniencia import commit_git, estado_da_arvore  # noqa: E402

DESTINO_PADRAO = "04-experimentos/avaliacao/resultados"

# Derivada da localização deste módulo, nunca do cwd.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

SPLIT_AVALIADO: str = "teste"
# Etapa da chave do registro (D-91): a releitura das predições já gravadas.
ETAPA_REGISTRO: str = "avaliacao"
ARQUIVO_RESULTADOS_JSON = "resultados.json"
ARQUIVO_RESULTADOS_CSV = "resultados.csv"
VERSAO_ESQUEMA = 1

# IC por pseudo-paciente (Phase 06.1-13, D-79): bloco OPCIONAL, ao lado do IC por
# imagem. Só existe quando `--pseudo-pacientes` é dado; o IC principal (D-67) não muda.
CHAVE_SENSIBILIDADE = "sensibilidade_por_pseudo_paciente"
NOTA_SENSIBILIDADE = (
    "análise de sensibilidade (D-79); o IC principal é por imagem (D-67)"
)
ESTRATO_DA_SENSIBILIDADE = "classe_do_grupo"

# Populações do protocolo, pela coluna `classe` (D-35). A ordem é a da saída.
CLASSE_POSITIVA = "Bleeding"
CLASSE_NEGATIVA = "Normal"
CLASSE_DESCRITIVA = "Ischemia"
POPULACOES: dict[str, str] = {
    "positivas": CLASSE_POSITIVA,
    "negativas": CLASSE_NEGATIVA,
    "descritiva_isquemia": CLASSE_DESCRITIVA,
}

# Valor declarado do Dice 0/0. Nunca acionado sobre as positivas, que têm
# referência não vazia por construção (conferido em `_exigir_populacoes`); está
# aqui para o artefato dizer qual convenção valeria.
VAZIO_VAZIO: float = 1.0

CONVENCOES: dict[str, str] = {
    "dice": (
        "Dice = 2|P∩R| / (|P| + |R|) sobre máscaras binárias já limiarizadas, sem "
        "epsilon de suavização (treinamento.metricas.dice_binario); 0/0 = vazio_vazio"
    ),
    "dice_agregado": (
        "Dice agregado = soma(2|P∩R|) / soma(|P| + |R|) sobre as positivas, razão "
        "de somas recalculada em cada réplica (bootstrap.ic_de_razao)"
    ),
    "falso_positivo": (
        "imagem com >= 1 pixel predito como hemorragia (treinamento.metricas."
        "taxa_falso_positivo); sem limiar de tamanho nem de componente"
    ),
    "erro_de_area": (
        "(|P| - |R|) x spacing_efetivo_linha x spacing_efetivo_coluna, em mm², "
        "com sinal (treinamento.metricas.erro_de_area_mm2)"
    ),
    "hd95": distancias.CONVENCAO_HD95,
    "assd": distancias.CONVENCAO_ASSD,
    "distancias_casos": (
        "HD95/ASSD só quando predição e referência são ambas não vazias (D-65); "
        "o N avaliado e o N excluído acompanham toda distância"
    ),
    "espacamento": (
        "spacing_efetivo_linha/coluna do CSV de split congelado, sem recálculo"
    ),
    "regiao_de_pad": (
        "nenhuma métrica mascara a faixa de pad (D-70): predição fora da região "
        "válida conta como erro do modelo"
    ),
    "comparacao": (
        "IC percentil pareado da diferença b - a, um vetor de índices por réplica "
        "aplicado aos dois modelos (D-66)"
    ),
}


@dataclass(frozen=True)
class Par:
    """Uma imagem do teste com a linha de predição de cada modelo."""

    registro: RegistroSplit
    linha_a: dict[str, str]
    linha_b: dict[str, str]


# --------------------------------------------------------------------------
# Leitura e pareamento
# --------------------------------------------------------------------------


def _chave(linha: dict[str, str]) -> tuple[str, str]:
    return (str(linha["grupo"]), str(linha["id"]))


def _indexar(linhas: Sequence[dict[str, str]], nome: str) -> dict[tuple[str, str], dict[str, str]]:
    indice: dict[tuple[str, str], dict[str, str]] = {}
    duplicadas = []
    for linha in linhas:
        chave = _chave(linha)
        if chave in indice:
            duplicadas.append(chave)
        indice[chave] = linha
    if duplicadas:
        raise ValueError(f"{nome}: chaves (grupo, id) duplicadas {sorted(set(duplicadas))[:10]}")
    return indice


def _faltantes(origem: set, alvo: set) -> list:
    return sorted(origem - alvo)[:20]


def parear_por_grupo_id(
    linhas_a: Sequence[dict[str, str]],
    linhas_b: Sequence[dict[str, str]],
    registros: Sequence[RegistroSplit],
) -> list[Par]:
    """Junta as predições dos dois modelos e os registros do teste por `(grupo, id)`.

    Os três conjuntos de chaves têm de ser **iguais**; qualquer divergência
    levanta `ValueError` citando os pares faltantes de cada lado. A ordem do
    resultado é a dos registros ordenados por `(grupo, int(id))` — nunca a dos
    CSVs, nunca a de listagem de diretório.
    """
    indice_a = _indexar(linhas_a, "predições do modelo a")
    indice_b = _indexar(linhas_b, "predições do modelo b")
    indice_r = {(r.grupo, r.id): r for r in registros}
    if len(indice_r) != len(registros):
        raise ValueError("registros do split: chaves (grupo, id) duplicadas")
    chaves_a, chaves_b, chaves_r = set(indice_a), set(indice_b), set(indice_r)
    if not (chaves_a == chaves_b == chaves_r):
        raise ValueError(
            "os conjuntos de (grupo, id) divergem; o pareamento exige igualdade. "
            f"Só no split: faltam em a {_faltantes(chaves_r, chaves_a)}, "
            f"faltam em b {_faltantes(chaves_r, chaves_b)}. "
            f"Fora do split: em a {_faltantes(chaves_a, chaves_r)}, "
            f"em b {_faltantes(chaves_b, chaves_r)}"
        )
    pares = []
    for chave in sorted(chaves_r, key=lambda c: (c[0], int(c[1]))):
        registro = indice_r[chave]
        linha_a, linha_b = indice_a[chave], indice_b[chave]
        for nome, linha in (("a", linha_a), ("b", linha_b)):
            if linha.get("classe") != registro.classe:
                raise ValueError(
                    f"classe divergente em {chave}: predições do modelo {nome} dizem "
                    f"{linha.get('classe')!r}, o split diz {registro.classe!r}"
                )
        pares.append(Par(registro=registro, linha_a=linha_a, linha_b=linha_b))
    return pares


def _ler_indice_predicoes(raiz_predicoes: Path) -> list[dict[str, str]]:
    caminho = raiz_predicoes / ARQUIVO_INDICE_PREDICOES
    if not caminho.is_file():
        raise FileNotFoundError(f"índice de predições ausente em {caminho}")
    with caminho.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        if tuple(leitor.fieldnames or ()) != COLUNAS_PREDICOES:
            raise ValueError(
                f"{caminho}: colunas {leitor.fieldnames} diferem do contrato {list(COLUNAS_PREDICOES)}"
            )
        linhas = list(leitor)
    fora = sorted({l["split"] for l in linhas} - {SPLIT_AVALIADO})
    if fora:
        raise ValueError(f"{caminho}: linhas de split {fora}; só {SPLIT_AVALIADO!r} é avaliado aqui")
    return linhas


def _ler_metadados_predicoes(raiz_predicoes: Path) -> dict[str, Any]:
    caminho = raiz_predicoes / ARQUIVO_METADADOS_PREDICOES
    if not caminho.is_file():
        raise FileNotFoundError(f"metadados de predições ausentes em {caminho}")
    metadados = json.loads(caminho.read_text(encoding="utf-8"))
    if metadados.get("split") != SPLIT_AVALIADO:
        raise ValueError(
            f"{caminho}: split {metadados.get('split')!r}; só {SPLIT_AVALIADO!r} é avaliado aqui"
        )
    return metadados


def descrever_decisao(metadados: dict[str, Any]) -> dict[str, Any]:
    """Como o modelo binarizou, lido do `predicoes.json` (contrato do 04-03).

    `.get` com default, nunca acesso direto: a **ausência** de
    `metodo_de_decisao`/`limiar_calibrado` significa limiar calibrado (U-Net,
    artefato legado); o nnU-Net grava `limiar: null` com `argmax`. Limiar
    declarado e nulo é o estado de um treino interrompido antes da calibração:
    falha fechada.
    """
    metodo = metadados.get("metodo_de_decisao", "limiar")
    calibrado = bool(metadados.get("limiar_calibrado", True))
    limiar = metadados.get("limiar")
    if metodo == "limiar" and limiar is None:
        raise ValueError(
            "predicoes.json declara decisão por limiar com limiar nulo: é o estado "
            "de um checkpoint sem calibração, e a máscara não é comparável"
        )
    return {
        "metodo_de_decisao": str(metodo),
        "limiar": None if limiar is None else float(limiar),
        "limiar_calibrado": calibrado,
    }


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def _carregar_mascara(caminho: Path) -> np.ndarray:
    if not caminho.is_file():
        raise FileNotFoundError(f"máscara ausente: {caminho}")
    mascara = np.load(caminho)
    if mascara.ndim != 2:
        raise ValueError(f"{caminho}: máscara deve ser 2D; recebido shape {mascara.shape}")
    return mascara


# --------------------------------------------------------------------------
# Populações
# --------------------------------------------------------------------------


def separar_populacoes(registros: Sequence[RegistroSplit]) -> dict[str, list[int]]:
    """Índices de cada população do protocolo, pela coluna `classe` (D-35).

    `alvo_trilha_b` não é consultado: é `true` também na `Ischemia` anotada.
    """
    return {
        nome: [i for i, r in enumerate(registros) if r.classe == classe]
        for nome, classe in POPULACOES.items()
    }


def _exigir_populacoes(registros: Sequence[RegistroSplit], populacoes: dict[str, list[int]]) -> None:
    for nome, indices in populacoes.items():
        if not indices:
            raise ValueError(f"população {nome!r} ({POPULACOES[nome]}) vazia no teste")
    sem_lesao = [registros[i].id for i in populacoes["positivas"] if registros[i].area_px == 0]
    if sem_lesao:
        raise ValueError(f"positivas sem lesão anotada (area_px == 0): {sem_lesao[:10]}")
    com_lesao = [registros[i].id for i in populacoes["negativas"] if registros[i].area_px != 0]
    if com_lesao:
        raise ValueError(f"negativas com lesão anotada (area_px != 0): {com_lesao[:10]}")


# --------------------------------------------------------------------------
# ICs
# --------------------------------------------------------------------------


def ic_dice_agregado(
    preditas: Sequence[np.ndarray],
    referencias: Sequence[np.ndarray],
    *,
    semente: int,
    n_reamostragens: int,
) -> bootstrap.ResultadoIC:
    """IC do Dice agregado, com o par numerador/denominador de `metricas`.

    A estimativa pontual é, por construção, a de `metricas.dice_agregado` —
    os dois partem de `metricas.componentes_do_dice`.
    """
    pares = [metricas.componentes_do_dice(p, r) for p, r in zip(preditas, referencias, strict=True)]
    return bootstrap.ic_de_razao(
        [n for n, _ in pares], [d for _, d in pares],
        semente=semente, n_reamostragens=n_reamostragens,
    )


@dataclass(frozen=True)
class _Unidades:
    """Pseudo-paciente e classe do grupo de cada imagem de uma população (D-79, D-74).

    `grupos[k]` e `classes[k]` descrevem a k-ésima imagem da MESMA sequência que o
    vetor de valores da métrica: alinhar errado é cercar o número de uma imagem
    com o grupo de outra, sem nenhum erro visível.
    """

    grupos: tuple[str, ...]
    classes: tuple[str, ...]

    def subconjunto(self, posicoes: Sequence[int]) -> _Unidades:
        return _Unidades(
            tuple(self.grupos[k] for k in posicoes), tuple(self.classes[k] for k in posicoes)
        )


@dataclass(frozen=True)
class _UnidadesPorPopulacao:
    positivas: _Unidades
    negativas: _Unidades
    descritiva_isquemia: _Unidades


def _unidades_por_populacao(
    registros: Sequence[RegistroSplit],
    populacoes: dict[str, list[int]],
    mapa: dict[tuple[str, str], tuple[str, str]],
) -> _UnidadesPorPopulacao:
    """Unidades de cada população, na ordem de `populacoes` (a dos valores por imagem).

    Imagem sem pseudo-paciente levanta `ValueError` citando `(grupo, id)`: nunca
    um grupo unitário implícito (T-06.1-48).
    """

    def de(nome: str) -> _Unidades:
        grupos, classes = unidades_das_imagens(
            [(registros[i].grupo, registros[i].id) for i in populacoes[nome]], mapa
        )
        return _Unidades(tuple(grupos), tuple(classes))

    return _UnidadesPorPopulacao(
        positivas=de("positivas"),
        negativas=de("negativas"),
        descritiva_isquemia=de("descritiva_isquemia"),
    )


def _ic_medio(
    valores: Sequence[float], *, semente: int, n_reamostragens: int, unidades: _Unidades | None
) -> bootstrap.ResultadoIC:
    """IC da média por imagem (`unidades=None`, D-67) ou por pseudo-paciente (D-79)."""
    if unidades is None:
        return bootstrap.ic_percentil(valores, semente=semente, n_reamostragens=n_reamostragens)
    return bootstrap.ic_percentil(
        valores, semente=semente, n_reamostragens=n_reamostragens,
        grupos=unidades.grupos, estratificar_por=unidades.classes,
    )


def _ic_pareado(
    a: Sequence[float], b: Sequence[float], *, semente: int, n_reamostragens: int,
    unidades: _Unidades | None,
) -> bootstrap.ResultadoIC:
    if unidades is None:
        return bootstrap.ic_percentil_pareado(a, b, semente=semente, n_reamostragens=n_reamostragens)
    return bootstrap.ic_percentil_pareado(
        a, b, semente=semente, n_reamostragens=n_reamostragens,
        grupos=unidades.grupos, estratificar_por=unidades.classes,
    )


def _ic_razao(
    numeradores: Sequence[float], denominadores: Sequence[float], *, semente: int,
    n_reamostragens: int, unidades: _Unidades | None,
) -> bootstrap.ResultadoIC:
    if unidades is None:
        return bootstrap.ic_de_razao(
            numeradores, denominadores, semente=semente, n_reamostragens=n_reamostragens
        )
    return bootstrap.ic_de_razao(
        numeradores, denominadores, semente=semente, n_reamostragens=n_reamostragens,
        grupos=unidades.grupos, estratificar_por=unidades.classes,
    )


def _ic_diferenca_de_razoes(
    componentes_a: Sequence[tuple[int, int]],
    componentes_b: Sequence[tuple[int, int]],
    *,
    semente: int,
    n_reamostragens: int,
    unidades: _Unidades | None = None,
) -> bootstrap.ResultadoIC:
    """IC pareado da diferença de Dices agregados (b − a), D-66.

    `ic_percentil_pareado` serve a diferenças de **médias**; o Dice agregado é
    razão de somas. `ic_de_metrica` sobre os índices das imagens aplica o mesmo
    vetor de índices aos dois modelos (o mesmo sorteio `(B, n)` da forma
    pareada) e recalcula as duas razões em cada réplica. Com `unidades`, o que se
    sorteia são pseudo-pacientes (D-79) e a réplica é a união dos seus membros.
    """
    num_a = np.array([n for n, _ in componentes_a], dtype=np.float64)
    den_a = np.array([d for _, d in componentes_a], dtype=np.float64)
    num_b = np.array([n for n, _ in componentes_b], dtype=np.float64)
    den_b = np.array([d for _, d in componentes_b], dtype=np.float64)

    def diferenca(indices: np.ndarray) -> float:
        soma_a, soma_b = den_a[indices].sum(), den_b[indices].sum()
        if soma_a == 0 or soma_b == 0:
            raise ZeroDivisionError("réplica sem predição nem referência")
        return float(num_b[indices].sum() / soma_b - num_a[indices].sum() / soma_a)

    if unidades is None:
        return bootstrap.ic_de_metrica(
            np.arange(num_a.size), diferenca, semente=semente, n_reamostragens=n_reamostragens
        )
    return bootstrap.ic_de_metrica(
        np.arange(num_a.size), diferenca, semente=semente, n_reamostragens=n_reamostragens,
        grupos=unidades.grupos, estratificar_por=unidades.classes,
    )


def _entrada(populacao: str, ic: bootstrap.ResultadoIC, **extras: Any) -> dict[str, Any]:
    return {"populacao": populacao, **extras, "ic": ic.como_dicionario()}


def _entrada_distancia(
    populacao: str, ic: bootstrap.ResultadoIC, *, n_avaliado: int, n_excluido: int, **extras: Any
) -> dict[str, Any]:
    """Entrada de HD95/ASSD: impossível de construir sem os dois N (D-65)."""
    for nome, valor in (("n_avaliado", n_avaliado), ("n_excluido", n_excluido)):
        if not isinstance(valor, int) or isinstance(valor, bool) or valor < 0:
            raise ValueError(f"distância sem {nome} válido: recebido {valor!r}")
    return _entrada(populacao, ic, n_avaliado=n_avaliado, n_excluido=n_excluido, **extras)


def _exigir_n_grupos(no: Any, caminho: str) -> None:
    """Toda entrada com `ic` dentro do bloco por pseudo-paciente traz `n_grupos` inteiro."""
    if not isinstance(no, dict):
        return
    if isinstance(no.get("ic"), dict) and not isinstance(no["ic"].get("n_grupos"), int):
        raise ValueError(f"{caminho}: IC por pseudo-paciente sem n_grupos (D-79)")
    for chave, valor in no.items():
        _exigir_n_grupos(valor, f"{caminho}/{chave}")


def validar_esquema(resultados: dict[str, Any]) -> None:
    """Recusa resultados com HD95/ASSD sem `n_avaliado`/`n_excluido` (T-05-09).

    O bloco opcional `sensibilidade_por_pseudo_paciente` (D-79) também é conferido:
    declara a unidade `pseudo_paciente` (nunca `imagem`) e cada IC traz `n_grupos`.
    Sem o bloco, nada muda: `VERSAO_ESQUEMA` continua 1.
    """

    def visitar(no: Any, caminho: str) -> None:
        if not isinstance(no, dict):
            return
        for chave, valor in no.items():
            if chave == CHAVE_SENSIBILIDADE and isinstance(valor, dict):
                if valor.get("unidade_de_reamostragem") != bootstrap.UNIDADE_DE_REAMOSTRAGEM_GRUPO:
                    raise ValueError(
                        f"{caminho}/{chave}: unidade_de_reamostragem deve ser "
                        f"{bootstrap.UNIDADE_DE_REAMOSTRAGEM_GRUPO!r}; recebido "
                        f"{valor.get('unidade_de_reamostragem')!r}"
                    )
                _exigir_n_grupos(valor, f"{caminho}/{chave}")
            if chave.startswith(("hd95", "assd")) and isinstance(valor, dict):
                for campo in ("n_avaliado", "n_excluido"):
                    if not isinstance(valor.get(campo), int):
                        raise ValueError(
                            f"{caminho}/{chave}: métrica de distância sem {campo} (D-65)"
                        )
            visitar(valor, f"{caminho}/{chave}")

    visitar(resultados, "")


# --------------------------------------------------------------------------
# Avaliação
# --------------------------------------------------------------------------


@dataclass
class _PorModelo:
    """Valores por imagem de um modelo, alinhados às populações."""

    dice: list[float]
    componentes: list[tuple[int, int]]
    erro_area: list[float]
    fp_negativas: list[float]
    area_negativas: list[float]
    fp_isquemia: list[float]
    area_isquemia: list[float]
    distancias: distancias.ResultadoDistancia


def _valores_do_modelo(
    pares: Sequence[Par],
    populacoes: dict[str, list[int]],
    preditas: dict[int, np.ndarray],
    referencias: dict[int, np.ndarray],
    areas: dict[int, int],
    falsos_positivos: dict[int, float],
) -> _PorModelo:
    positivas = populacoes["positivas"]
    preds_pos = [preditas[i] for i in positivas]
    refs_pos = [referencias[i] for i in positivas]
    spacings = [
        (pares[i].registro.spacing_efetivo_linha, pares[i].registro.spacing_efetivo_coluna)
        for i in positivas
    ]

    def fp(indices: list[int]) -> list[float]:
        return [falsos_positivos[i] for i in indices]

    return _PorModelo(
        dice=[metricas.dice_binario(p, r, vazio_vazio=VAZIO_VAZIO) for p, r in zip(preds_pos, refs_pos)],
        componentes=[metricas.componentes_do_dice(p, r) for p, r in zip(preds_pos, refs_pos)],
        erro_area=[
            metricas.erro_de_area_mm2(p, r, spacing_linha=sl, spacing_coluna=sc)
            for p, r, (sl, sc) in zip(preds_pos, refs_pos, spacings)
        ],
        fp_negativas=fp(populacoes["negativas"]),
        area_negativas=[float(areas[i]) for i in populacoes["negativas"]],
        fp_isquemia=fp(populacoes["descritiva_isquemia"]),
        area_isquemia=[float(areas[i]) for i in populacoes["descritiva_isquemia"]],
        distancias=distancias.agregar_distancias(preds_pos, refs_pos, spacings),
    )


def _carregar_modelo(
    pares: Sequence[Par],
    raiz_predicoes: Path,
    lado: str,
    populacoes: dict[str, list[int]],
) -> tuple[dict[int, np.ndarray], dict[int, int], dict[int, float]]:
    """Máscaras das positivas; área e indicador de FP de todas as imagens.

    Só as positivas ficam em memória inteiras; das outras bastam a área e o
    indicador de FP, calculados na leitura. A área
    lida da máscara tem de bater com `area_predita_px` do índice — senão o
    índice descreve outra máscara.
    """
    raiz_execucao = raiz_predicoes.parent.parent
    positivas = set(populacoes["positivas"])
    preditas: dict[int, np.ndarray] = {}
    areas: dict[int, int] = {}
    falsos_positivos: dict[int, float] = {}
    for i, par in enumerate(pares):
        linha = par.linha_a if lado == "a" else par.linha_b
        mascara = _carregar_mascara(raiz_execucao / linha["caminho_predicao"])
        area = metricas.area_predita_px(mascara)
        if area != int(linha["area_predita_px"]):
            raise ValueError(
                f"{linha['caminho_predicao']}: area_predita_px do índice "
                f"({linha['area_predita_px']}) difere da máscara ({area})"
            )
        areas[i] = area
        # A função da métrica aplicada a uma imagem: 0,0 ou 1,0, e a média
        # destes valores sobre a população é `taxa_falso_positivo` dela.
        falsos_positivos[i] = metricas.taxa_falso_positivo([mascara])
        if i in positivas:
            preditas[i] = mascara
    return preditas, areas, falsos_positivos


def _metricas_do_modelo(
    v: _PorModelo,
    *,
    semente: int,
    n_reamostragens: int,
    unidades: _UnidadesPorPopulacao | None = None,
) -> tuple[dict, dict]:
    """ICs de um modelo: por imagem (`unidades=None`, o IC principal) ou por pseudo-paciente.

    Com `unidades`, cada métrica usa os grupos da SUA população: as positivas no
    Dice e no erro de área, as negativas na FP e na área predita, as isquemias nas
    descritivas e, em HD95/ASSD, só as positivas em que a distância existe
    (`indices_avaliados`, D-65).
    """
    d = v.distancias
    n_pos = len(v.dice)
    pos = None if unidades is None else unidades.positivas
    neg = None if unidades is None else unidades.negativas
    isq = None if unidades is None else unidades.descritiva_isquemia
    dist = None if unidades is None else unidades.positivas.subconjunto(d.indices_avaliados)

    def ic(valores: Sequence[float], u: _Unidades | None) -> bootstrap.ResultadoIC:
        return _ic_medio(valores, semente=semente, n_reamostragens=n_reamostragens, unidades=u)

    principais = {
        "dice_medio_por_imagem": _entrada(CLASSE_POSITIVA, ic(v.dice, pos)),
        "dice_agregado": _entrada(
            CLASSE_POSITIVA,
            _ic_razao(
                [n for n, _ in v.componentes], [x for _, x in v.componentes],
                semente=semente, n_reamostragens=n_reamostragens, unidades=pos,
            ),
        ),
        "taxa_falso_positivo": _entrada(CLASSE_NEGATIVA, ic(v.fp_negativas, neg)),
        "area_media_predita_px": _entrada(CLASSE_NEGATIVA, ic(v.area_negativas, neg)),
        "erro_de_area_mm2_medio": _entrada(CLASSE_POSITIVA, ic(v.erro_area, pos)),
        "erro_absoluto_de_area_mm2_medio": _entrada(
            CLASSE_POSITIVA, ic([abs(x) for x in v.erro_area], pos)
        ),
        "hd95_mm": _entrada_distancia(
            CLASSE_POSITIVA, ic(d.hd95_por_imagem, dist),
            n_avaliado=d.n_avaliado, n_excluido=d.n_excluido, n_populacao=n_pos,
        ),
        "assd_mm": _entrada_distancia(
            CLASSE_POSITIVA, ic(d.assd_por_imagem, dist),
            n_avaliado=d.n_avaliado, n_excluido=d.n_excluido, n_populacao=n_pos,
        ),
    }
    descritivas = {
        "nota": (
            "D-68: linha DESCRITIVA. A taxa de FP da AVAL-02 é sobre as Normal; "
            "aqui, a fração das Ischemia com >= 1 pixel predito como hemorragia"
        ),
        "taxa_falso_positivo": _entrada(CLASSE_DESCRITIVA, ic(v.fp_isquemia, isq)),
        "area_media_predita_px": _entrada(CLASSE_DESCRITIVA, ic(v.area_isquemia, isq)),
    }
    return principais, descritivas


def _comparacao(
    va: _PorModelo,
    vb: _PorModelo,
    *,
    semente: int,
    n_reamostragens: int,
    unidades: _UnidadesPorPopulacao | None = None,
) -> dict:
    """Diferenças pareadas b − a, por imagem (`unidades=None`) ou por pseudo-paciente.

    O alinhamento por `comuns` vale para os dois: as unidades da distância
    pareada são as das positivas em `comuns`, na mesma ordem dos valores.
    """
    pos = None if unidades is None else unidades.positivas
    neg = None if unidades is None else unidades.negativas

    def pareado(a: Sequence[float], b: Sequence[float], u: _Unidades | None) -> bootstrap.ResultadoIC:
        return _ic_pareado(a, b, semente=semente, n_reamostragens=n_reamostragens, unidades=u)

    n_pos = len(va.dice)
    da, db = va.distancias, vb.distancias
    comuns = sorted(set(da.indices_avaliados) & set(db.indices_avaliados))
    if not comuns:
        raise ValueError("nenhuma positiva avaliável pelos dois modelos: sem IC pareado de distância")
    posicao_a = {indice: k for k, indice in enumerate(da.indices_avaliados)}
    posicao_b = {indice: k for k, indice in enumerate(db.indices_avaliados)}

    def alinhar(campo: str) -> tuple[list[float], list[float]]:
        valores_a = getattr(da, campo)
        valores_b = getattr(db, campo)
        return [valores_a[posicao_a[i]] for i in comuns], [valores_b[posicao_b[i]] for i in comuns]

    def distancia(campo: str) -> dict:
        a, b = alinhar(campo)
        return _entrada_distancia(
            CLASSE_POSITIVA, pareado(a, b, None if pos is None else pos.subconjunto(comuns)),
            n_avaliado=len(comuns), n_excluido=n_pos - len(comuns), n_populacao=n_pos,
            n_avaliado_a=da.n_avaliado, n_avaliado_b=db.n_avaliado, n_pareado=len(comuns),
        )

    return {
        "dice_medio_por_imagem": _entrada(CLASSE_POSITIVA, pareado(va.dice, vb.dice, pos)),
        "dice_agregado": _entrada(
            CLASSE_POSITIVA,
            _ic_diferenca_de_razoes(
                va.componentes, vb.componentes, semente=semente, n_reamostragens=n_reamostragens,
                unidades=pos,
            ),
        ),
        "taxa_falso_positivo": _entrada(
            CLASSE_NEGATIVA, pareado(va.fp_negativas, vb.fp_negativas, neg)
        ),
        "area_media_predita_px": _entrada(
            CLASSE_NEGATIVA, pareado(va.area_negativas, vb.area_negativas, neg)
        ),
        "erro_de_area_mm2_medio": _entrada(CLASSE_POSITIVA, pareado(va.erro_area, vb.erro_area, pos)),
        "erro_absoluto_de_area_mm2_medio": _entrada(
            CLASSE_POSITIVA,
            pareado([abs(x) for x in va.erro_area], [abs(x) for x in vb.erro_area], pos),
        ),
        "hd95_mm": distancia("hd95_por_imagem"),
        "assd_mm": distancia("assd_por_imagem"),
    }


def _tem_sensibilidade(resultados: dict[str, Any]) -> bool:
    return any(CHAVE_SENSIBILIDADE in modelo for modelo in resultados["modelos"].values())


def _linhas_csv(resultados: dict[str, Any]) -> list[dict[str, Any]]:
    """Linhas do CSV. Sem o bloco por pseudo-paciente, são exatamente as de antes.

    Com o bloco, TODA linha ganha `unidade` (`imagem` ou `pseudo_paciente`) e
    `n_grupos` (vazio nas linhas por imagem); as linhas por imagem vêm primeiro,
    na mesma ordem e com os mesmos valores do CSV sem o argumento.
    """
    linhas = []
    com_grupos = _tem_sensibilidade(resultados)

    def acrescentar(
        modelo: str, tipo: str, metrica: str, entrada: dict, unidade: str | None = None
    ) -> None:
        ic = entrada["ic"]
        linha = {
            "modelo": modelo,
            "tipo": tipo,
            "metrica": metrica,
            "populacao": entrada["populacao"],
            "estimativa": repr(ic["estimativa"]),
            "ic_inferior": repr(ic["inferior"]),
            "ic_superior": repr(ic["superior"]),
            "n": ic["n"],
            "n_avaliado": entrada.get("n_avaliado", ""),
            "n_excluido": entrada.get("n_excluido", ""),
            "n_reamostragens": ic["n_reamostragens"],
            "n_descartes": ic["n_descartes"],
            "semente": ic["semente"],
        }
        if com_grupos:
            linha["unidade"] = unidade
            linha["n_grupos"] = ic.get("n_grupos", "")
        linhas.append(linha)

    def percorrer(
        modelos: dict[str, Any], comparacao: dict[str, Any], unidade: str | None, bloco: str | None
    ) -> None:
        for rotulo, modelo in modelos.items():
            origem = modelo if bloco is None else modelo[bloco]
            for metrica, entrada in origem["metricas"].items():
                acrescentar(rotulo, "principal", metrica, entrada, unidade)
            for metrica, entrada in origem["descritivas_isquemia"].items():
                if isinstance(entrada, dict):
                    acrescentar(rotulo, "descritiva", metrica, entrada, unidade)
        origem = comparacao if bloco is None else comparacao[bloco]
        for metrica, entrada in origem["metricas"].items():
            acrescentar(comparacao["sentido"], "diferenca_pareada", metrica, entrada, unidade)

    percorrer(
        resultados["modelos"], resultados["comparacao"], bootstrap.UNIDADE_DE_REAMOSTRAGEM, None
    )
    if com_grupos:
        percorrer(
            resultados["modelos"], resultados["comparacao"],
            bootstrap.UNIDADE_DE_REAMOSTRAGEM_GRUPO, CHAVE_SENSIBILIDADE,
        )
    return linhas


COLUNAS_RESULTADOS_CSV = (
    "modelo", "tipo", "metrica", "populacao", "estimativa", "ic_inferior", "ic_superior",
    "n", "n_avaliado", "n_excluido", "n_reamostragens", "n_descartes", "semente",
)
# Só quando há o bloco por pseudo-paciente: o cabeçalho sem o argumento não muda.
COLUNAS_RESULTADOS_CSV_COM_GRUPOS = (*COLUNAS_RESULTADOS_CSV, "unidade", "n_grupos")


def _exigir_resultados_ausentes(destino: Path) -> None:
    """Recusa um destino que já tem `resultados.json` ou `resultados.csv` (não sobrescreve)."""
    ocupados = [
        nome
        for nome in (ARQUIVO_RESULTADOS_JSON, ARQUIVO_RESULTADOS_CSV)
        if (Path(destino) / nome).exists()
    ]
    if ocupados:
        raise ValueError(
            f"o destino {destino} já tem {ocupados}; esta CLI não sobrescreve resultados "
            "(os números do artigo saem daqui, e o v1 fica byte a byte). Use outro "
            "--destino; apagar os arquivos à mão é decisão da pesquisadora."
        )


def _campo_das_predicoes(metadados: dict[str, Any], campo: str, rotulo: str) -> str:
    """Campo de texto obrigatório do `predicoes.json`; ausente ou vazio é erro (falha fechada)."""
    valor = metadados.get(campo)
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(
            f"o predicoes.json de {rotulo} não grava {campo!r} (recebido {valor!r}); sem "
            "ele não há como provar de que modelo e de que split vêm as predições "
            "(D-91, D-92)."
        )
    return valor


def _reservar_leituras(
    raiz_registro: Path,
    *,
    caminho_split: Path,
    destino: Path,
    repositorio: Path,
    commit: str,
    lados: Sequence[tuple[str, Path, dict[str, Any]]],
) -> dict[str, str]:
    """Guarda D-92 e reserva do registro (D-80) para os dois lados; devolve rótulo -> reserva.

    `lados` é `(rótulo, diretório das predições, metadados)`. A ordem é parte do
    contrato e acontece TODA antes de `carregar_split_de_avaliacao`: guarda do
    split dos dois lados, sha256 dos dois checkpoints, consulta das duas chaves e
    só então as duas reservas — uma recusa de um lado não pode deixar a reserva
    do outro órfã.
    """
    for rotulo, _raiz, metadados in lados:
        exigir_checkpoint_treinado_neste_split(
            caminho_split_config=caminho_split,
            caminho_split_checkpoint=_campo_das_predicoes(metadados, "caminho_split_interno", rotulo),
            repositorio=repositorio,
            descricao=f"predições de {rotulo}",
        )

    sha256_split = sha256_de_arquivo(caminho_split)
    checkpoints: dict[str, str] = {}
    for rotulo, _raiz, metadados in lados:
        caminho_checkpoint = Path(_campo_das_predicoes(metadados, "checkpoint", rotulo))
        if not caminho_checkpoint.is_file():
            raise FileNotFoundError(
                f"checkpoint de {rotulo} ausente em {caminho_checkpoint}: o registro "
                "identifica o modelo pelo sha256 do .pth que gerou as predições."
            )
        checkpoints[rotulo] = sha256_de_arquivo(caminho_checkpoint)
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError(
            "os dois lados vêm do mesmo checkpoint: as duas chaves do registro seriam "
            f"iguais e a segunda reserva recusaria a primeira; recebido {sorted(checkpoints)}."
        )

    for rotulo, sha256_checkpoint in checkpoints.items():
        anterior = consultar_leitura(
            raiz_registro,
            sha256_split=sha256_split,
            split=SPLIT_AVALIADO,
            sha256_checkpoint=sha256_checkpoint,
            etapa=ETAPA_REGISTRO,
        )
        if anterior is not None:
            reserva = Path(raiz_registro) / chave_de_leitura(
                sha256_split=sha256_split,
                split=SPLIT_AVALIADO,
                sha256_checkpoint=sha256_checkpoint,
                etapa=ETAPA_REGISTRO,
            )
            resumo = {c: anterior[c] for c in ("destino", "instante", "origem") if c in anterior}
            raise LeituraJaRegistrada(
                f"o split {SPLIT_AVALIADO!r} já foi lido pelo checkpoint de {rotulo} na "
                f"etapa {ETAPA_REGISTRO!r}: reserva existente em {reserva} ({resumo}). "
                "Nenhuma reserva nova foi criada. Não há opção de forçar: reabrir a "
                "leitura é apagar esse arquivo à mão, ato deliberado da pesquisadora."
            )

    reservas: dict[str, str] = {}
    for rotulo, raiz, _metadados in lados:
        reservas[rotulo] = str(
            reservar_leitura(
                raiz_registro,
                caminho_split=caminho_split,
                split=SPLIT_AVALIADO,
                sha256_checkpoint=checkpoints[rotulo],
                etapa=ETAPA_REGISTRO,
                contexto={
                    "destino": str(destino),
                    "rotulo": rotulo,
                    "predicoes": str(raiz),
                    "commit_git": commit,
                },
            )
        )
    return reservas


def _gravar(destino: Path, resultados: dict[str, Any]) -> None:
    """Grava os dois arquivos; quem chama já garantiu que o destino não os tem."""
    validar_esquema(resultados)
    destino.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(resultados, ensure_ascii=False, indent=2) + "\n"
    with (destino / ARQUIVO_RESULTADOS_JSON).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)
    with (destino / ARQUIVO_RESULTADOS_CSV).open("w", encoding="utf-8", newline="") as fh:
        colunas = (
            COLUNAS_RESULTADOS_CSV_COM_GRUPOS if _tem_sensibilidade(resultados) else COLUNAS_RESULTADOS_CSV
        )
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(_linhas_csv(resultados))


def _descrever_predicoes(raiz: Path, metadados: dict[str, Any]) -> dict[str, Any]:
    return {
        "diretorio": str(raiz),
        "sha256_predicoes_csv": _sha256(raiz / ARQUIVO_INDICE_PREDICOES),
        "sha256_predicoes_json": _sha256(raiz / ARQUIVO_METADADOS_PREDICOES),
        "decisao": descrever_decisao(metadados),
        "metadados": metadados,
    }


def avaliar(
    predicoes_a: Path,
    predicoes_b: Path,
    *,
    rotulo_a: str,
    rotulo_b: str,
    caminho_split: Path,
    raiz_cache: Path,
    destino: Path,
    raiz_registro: Path,
    semente: int = bootstrap.SEMENTE_PADRAO,
    n_reamostragens: int = bootstrap.N_REAMOSTRAGENS,
    repositorio: Path = RAIZ_REPOSITORIO,
    caminho_pseudo_pacientes: Path | None = None,
) -> dict[str, Any]:
    """Avalia os dois modelos no teste e grava `resultados.json`/`resultados.csv`.

    `predicoes_a`/`predicoes_b` são os diretórios `predicoes/teste/` de cada
    modelo. Devolve o dicionário gravado. `repositorio` é parâmetro para que os
    testes apontem para um repositório git temporário; `raiz_registro` é
    obrigatório e sem padrão (quem chama diz onde mora o registro global).

    Com `caminho_pseudo_pacientes` (o `pseudo_pacientes.csv` do split v2), cada
    modelo e a comparação ganham o bloco `sensibilidade_por_pseudo_paciente`: o
    IC que reamostra pseudo-pacientes, estratificado pela classe do grupo (D-79).
    O bloco principal é o mesmo com e sem o argumento (IC por imagem, D-67).

    A ordem é contrato (D-80, D-92): rótulos, destino sem resultados, metadados
    das predições, cobertura dos pseudo-pacientes, guarda do split, reserva dos
    dois checkpoints e só então `carregar_split_de_avaliacao`. Recusa antes da
    reserva não a consome — inclusive a de uma imagem sem pseudo-paciente, que
    se confere contra o índice das predições antes de gastar a leitura do teste.
    """
    if rotulo_a == rotulo_b:
        raise ValueError(f"os rótulos dos dois modelos devem diferir; recebido {rotulo_a!r} duas vezes")
    predicoes_a, predicoes_b = Path(predicoes_a).absolute(), Path(predicoes_b).absolute()
    caminho_split, raiz_cache = Path(caminho_split).absolute(), Path(raiz_cache).absolute()
    destino = Path(destino)
    _exigir_resultados_ausentes(destino)

    metadados_a = _ler_metadados_predicoes(predicoes_a)
    metadados_b = _ler_metadados_predicoes(predicoes_b)
    descricao_a = _descrever_predicoes(predicoes_a, metadados_a)
    descricao_b = _descrever_predicoes(predicoes_b, metadados_b)

    mapa_pseudo: dict[tuple[str, str], tuple[str, str]] | None = None
    if caminho_pseudo_pacientes is not None:
        caminho_pseudo_pacientes = Path(caminho_pseudo_pacientes).absolute()
        mapa_pseudo = ler_pseudo_pacientes(caminho_pseudo_pacientes, SPLIT_AVALIADO)
        for raiz_predicoes in (predicoes_a, predicoes_b):
            unidades_das_imagens(
                [_chave(linha) for linha in _ler_indice_predicoes(raiz_predicoes)], mapa_pseudo
            )

    git = commit_git(Path(repositorio))
    reservas = _reservar_leituras(
        raiz_registro,
        caminho_split=caminho_split,
        destino=destino,
        repositorio=Path(repositorio),
        commit=git["commit"],
        lados=(
            (rotulo_a, predicoes_a, metadados_a),
            (rotulo_b, predicoes_b, metadados_b),
        ),
    )

    registros_teste = carregar_split_de_avaliacao(caminho_split, SPLIT_AVALIADO)
    pares = parear_por_grupo_id(
        _ler_indice_predicoes(predicoes_a), _ler_indice_predicoes(predicoes_b), registros_teste
    )
    registros = [p.registro for p in pares]
    populacoes = separar_populacoes(registros)
    _exigir_populacoes(registros, populacoes)

    # Referências: as positivas inteiras (Dice, área, distância); das outras só
    # a forma, para a contagem da região válida.
    referencias: dict[int, np.ndarray] = {}
    positivas = set(populacoes["positivas"])
    regiao_menor: dict[str, int] = {classe: 0 for classe in POPULACOES.values()}
    for i, registro in enumerate(registros):
        referencia = _carregar_mascara(raiz_cache / registro.caminho_mascara)
        if i in positivas:
            referencias[i] = referencia
        if registro.linhas_validas < referencia.shape[0] or registro.colunas_validas < referencia.shape[1]:
            regiao_menor[registro.classe] = regiao_menor.get(registro.classe, 0) + 1

    valores = {}
    for lado, raiz in (("a", predicoes_a), ("b", predicoes_b)):
        preditas, areas, falsos_positivos = _carregar_modelo(pares, raiz, lado, populacoes)
        valores[lado] = _valores_do_modelo(
            pares, populacoes, preditas, referencias, areas, falsos_positivos
        )
        del preditas

    # Autoritativo: as unidades das imagens do split lido, na ordem das populações.
    unidades = (
        None if mapa_pseudo is None else _unidades_por_populacao(registros, populacoes, mapa_pseudo)
    )
    cabecalho_sensibilidade = {
        "unidade_de_reamostragem": bootstrap.UNIDADE_DE_REAMOSTRAGEM_GRUPO,
        "estratificado_por": ESTRATO_DA_SENSIBILIDADE,
        "nota": NOTA_SENSIBILIDADE,
    }

    modelos = {}
    for lado, rotulo, descricao in (("a", rotulo_a, descricao_a), ("b", rotulo_b, descricao_b)):
        principais, descritivas = _metricas_do_modelo(
            valores[lado], semente=semente, n_reamostragens=n_reamostragens
        )
        modelos[rotulo] = {
            "predicoes": descricao,
            "metricas": principais,
            "descritivas_isquemia": descritivas,
        }
        if unidades is not None:
            principais_g, descritivas_g = _metricas_do_modelo(
                valores[lado], semente=semente, n_reamostragens=n_reamostragens, unidades=unidades
            )
            modelos[rotulo][CHAVE_SENSIBILIDADE] = {
                **cabecalho_sensibilidade,
                "metricas": principais_g,
                "descritivas_isquemia": descritivas_g,
            }
    comparacao = {
        "sentido": f"{rotulo_b} − {rotulo_a}",
        "metricas": _comparacao(
            valores["a"], valores["b"], semente=semente, n_reamostragens=n_reamostragens
        ),
    }
    if unidades is not None:
        comparacao[CHAVE_SENSIBILIDADE] = {
            **cabecalho_sensibilidade,
            "metricas": _comparacao(
                valores["a"], valores["b"], semente=semente, n_reamostragens=n_reamostragens,
                unidades=unidades,
            ),
        }

    estado = estado_da_arvore(Path(repositorio))
    resultados: dict[str, Any] = {
        "versao_esquema": VERSAO_ESQUEMA,
        "split": SPLIT_AVALIADO,
        "n_imagens": len(pares),
        "composicao": {classe: len(populacoes[nome]) for nome, classe in POPULACOES.items()},
        "populacoes": dict(POPULACOES),
        "vazio_vazio": VAZIO_VAZIO,
        "regiao_valida": {
            "mascara_aplicada": False,
            "decisao": "D-70",
            "n_menor_que_a_matriz": sum(regiao_menor.values()),
            "por_classe": {classe: regiao_menor[classe] for classe in POPULACOES.values()},
        },
        "bootstrap": {
            "n_reamostragens": int(n_reamostragens),
            "nivel_confianca": bootstrap.NIVEL_CONFIANCA,
            "metodo": bootstrap.METODO,
            "unidade_de_reamostragem": bootstrap.UNIDADE_DE_REAMOSTRAGEM,
            "semente": int(semente),
        },
        "convencoes": dict(CONVENCOES),
        "modelos": modelos,
        "comparacao": comparacao,
        "proveniencia": {
            "caminho_split": str(caminho_split),
            "sha256_split": _sha256(caminho_split),
            "raiz_cache": str(raiz_cache),
            "commit_git": git["commit"],
            "arvore_suja": bool(estado["arvore_suja"]),
            # D-80: onde a leitura de cada modelo foi reservada (rótulo -> arquivo).
            "reservas_leitura": reservas,
        },
    }
    if caminho_pseudo_pacientes is not None:
        # D-79: de onde saíram os grupos do bloco de sensibilidade (congelado no 06.1-11).
        resultados["proveniencia"]["pseudo_pacientes"] = {
            "caminho": str(caminho_pseudo_pacientes),
            "sha256": sha256_do_csv(caminho_pseudo_pacientes),
            "split": SPLIT_AVALIADO,
        }
    _gravar(destino, resultados)
    return resultados


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Avalia U-Net e nnU-Net sobre as máscaras do teste congelado e grava "
            "resultados.json/resultados.csv (AVAL-01 a AVAL-04)."
        )
    )
    parser.add_argument("--predicoes-a", required=True, help="diretório predicoes/teste/ do modelo a")
    parser.add_argument("--predicoes-b", required=True, help="diretório predicoes/teste/ do modelo b")
    parser.add_argument("--rotulo-a", default="U-Net", help="nome do modelo a no relatório")
    parser.add_argument("--rotulo-b", default="nnU-Net", help="nome do modelo b no relatório")
    parser.add_argument(
        "--config", required=True,
        help=(
            "YAML do experimento (obrigatório, sem padrão: D-92): dá o CSV de split, "
            "a raiz do cache das referências e a raiz do registro de leituras"
        ),
    )
    parser.add_argument(
        "--destino", default=DESTINO_PADRAO,
        help="pasta de resultados.json/.csv; um destino que já os tem é recusado (não sobrescreve)",
    )
    parser.add_argument(
        "--pseudo-pacientes", default=None,
        help=(
            "pseudo_pacientes.csv do split v2 (02-dados/splits/v2/pseudo_pacientes.csv): "
            "acrescenta o IC por pseudo-paciente (sensibilidade, D-79) ao lado do IC por "
            "imagem, que não muda (D-67). Sem ele, a saída é a de antes."
        ),
    )
    parser.add_argument("--semente", type=int, default=bootstrap.SEMENTE_PADRAO)
    parser.add_argument("--n-reamostragens", type=int, default=bootstrap.N_REAMOSTRAGENS)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="CHAVE=VALOR",
        help="override de configuração, repetível. Chave inexistente é erro.",
    )
    return parser


def _resolver_caminho(valor: str) -> Path:
    """Relativo resolvido contra o REPOSITÓRIO, nunca contra o cwd."""
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)
    config = carregar_configuracao(str(_resolver_caminho(opcoes.config)), opcoes.overrides)
    raiz_saida = resolver_raiz_saida(config.saida.raiz)
    raiz_cache = raiz_do_cache(raiz_saida, config.preprocessamento.versao_cache)
    destino = _resolver_caminho(opcoes.destino)
    avaliar(
        Path(opcoes.predicoes_a),
        Path(opcoes.predicoes_b),
        rotulo_a=opcoes.rotulo_a,
        rotulo_b=opcoes.rotulo_b,
        caminho_split=_resolver_caminho(config.preprocessamento.caminho_split_interno),
        raiz_cache=raiz_cache,
        destino=destino,
        raiz_registro=raiz_do_registro(raiz_saida),
        semente=opcoes.semente,
        n_reamostragens=opcoes.n_reamostragens,
        repositorio=RAIZ_REPOSITORIO,
        caminho_pseudo_pacientes=(
            None if opcoes.pseudo_pacientes is None else _resolver_caminho(opcoes.pseudo_pacientes)
        ),
    )
    print(f"avaliar: resultados gravados em {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
