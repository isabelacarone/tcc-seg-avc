"""Avaliação dos dois modelos da Trilha B no teste congelado (Seção 2.8; AVAL-01 a AVAL-04).

Lê as máscaras do teste que o 05-01 congelou em disco — uma leitura por modelo,
já feita — e as compara com a referência do cache. **Não toca pixel de
imagem**: só máscaras binárias. Por isso, ao contrário de `inferir_teste.py`,
esta CLI é reexecutável de propósito (ver "Escrita", abaixo). Os números do
artigo saem todos daqui (regra P5 do `04-VALIDATION.md`), e a pergunta que eles
respondem é "está na faixa?", não "qual ganhou?".

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/avaliar.py \\
        --predicoes-a <execucao_unet>/predicoes/teste --rotulo-a U-Net \\
        --predicoes-b <execucao_nnunet>/predicoes/teste --rotulo-b nnU-Net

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

Escrita
-------
`resultados.json` e `resultados.csv` são **sobrescritos por inteiro** a cada
execução, nunca mesclados, e o resultado é determinístico pela semente: a
sobrescrita é idempotente. Não há `exigir_predicoes_ausentes` aqui — aquela
trava protege a leitura de pixel do teste, que esta etapa não faz.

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

CONFIGURACAO_PADRAO = "04-experimentos/configuracoes/unet-base.yaml"
DESTINO_PADRAO = "04-experimentos/avaliacao/resultados"

# Derivada da localização deste módulo, nunca do cwd.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

SPLIT_AVALIADO: str = "teste"
ARQUIVO_RESULTADOS_JSON = "resultados.json"
ARQUIVO_RESULTADOS_CSV = "resultados.csv"
VERSAO_ESQUEMA = 1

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


def _ic_diferenca_de_razoes(
    componentes_a: Sequence[tuple[int, int]],
    componentes_b: Sequence[tuple[int, int]],
    *,
    semente: int,
    n_reamostragens: int,
) -> bootstrap.ResultadoIC:
    """IC pareado da diferença de Dices agregados (b − a), D-66.

    `ic_percentil_pareado` serve a diferenças de **médias**; o Dice agregado é
    razão de somas. `ic_de_metrica` sobre os índices das imagens aplica o mesmo
    vetor de índices aos dois modelos (o mesmo sorteio `(B, n)` da forma
    pareada) e recalcula as duas razões em cada réplica.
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

    return bootstrap.ic_de_metrica(
        np.arange(num_a.size), diferenca, semente=semente, n_reamostragens=n_reamostragens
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


def validar_esquema(resultados: dict[str, Any]) -> None:
    """Recusa resultados com HD95/ASSD sem `n_avaliado`/`n_excluido` (T-05-09)."""

    def visitar(no: Any, caminho: str) -> None:
        if not isinstance(no, dict):
            return
        for chave, valor in no.items():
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


def _metricas_do_modelo(v: _PorModelo, *, semente: int, n_reamostragens: int) -> tuple[dict, dict]:
    def ic(valores: Sequence[float]) -> bootstrap.ResultadoIC:
        return bootstrap.ic_percentil(valores, semente=semente, n_reamostragens=n_reamostragens)

    d = v.distancias
    n_pos = len(v.dice)
    principais = {
        "dice_medio_por_imagem": _entrada(CLASSE_POSITIVA, ic(v.dice)),
        "dice_agregado": _entrada(
            CLASSE_POSITIVA,
            bootstrap.ic_de_razao(
                [n for n, _ in v.componentes], [x for _, x in v.componentes],
                semente=semente, n_reamostragens=n_reamostragens,
            ),
        ),
        "taxa_falso_positivo": _entrada(CLASSE_NEGATIVA, ic(v.fp_negativas)),
        "area_media_predita_px": _entrada(CLASSE_NEGATIVA, ic(v.area_negativas)),
        "erro_de_area_mm2_medio": _entrada(CLASSE_POSITIVA, ic(v.erro_area)),
        "erro_absoluto_de_area_mm2_medio": _entrada(
            CLASSE_POSITIVA, ic([abs(x) for x in v.erro_area])
        ),
        "hd95_mm": _entrada_distancia(
            CLASSE_POSITIVA, ic(d.hd95_por_imagem),
            n_avaliado=d.n_avaliado, n_excluido=d.n_excluido, n_populacao=n_pos,
        ),
        "assd_mm": _entrada_distancia(
            CLASSE_POSITIVA, ic(d.assd_por_imagem),
            n_avaliado=d.n_avaliado, n_excluido=d.n_excluido, n_populacao=n_pos,
        ),
    }
    descritivas = {
        "nota": (
            "D-68: linha DESCRITIVA. A taxa de FP da AVAL-02 é sobre as Normal; "
            "aqui, a fração das Ischemia com >= 1 pixel predito como hemorragia"
        ),
        "taxa_falso_positivo": _entrada(CLASSE_DESCRITIVA, ic(v.fp_isquemia)),
        "area_media_predita_px": _entrada(CLASSE_DESCRITIVA, ic(v.area_isquemia)),
    }
    return principais, descritivas


def _comparacao(va: _PorModelo, vb: _PorModelo, *, semente: int, n_reamostragens: int) -> dict:
    def pareado(a: Sequence[float], b: Sequence[float]) -> bootstrap.ResultadoIC:
        return bootstrap.ic_percentil_pareado(a, b, semente=semente, n_reamostragens=n_reamostragens)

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
            CLASSE_POSITIVA, pareado(a, b),
            n_avaliado=len(comuns), n_excluido=n_pos - len(comuns), n_populacao=n_pos,
            n_avaliado_a=da.n_avaliado, n_avaliado_b=db.n_avaliado, n_pareado=len(comuns),
        )

    return {
        "dice_medio_por_imagem": _entrada(CLASSE_POSITIVA, pareado(va.dice, vb.dice)),
        "dice_agregado": _entrada(
            CLASSE_POSITIVA,
            _ic_diferenca_de_razoes(
                va.componentes, vb.componentes, semente=semente, n_reamostragens=n_reamostragens
            ),
        ),
        "taxa_falso_positivo": _entrada(CLASSE_NEGATIVA, pareado(va.fp_negativas, vb.fp_negativas)),
        "area_media_predita_px": _entrada(CLASSE_NEGATIVA, pareado(va.area_negativas, vb.area_negativas)),
        "erro_de_area_mm2_medio": _entrada(CLASSE_POSITIVA, pareado(va.erro_area, vb.erro_area)),
        "erro_absoluto_de_area_mm2_medio": _entrada(
            CLASSE_POSITIVA,
            pareado([abs(x) for x in va.erro_area], [abs(x) for x in vb.erro_area]),
        ),
        "hd95_mm": distancia("hd95_por_imagem"),
        "assd_mm": distancia("assd_por_imagem"),
    }


def _linhas_csv(resultados: dict[str, Any]) -> list[dict[str, Any]]:
    linhas = []

    def acrescentar(modelo: str, tipo: str, metrica: str, entrada: dict) -> None:
        ic = entrada["ic"]
        linhas.append(
            {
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
        )

    for rotulo, modelo in resultados["modelos"].items():
        for metrica, entrada in modelo["metricas"].items():
            acrescentar(rotulo, "principal", metrica, entrada)
        for metrica, entrada in modelo["descritivas_isquemia"].items():
            if isinstance(entrada, dict):
                acrescentar(rotulo, "descritiva", metrica, entrada)
    sentido = resultados["comparacao"]["sentido"]
    for metrica, entrada in resultados["comparacao"]["metricas"].items():
        acrescentar(sentido, "diferenca_pareada", metrica, entrada)
    return linhas


COLUNAS_RESULTADOS_CSV = (
    "modelo", "tipo", "metrica", "populacao", "estimativa", "ic_inferior", "ic_superior",
    "n", "n_avaliado", "n_excluido", "n_reamostragens", "n_descartes", "semente",
)


def _gravar(destino: Path, resultados: dict[str, Any]) -> None:
    """Sobrescreve os dois arquivos por inteiro — nunca mescla com uma execução anterior."""
    validar_esquema(resultados)
    destino.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(resultados, ensure_ascii=False, indent=2) + "\n"
    with (destino / ARQUIVO_RESULTADOS_JSON).open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)
    with (destino / ARQUIVO_RESULTADOS_CSV).open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_RESULTADOS_CSV, lineterminator="\n")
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
    semente: int = bootstrap.SEMENTE_PADRAO,
    n_reamostragens: int = bootstrap.N_REAMOSTRAGENS,
    repositorio: Path = RAIZ_REPOSITORIO,
) -> dict[str, Any]:
    """Avalia os dois modelos no teste e grava `resultados.json`/`resultados.csv`.

    `predicoes_a`/`predicoes_b` são os diretórios `predicoes/teste/` de cada
    modelo. Devolve o dicionário gravado. `repositorio` é parâmetro para que os
    testes apontem para um repositório git temporário.
    """
    if rotulo_a == rotulo_b:
        raise ValueError(f"os rótulos dos dois modelos devem diferir; recebido {rotulo_a!r} duas vezes")
    predicoes_a, predicoes_b = Path(predicoes_a).absolute(), Path(predicoes_b).absolute()
    caminho_split, raiz_cache = Path(caminho_split).absolute(), Path(raiz_cache).absolute()

    metadados_a = _ler_metadados_predicoes(predicoes_a)
    metadados_b = _ler_metadados_predicoes(predicoes_b)
    descricao_a = _descrever_predicoes(predicoes_a, metadados_a)
    descricao_b = _descrever_predicoes(predicoes_b, metadados_b)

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

    git = commit_git(Path(repositorio))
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
        "comparacao": {
            "sentido": f"{rotulo_b} − {rotulo_a}",
            "metricas": _comparacao(
                valores["a"], valores["b"], semente=semente, n_reamostragens=n_reamostragens
            ),
        },
        "proveniencia": {
            "caminho_split": str(caminho_split),
            "sha256_split": _sha256(caminho_split),
            "raiz_cache": str(raiz_cache),
            "commit_git": git["commit"],
            "arvore_suja": bool(estado["arvore_suja"]),
        },
    }
    _gravar(Path(destino), resultados)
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
        "--config", default=CONFIGURACAO_PADRAO,
        help="YAML do experimento: dá o CSV de split e a raiz do cache das referências",
    )
    parser.add_argument("--destino", default=DESTINO_PADRAO, help="pasta de resultados.json/.csv")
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
    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    destino = _resolver_caminho(opcoes.destino)
    avaliar(
        Path(opcoes.predicoes_a),
        Path(opcoes.predicoes_b),
        rotulo_a=opcoes.rotulo_a,
        rotulo_b=opcoes.rotulo_b,
        caminho_split=_resolver_caminho(config.preprocessamento.caminho_split_interno),
        raiz_cache=raiz_cache,
        destino=destino,
        semente=opcoes.semente,
        n_reamostragens=opcoes.n_reamostragens,
        repositorio=RAIZ_REPOSITORIO,
    )
    print(f"avaliar: resultados gravados em {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
