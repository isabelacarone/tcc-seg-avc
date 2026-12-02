"""Grafo de pseudo-pacientes do protocolo v2 (PREP-05; D-84, D-85, D-82).

A base não tem PatientID (D-82), então "mesmo paciente" é inferido: duas imagens
são **vizinhas** quando foram adquiridas do mesmo jeito (mesma assinatura de
aquisição) e são quase a mesma fatia (Pearson alto numa representação grosseira
dos pixels). Os componentes conexos desse grafo são os pseudo-pacientes que o
split v2 mantém inteiros de um lado (D-72).

Este módulo entrega as quatro peças da D-84 e nada mais:

1. `assinatura_de_aquisicao`: (Rows, Columns, PixelSpacing linha/coluna,
   SliceThickness, RescaleIntercept) lida do DICOM e normalizada.
2. `representacao`: HU do cache v1 → janela WL 40/WW 80 em [0, 1] → média em
   blocos 8×8 → vetor de 4.096 posições, centrado e de norma 1.
3. `arestas_candidatas`: pares de MESMA assinatura com r de Pearson ≥ 0,90.
4. `componentes`: componentes conexos para um τ dado, sobre as arestas.

Propriedades que valem por construção, não por disciplina:

1. **Aresta = mesma assinatura E r ≥ `R_MINIMO_ARESTA`.** Duas imagens de
   assinaturas diferentes nunca se ligam, por mais parecidos que sejam os
   pixels: quem adquire de outro jeito não é a mesma aquisição.
2. **r final em float64.** O Gram em blocos roda em float32 só para achar
   candidatos (com margem `MARGEM_FLOAT32`); o r que vale é o produto interno
   dos vetores float64. O BLAS em float32 varia com threads e com a máquina, e
   um par a 1e-7 de τ mudaria de lado de uma máquina para outra. O r sai
   arredondado a `CASAS_R` casas, e é esse valor que o CSV guarda e que
   `componentes` compara com o τ.
3. **O grafo cobre os 6.830 nós do cache** (internos e externos; as 20 cópias de
   duplicata exata não estão no cache, D-23/D-24) e só usa pixels: nenhum
   modelo, nenhum parâmetro escolhido olhando resultado. Pixels do teste v1
   entram só como nós do grafo (D-75).
4. **τ não é decidido aqui.** O piso 0,90 é o limite inferior da faixa mais
   baixa da auditoria (D-82), então as arestas servem a qualquer τ ≥ 0,90 e os
   componentes se refazem por `connected_components`. Quem escolhe τ é a
   calibração (06.1-06), só com treino e validação.

Linha de comando (duas etapas, cada uma grava um CSV versionado em
`02-dados/splits/v2/`; as duas dependem só do índice do cache v1):

    uv run python 04-experimentos/preprocessamento/pseudo_pacientes.py assinaturas \\
        --indice "$TCC_RAIZ_SAIDA/preproc/v1/indice_cache.csv" \\
        --raiz-dataset 02-dados/dataset/Brain_Stroke_CT_Dataset \\
        --destino 02-dados/splits/v2/assinaturas.csv
    uv run python 04-experimentos/preprocessamento/pseudo_pacientes.py arestas \\
        --indice "$TCC_RAIZ_SAIDA/preproc/v1/indice_cache.csv" \\
        --assinaturas 02-dados/splits/v2/assinaturas.csv \\
        --destino 02-dados/splits/v2/arestas.csv

Os nós do grafo seguem a ordem do índice ordenado por `(grupo, int(id))`, e os
CSVs saem com `\\n`, UTF-8 e sem carimbo de tempo: regerar dá o mesmo arquivo,
byte a byte. Todo caminho lido do índice passa por `resolver_contido`
(T-04-01): o CSV é dado externo e não pode apontar para fora da raiz.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pydicom
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.materializar import escrever_csv, raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    resolver_contido,
    resolver_raiz_saida,
)

# Campos DICOM que compõem a assinatura de aquisição (D-84).
CAMPOS_ASSINATURA = (
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "RescaleIntercept",
)

# Normalização da assinatura: o espaçamento aparece com ruído abaixo de 1e-4 mm
# (268 valores brutos viram 230 com 4 casas) e a espessura como "5", "5.000000"
# e "5.0". Sem normalizar, a mesma aquisição viraria assinaturas diferentes.
CASAS_ESPACAMENTO = 4
CASAS_ESPESSURA = 3

# Janela WL 40 / WW 80: [0, 80] HU mapeado para [0, 1] e recortado (D-84).
HU_JANELA_MIN = 0.0
HU_JANELA_LARGURA = 80.0
LADO_BLOCO = 8

# Piso das arestas = limite inferior da faixa mais baixa da auditoria (D-82).
R_MINIMO_ARESTA = 0.90
CASAS_R = 6

# Linhas por bloco do Gram (~1.024 x 6.830 em float32, ~28 MB) e margem para o
# float32: candidato = r >= piso - margem, depois recalculado em float64.
TAMANHO_BLOCO_GRAM = 1024
MARGEM_FLOAT32 = 1e-4

# Norma abaixo disto = imagem constante (após a janela): Pearson indefinido.
NORMA_MINIMA = 1e-8

# Pares candidatos recalculados por vez em float64 (cada par custa 2 x 32 KB).
PARES_POR_LOTE = 2048

COLUNAS_ARESTAS = ("grupo_a", "id_a", "grupo_b", "id_b", "r")
COLUNAS_ASSINATURAS = (
    "id",
    "grupo",
    "rows",
    "columns",
    "espacamento_linha",
    "espacamento_coluna",
    "espessura",
    "intercepto",
    "assinatura",
)
# Colunas do `indice_cache.csv` que este módulo lê; as demais não lhe dizem respeito.
COLUNAS_INDICE_USADAS = ("id", "grupo", "caminho_origem", "caminho_hu")
VERSAO_CACHE_PADRAO = "v1"
# Imagens por mensagem de progresso: a primeira leitura a frio do cache leva minutos.
PASSO_PROGRESSO = 1000


def _numero(conjunto, campo: str, tipo):
    """`tipo(conjunto.<campo>)`, com erro que diz o campo se o valor não converte."""
    valor = getattr(conjunto, campo)
    try:
        return tipo(valor)
    except (TypeError, ValueError) as erro:
        raise ValueError(f"{campo} não é numérico: recebido {valor!r}") from erro


def assinatura_de_aquisicao(conjunto) -> tuple[int, int, float, float, float, float]:
    """(Rows, Columns, PixelSpacing[0], PixelSpacing[1], SliceThickness, RescaleIntercept).

    Falha fechada: atributo ausente é erro, nunca default. Um default (por
    exemplo espessura 0) fundiria aquisições diferentes numa só assinatura e
    liberaria arestas que a regra proíbe — em silêncio.

    O `PixelSpacing` do DICOM é `[linha, coluna]` (PS3.3 C.7.6.3.1.4) e a ordem
    é preservada: 0,4 x 0,5 e 0,5 x 0,4 são aquisições diferentes.
    """
    for campo in CAMPOS_ASSINATURA:
        if campo not in conjunto:
            raise ValueError(f"atributo DICOM obrigatório ausente: {campo}")
    bruto = conjunto.PixelSpacing
    try:
        espacamento = list(bruto)
    except TypeError:  # um único valor DS não é iterável
        espacamento = [bruto]
    if len(espacamento) != 2:
        raise ValueError(f"PixelSpacing deve ter 2 valores; recebido {espacamento}")
    try:
        linha, coluna = (round(float(valor), CASAS_ESPACAMENTO) for valor in espacamento)
    except (TypeError, ValueError) as erro:
        raise ValueError(f"PixelSpacing não é numérico: recebido {espacamento}") from erro
    return (
        _numero(conjunto, "Rows", int),
        _numero(conjunto, "Columns", int),
        linha,
        coluna,
        round(_numero(conjunto, "SliceThickness", float), CASAS_ESPESSURA),
        _numero(conjunto, "RescaleIntercept", float),
    )


def formatar_assinatura(assinatura: Sequence[float]) -> str:
    """Texto canônico da assinatura, com `|` de separador (ex.: `512|512|0.4883|0.4883|5.0|-1024.0`).

    É a chave de igualdade do grafo e vai para o `assinaturas.csv`. Os inteiros
    saem sem `.0` e os floats pelo `repr` do Python, estável entre execuções.
    """
    if len(assinatura) != len(CAMPOS_ASSINATURA) + 1:
        raise ValueError(
            f"assinatura deve ter {len(CAMPOS_ASSINATURA) + 1} componentes "
            f"(Rows, Columns, linha, coluna, espessura, intercepto); recebido {assinatura!r}"
        )
    inteiros = [str(int(valor)) for valor in assinatura[:2]]
    reais = [repr(float(valor)) for valor in assinatura[2:]]
    return "|".join(inteiros + reais)


def ler_assinatura_dicom(caminho: Path) -> tuple[int, int, float, float, float, float]:
    """Assinatura lida do cabeçalho do DICOM, sem decodificar o pixel."""
    conjunto = pydicom.dcmread(
        caminho, stop_before_pixels=True, specific_tags=list(CAMPOS_ASSINATURA)
    )
    try:
        return assinatura_de_aquisicao(conjunto)
    except ValueError as erro:
        raise ValueError(f"{caminho}: {erro}") from erro


def representacao(hu: np.ndarray, *, lado_bloco: int = LADO_BLOCO) -> np.ndarray:
    """Vetor float64 centrado e de norma 1 da imagem HU (D-84).

    `clip((hu - 0) / 80, 0, 1)` (WL 40/WW 80), média em blocos
    `lado_bloco x lado_bloco`, achatado, centrado e dividido pela norma. Com os
    vetores assim normalizados, o produto interno de dois deles É o r de
    Pearson. Imagem 512x512 com blocos 8x8 dá 4.096 posições.

    Imagem constante depois da janela (inclusive toda acima de 80 HU) tem
    variância zero e Pearson indefinido: erro, nunca um vetor de zeros que
    pareceria "diferente de tudo".
    """
    hu = np.asarray(hu)
    if hu.ndim != 2 or hu.shape[0] % lado_bloco or hu.shape[1] % lado_bloco:
        raise ValueError(
            f"a representação exige imagem 2-D com lados múltiplos de {lado_bloco}; "
            f"recebida forma {hu.shape}"
        )
    janela = np.clip((hu.astype(np.float64) - HU_JANELA_MIN) / HU_JANELA_LARGURA, 0.0, 1.0)
    linhas, colunas = hu.shape
    medias = janela.reshape(linhas // lado_bloco, lado_bloco, colunas // lado_bloco, lado_bloco)
    vetor = medias.mean(axis=(1, 3)).ravel()
    vetor = vetor - vetor.mean()
    norma = float(np.linalg.norm(vetor))
    if norma < NORMA_MINIMA:
        raise ValueError("imagem de variância zero: Pearson indefinido")
    return vetor / norma


def arestas_candidatas(
    representacoes: np.ndarray,
    assinaturas: Sequence[str],
    *,
    r_minimo: float = R_MINIMO_ARESTA,
    tamanho_bloco: int = TAMANHO_BLOCO_GRAM,
) -> list[tuple[int, int, float]]:
    """Arestas `(i, j, r)` com `i < j`, MESMA assinatura e `r >= r_minimo`.

    `representacoes` é (n, d), uma `representacao` por linha, e `assinaturas`
    traz uma chave por linha. O Gram roda em blocos de `tamanho_bloco` linhas
    em float32 só para achar candidatos (`r >= r_minimo - MARGEM_FLOAT32`);
    cada candidato é recalculado em float64 (produto interno dos vetores
    float64) e só fica se `r >= r_minimo`. Motivo do recálculo: o BLAS em
    float32 varia com threads e com a máquina, e um par a 1e-7 do piso mudaria
    de lado entre execuções. O r devolvido é arredondado a `CASAS_R` casas — o
    mesmo valor que o CSV guarda, então reler o CSV não muda nenhum componente.

    A saída vem ordenada por `(i, j)` por construção (blocos crescentes e
    `np.nonzero` em ordem de linha), sem depender do `tamanho_bloco`.
    """
    matriz = np.asarray(representacoes, dtype=np.float64)
    if matriz.ndim != 2:
        raise ValueError(f"representacoes deve ser 2-D (n, d); recebida forma {matriz.shape}")
    n_nos = matriz.shape[0]
    if len(assinaturas) != n_nos:
        raise ValueError(
            f"{n_nos} representações para {len(assinaturas)} assinaturas: "
            "devem ter o mesmo tamanho"
        )
    if tamanho_bloco < 1:
        raise ValueError(f"tamanho_bloco deve ser >= 1; recebido {tamanho_bloco}")

    _, codigos = np.unique(np.asarray(assinaturas), return_inverse=True)
    codigos = codigos.reshape(-1)
    em_float32 = matriz.astype(np.float32)
    posicoes = np.arange(n_nos)
    arestas: list[tuple[int, int, float]] = []
    for inicio in range(0, n_nos, tamanho_bloco):
        fim = min(inicio + tamanho_bloco, n_nos)
        gram = em_float32[inicio:fim] @ em_float32.T
        candidatos = (
            (gram >= r_minimo - MARGEM_FLOAT32)
            & (codigos[inicio:fim, None] == codigos[None, :])
            & (posicoes[inicio:fim, None] < posicoes[None, :])
        )
        linhas, colunas = np.nonzero(candidatos)
        linhas = linhas + inicio
        for lote in range(0, linhas.size, PARES_POR_LOTE):
            i_lote = linhas[lote : lote + PARES_POR_LOTE]
            j_lote = colunas[lote : lote + PARES_POR_LOTE]
            exatos = np.einsum("ij,ij->i", matriz[i_lote], matriz[j_lote])
            for i, j, r in zip(i_lote.tolist(), j_lote.tolist(), exatos.tolist()):
                if r >= r_minimo:
                    arestas.append((i, j, round(r, CASAS_R)))
    return arestas


def componentes(
    n_nos: int,
    arestas: Iterable[tuple[int, int, float]],
    *,
    tau: float,
) -> np.ndarray:
    """Rótulo de componente de cada nó, ligando só as arestas com `r >= tau`.

    `connected_components(directed=False)`. Nó sem aresta é componente
    unitário. `tau` abaixo do piso das arestas é erro: as arestas só existem
    para `r >= R_MINIMO_ARESTA`, então um τ menor devolveria componentes
    menores que os verdadeiros, em silêncio.
    """
    if tau < R_MINIMO_ARESTA:
        raise ValueError(
            f"tau {tau} abaixo do piso {R_MINIMO_ARESTA} das arestas: o grafo não "
            "tem as arestas entre os dois valores e os componentes sairiam errados"
        )
    ligadas = [(i, j) for i, j, r in arestas if r >= tau]
    for i, j in ligadas:
        if not (0 <= i < n_nos and 0 <= j < n_nos):
            raise ValueError(f"aresta ({i}, {j}) fora do intervalo de nós [0, {n_nos})")
    if ligadas:
        origem, destino = (np.asarray(lado, dtype=np.int64) for lado in zip(*ligadas))
        grafo = coo_matrix((np.ones(len(ligadas)), (origem, destino)), shape=(n_nos, n_nos))
    else:
        grafo = coo_matrix((n_nos, n_nos))
    _, rotulos = connected_components(grafo, directed=False)
    return rotulos


def ler_arestas(caminho: Path) -> list[dict]:
    """Lê o `arestas.csv` (`grupo_a,id_a,grupo_b,id_b,r`), com `r` como float."""
    with Path(caminho).open("r", encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        if tuple(leitor.fieldnames or ()) != COLUNAS_ARESTAS:
            raise ValueError(
                f"{caminho}: cabeçalho deve ser {','.join(COLUNAS_ARESTAS)}; "
                f"recebido {leitor.fieldnames}"
            )
        return [
            {**{coluna: linha[coluna] for coluna in COLUNAS_ARESTAS[:-1]}, "r": float(linha["r"])}
            for linha in leitor
        ]


def _chave_do_no(linha: dict[str, str]) -> tuple[str, int]:
    """Ordem dos nós: `(grupo, int(id))`, a mesma de `materializar.escrever_csv`."""
    try:
        return linha["grupo"], int(linha["id"])
    except ValueError as erro:
        raise ValueError(
            f"id não numérico no índice: ({linha['grupo']}, {linha['id']!r})"
        ) from erro


def _ler_indice(caminho: Path) -> list[dict[str, str]]:
    """Linhas do `indice_cache.csv` ordenadas por `(grupo, int(id))`, falha fechada.

    A ordem do índice é a ordem dos nós, e é ela (não a de leitura de arquivos)
    que torna o CSV de arestas reproduzível. Os ids são únicos na base (as
    exclusões do v1 são chaveadas só por `id`): id repetido em dois grupos é
    índice corrompido e o `frozenset` de ids deixaria de identificar um par.
    """
    caminho = Path(caminho)
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        ausentes = [c for c in COLUNAS_INDICE_USADAS if c not in (leitor.fieldnames or ())]
        if ausentes:
            raise ValueError(f"{caminho}: colunas ausentes no índice do cache: {ausentes}")
        linhas = list(leitor)
    if not linhas:
        raise ValueError(f"{caminho}: índice do cache vazio")
    grupo_do_id: dict[str, str] = {}
    for linha in linhas:
        identificador = linha["id"]
        if identificador in grupo_do_id:
            raise ValueError(
                f"id {identificador} duplicado no índice {caminho} (grupos "
                f"{grupo_do_id[identificador]} e {linha['grupo']}): os ids são únicos na base"
            )
        grupo_do_id[identificador] = linha["grupo"]
    return sorted(linhas, key=_chave_do_no)


def _ler_assinaturas(caminho: Path) -> dict[tuple[str, str], str]:
    """`(grupo, id) -> texto da assinatura` lido do `assinaturas.csv`."""
    caminho = Path(caminho)
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        if tuple(leitor.fieldnames or ()) != COLUNAS_ASSINATURAS:
            raise ValueError(
                f"{caminho}: cabeçalho deve ser {','.join(COLUNAS_ASSINATURAS)}; "
                f"recebido {leitor.fieldnames}"
            )
        assinaturas: dict[tuple[str, str], str] = {}
        for linha in leitor:
            chave = (linha["grupo"], linha["id"])
            if chave in assinaturas:
                raise ValueError(f"{caminho}: (grupo, id) {chave} repetido")
            assinaturas[chave] = linha["assinatura"]
    return assinaturas


def gerar_assinaturas(indice: Path, raiz_dataset: Path, destino: Path) -> int:
    """Grava o `assinaturas.csv` das imagens do índice, lidas dos DICOM.

    `caminho_origem` é relativo à raiz do dataset (como em `materializar.py`) e
    passa por `resolver_contido`. Devolve o número de linhas gravadas.
    """
    linhas = _ler_indice(indice)
    saida: list[dict[str, str]] = []
    for posicao, linha in enumerate(linhas, start=1):
        caminho = resolver_contido(
            Path(raiz_dataset), linha["caminho_origem"], descricao="caminho_origem do índice do cache"
        )
        texto = formatar_assinatura(ler_assinatura_dicom(caminho))
        rows, columns, linha_mm, coluna_mm, espessura, intercepto = texto.split("|")
        saida.append(
            {
                "id": linha["id"],
                "grupo": linha["grupo"],
                "rows": rows,
                "columns": columns,
                "espacamento_linha": linha_mm,
                "espacamento_coluna": coluna_mm,
                "espessura": espessura,
                "intercepto": intercepto,
                "assinatura": texto,
            }
        )
        if posicao % PASSO_PROGRESSO == 0:
            print(f"  {posicao}/{len(linhas)} cabeçalhos lidos")
    return escrever_csv(Path(destino), COLUNAS_ASSINATURAS, saida)


def gerar_arestas(indice: Path, raiz_cache: Path, assinaturas: Path, destino: Path) -> int:
    """Grava o `arestas.csv` (mesma assinatura, r >= `R_MINIMO_ARESTA`) do cache.

    Falha fechada: id duplicado no índice, imagem sem linha em `assinaturas`
    e imagem de variância zero interrompem a geração em vez de produzir um
    grafo com nó faltando. Devolve o número de arestas gravadas.
    """
    linhas = _ler_indice(indice)
    assinatura_de = _ler_assinaturas(assinaturas)
    chaves = [(linha["grupo"], linha["id"]) for linha in linhas]
    sem_assinatura = [chave for chave in chaves if chave not in assinatura_de]
    if sem_assinatura:
        raise ValueError(
            f"{len(sem_assinatura)} imagem(ns) do índice sem linha em {assinaturas}: "
            f"(grupo, id) = {sem_assinatura[:5]}"
        )

    matriz: np.ndarray | None = None
    for posicao, linha in enumerate(linhas):
        origem = resolver_contido(
            Path(raiz_cache), linha["caminho_hu"], descricao="caminho_hu do índice do cache"
        )
        try:
            vetor = representacao(np.load(origem))
        except ValueError as erro:
            raise ValueError(f"({linha['grupo']}, {linha['id']}): {erro}") from erro
        if matriz is None:
            matriz = np.empty((len(linhas), vetor.size), dtype=np.float64)
        elif vetor.size != matriz.shape[1]:
            raise ValueError(
                f"({linha['grupo']}, {linha['id']}): representação de {vetor.size} "
                f"posições, esperadas {matriz.shape[1]}"
            )
        matriz[posicao] = vetor
        if (posicao + 1) % PASSO_PROGRESSO == 0:
            print(f"  {posicao + 1}/{len(linhas)} imagens lidas")

    arestas = arestas_candidatas(matriz, [assinatura_de[chave] for chave in chaves])

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    # newline="" é obrigatório no Windows: sem isso o csv grava "\r\r\n".
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_ARESTAS, lineterminator="\n")
        escritor.writeheader()
        for i, j, r in arestas:
            escritor.writerow(
                {
                    "grupo_a": chaves[i][0],
                    "id_a": chaves[i][1],
                    "grupo_b": chaves[j][0],
                    "id_b": chaves[j][1],
                    "r": f"{r:.{CASAS_R}f}",
                }
            )
    return len(arestas)


def principal(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subcomandos = analisador.add_subparsers(dest="comando", required=True)

    ass = subcomandos.add_parser(
        "assinaturas", help="lê a assinatura de aquisição de cada DICOM do índice"
    )
    ass.add_argument("--indice", type=Path, required=True, help="indice_cache.csv do cache v1")
    ass.add_argument(
        "--raiz-dataset",
        type=Path,
        required=True,
        help="raiz da base a que `caminho_origem` é relativo (a mesma passada ao materializar.py)",
    )
    ass.add_argument("--destino", type=Path, required=True, help="assinaturas.csv a gravar")

    are = subcomandos.add_parser(
        "arestas", help="pares de mesma assinatura com r de Pearson >= 0,90"
    )
    are.add_argument("--indice", type=Path, required=True, help="indice_cache.csv do cache v1")
    are.add_argument(
        "--raiz-saida",
        default=None,
        help="raiz de saída do cache; na ausência usa TCC_RAIZ_SAIDA (D-12, sem default)",
    )
    are.add_argument(
        "--versao-cache", default=VERSAO_CACHE_PADRAO, help="versão do cache (subpasta de preproc/)"
    )
    are.add_argument("--assinaturas", type=Path, required=True, help="assinaturas.csv já gerado")
    are.add_argument("--destino", type=Path, required=True, help="arestas.csv a gravar")

    parsed = analisador.parse_args(argumentos)
    if parsed.comando == "assinaturas":
        total = gerar_assinaturas(parsed.indice, parsed.raiz_dataset, parsed.destino)
        print(f"{total} assinaturas gravadas em {parsed.destino}")
    else:
        raiz_cache = raiz_do_cache(resolver_raiz_saida(parsed.raiz_saida), parsed.versao_cache)
        total = gerar_arestas(parsed.indice, raiz_cache, parsed.assinaturas, parsed.destino)
        print(f"{total} arestas gravadas em {parsed.destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
