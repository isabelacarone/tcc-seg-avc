"""Geração dos splits congelados 70/15/15 (Seção 2.6; PREP-05, D-19 a D-22).

Este script é o **ponto de não retorno do protocolo**: depois que os CSVs que
ele produz forem commitados, o conjunto de teste está congelado e todo número
do artigo pressupõe exatamente esta partição.

Três propriedades valem por construção, não por disciplina:

1. **Ordem obrigatória, numa única execução: exclusões → tercis → sorteio.**
   As fronteiras dos tercis dependem do conjunto; calculá-las antes de aplicar
   as exclusões (PREP-03 e D-26) moveria as fronteiras e mudaria o split sem
   que ninguém percebesse depois.
2. **Gerador isolado.** `numpy.random.default_rng(SEMENTE_PROTOCOLO)` próprio
   desta função. Usar o estado global semeado em `sementes.py` faria o resultado
   depender de quanto do RNG já foi consumido por outro código no mesmo
   processo — defeito que só aparece quando alguém tenta reproduzir.
3. **Reprodutibilidade byte a byte entre máquinas.** `lineterminator="\\n"`
   (o padrão do `csv` no Windows é `\\r\\n`), UTF-8 e formato fixo de float.

A `External_Test` nunca entra no pool interno (D-19): sai em
`split_externo.csv` com `split=externo`. O `labels.csv` dela é **binário**
(130 negativas / 70 positivas) e **não traz subtipo**, por isso a coluna
`classe` ali recebe `externo_positivo`/`externo_negativo` e nunca `Ischemia`
ou `Bleeding` — a validação externa não pode afirmar nada sobre isquêmico
contra hemorrágico.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treinamento.sementes import SEMENTE_PROTOCOLO  # noqa: E402

GRUPO_EXTERNO = "External_Test"
CLASSES_COM_LESAO = ("Bleeding", "Ischemia")
CLASSE_SEM_LESAO = "Normal"

# Proporções fixadas pelo protocolo (Seção 2.6), não escolha de implementação.
PROPORCOES = (("treino", 0.70), ("validacao", 0.15), ("teste", 0.15))

# Tercil atribuído a quem não tem lesão anotada. `0` é "classe sem lesão"
# (Normal) e `-1` é "não aplicável" (rótulo positivo com máscara vazia, D-26):
# área zero não é lesão pequena, e misturar as duas num único código faria o
# estrato mentir depois do congelamento.
TERCIL_SEM_LESAO = 0
TERCIL_NAO_APLICAVEL = -1

COLUNAS_SPLIT = (
    "id",
    "grupo",
    "classe",
    "rotulo",
    "caminho_hu",
    "caminho_mascara",
    "split",
    "tercil",
    "estrato",
    "area_px",
    "area_mm2",
    "fracao_area",
    "linhas_validas",
    "colunas_validas",
    "spacing_efetivo_linha",
    "spacing_efetivo_coluna",
    "alvo_trilha_b",
    "avaliacao_trilha_b",
    "sha256_pixeldata",
)

# Colunas numéricas não inteiras: formato fixo para que a regeneração seja
# byte a byte idêntica em qualquer máquina, independentemente do `repr` de
# float da plataforma.
CASAS_DECIMAIS = 6


def _formatar_float(valor: float) -> str:
    return f"{float(valor):.{CASAS_DECIMAIS}f}"


def _chave_de_ordenacao(identificador: str) -> tuple[int, int | str]:
    """Ordena IDs numéricos como número e o resto como texto, sem exceção.

    A base usa IDs numéricos; a chave mista existe para que uma base futura com
    ID não numérico ainda ordene de forma total e determinística, em vez de
    levantar erro no meio de uma geração irreversível.
    """
    texto = str(identificador)
    return (0, int(texto)) if texto.isdigit() else (1, texto)


def _ler_csv(caminho: Path) -> list[dict[str, str]]:
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def repartir_maior_resto(total: int, proporcoes: tuple[float, ...]) -> tuple[int, ...]:
    """Reparte `total` pelas proporções com o método do maior resto.

    `int(0.70 * n)` por estrato faria os totais não fecharem em 100%; aqui as
    sobras são distribuídas por parte fracionária decrescente, com desempate
    determinístico pela ordem das proporções (treino → validação → teste).
    """
    if total < 0:
        raise ValueError(f"total deve ser >= 0; recebido {total}")
    exatos = [total * proporcao for proporcao in proporcoes]
    quotas = [int(valor) for valor in exatos]
    faltam = total - sum(quotas)
    ordem = sorted(
        range(len(proporcoes)),
        key=lambda i: (-(exatos[i] - quotas[i]), i),
    )
    for posicao in range(faltam):
        quotas[ordem[posicao]] += 1
    return tuple(quotas)


def calcular_fronteiras(areas: list[float]) -> tuple[float, float]:
    """Fronteiras dos tercis (quantis 1/3 e 2/3) em mm², já arredondadas.

    O arredondamento para `CASAS_DECIMAIS` é o mesmo que vai para o CSV e para
    `estratos.json`: sem ele, a fronteira gravada e a fronteira efetivamente
    aplicada poderiam divergir no último bit, e o estrato deixaria de ser
    reconstruível a partir do artefato.
    """
    if not areas:
        raise ValueError("fronteiras de tercil exigem ao menos uma área; recebida lista vazia")
    quantis = np.quantile(np.asarray(sorted(areas), dtype=np.float64), [1 / 3, 2 / 3])
    return (round(float(quantis[0]), CASAS_DECIMAIS), round(float(quantis[1]), CASAS_DECIMAIS))


def atribuir_tercil(area_mm2: float, fronteiras: tuple[float, float]) -> int:
    primeira, segunda = fronteiras
    if area_mm2 <= primeira:
        return 1
    if area_mm2 <= segunda:
        return 2
    return 3


def _validar_afericao(indice: list[dict[str, str]], afericao: Path) -> None:
    """Recusa gerar o split sem aferição de HU cobrindo todo o índice.

    Sem a aferição completa não se sabe se o pool está correto, e o split é
    irreversível: gerar sobre um pool errado custaria a fase inteira.
    """
    if not afericao.is_file():
        raise FileNotFoundError(
            f"afericao_hu.csv ausente em {afericao}; o split não é gerado sem a aferição completa"
        )
    aferidos = {linha["id"] for linha in _ler_csv(afericao)}
    faltantes = {linha["id"] for linha in indice} - aferidos
    if faltantes:
        raise ValueError(
            "aferição de HU incompleta: "
            f"{len(faltantes)} de {len(indice)} imagens do índice sem linha em {afericao.name} "
            f"(exemplos: {sorted(faltantes, key=_chave_de_ordenacao)[:5]})"
        )


def _ler_exclusoes(caminho: Path) -> tuple[set[str], set[str]]:
    """Devolve (ids com escopo total, ids com escopo trilha_b).

    O que define a remoção é o **escopo**, nunca o motivo (D-26): filtrar por
    motivo tiraria da Trilha A as imagens que só deviam sair da Trilha B.
    """
    totais: set[str] = set()
    trilha_b: set[str] = set()
    for linha in _ler_csv(caminho):
        escopo = linha["escopo"]
        if escopo == "total":
            totais.add(linha["id"])
        elif escopo == "trilha_b":
            trilha_b.add(linha["id"])
        else:
            raise ValueError(f"escopo desconhecido em {caminho.name}: {escopo!r}")
    return totais, trilha_b


def _escrever_csv(destino: Path, registros: list[dict[str, object]]) -> None:
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(COLUNAS_SPLIT), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(registros)


def _registro(
    linha: dict[str, str],
    *,
    classe: str,
    split: str,
    tercil: int,
    estrato: str,
    alvo: bool,
    avaliacao: bool,
) -> dict[str, object]:
    return {
        "id": linha["id"],
        "grupo": linha["grupo"],
        "classe": classe,
        "rotulo": int(linha["rotulo"]),
        "caminho_hu": linha["caminho_hu"],
        "caminho_mascara": linha["caminho_mascara"],
        "split": split,
        "tercil": tercil,
        "estrato": estrato,
        "area_px": int(linha["area_px"]),
        "area_mm2": _formatar_float(linha["area_mm2"]),
        "fracao_area": _formatar_float(linha["fracao_area"]),
        "linhas_validas": int(linha["linhas_validas"]),
        "colunas_validas": int(linha["colunas_validas"]),
        "spacing_efetivo_linha": _formatar_float(linha["spacing_efetivo_linha"]),
        "spacing_efetivo_coluna": _formatar_float(linha["spacing_efetivo_coluna"]),
        "alvo_trilha_b": "true" if alvo else "false",
        "avaliacao_trilha_b": "true" if avaliacao else "false",
        "sha256_pixeldata": linha["sha256_pixeldata"],
    }


def gerar_splits(
    indice_cache: Path,
    exclusoes: Path,
    afericao: Path,
    destino: Path,
    semente: int = SEMENTE_PROTOCOLO,
) -> None:
    """Grava `split_interno.csv`, `split_externo.csv` e `estratos.json` em `destino`.

    Toda a informação vem dos três CSVs de entrada: o script **não relê** DICOM,
    OVERLAY nem PNG. A área já foi medida na resolução nativa pelo plano 02-05,
    e remedi-la aqui abriria caminho para dois valores divergentes da mesma
    imagem — um no cache, outro no split congelado.
    """
    indice = _ler_csv(indice_cache)
    if not indice:
        raise ValueError(f"índice do cache vazio em {indice_cache}")
    _validar_afericao(indice, afericao)
    totais, apenas_trilha_b = _ler_exclusoes(exclusoes)

    # ETAPA 1 — exclusões. Precede o cálculo dos tercis, e a ordem não é
    # detalhe de implementação: inverter move as fronteiras de um split que
    # nunca mais será regerado.
    pool = [linha for linha in indice if linha["id"] not in totais]
    internas = [linha for linha in pool if linha["grupo"] != GRUPO_EXTERNO]
    externas = [linha for linha in pool if linha["grupo"] == GRUPO_EXTERNO]

    # ETAPA 2 — tercis, por classe, só com área > 0. Máscara vazia tem área
    # zero sem ter lesão pequena: incluí-la puxaria as fronteiras para baixo.
    fronteiras: dict[str, tuple[float, float]] = {}
    for classe in CLASSES_COM_LESAO:
        areas = [
            float(linha["area_mm2"])
            for linha in internas
            if linha["grupo"] == classe and float(linha["area_mm2"]) > 0.0
        ]
        if areas:
            fronteiras[classe] = calcular_fronteiras(areas)

    # Fronteiras descritivas da External_Test: ela não tem subtipo, então o
    # tercil dela não pode sair das fronteiras de uma classe que não se sabe
    # qual é. Usa-se a distribuição das duas classes com lesão juntas, e o
    # valor é descritivo — não há sorteio na validação externa.
    areas_com_lesao = [
        float(linha["area_mm2"])
        for linha in internas
        if linha["grupo"] in CLASSES_COM_LESAO and float(linha["area_mm2"]) > 0.0
    ]
    if areas_com_lesao:
        fronteiras["externo_descritivo"] = calcular_fronteiras(areas_com_lesao)

    por_estrato: dict[str, list[dict[str, str]]] = {}
    atributos: dict[str, tuple[str, int, str, bool, bool]] = {}
    for linha in internas:
        classe = linha["grupo"]
        area = float(linha["area_mm2"])
        tem_mascara = int(linha["area_px"]) > 0 and linha["id"] not in apenas_trilha_b
        if classe == CLASSE_SEM_LESAO:
            tercil, estrato = TERCIL_SEM_LESAO, f"{classe}_t0"
        elif area > 0.0 and tem_mascara:
            tercil = atribuir_tercil(area, fronteiras[classe])
            estrato = f"{classe}_t{tercil}"
        else:
            tercil, estrato = TERCIL_NAO_APLICAVEL, f"{classe}_sem_mascara"
        alvo = tem_mascara and area > 0.0
        # Duas colunas distintas de propósito: `avaliacao_trilha_b` é verdadeiro
        # também para as negativas, porque o protocolo exige medir falso
        # positivo nelas. Uma coluna só seria reinterpretada após o congelamento.
        avaliacao = alvo or int(linha["rotulo"]) == 0
        atributos[linha["id"]] = (classe, tercil, estrato, alvo, avaliacao)
        por_estrato.setdefault(estrato, []).append(linha)

    # ETAPA 3 — sorteio, com gerador isolado e listas ordenadas: a ordem do
    # sistema de arquivos não é garantida e muda entre máquinas.
    gerador = np.random.default_rng(semente)
    split_de: dict[str, str] = {}
    contagem_estrato: dict[str, dict[str, int]] = {}
    for estrato in sorted(por_estrato):
        ids = sorted((linha["id"] for linha in por_estrato[estrato]), key=_chave_de_ordenacao)
        quotas = repartir_maior_resto(len(ids), tuple(p for _, p in PROPORCOES))
        ordem = gerador.permutation(len(ids))
        limites = np.cumsum(quotas)
        for posicao, indice_sorteado in enumerate(ordem):
            if posicao < limites[0]:
                rotulo_split = PROPORCOES[0][0]
            elif posicao < limites[1]:
                rotulo_split = PROPORCOES[1][0]
            else:
                rotulo_split = PROPORCOES[2][0]
            split_de[ids[indice_sorteado]] = rotulo_split
        contagem_estrato[estrato] = {
            "total": len(ids),
            **{nome: int(quota) for (nome, _), quota in zip(PROPORCOES, quotas)},
        }

    registros_internos = []
    for linha in sorted(internas, key=lambda ln: (ln["grupo"], _chave_de_ordenacao(ln["id"]))):
        classe, tercil, estrato, alvo, avaliacao = atributos[linha["id"]]
        registros_internos.append(
            _registro(
                linha,
                classe=classe,
                split=split_de[linha["id"]],
                tercil=tercil,
                estrato=estrato,
                alvo=alvo,
                avaliacao=avaliacao,
            )
        )

    registros_externos = []
    for linha in sorted(externas, key=lambda ln: _chave_de_ordenacao(ln["id"])):
        positiva = int(linha["rotulo"]) == 1
        classe = "externo_positivo" if positiva else "externo_negativo"
        area = float(linha["area_mm2"])
        tem_mascara = int(linha["area_px"]) > 0 and linha["id"] not in apenas_trilha_b
        if area > 0.0 and tem_mascara and "externo_descritivo" in fronteiras:
            tercil = atribuir_tercil(area, fronteiras["externo_descritivo"])
        elif positiva:
            tercil = TERCIL_NAO_APLICAVEL
        else:
            tercil = TERCIL_SEM_LESAO
        alvo = tem_mascara and area > 0.0
        registros_externos.append(
            _registro(
                linha,
                classe=classe,
                split="externo",
                tercil=tercil,
                estrato=f"{classe}_t{tercil}",
                alvo=alvo,
                avaliacao=alvo or not positiva,
            )
        )

    destino.mkdir(parents=True, exist_ok=True)
    _escrever_csv(destino / "split_interno.csv", registros_internos)
    _escrever_csv(destino / "split_externo.csv", registros_externos)

    estratos = {
        "semente": int(semente),
        "proporcoes": {nome: proporcao for nome, proporcao in PROPORCOES},
        "fronteiras_tercil_mm2": {
            classe: {"primeira": valores[0], "segunda": valores[1]}
            for classe, valores in sorted(fronteiras.items())
        },
        "estratos": {nome: contagem_estrato[nome] for nome in sorted(contagem_estrato)},
        "total_interno": len(registros_internos),
        "total_externo": len(registros_externos),
    }
    # Sem carimbo de tempo, de propósito: um campo que muda a cada execução
    # tornaria impossível verificar a regeneração byte a byte.
    (destino / "estratos.json").write_text(
        json.dumps(estratos, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("indice_cache", type=Path)
    analisador.add_argument("exclusoes", type=Path)
    analisador.add_argument("afericao", type=Path)
    analisador.add_argument("destino", type=Path)
    analisador.add_argument("--semente", type=int, default=SEMENTE_PROTOCOLO)
    opcoes = analisador.parse_args(argumentos)
    gerar_splits(
        opcoes.indice_cache,
        opcoes.exclusoes,
        opcoes.afericao,
        opcoes.destino,
        semente=opcoes.semente,
    )
    print(f"splits gravados em {opcoes.destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
