"""Leitura fail-closed do `pseudo_pacientes.csv` do split v2 (D-79, D-74).

O IC por pseudo-paciente das duas CLIs de tabela (`avaliar.py`, Trilha B, e
`avaliar_classificacao.py`, Trilha A) precisa, para cada imagem avaliada, de dois
rótulos: o pseudo-paciente (a unidade reamostrada) e a classe do grupo (o estrato
da reamostragem). Eles moram em `02-dados/splits/v2/pseudo_pacientes.csv`, que o
06.1-11 congelou ao lado do split.

Por que um módulo próprio, e não uma função de cada CLI
-------------------------------------------------------
`avaliar_classificacao.py` não pode importar `avaliar.py`: este importa
`treinamento.inferencia`, que fixa `CUBLAS_WORKSPACE_CONFIG` ao ser importada, e a
calibração da Trilha A rodou sem ela. Copiar o leitor nas duas CLIs deixaria
duas regras de falha fechada para manter iguais. Este módulo só importa a stdlib:
não lê pixel, não lê o split de avaliação e não passa pelo registro.

Falha fechada (T-06.1-48)
-------------------------
Uma imagem sem linha neste CSV NUNCA vira um grupo unitário implícito: isso
devolveria, em silêncio, o IC por imagem com o nome de IC por pseudo-paciente.
`unidades_das_imagens` levanta `ValueError` citando `(grupo, id)`. Também são
erro: coluna obrigatória ausente, chave `(grupo, id)` repetida no split pedido,
campo vazio, nenhuma linha do split pedido e um pseudo-paciente com mais de uma
`classe_do_grupo` (o estrato tem de ser constante dentro do grupo, D-74).
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path

COLUNAS_OBRIGATORIAS: tuple[str, ...] = (
    "id", "grupo", "pseudo_paciente", "classe_do_grupo", "split",
)

# Caminho do artefato congelado pelo 06.1-11 (relativo ao repositório).
CAMINHO_PADRAO_V2: str = "02-dados/splits/v2/pseudo_pacientes.csv"

# `(grupo, id)` -> `(pseudo_paciente, classe_do_grupo)`.
MapaDePseudoPacientes = dict[tuple[str, str], tuple[str, str]]


def ler_pseudo_pacientes(caminho: Path, split: str) -> MapaDePseudoPacientes:
    """Mapa `(grupo, id) -> (pseudo_paciente, classe_do_grupo)` das linhas de `split`.

    Só as linhas cuja coluna `split` é igual ao `split` pedido entram: o CSV
    cobre treino, validação, teste e externo, e a chave `(grupo, id)` de outro
    split é ignorada de propósito (uma imagem do teste que só aparece em outro
    split é, para esta leitura, uma imagem sem pseudo-paciente).
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"pseudo_pacientes.csv ausente em {caminho}")
    with caminho.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        colunas = tuple(leitor.fieldnames or ())
        faltam = [c for c in COLUNAS_OBRIGATORIAS if c not in colunas]
        if faltam:
            raise ValueError(
                f"{caminho}: faltam as colunas {faltam}; recebido {list(colunas)}"
            )
        linhas = [linha for linha in leitor if linha["split"] == split]
    if not linhas:
        raise ValueError(f"{caminho}: nenhuma linha com split {split!r}")

    mapa: MapaDePseudoPacientes = {}
    duplicadas: list[tuple[str, str]] = []
    for linha in linhas:
        chave = (linha["grupo"], linha["id"])
        pseudo, classe = linha["pseudo_paciente"], linha["classe_do_grupo"]
        for nome, valor in (
            ("id", chave[1]), ("grupo", chave[0]),
            ("pseudo_paciente", pseudo), ("classe_do_grupo", classe),
        ):
            if not valor.strip():
                raise ValueError(f"{caminho}: {nome} vazio na linha {chave} do split {split!r}")
        if chave in mapa:
            duplicadas.append(chave)
        mapa[chave] = (pseudo, classe)
    if duplicadas:
        raise ValueError(
            f"{caminho}: chaves (grupo, id) repetidas no split {split!r}: {sorted(set(duplicadas))[:10]}"
        )

    classes_por_pseudo: dict[str, set[str]] = {}
    for pseudo, classe in mapa.values():
        classes_por_pseudo.setdefault(pseudo, set()).add(classe)
    variaveis = {p: sorted(c) for p, c in classes_por_pseudo.items() if len(c) > 1}
    if variaveis:
        exemplo = dict(sorted(variaveis.items())[:5])
        raise ValueError(
            f"{caminho}: pseudo-paciente com mais de uma classe_do_grupo no split {split!r} "
            f"(o estrato tem de ser constante dentro do grupo, D-74): {exemplo}"
        )
    return mapa


def unidades_das_imagens(
    chaves: Sequence[tuple[str, str]], mapa: MapaDePseudoPacientes
) -> tuple[list[str], list[str]]:
    """`(pseudo_paciente, classe_do_grupo)` de cada chave, na ordem de `chaves`.

    Chave ausente do mapa é `ValueError` citando `(grupo, id)`: nunca um grupo
    unitário implícito.
    """
    sem_grupo = [tuple(chave) for chave in chaves if tuple(chave) not in mapa]
    if sem_grupo:
        raise ValueError(
            f"{len(sem_grupo)} imagem(ns) avaliada(s) sem pseudo-paciente no CSV "
            f"(grupo, id): {sorted(set(sem_grupo))[:10]}; não existe grupo unitário implícito"
        )
    return (
        [mapa[tuple(chave)][0] for chave in chaves],
        [mapa[tuple(chave)][1] for chave in chaves],
    )


def sha256_do_csv(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()
