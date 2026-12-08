"""Leitura guardada do split v2: só treino e validação, com pseudo-paciente (D-97, D-100).

A parte descritiva da Fase 7 não pode tocar o teste v2, congelado desde o split e
lido uma única vez pelo 06.1-16. Esta é a única porta de entrada do pacote
`analises/` para as linhas do split, e ela tem duas travas:

1. `splits` é validado contra `SPLITS_DESCRITIVOS` **antes de abrir qualquer
   arquivo**; qualquer outro valor é `ValueError`.
2. Cada split é lido por `treinamento.dados.carregar_split`, que recusa o teste por
   construção (D-22). Nunca pela leitura genérica do mesmo módulo, que é
   compartilhada com a avaliação e não julga qual split lê.

Este módulo não declara nenhuma constante igual ao nome do teste ou do externo: a
mensagem de recusa monta o texto a partir do valor recebido, e o teste AST de
`test_analises_guarda_teste.py` falha se um desses literais aparecer no pacote.

O pseudo-paciente vem do `pseudo_pacientes.csv` (`ler_pseudo_pacientes`), não do
split: a coluna `pseudo_paciente` do CSV v2 não está em `RegistroSplit`. Imagem sem
pseudo-paciente é erro, nunca grupo unitário implícito (T-06.1-48).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from avaliacao.mapa_pseudo_pacientes import ler_pseudo_pacientes, unidades_das_imagens
from treinamento.dados import RegistroSplit, carregar_split

SPLITS_DESCRITIVOS: tuple[str, ...] = ("treino", "validacao")


@dataclass(frozen=True)
class ImagemDescritiva:
    """Uma imagem de treino ou validação com a unidade do IC por pseudo-paciente."""

    registro: RegistroSplit
    pseudo_paciente: str
    classe_do_grupo: str


def carregar_treino_validacao(
    caminho_split: Path,
    caminho_pseudo_pacientes: Path,
    splits: Sequence[str] = SPLITS_DESCRITIVOS,
) -> list[ImagemDescritiva]:
    """Imagens dos `splits` pedidos, ordenadas por `(split, grupo, id)`.

    Levanta `ValueError` se `splits` for vazio ou contiver algo fora de
    `SPLITS_DESCRITIVOS`, sem abrir arquivo. Falha fechada se alguma imagem não
    tiver pseudo-paciente no CSV.
    """
    pedidos = tuple(splits)
    if not pedidos:
        raise ValueError(f"nenhum split pedido; esperado algum entre {list(SPLITS_DESCRITIVOS)}")
    recusados = [split for split in pedidos if split not in SPLITS_DESCRITIVOS]
    if recusados:
        raise ValueError(
            f"a análise descritiva lê apenas {list(SPLITS_DESCRITIVOS)}; "
            f"recebido {recusados!r} (D-97)"
        )

    imagens: list[ImagemDescritiva] = []
    for split in dict.fromkeys(pedidos):
        registros = carregar_split(Path(caminho_split), split)
        mapa = ler_pseudo_pacientes(Path(caminho_pseudo_pacientes), split)
        pseudo, classes = unidades_das_imagens([(r.grupo, r.id) for r in registros], mapa)
        imagens.extend(
            ImagemDescritiva(registro=r, pseudo_paciente=p, classe_do_grupo=c)
            for r, p, c in zip(registros, pseudo, classes)
        )
    imagens.sort(key=lambda im: (im.registro.split, im.registro.grupo, im.registro.id))
    return imagens
