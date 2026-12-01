"""Carregamento dos splits para treino (Seção 2.6; PREP-06, D-22).

O conjunto de teste é congelado desde a geração do split, e esta é a guarda
que o protege **por construção**: `carregar_split` aceita apenas `"treino"` e
`"validacao"`. Não existe parâmetro, flag ou variável de ambiente que libere
`"teste"` — quem precisa do teste usa `avaliacao.dados_avaliacao`, que vive em
outro pacote.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: a função de avaliação mora em pacote
separado de propósito. Se ela morasse neste módulo, todo código de treino que
importa `treinamento.dados` já teria o teste a uma linha de distância, e a
proibição de D-22 viraria comentário. Em pacote separado, ler o teste dentro
do treino exige um `import` que salta aos olhos no diff e é detectável
automaticamente — `test_nenhum_modulo_de_treinamento_importa_avaliacao`.

O retorno é `list`, não DataFrame: arrastar pandas para o laço de treino
custaria memória e tempo por lote sem oferecer nada que o laço use.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path

SPLITS_DE_TREINO: frozenset[str] = frozenset({"treino", "validacao"})

# NOME do split congelado, e não acesso a ele: `carregar_split` continua
# recusando-o. Existe para que quem só ROTULA artefatos do teste — o exportador
# do nnU-Net, que lê um índice gerado por `avaliacao/` e nunca o CSV de split —
# não precise do literal nem importe `avaliacao` (05-01; guarda AST em
# `test_converter_teste_nnunet.py`).
SPLIT_TESTE: str = "teste"


@dataclass(frozen=True)
class RegistroSplit:
    """Uma linha de `split_interno.csv` / `split_externo.csv` (PREP-05)."""

    id: str
    grupo: str
    classe: str
    rotulo: int
    caminho_hu: str
    caminho_mascara: str
    split: str
    tercil: int
    estrato: str
    area_px: int
    area_mm2: float
    fracao_area: float
    linhas_validas: int
    colunas_validas: int
    spacing_efetivo_linha: float
    spacing_efetivo_coluna: float
    alvo_trilha_b: bool
    avaliacao_trilha_b: bool
    sha256_pixeldata: str


# Chaveado pelo NOME do tipo porque `from __future__ import annotations` deixa
# `field.type` como string: um dicionário chaveado pelo tipo real nunca casaria.
_CONVERSORES = {
    "int": int,
    "float": float,
    "str": str,
    "bool": lambda texto: {"true": True, "false": False}[str(texto).strip().lower()],
}


def _converter(linha: dict[str, str]) -> RegistroSplit:
    valores = {}
    for campo in fields(RegistroSplit):
        if campo.name not in linha:
            raise ValueError(
                f"coluna ausente no CSV de split: {campo.name!r}; "
                f"colunas encontradas: {sorted(linha)}"
            )
        nome_tipo = campo.type if isinstance(campo.type, str) else campo.type.__name__
        valores[campo.name] = _CONVERSORES[nome_tipo](linha[campo.name])
    return RegistroSplit(**valores)


def ler_registros(caminho_csv: Path, split: str) -> list[RegistroSplit]:
    """Lê as linhas do CSV cujo `split` é o pedido, sem julgar qual é.

    A guarda de D-22 **não** mora aqui: esta função é compartilhada com o
    pacote de avaliação, que legitimamente lê `teste` e `externo`. Quem aplica
    a restrição é `carregar_split`.
    """
    caminho = Path(caminho_csv)
    if not caminho.is_file():
        raise FileNotFoundError(f"CSV de split ausente em {caminho}")
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        registros = [_converter(linha) for linha in csv.DictReader(fh) if linha["split"] == split]
    if not registros:
        raise ValueError(
            f"nenhuma linha com split={split!r} em {caminho.name}; "
            "um split vazio em silêncio treinaria sobre nada"
        )
    return registros


def carregar_split(caminho_csv: Path, split: str) -> list[RegistroSplit]:
    """Carrega um split de treino. O teste congelado é inacessível aqui (D-22, PREP-06)."""
    if split not in SPLITS_DE_TREINO:
        raise ValueError(
            f"carregar_split aceita apenas {sorted(SPLITS_DE_TREINO)}; recebido {split!r}. "
            "O teste congelado só é legível por "
            "avaliacao.dados_avaliacao.carregar_split_de_avaliacao (D-22)."
        )
    return ler_registros(caminho_csv, split)
