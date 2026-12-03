"""`splits_final.json` imposto a partir do split congelado (D-52, D-22).

O nnU-Net faz validação cruzada de 5 folds por conta própria quando não
encontra um `splits_final.json`. Isto aqui é o que o impede: uma **lista com
uma única entrada**, `{"train": [...], "val": [...]}`, com os `case_id` que
vêm do `02-dados/splits/split_interno.csv` congelado em 2026-11-12.

POR QUE UMA ÚNICA ENTRADA
-------------------------
Com uma entrada, `fold 0` é o único fold correto — e qualquer outro valor vira
erro detectável. Isso importa porque `fold >= len(splits)` **não é erro** para
o framework: ele cai num 80:20 aleatório e treina, em silêncio, numa partição
que o artigo não descreve.

ONDE O ARQUIVO É GRAVADO, E POR QUE NOS DOIS LUGARES
-----------------------------------------------------
- `$nnUNet_raw/Dataset501_AVCTC2D/splits_final.json` — porque é **ali** que o
  `ExperimentPlanner.__init__` procura o arquivo, para copiá-lo para
  `nnUNet_preprocessed/` (`default_experiment_planner.py:85-87`). E a função de
  cópia **não sobrescreve**: se o destino já existe, ela compara os conjuntos e
  dispara `AssertionError` quando divergem (`:574-589`). Ou seja, o framework
  nos dá de graça a guarda que a D-52 pediu — uma re-execução com split
  divergente quebra ruidosamente, em vez de treinar na partição errada.
- `02-dados/splits/nnunet/splits_final.json` — **versionado no git**. É texto,
  é pequeno, e é o artefato que prova o critério 2 do ROADMAP para quem lê o
  repositório sem ter `tcc-runs`.

MESMA SELEÇÃO, MESMOS PARÂMETROS, E CONFERÊNCIA CONTRA O ÍNDICE (WR-01)
-----------------------------------------------------------------------
A seleção dos casos é a MESMA função da conversão (`selecionar_casos`) e com os
MESMOS parâmetros: semente e CSV saem da configuração versionada
(`--config`/`--set`), como em `conversao.py`. Antes, este módulo chamava a
seleção com a semente padrão e o CSV padrão, e um `--set semente=...` na
conversão produziria um `imagesTr` que este arquivo não descreve.

No modo raw (padrão), o `conversao.csv` gravado pela conversão é a fonte
auditável: o `{case_id: split}` derivado do `splits_final.json` é conferido
contra ele ANTES de gravar qualquer destino, e qualquer divergência — ou o
índice ausente — é erro, sem nada escrito (D-18, falha fechada). No modo
`--sem-raw` a conferência não roda: é o uso do 04-01, em que o dataset pode
ainda não existir.

O QUE ESTE MÓDULO **NÃO** GARANTE
----------------------------------
Que o treino usou esta partição. Os três modos de falha conhecidos —
(F1) arquivo ausente no momento do treino, que gera 5 folds próprios;
(F2) `fold >= len(splits)`, que faz um 80:20 aleatório e **não** é erro;
(F3) `fold == "all"`, em que `val_keys = tr_keys` — produzem todos um
`splits_final.json` perfeito no disco e um treino em outra partição. Esta é a
**camada 1** de três: a camada 2 é o `assert` nativo da cópia, citado acima, e
a camada 3 é a conferência do log pós-treino, no plano 04-03. A camada 3 não é
redundante.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Mesmo motivo de `conversao.py`: a pasta `04-experimentos` comeca com digito e
# nunca pode aparecer num import (D-16/D-17); executado como script, `__file__`
# e o unico ponto de partida confiavel.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import caminhos  # noqa: E402
from nnunet_trilha_b.conversao import (  # noqa: E402
    CONFIGURACAO_PADRAO,
    case_id_de,
    selecionar_casos,
)
from treinamento.configuracao import carregar_configuracao  # noqa: E402
from treinamento.dados import RegistroSplit, carregar_split  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
CAMINHO_SPLIT_PADRAO = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"
# Copia versionada no git: prova o criterio 2 do ROADMAP para quem le o
# repositorio sem ter a raiz de saida.
CAMINHO_VERSIONADO = (
    RAIZ_REPOSITORIO / "02-dados" / "splits" / "nnunet" / "splits_final.json"
)
# Constante imutável do artefato do v1: `CAMINHO_VERSIONADO` pode ser desviado
# (testes), mas a recusa de sobrescrever o v1 compara sempre com esta.
CAMINHO_VERSIONADO_V1 = CAMINHO_VERSIONADO


def _case_ids(registros: Sequence[RegistroSplit], *, chave: str) -> list[str]:
    if not registros:
        raise ValueError(
            f"{chave!r} ficaria vazio: um lado vazio no splits_final.json faz o "
            "nnU-Net treinar ou validar sobre nada, sem reclamar"
        )
    # Ordem estável, e não a de leitura do CSV: é o que torna a geração
    # idempotente byte a byte.
    identificadores = sorted(case_id_de(r.grupo, r.id) for r in registros)
    if len(set(identificadores)) != len(identificadores):
        raise ValueError(f"{chave!r} tem case_id repetido")
    return identificadores


def gerar_splits(
    casos_treino: Sequence[RegistroSplit],
    casos_validacao: Sequence[RegistroSplit],
) -> list[dict[str, list[str]]]:
    """Lista com UMA entrada `{"train": [...], "val": [...]}` (§2.1)."""
    treino = _case_ids(casos_treino, chave="train")
    validacao = _case_ids(casos_validacao, chave="val")

    intersecao = set(treino) & set(validacao)
    if intersecao:
        # O `nnUNetTrainer` apenas AVISA nesse caso e continua treinando
        # (`nnUNetTrainer.py:652-654`), o que vazaria validação para dentro do
        # treino com uma linha de log que ninguém lê. A guarda tem de ser nossa.
        raise ValueError(
            "train e val se intersectam no splits_final.json; "
            f"{len(intersecao)} case_id em comum, por exemplo "
            f"{sorted(intersecao)[:3]}"
        )
    return [{"train": treino, "val": validacao}]


def escrever_splits(destino: Path, splits: list[dict[str, list[str]]]) -> None:
    """Grava o JSON de forma determinística.

    `newline="\\n"` explícito: no Windows o padrão gravaria `\\r\\n`, e o
    arquivo versionado deixaria de ser comparável byte a byte com o gerado em
    outra máquina.
    """
    if len(splits) != 1:
        raise ValueError(
            f"splits_final.json desta fase tem exatamente uma entrada (D-52); "
            f"recebido {len(splits)}"
        )
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(splits, indent=2, ensure_ascii=False) + "\n"
    with destino.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)


_SPLIT_DA_CHAVE = {"train": "treino", "val": "validacao"}


def conferir_contra_conversao(
    pasta_dataset: Path, splits: list[dict[str, list[str]]]
) -> None:
    """Falha fechado se o `splits_final.json` divergir do `conversao.csv` (WR-01).

    O `conversao.csv` descreve o que de fato está em `imagesTr`; um
    `splits_final.json` que discorde dele treinaria numa partição que nenhum
    artefato registra.
    """
    indice = Path(pasta_dataset) / caminhos.ARQUIVO_INDICE_CONVERSAO
    if not indice.is_file():
        raise ValueError(
            f"conversao.csv ausente em {indice}: sem o índice da conversão não há "
            "contra o que conferir o splits_final.json. Converta o dataset antes, "
            "ou use --sem-raw para gerar só a cópia versionada."
        )
    with indice.open(encoding="utf-8", newline="") as fh:
        do_indice = {linha["case_id"]: linha["split"] for linha in csv.DictReader(fh)}

    dos_splits: dict[str, str] = {}
    for chave, nome_split in _SPLIT_DA_CHAVE.items():
        for case_id in splits[0][chave]:
            dos_splits[case_id] = nome_split

    divergentes = sorted(
        case_id
        for case_id in set(do_indice) | set(dos_splits)
        if do_indice.get(case_id) != dos_splits.get(case_id)
    )
    if divergentes:
        exemplos = [
            f"{case_id}: conversao.csv={do_indice.get(case_id)!r}, "
            f"splits={dos_splits.get(case_id)!r}"
            for case_id in divergentes[:3]
        ]
        raise ValueError(
            f"splits_final.json diverge do conversao.csv em {indice}: "
            f"{len(divergentes)} case_id divergentes, por exemplo {exemplos}. "
            "Conversão e splits precisam da mesma semente e do mesmo CSV."
        )


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Gera o splits_final.json da Trilha B a partir do split congelado "
            "(D-52), nas duas posições em que ele precisa existir."
        )
    )
    parser.add_argument(
        "--config",
        default=CONFIGURACAO_PADRAO,
        help="YAML do experimento; dele saem a semente e o CSV, como na conversão",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "split interno congelado (D-22); por padrão, o declarado em "
            "preprocessamento.caminho_split_interno. O split `teste` é "
            "inalcançável daqui"
        ),
    )
    parser.add_argument(
        "--destino-raw",
        default=None,
        help=(
            "pasta do dataset; por padrão, $nnUNet_raw/"
            f"{caminhos.NOME_DATASET} (exportada por guarda_nnunet.sh)"
        ),
    )
    parser.add_argument(
        "--destino-versionado",
        default=None,
        help=(
            "arquivo da cópia versionada; por padrão, "
            "02-dados/splits/nnunet/splits_final.json (o do v1). Obrigatório "
            "quando o split não é o do v1, por exemplo "
            "02-dados/splits/v2/nnunet/splits_final.json"
        ),
    )
    parser.add_argument(
        "--sem-raw",
        action="store_true",
        default=False,
        help=(
            "gerar apenas a cópia versionada em 02-dados/splits/nnunet/. Existe "
            "para que o artefato do critério 2 possa ser produzido antes de o "
            "dataset ser convertido, numa máquina sem as raízes do nnU-Net. "
            "Neste modo a conferência contra o conversao.csv não roda."
        ),
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="CHAVE=VALOR",
        help="override de configuração, repetível. Chave inexistente é erro.",
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    parser = construir_parser()
    opcoes = parser.parse_args(argumentos)

    config = carregar_configuracao(opcoes.config, opcoes.overrides)
    caminho_csv = Path(opcoes.csv or config.preprocessamento.caminho_split_interno)
    if not caminho_csv.is_absolute():
        caminho_csv = (RAIZ_REPOSITORIO / caminho_csv).resolve()

    # Antes de ler o split e de qualquer escrita (T-06.1-67): um split que não
    # é o do v1 não pode cair, por omissão, em cima do splits_final.json do v1.
    split_do_v1 = caminho_csv.resolve() == CAMINHO_SPLIT_PADRAO.resolve()
    if opcoes.destino_versionado:
        destino_versionado = Path(opcoes.destino_versionado)
        if not destino_versionado.is_absolute():
            destino_versionado = (RAIZ_REPOSITORIO / destino_versionado).resolve()
    else:
        destino_versionado = CAMINHO_VERSIONADO
    if not split_do_v1 and (
        destino_versionado.resolve() == CAMINHO_VERSIONADO_V1.resolve()
    ):
        raise ValueError(
            f"o split {caminho_csv} não é o do v1 e o padrão sobrescreveria o "
            "splits_final.json do v1; passe --destino-versionado "
            "02-dados/splits/v2/nnunet/splits_final.json"
        )

    # `carregar_split`, nunca `ler_registros`: a guarda da D-22 mora na
    # primeira. A seleção é a MESMA função da conversão, e não uma cópia — um
    # splits_final.json que discordasse do conteúdo de `imagesTr` quebraria o
    # treino com um KeyError no melhor caso. E com a MESMA semente (WR-01).
    selecionados = selecionar_casos(
        carregar_split(caminho_csv, "treino"),
        carregar_split(caminho_csv, "validacao"),
        semente=config.semente,
    )
    splits = gerar_splits(
        [r for r in selecionados if r.split == "treino"],
        [r for r in selecionados if r.split == "validacao"],
    )

    destinos = [destino_versionado]
    if not opcoes.sem_raw:
        # Split que não é o do v1 nunca cai, por omissão, no raw do Dataset501.
        nome_dataset = caminhos.NOME_DATASET if split_do_v1 else caminhos.NOME_DATASET_V2
        pasta = (
            Path(opcoes.destino_raw).resolve()
            if opcoes.destino_raw
            else caminhos.pasta_dataset(caminhos.raiz_raw(), nome_dataset)
        )
        # Antes do laço de escrita: se diverge, nada é gravado.
        conferir_contra_conversao(pasta, splits)
        destinos.append(pasta / caminhos.ARQUIVO_SPLITS)

    for destino in destinos:
        escrever_splits(destino, splits)
        print(f"splits: {destino}")
    print(
        f"splits: train={len(splits[0]['train'])} val={len(splits[0]['val'])} "
        "(uma única entrada; fold 0 é o único correto)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
