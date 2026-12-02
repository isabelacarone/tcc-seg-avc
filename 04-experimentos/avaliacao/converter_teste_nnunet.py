"""Imagens do teste congelado no formato de entrada do nnU-Net (SEG-04b).

Gera, para cada registro do split de teste, um `<case_id>_0000.nii.gz` com o
HU do cache, e o índice `conversao_teste.csv` que leva cada `case_id` de volta
a `(grupo, id)`. É este índice que `nnunet_trilha_b/exportar_predicoes.py`
recebe em `--conversao-csv` quando exporta as predições do teste.

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/converter_teste_nnunet.py \\
        --config 04-experimentos/configuracoes/unet-base.yaml \\
        --checkpoint <nnUNet_results>/Dataset501_AVCTC2D/<...>/fold_0/checkpoint_final.pth

`--config` e `--checkpoint` são OBRIGATÓRIOS e não têm padrão (D-92). O YAML
decide qual split é lido (e, por `DATASETS_POR_SPLIT`, qual dataset do nnU-Net o
checkpoint tem de ser); um padrão silencioso em `unet-base.yaml` (v1) lia o
teste v1 sempre que o argumento era esquecido.

POR QUE ESTE MÓDULO MORA EM `avaliacao/`, E NÃO EM `nnunet_trilha_b/` (D-22, P6)
-------------------------------------------------------------------------------
`nnunet_trilha_b/conversao.py` obtém os registros pela guarda de treino, que
recusa o teste, e `nnunet_trilha_b/caminhos.py` NÃO tem constante para
`imagesTs`. As duas ausências são deliberadas e não são relaxadas aqui: a ponte
para o teste é construída do lado que tem permissão de ler o split congelado.
Daqui só se IMPORTA o que é receita — `case_id_de`, `COLUNAS_CONVERSAO`, a
montagem da imagem 2D e as constantes de nome —, para que as imagens do teste
saiam pelo mesmo caminho de código das de treino.

POR QUE O DESTINO FICA FORA DO DATASET DO nnU-Net
-------------------------------------------------
O destino padrão é `<raiz_saida>/nnunet/entrada-teste/` (v1) ou `entrada-teste-v2/`
(v2), fora de `nnUNet_raw/Dataset<NNN>_*/`, e qualquer destino chamado `imagesTs`
ou dentro de QUALQUER dataset (`^Dataset\\d{3}_`, não só o 501) é recusado. Materializar `imagesTs` dentro do dataset é o
convite para um `nnUNetv2_predict -i imagesTs` meses depois, sobre um teste que
já foi lido (docstring de `caminhos.py`).

A INTENSIDADE NÃO É TOCADA (D-49) E O SPACING É UNIFORME (D-54)
--------------------------------------------------------------
HU `int16` entregue como está, sem offset e sem reescala, com spacing
(1,0; 1,0) — exatamente como o treino foi convertido. Qualquer diferença aqui
faria o modelo ver no teste uma distribuição que não viu no treino. As
métricas em mm da Phase 5 saem das colunas `spacing_efetivo_*` do índice.

**Nenhum label é escrito:** o teste entrega imagem ao framework, nunca máscara.

EXECUÇÃO ÚNICA E ÁRVORE LIMPA
-----------------------------
Um `conversao_teste.csv` já presente no destino é erro, e não há opção de
forçar, pela mesma razão de `inferir_teste.py`. E a conversão É a leitura do
teste no caminho do nnU-Net, então a árvore git suja é recusada antes de
qualquer registro ser lido (D-13).

REGISTRO GLOBAL E GUARDA DE DATASET (Phase 06.1: D-80, D-91, D-92)
-----------------------------------------------------------------
A trava por diretório acima só vale para o MESMO destino. Depois das validações
baratas e ANTES de `carregar_split_de_avaliacao`, a conversão (1) exige que o
checkpoint pertença ao dataset do nnU-Net que o split do `--config` pede — pelo
NOME das pastas do caminho, e sem nome de dataset identificável a resposta é
recusa (falha fechada) — e (2) reserva a leitura no registro global (etapa
`conversao`). A recusa de (1) não consome a reserva. Como defesa em
profundidade, depois de ler o split confere-se que nenhum (grupo, id) do teste
está no treino ou na validação do `conversao.csv` do dataset do checkpoint: se
estiver, a reserva já foi consumida e nenhuma imagem é gravada.

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao.dados_avaliacao import carregar_split_de_avaliacao  # noqa: E402
from avaliacao.inferir_teste import exigir_arvore_limpa  # noqa: E402
from avaliacao.registro_leituras import (  # noqa: E402
    CheckpointDeOutroSplit,
    raiz_do_registro,
    reservar_leitura,
    sha256_de_arquivo,
)
from nnunet_trilha_b import caminhos  # noqa: E402
from nnunet_trilha_b.conversao import (  # noqa: E402
    COLUNAS_CONVERSAO,
    _imagem_2d,
    case_id_de,
)
from preprocessamento.materializar import escrever_csv, raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    carregar_configuracao,
    resolver_contido,
    resolver_raiz_saida,
)
from treinamento.proveniencia import commit_git  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

SPLIT_DESTA_CLI: str = "teste"

# Um dataset do nnU-Net v2 chama-se `Dataset<ID de três dígitos>_<nome>`. A regra
# é o PADRÃO, e não a lista de nomes que já existem: o v2 do protocolo ganha o
# 502, e o próximo dataset de amanhã não pode virar uma brecha (T-06.1-16).
_PADRAO_DATASET = re.compile(r"^Dataset\d{3}_")

# D-92: cada split de treino tem o seu dataset nnU-Net, e o checkpoint que converte
# o teste de um split tem de ser do dataset daquele split. Chave: caminho do split
# relativo ao repositório, em separador `/`. Split fora da tabela é erro.
DATASETS_POR_SPLIT: dict[str, str] = {
    "02-dados/splits/split_interno.csv": "Dataset501_AVCTC2D",
    "02-dados/splits/v2/split_interno.csv": "Dataset502_AVCTC2D",
}
# Destino padrão de cada dataset. O diretório `entrada-teste` do v1 já existe em
# disco e tem o `conversao_teste.csv` que serve de trava; o v2 ganha o seu.
DESTINOS_POR_DATASET: dict[str, str] = {
    "Dataset501_AVCTC2D": "entrada-teste",
    "Dataset502_AVCTC2D": "entrada-teste-v2",
}
DATASET_PADRAO = "Dataset501_AVCTC2D"

# Splits do `conversao.csv` que o modelo viu ao treinar. O teste não pode estar
# em nenhum deles.
SPLITS_DE_AJUSTE: frozenset[str] = frozenset({"treino", "validacao"})

ARQUIVO_INDICE_TESTE: str = "conversao_teste.csv"

# `<raiz_saida>/nnunet/entrada-teste`: irmão de `raw/`, `preprocessed/` e
# `results/`, nunca dentro deles.
SUBPASTA_NNUNET = "nnunet"
NOME_DIRETORIO_ENTRADA = "entrada-teste"

# O ÚNICO uso do nome neste módulo é para recusá-lo (ver a docstring).
NOME_DIRETORIO_RECUSADO = "imagesTs"


def destino_padrao(raiz_saida: Path, nome_dataset: str = DATASET_PADRAO) -> Path:
    """`<raiz_saida>/nnunet/<entrada-teste do dataset>`; dataset sem destino é erro."""
    if nome_dataset not in DESTINOS_POR_DATASET:
        raise ValueError(
            f"sem destino padrão para o dataset {nome_dataset!r}; conhecidos: "
            f"{sorted(DESTINOS_POR_DATASET)}"
        )
    return Path(raiz_saida) / SUBPASTA_NNUNET / DESTINOS_POR_DATASET[nome_dataset]


def dataset_esperado_do_split(
    caminho_split: Path | str, repositorio: Path = RAIZ_REPOSITORIO
) -> str:
    """Dataset do nnU-Net que o split do `--config` exige (D-92). Fora da tabela: erro.

    Caminho relativo ou absoluto DENTRO do repositório dá a mesma chave, e o
    separador do Windows é normalizado. Um absoluto de fora do repositório nunca
    está na tabela: não há como saber a que dataset pertence, e adivinhar seria
    deixar passar um checkpoint de outro split.
    """
    caminho = Path(str(caminho_split).replace("\\", "/"))
    if caminho.is_absolute():
        try:
            caminho = caminho.resolve().relative_to(Path(repositorio).resolve())
        except ValueError:
            pass
    chave = caminho.as_posix()
    if chave not in DATASETS_POR_SPLIT:
        raise ValueError(
            f"o split {chave!r} não tem dataset nnU-Net conhecido; esperado um de "
            f"{sorted(DATASETS_POR_SPLIT)}. Sem o dataset não há como provar que o "
            "checkpoint foi treinado neste split (D-92)."
        )
    return DATASETS_POR_SPLIT[chave]


def exigir_checkpoint_do_dataset(
    caminho_checkpoint: Path | str, dataset_esperado: str
) -> None:
    """Recusa checkpoint de outro dataset nnU-Net, ou sem dataset identificável (D-92).

    O dataset do checkpoint é lido do NOME das pastas do caminho
    (`<nnUNet_results>/Dataset501_AVCTC2D/...`): o `checkpoint_final.pth` do
    nnU-Net não grava o split. Falha fechada: nenhuma parte `Dataset<NNN>_` é
    recusa, e não "sem dataset = aceito"; mais de um dataset no caminho, ou um
    diferente do esperado, também.
    """
    encontrados = [
        parte for parte in Path(caminho_checkpoint).parts if _PADRAO_DATASET.match(parte)
    ]
    if not encontrados:
        raise CheckpointDeOutroSplit(
            f"o caminho do checkpoint {Path(caminho_checkpoint)} não tem nenhuma "
            f"pasta Dataset<NNN>_*: não há como saber em que split ele foi treinado "
            f"e a resposta, sem dataset identificável, é recusa (esperado "
            f"{dataset_esperado!r}). Aponte para o checkpoint dentro de nnUNet_results."
        )
    divergentes = [parte for parte in encontrados if parte != dataset_esperado]
    if divergentes:
        raise CheckpointDeOutroSplit(
            f"o checkpoint {Path(caminho_checkpoint)} é do dataset "
            f"{sorted(set(encontrados))}, e o split do --config pede "
            f"{dataset_esperado!r}; o modelo viu, no treino, imagens que este "
            "split põe no teste, e o número lido assim não se defende (D-92)."
        )


def _exigir_destino_permitido(destino: Path) -> None:
    """Recusa `imagesTs` e qualquer lugar dentro do dataset do nnU-Net."""
    if destino.name == NOME_DIRETORIO_RECUSADO:
        raise ValueError(
            f"destino recusado: {destino}. Um diretório chamado "
            f"{NOME_DIRETORIO_RECUSADO!r} é o convite para um nnUNetv2_predict "
            "sobre o teste meses depois (P6/D-22); use o destino padrão."
        )
    for parte in destino.parts:
        if _PADRAO_DATASET.match(parte):
            raise ValueError(
                f"destino recusado: {destino}. As imagens do teste não entram em "
                f"nenhum dataset do nnU-Net ({parte!r} casa Dataset<NNN>_*; "
                "P6/D-22, T-06.1-16); use o destino padrão, fora de nnUNet_raw."
            )


def _exigir_conversao_ausente(destino: Path) -> None:
    indice = destino / ARQUIVO_INDICE_TESTE
    if indice.is_file():
        raise ValueError(
            f"o teste congelado já foi convertido neste destino: {indice}. Não há "
            "opção de forçar; apagar o diretório à mão é decisão da pesquisadora."
        )


def _ids_de_ajuste_do_indice(caminho_conversao: Path) -> set[tuple[str, str]]:
    """(grupo, id) com split treino/validacao no `conversao.csv` do dataset.

    Lido como texto, e não com `csv`: o teste AST deste módulo proíbe leitor de
    CSV (é por ali que o congelamento vazaria), e o `conversao.csv` não é o
    split. A leitura é de falha fechada: linha com número de campos diferente do
    cabeçalho (um campo com vírgula, por exemplo) é erro, nunca linha ignorada.
    """
    caminho = Path(caminho_conversao)
    if not caminho.is_file():
        raise ValueError(
            f"conversao.csv ausente em {caminho}: sem o índice do dataset não há "
            "como conferir que o modelo não viu o teste no treino. Aponte "
            "nnUNet_raw para o dataset do checkpoint (guarda_nnunet.sh)."
        )
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    if not linhas:
        raise ValueError(f"conversao.csv vazio em {caminho}")
    cabecalho = linhas[0].split(",")
    faltam = [coluna for coluna in ("id", "grupo", "split") if coluna not in cabecalho]
    if faltam:
        raise ValueError(f"conversao.csv em {caminho} sem as colunas {faltam}")
    ids: set[tuple[str, str]] = set()
    for numero, linha in enumerate(linhas[1:], start=2):
        if not linha.strip():
            continue
        campos = linha.split(",")
        if len(campos) != len(cabecalho):
            raise ValueError(
                f"conversao.csv em {caminho}, linha {numero}: {len(campos)} campos "
                f"para {len(cabecalho)} colunas; a leitura é de falha fechada."
            )
        registro = dict(zip(cabecalho, campos))
        if registro["split"] in SPLITS_DE_AJUSTE:
            ids.add((registro["grupo"], registro["id"]))
    return ids


def converter_teste(
    *,
    caminho_csv: Path,
    raiz_cache: Path,
    destino: Path,
    caminho_checkpoint: Path,
    dataset_esperado: str,
    raiz_registro: Path,
    caminho_conversao_treino: Path | None = None,
    repositorio: Path = RAIZ_REPOSITORIO,
) -> int:
    """Converte o teste congelado e devolve o número de imagens gravadas.

    Ordem: destino permitido, árvore limpa, conversão ausente, dataset do
    checkpoint (D-92) e reserva no registro global (D-80) são conferidos ANTES
    de `carregar_split_de_avaliacao`; nada é criado no disco antes disso, e as
    recusas de pré-condição não consomem a reserva. `repositorio` é parâmetro
    para que os testes usem um git temporário.

    `caminho_conversao_treino` é o `conversao.csv` do dataset do checkpoint: com
    ele, nenhum (grupo, id) do teste pode estar no treino ou na validação dele
    (defesa em profundidade, T-06.1-13). Sem ele a conferência é pulada, e o
    `principal` sempre o passa.
    """
    destino = Path(destino)
    _exigir_destino_permitido(destino)
    exigir_arvore_limpa(Path(repositorio))
    _exigir_conversao_ausente(destino)

    caminho_checkpoint = Path(caminho_checkpoint)
    exigir_checkpoint_do_dataset(caminho_checkpoint, dataset_esperado)
    if not caminho_checkpoint.is_file():
        raise FileNotFoundError(
            f"checkpoint ausente em {caminho_checkpoint}: o registro identifica o "
            "modelo pelo sha256 do arquivo."
        )
    # Lido ANTES da reserva (é barato e não toca o teste): índice ausente ou
    # malformado é pré-condição, não consome a leitura.
    ids_de_ajuste = (
        _ids_de_ajuste_do_indice(caminho_conversao_treino)
        if caminho_conversao_treino is not None
        else None
    )

    # D-80: a trava é do split lido e do modelo que o lê, não do `--destino`.
    reservar_leitura(
        raiz_registro,
        caminho_split=Path(caminho_csv),
        split=SPLIT_DESTA_CLI,
        sha256_checkpoint=sha256_de_arquivo(caminho_checkpoint),
        etapa="conversao",
        contexto={
            "destino": str(destino),
            "commit_git": commit_git(Path(repositorio))["commit"],
        },
    )

    raiz_cache = Path(raiz_cache).resolve()
    # A ÚNICA leitura do split congelado neste módulo.
    registros = carregar_split_de_avaliacao(Path(caminho_csv), SPLIT_DESTA_CLI)
    if not registros:
        raise ValueError(f"nenhum registro {SPLIT_DESTA_CLI!r} em {caminho_csv}")
    if ids_de_ajuste is not None:
        vazados = sorted(
            f"{registro.grupo}/{registro.id}"
            for registro in registros
            if (registro.grupo, registro.id) in ids_de_ajuste
        )
        if vazados:
            raise ValueError(
                f"{len(vazados)} imagem(ns) do teste, por exemplo {vazados[:3]}, "
                f"estão no treino ou na validação do conversao.csv do dataset "
                f"{dataset_esperado!r}: o modelo já as viu. A reserva da leitura "
                "JÁ foi consumida (o split foi lido) e nenhuma imagem foi gravada; "
                "reabri-la é apagar o arquivo do registro à mão, decisão da "
                "pesquisadora, depois de entender por que o split e o dataset divergem."
            )

    destino.mkdir(parents=True, exist_ok=True)
    linhas: list[dict[str, str]] = []
    for registro in registros:
        case_id = case_id_de(registro.grupo, registro.id)
        # T-04-01: contenção em toda montagem de caminho a partir do CSV.
        origem_hu = resolver_contido(
            raiz_cache, registro.caminho_hu, descricao="caminho_hu do split"
        )
        hu = np.load(origem_hu)
        nome = f"{case_id}{caminhos.SUFIXO_CANAL}{caminhos.EXTENSAO}"
        destino_imagem = resolver_contido(
            destino, nome, descricao=f"a imagem do caso {case_id!r}"
        )
        # D-49: HU como está; a mesma receita de `conversao.converter`.
        sitk.WriteImage(
            _imagem_2d(hu.astype(np.int16, copy=False)), str(destino_imagem)
        )
        linhas.append(
            {
                "id": registro.id,
                "grupo": registro.grupo,
                "classe": registro.classe,
                "split": registro.split,
                "case_id": case_id,
                "caminho_imagem": nome,
                # Sem label, de propósito: a coluna existe para o índice ter a
                # forma de `conversao.csv`, e fica vazia.
                "caminho_label": "",
                "spacing_efetivo_linha": f"{registro.spacing_efetivo_linha:.6f}",
                "spacing_efetivo_coluna": f"{registro.spacing_efetivo_coluna:.6f}",
            }
        )

    # O índice por ÚLTIMO: ele é a trava de execução única, e só pode existir
    # quando todas as imagens já estão no disco.
    escrever_csv(destino / ARQUIVO_INDICE_TESTE, COLUNAS_CONVERSAO, linhas)
    return len(linhas)


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Converte as imagens do teste congelado para a entrada do nnU-Net, "
            "fora do dataset e sem labels (SEG-04b)."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "YAML do experimento (obrigatório, sem padrão: D-92); dele saem a raiz "
            "de saída, a versão do cache e o split"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "checkpoint_final.pth do nnU-Net, dentro de nnUNet_results; só dele saem "
            "o sha256 (identidade do modelo) e o dataset, e o arquivo não é aberto"
        ),
    )
    parser.add_argument(
        "--destino",
        default=None,
        help=(
            "diretório de saída; por padrão, <raiz_saida>/nnunet/entrada-teste "
            "(v1) ou entrada-teste-v2 (v2), conforme o split do --config"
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


def _resolver_caminho(valor: str) -> Path:
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)
    config = carregar_configuracao(str(_resolver_caminho(opcoes.config)), opcoes.overrides)
    caminho_split = config.preprocessamento.caminho_split_interno
    # Split fora da tabela é erro aqui, antes de qualquer outra coisa.
    dataset_esperado = dataset_esperado_do_split(caminho_split)
    raiz_saida = resolver_raiz_saida(config.saida.raiz)
    destino = (
        Path(opcoes.destino).resolve()
        if opcoes.destino
        else destino_padrao(raiz_saida, dataset_esperado)
    )
    quantidade = converter_teste(
        caminho_csv=_resolver_caminho(caminho_split),
        raiz_cache=raiz_do_cache(raiz_saida, config.preprocessamento.versao_cache),
        destino=destino,
        caminho_checkpoint=Path(opcoes.checkpoint),
        dataset_esperado=dataset_esperado,
        raiz_registro=raiz_do_registro(raiz_saida),
        caminho_conversao_treino=(
            caminhos.pasta_dataset(caminhos.raiz_raw(), dataset_esperado)
            / caminhos.ARQUIVO_INDICE_CONVERSAO
        ),
    )
    print(f"converter_teste_nnunet: {quantidade} imagens do teste em {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
