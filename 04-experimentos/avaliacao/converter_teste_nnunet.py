"""Imagens do teste congelado no formato de entrada do nnU-Net (SEG-04b).

Gera, para cada registro do split de teste, um `<case_id>_0000.nii.gz` com o
HU do cache, e o índice `conversao_teste.csv` que leva cada `case_id` de volta
a `(grupo, id)`. É este índice que `nnunet_trilha_b/exportar_predicoes.py`
recebe em `--conversao-csv` quando exporta as predições do teste.

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/converter_teste_nnunet.py \\
        --config 04-experimentos/configuracoes/unet-base.yaml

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
O destino padrão é `<raiz_saida>/nnunet/entrada-teste/`, fora de
`nnUNet_raw/Dataset501_AVCTC2D/`, e qualquer destino chamado `imagesTs` ou
dentro do dataset é recusado. Materializar `imagesTs` dentro do dataset é o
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

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao.dados_avaliacao import carregar_split_de_avaliacao  # noqa: E402
from avaliacao.inferir_teste import exigir_arvore_limpa  # noqa: E402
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

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
CONFIGURACAO_PADRAO = "04-experimentos/configuracoes/unet-base.yaml"

SPLIT_DESTA_CLI: str = "teste"

ARQUIVO_INDICE_TESTE: str = "conversao_teste.csv"

# `<raiz_saida>/nnunet/entrada-teste`: irmão de `raw/`, `preprocessed/` e
# `results/`, nunca dentro deles.
SUBPASTA_NNUNET = "nnunet"
NOME_DIRETORIO_ENTRADA = "entrada-teste"

# O ÚNICO uso do nome neste módulo é para recusá-lo (ver a docstring).
NOME_DIRETORIO_RECUSADO = "imagesTs"


def destino_padrao(raiz_saida: Path) -> Path:
    return Path(raiz_saida) / SUBPASTA_NNUNET / NOME_DIRETORIO_ENTRADA


def _exigir_destino_permitido(destino: Path) -> None:
    """Recusa `imagesTs` e qualquer lugar dentro do dataset do nnU-Net."""
    if destino.name == NOME_DIRETORIO_RECUSADO:
        raise ValueError(
            f"destino recusado: {destino}. Um diretório chamado "
            f"{NOME_DIRETORIO_RECUSADO!r} é o convite para um nnUNetv2_predict "
            "sobre o teste meses depois (P6/D-22); use o destino padrão."
        )
    if caminhos.NOME_DATASET in destino.parts:
        raise ValueError(
            f"destino recusado: {destino}. As imagens do teste não entram no "
            f"dataset {caminhos.NOME_DATASET} do nnU-Net (P6/D-22); use o "
            "destino padrão, fora de nnUNet_raw."
        )


def _exigir_conversao_ausente(destino: Path) -> None:
    indice = destino / ARQUIVO_INDICE_TESTE
    if indice.is_file():
        raise ValueError(
            f"o teste congelado já foi convertido neste destino: {indice}. Não há "
            "opção de forçar; apagar o diretório à mão é decisão da pesquisadora."
        )


def converter_teste(
    *,
    caminho_csv: Path,
    raiz_cache: Path,
    destino: Path,
    repositorio: Path = RAIZ_REPOSITORIO,
) -> int:
    """Converte o teste congelado e devolve o número de imagens gravadas.

    Ordem: destino permitido, árvore limpa e conversão ausente são conferidos
    ANTES de `carregar_split_de_avaliacao`; nada é criado no disco antes disso.
    `repositorio` é parâmetro para que os testes usem um git temporário.
    """
    destino = Path(destino)
    _exigir_destino_permitido(destino)
    exigir_arvore_limpa(Path(repositorio))
    _exigir_conversao_ausente(destino)

    raiz_cache = Path(raiz_cache).resolve()
    # A ÚNICA leitura do split congelado neste módulo.
    registros = carregar_split_de_avaliacao(Path(caminho_csv), SPLIT_DESTA_CLI)
    if not registros:
        raise ValueError(f"nenhum registro {SPLIT_DESTA_CLI!r} em {caminho_csv}")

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
        default=CONFIGURACAO_PADRAO,
        help="YAML do experimento; dele saem a raiz de saída, a versão do cache e o split",
    )
    parser.add_argument(
        "--destino",
        default=None,
        help="diretório de saída; por padrão, <raiz_saida>/nnunet/entrada-teste",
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
    raiz_saida = resolver_raiz_saida(config.saida.raiz)
    destino = (
        Path(opcoes.destino).resolve() if opcoes.destino else destino_padrao(raiz_saida)
    )
    quantidade = converter_teste(
        caminho_csv=_resolver_caminho(config.preprocessamento.caminho_split_interno),
        raiz_cache=raiz_do_cache(raiz_saida, config.preprocessamento.versao_cache),
        destino=destino,
    )
    print(f"converter_teste_nnunet: {quantidade} imagens do teste em {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
