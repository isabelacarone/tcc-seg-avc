"""Layout e constantes de nome do dataset nnU-Net desta fase (Phase 4).

O nnU-Net não recebe caminhos por argumento: ele lê `nnUNet_raw`,
`nnUNet_preprocessed` e `nnUNet_results` do ambiente, que é o que
`01-ambiente/guarda_nnunet.sh` exporta. Este módulo é o único lugar do pipeline
que traduz essas variáveis em `Path`, e o único que conhece o nome do dataset.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: os nomes são curtos de propósito. O nome do
dataset e o do plano entram **duas vezes** no caminho que o nnU-Net monta
(`nnUNet_preprocessed/<dataset>/<plano>_<config>/...`), e o limite prático de
caminho do Windows é de 260 caracteres sob a raiz de saída — que já é um
caminho absoluto. `Dataset501_AVCTC2D` é o maior nome que cabe com folga.
"""

from __future__ import annotations

import os
from pathlib import Path

# Identificador do dataset no idioma do nnU-Net v2: `Dataset<ID>_<nome>`, com
# ID de três dígitos. 501 fica fora da faixa dos datasets públicos que o
# framework distribui, logo não colide com nada já baixado.
NOME_DATASET = "Dataset501_AVCTC2D"
# Protocolo v2 (Phase 06.1): dataset próprio, para que o split agrupado por
# pseudo-paciente nunca compartilhe pasta com o raw/preprocessed/results do v1.
NOME_DATASET_V2 = "Dataset502_AVCTC2D"

# Um único canal de entrada (HU), logo sempre `_0000`. O nnU-Net exige o
# sufixo de canal nas imagens e a ausência dele nos labels — não é convenção
# nossa, é o que o `SimpleITKIO` usa para parear imagem e rótulo.
SUFIXO_CANAL = "_0000"
EXTENSAO = ".nii.gz"

# D-54: TODO NIfTI desta fase declara spacing (1,0; 1,0). Ver a docstring de
# `conversao.converter` para o porquê.
SPACING_UNIFORME = (1.0, 1.0)

SUBPASTA_IMAGENS_TR = "imagesTr"
SUBPASTA_LABELS_TR = "labelsTr"

# NÃO existe constante para `imagesTs`, e isso é deliberado (P6/D-22): o teste
# está congelado desde o split, e um nome disponível no módulo é o primeiro
# passo para alguém materializá-lo.

ARQUIVO_INDICE_CONVERSAO = "conversao.csv"
ARQUIVO_DATASET_JSON = "dataset.json"
ARQUIVO_SPLITS = "splits_final.json"

VAR_RAW = "nnUNet_raw"
VAR_PREPROCESSED = "nnUNet_preprocessed"
VAR_RESULTS = "nnUNet_results"
VAR_EXECUCAO = "TCC_EXECUCAO_NNUNET"


def _raiz_do_ambiente(nome: str) -> Path:
    """Lê uma raiz do ambiente, com erro que diz como corrigir."""
    valor = os.environ.get(nome)
    if not valor or not valor.strip():
        raise ValueError(
            f"{nome} ausente ou vazia no ambiente; recebido {valor!r}. "
            "Carregue a guarda na MESMA invocação de shell: "
            "`source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet ...` "
            "— estado de shell não persiste entre invocações."
        )
    return Path(valor).expanduser().resolve()


def raiz_raw() -> Path:
    return _raiz_do_ambiente(VAR_RAW)


def raiz_preprocessed() -> Path:
    return _raiz_do_ambiente(VAR_PREPROCESSED)


def raiz_results() -> Path:
    return _raiz_do_ambiente(VAR_RESULTS)


def raiz_execucao() -> Path:
    """Raiz da execução de referência da fase, de nome FIXO.

    É por esta variável que os testes de artefato do plano 04-03 acham a
    execução real. Sem um nome previsível eles pulariam sempre, e a suíte
    ficaria verde por não ter verificado nada.
    """
    return _raiz_do_ambiente(VAR_EXECUCAO)


def pasta_dataset(raiz: Path, nome_dataset: str = NOME_DATASET) -> Path:
    """`<raiz_raw>/Dataset501_AVCTC2D`. `raiz` é parâmetro para que os testes
    possam montar o dataset em `tmp_path` sem mexer no ambiente do processo."""
    return Path(raiz) / nome_dataset


def pasta_imagens_tr(pasta: Path) -> Path:
    return Path(pasta) / SUBPASTA_IMAGENS_TR


def pasta_labels_tr(pasta: Path) -> Path:
    return Path(pasta) / SUBPASTA_LABELS_TR


def caminho_imagem(pasta: Path, case_id: str) -> Path:
    return pasta_imagens_tr(pasta) / f"{case_id}{SUFIXO_CANAL}{EXTENSAO}"


def caminho_label(pasta: Path, case_id: str) -> Path:
    return pasta_labels_tr(pasta) / f"{case_id}{EXTENSAO}"
