"""Conversão do cache da Phase 2 para o formato nnU-Net v2 (SEG-03, critério 1).

Materializa cada imagem selecionada do `split_interno.csv` como um par
`imagesTr/<case_id>_0000.nii.gz` + `labelsTr/<case_id>.nii.gz`, escreve o
`dataset.json` da v2 e um índice `conversao.csv` reversível. A conversão é
**idempotente byte a byte**: rodar duas vezes sobre a mesma entrada produz os
mesmos arquivos, com o mesmo sha256.

Uso
---
    source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet python \\
        04-experimentos/nnunet_trilha_b/conversao.py \\
        --csv 02-dados/splits/split_interno.csv \\
        --versao-cache v1

O TESTE CONGELADO NÃO É ALCANÇÁVEL DAQUI (D-22)
------------------------------------------------
Os registros vêm de `treinamento.dados.carregar_split`, que aceita apenas
`treino` e `validacao`. Ler o CSV com `pandas` ou com `csv` cru contornaria
essa guarda — é exatamente por ali que o teste congelado vazaria. Nenhuma
linha deste módulo menciona o split `teste`, e `imagesTs` **nunca** é criado:
um diretório que existe é o convite para `nnUNetv2_predict -i imagesTs` meses
depois.

QUAIS CASOS ENTRAM (D-35, D-51)
-------------------------------
Treino: **todas** as `classe == "Bleeding"` mais um número igual de `Normal`,
sorteadas sem reposição com a semente 42 do protocolo. O filtro é por
`classe`, **nunca** por `alvo_trilha_b` — este último é verdadeiro em toda
imagem com lesão anotada, inclusive nas isquêmicas, e usá-lo arrastaria as
isquêmicas para dentro da Trilha B em silêncio (D-35).

Validação: entra **inteira**, de todas as classes. No nnU-Net a validação vive
em `imagesTr`, e é o `splits_final.json` (ver `splits.py`) que diz quais casos
são de treino e quais são de validação. Por isso `numTraining` conta os dois.
Mantê-la inteira é o que preserva o pareamento por `(grupo, id)` com a U-Net de
referência nas 997 imagens de validação.

Label: o label da Trilha B é a máscara de **hemorragia**. Em toda imagem cuja
`classe` não é `Bleeding` ele é **todo zero**, por definição — inclusive numa
`Ischemia` com lesão anotada, cuja máscara do cache é a lesão isquêmica (D-35).
Correção do CR-01 (2026-11-17): a conversão do 04-02 filtrava por classe só o
treino e gravou as 171 `Ischemia` da validação com a lesão como rótulo 1. Como
o fingerprint do nnU-Net amostra intensidade onde `label > 0`, a janela da
`CTNormalization` saiu calculada em parte sobre isquemia. Com o label zerado, o
fingerprint passa a ver só pixels de hemorragia. Filtrar a validação por classe
foi a alternativa recusada pela pesquisadora: quebraria o pareamento 997:997.

POR QUE TODO NIfTI TEM SPACING (1,0; 1,0) — D-54
-------------------------------------------------
O cache tem spacing efetivo diferente por imagem (a base tem 114 espaçamentos
distintos). Com o spacing real no cabeçalho, o nnU-Net reamostraria tudo para a
mediana e treinaria numa grade que **não** é a da U-Net de referência da
Phase 3 — as duas trilhas deixariam de ser comparáveis, que é o ponto da fase.
O cabeçalho aqui é veículo de array, não de física: as métricas em mm da
Phase 5 saem das colunas `spacing_efetivo_*`, que continuam gravadas no
`conversao.csv`.

A intensidade **não** é tocada (D-49): HU `int16` vai para o disco como está, e
a normalização é entregue ao método — é `channel_names == {"0": "CT"}` que faz
o nnU-Net usar `CTNormalization` com as estatísticas do dataset inteiro.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# O pacote de nível superior é `treinamento`/`nnunet_trilha_b`, alcançado pela
# pasta `04-experimentos`, que começa com dígito e por isso nunca pode aparecer
# num import (D-16/D-17). Executado como script, `__file__` é o único ponto de
# partida confiável — o cwd não é.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import caminhos  # noqa: E402
from preprocessamento.materializar import (  # noqa: E402
    escrever_csv,
    raiz_do_cache,
)
from treinamento.configuracao import (  # noqa: E402
    carregar_configuracao,
    resolver_contido,
    resolver_raiz_saida,
)
from treinamento.conjunto_dados import CLASSE_NEGATIVA, CLASSE_POSITIVA  # noqa: E402
from treinamento.dados import RegistroSplit, carregar_split  # noqa: E402
from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
CONFIGURACAO_PADRAO = str(
    RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base.yaml"
)

COLUNAS_CONVERSAO = (
    "id",
    "grupo",
    "classe",
    "split",
    "case_id",
    "caminho_imagem",
    "caminho_label",
    "spacing_efetivo_linha",
    "spacing_efetivo_coluna",
)

SEPARADOR_CASE_ID = "_"


def case_id_de(grupo: str, id_imagem: str) -> str:
    """`<grupo>_<id>`, com a bijetividade validada na composição.

    O `case_id` é nome de arquivo no disco E chave do `splits_final.json`: se
    um `grupo` ou um `id` contivesse `_`, `par_do_case_id` desfaria a
    composição no lugar errado e o `conversao.csv` deixaria de ser reversível.
    Validar aqui faz o erro aparecer na conversão, e não meses depois na
    Phase 5, quando já não dá para saber de qual imagem veio cada máscara.
    """
    for nome, valor in (("grupo", grupo), ("id", id_imagem)):
        if not str(valor).strip():
            raise ValueError(f"{nome} deve ser não vazio; recebido {valor!r}")
        if SEPARADOR_CASE_ID in str(valor):
            raise ValueError(
                f"{nome} não pode conter {SEPARADOR_CASE_ID!r}, que é o separador "
                f"do case_id; recebido {valor!r}"
            )
    return f"{grupo}{SEPARADOR_CASE_ID}{id_imagem}"


def par_do_case_id(case_id: str) -> tuple[str, str]:
    """Inverso de `case_id_de`: devolve `(grupo, id)`."""
    grupo, separador, id_imagem = str(case_id).partition(SEPARADOR_CASE_ID)
    if not separador or not grupo or not id_imagem:
        raise ValueError(
            f"case_id não tem a forma <grupo>_<id>; recebido {case_id!r}"
        )
    return grupo, id_imagem


def selecionar_casos(
    registros_treino: list[RegistroSplit],
    registros_validacao: list[RegistroSplit],
    *,
    semente: int = SEMENTE_PROTOCOLO,
) -> list[RegistroSplit]:
    """Casos que serão materializados: treino balanceado 1:1 + validação inteira.

    O sorteio corre sobre os candidatos **ordenados por `case_id`**, não sobre
    a ordem de leitura do CSV: assim a amostra não depende de como o arquivo
    foi gravado, e duas chamadas com a mesma semente devolvem a mesma lista
    (D-51).
    """
    positivas = sorted(
        (r for r in registros_treino if r.classe == CLASSE_POSITIVA),
        key=lambda r: case_id_de(r.grupo, r.id),
    )
    candidatas = sorted(
        (r for r in registros_treino if r.classe == CLASSE_NEGATIVA),
        key=lambda r: case_id_de(r.grupo, r.id),
    )
    if not positivas:
        raise ValueError(
            f"nenhum registro de treino com classe == {CLASSE_POSITIVA!r}; "
            "a Trilha B treinaria sobre nada"
        )
    if len(candidatas) < len(positivas):
        raise ValueError(
            f"negativas insuficientes para o balanceamento 1:1 (D-51): "
            f"{len(positivas)} positivas contra {len(candidatas)} candidatas "
            f"{CLASSE_NEGATIVA!r} no treino"
        )

    fixar_sementes(semente)
    indices = np.random.choice(len(candidatas), size=len(positivas), replace=False)
    negativas = [candidatas[i] for i in sorted(indices)]

    de_treino = sorted(
        positivas + negativas, key=lambda r: case_id_de(r.grupo, r.id)
    )
    de_validacao = sorted(
        registros_validacao, key=lambda r: case_id_de(r.grupo, r.id)
    )
    if not de_validacao:
        raise ValueError("split de validação vazio; o nnU-Net não teria o que avaliar")
    return de_treino + de_validacao


def _imagem_2d(arranjo: np.ndarray) -> sitk.Image:
    """`sitk.Image` 2D de verdade, com spacing uniforme (D-54).

    RESTRIÇÃO DO FRAMEWORK: o `SimpleITKIO` do nnU-Net trata `ndim == 2`
    nativamente e insere sozinho o eixo de fatia com spacing `max * 999`.
    Inventar aqui uma dimensão dummy produziria um volume 3D de uma fatia, que
    é outro caminho de código dentro do framework.
    """
    if arranjo.ndim != 2:
        raise ValueError(f"esperado array 2D; recebido forma {arranjo.shape}")
    imagem = sitk.GetImageFromArray(np.ascontiguousarray(arranjo))
    imagem.SetSpacing(caminhos.SPACING_UNIFORME)
    imagem.SetOrigin((0.0, 0.0))
    imagem.SetDirection((1.0, 0.0, 0.0, 1.0))
    return imagem


def _exigir_dataset_ausente(destino_indice: Path, forcar: bool) -> None:
    """Idempotência no molde de `materializar.exigir_cache_ausente`.

    Um dataset meio de uma versão e meio de outra é exatamente o defeito que a
    Phase 2 já tratou: o índice descreveria só a última execução.
    """
    if destino_indice.is_file() and not forcar:
        raise ValueError(
            f"já existe um dataset convertido aqui: {destino_indice}. "
            "Use --forcar para regerar."
        )


def _dataset_json(numero_de_treino: int) -> dict:
    """Schema do `dataset.json` da v2 — espelho validado por teste.

    `channel_names == {"0": "CT"}` NÃO é cosmético: é esta string que seleciona
    `CTNormalization` (clip nos percentis 0,5/99,5 do dataset inteiro, depois
    z-score com média e desvio do dataset). Um `"CT scan"` ou `"HU"` não é erro
    para o framework — ele cai em `ZScoreNormalization` **por imagem**, que é
    outro método, e o treino segue em silêncio com um pré-processamento que o
    artigo não descreve.

    Sem a chave `dataset`: ela seria uma segunda fonte de verdade sobre quais
    casos existem, divergindo do disco na primeira reconversão (o anti-padrão
    que a D-47 já recusou).
    """
    return {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "hemorragia": 1},
        "numTraining": numero_de_treino,
        "file_ending": caminhos.EXTENSAO,
        "overwrite_image_reader_writer": "SimpleITKIO",
    }


def _escrever_json(destino: Path, documento: dict) -> None:
    """JSON determinístico: `indent=2`, `\\n` explícito e `ensure_ascii=False`.

    `newline="\\n"` não é detalhe: no Windows o padrão gravaria `\\r\\n`, e o
    arquivo deixaria de ser comparável byte a byte entre duas conversões feitas
    em máquinas diferentes.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(documento, indent=2, ensure_ascii=False) + "\n"
    with destino.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)


def converter(
    *,
    caminho_csv: Path,
    raiz_cache: Path,
    pasta_dataset: Path,
    semente: int = SEMENTE_PROTOCOLO,
    forcar: bool = False,
) -> int:
    """Materializa o dataset nnU-Net e devolve o número de casos convertidos.

    Sem `forcar`, um destino que já tem `conversao.csv` é recusado antes de
    qualquer escrita ou remoção. Com `forcar` (WR-02), `imagesTr/` e
    `labelsTr/` são **apagadas inteiras** antes de regravar: o nnU-Net enumera
    o diretório, e um arquivo órfão de uma conversão anterior entraria no
    fingerprint sem constar do índice. A remoção acontece só DEPOIS da seleção
    dos casos, para que um CSV inválido não deixe o dataset vazio. Nada fora
    dessas duas pastas é apagado — `dataset.json` e `conversao.csv` são
    reescritos, e o `splits_final.json` não é tocado.
    """
    caminho_csv = Path(caminho_csv)
    raiz_cache = Path(raiz_cache).resolve()
    pasta_dataset = Path(pasta_dataset)

    destino_indice = pasta_dataset / caminhos.ARQUIVO_INDICE_CONVERSAO
    _exigir_dataset_ausente(destino_indice, forcar)

    # `carregar_split`, nunca `ler_registros` nem `pandas`: a guarda da D-22
    # mora na primeira, e é ela que torna o teste congelado inalcançável daqui.
    casos = selecionar_casos(
        carregar_split(caminho_csv, "treino"),
        carregar_split(caminho_csv, "validacao"),
        semente=semente,
    )

    pasta_imagens = caminhos.pasta_imagens_tr(pasta_dataset)
    pasta_labels = caminhos.pasta_labels_tr(pasta_dataset)
    if forcar:
        # Sem `ignore_errors`: uma pasta que não se consegue apagar (handle
        # aberto, antivírus) tem de parar a conversão, não virar mistura.
        for pasta in (pasta_imagens, pasta_labels):
            if pasta.is_dir():
                shutil.rmtree(pasta)
    pasta_imagens.mkdir(parents=True, exist_ok=True)
    pasta_labels.mkdir(parents=True, exist_ok=True)

    linhas: list[dict[str, str]] = []
    for registro in casos:
        case_id = case_id_de(registro.grupo, registro.id)
        # T-04-01: `resolver_contido` em toda montagem de caminho a partir de
        # campo do CSV. Um `caminho_hu` com `..` leria fora da raiz do cache, e
        # quem grava cria os diretórios do caminho.
        origem_hu = resolver_contido(
            raiz_cache, registro.caminho_hu, descricao="caminho_hu do split"
        )
        origem_mascara = resolver_contido(
            raiz_cache, registro.caminho_mascara, descricao="caminho_mascara do split"
        )

        hu = np.load(origem_hu)
        mascara = np.load(origem_mascara)
        if hu.shape != mascara.shape:
            raise ValueError(
                f"imagem e máscara de {case_id} têm formas diferentes: "
                f"{hu.shape} contra {mascara.shape}"
            )
        valores = set(np.unique(mascara).tolist())
        if not valores.issubset({0, 1}):
            raise ValueError(
                f"máscara de {case_id} não é binária; valores encontrados: "
                f"{sorted(valores)}"
            )
        if registro.classe != CLASSE_POSITIVA:
            # CR-01/D-35: o label é a máscara de HEMORRAGIA; numa imagem de
            # outra classe ela é vazia por definição, mesmo que o cache traga
            # uma lesão anotada (isquemia). Vale para treino e validação.
            mascara = np.zeros_like(mascara)

        destino_imagem = caminhos.caminho_imagem(pasta_dataset, case_id)
        destino_label = caminhos.caminho_label(pasta_dataset, case_id)
        # D-49: HU entregue como está, sem offset e sem reescala.
        sitk.WriteImage(_imagem_2d(hu.astype(np.int16, copy=False)), str(destino_imagem))
        sitk.WriteImage(
            _imagem_2d(mascara.astype(np.uint8, copy=False)), str(destino_label)
        )

        linhas.append(
            {
                "id": registro.id,
                "grupo": registro.grupo,
                "classe": registro.classe,
                "split": registro.split,
                "case_id": case_id,
                "caminho_imagem": destino_imagem.relative_to(pasta_dataset).as_posix(),
                "caminho_label": destino_label.relative_to(pasta_dataset).as_posix(),
                "spacing_efetivo_linha": f"{registro.spacing_efetivo_linha:.6f}",
                "spacing_efetivo_coluna": f"{registro.spacing_efetivo_coluna:.6f}",
            }
        )

    _escrever_json(
        pasta_dataset / caminhos.ARQUIVO_DATASET_JSON, _dataset_json(len(linhas))
    )
    escrever_csv(destino_indice, COLUNAS_CONVERSAO, linhas)
    return len(linhas)


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Converte o cache de pré-processamento da Phase 2 para o formato "
            "nnU-Net v2 (SEG-03), de forma idempotente e auditável."
        )
    )
    parser.add_argument(
        "--config",
        default=CONFIGURACAO_PADRAO,
        help="YAML do experimento; dele saem a raiz de saída e a versão do cache",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "split congelado; por padrão, o declarado em "
            "preprocessamento.caminho_split_interno"
        ),
    )
    parser.add_argument(
        "--destino",
        default=None,
        help=(
            "pasta do dataset; por padrão, $nnUNet_raw/"
            f"{caminhos.NOME_DATASET} (exportada por guarda_nnunet.sh)"
        ),
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        default=False,
        help="regerar um dataset já convertido no destino",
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


def _resolver_caminho(relativo: str) -> Path:
    caminho = Path(relativo)
    return caminho if caminho.is_absolute() else (RAIZ_REPOSITORIO / caminho).resolve()


def principal(argumentos: list[str] | None = None) -> int:
    parser = construir_parser()
    opcoes = parser.parse_args(argumentos)

    config = carregar_configuracao(opcoes.config, opcoes.overrides)
    caminho_csv = _resolver_caminho(
        opcoes.csv or config.preprocessamento.caminho_split_interno
    )
    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    pasta = (
        Path(opcoes.destino).resolve()
        if opcoes.destino
        else caminhos.pasta_dataset(caminhos.raiz_raw())
    )

    convertidos = converter(
        caminho_csv=caminho_csv,
        raiz_cache=raiz_cache,
        pasta_dataset=pasta,
        semente=config.semente,
        forcar=opcoes.forcar,
    )
    print(f"conversao: {convertidos} casos em {pasta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
