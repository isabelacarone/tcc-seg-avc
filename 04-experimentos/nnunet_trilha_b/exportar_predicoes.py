"""Predições do nnU-Net no contrato de leitura da Phase 5 (SEG-03, critério 3).

Converte o `validation/` que o `nnUNetv2_train` escreve de graça ao fim do
treino para **exatamente** a árvore que `treinamento/inferencia.py` produz para
a U-Net:

    <destino>/predicoes/validacao/mascara/<grupo>/<id>.npy        uint8 {0,1}
    <destino>/predicoes/validacao/probabilidade/<grupo>/<id>.npy  float32
    <destino>/predicoes/validacao/predicoes.csv
    <destino>/predicoes/validacao/predicoes.json

Desde o plano 05-01 exporta também o teste congelado (`--split` com o nome de
`treinamento.dados.SPLIT_TESTE`), pelo MESMO caminho de código, para que as
duas arquiteturas cheguem à Phase 5 pareadas por `(grupo, id)`. Três regras:

- **Este módulo não lê o teste.** Ele lê um índice (`conversao_teste.csv`)
  gerado por `avaliacao/converter_teste_nnunet.py`, do lado que tem permissão
  de ler o split congelado, e os NIfTI que o `nnUNetv2_predict` escreveu.
  Nenhum módulo de `nnunet_trilha_b` importa `avaliacao` nem chama o
  carregador de avaliação (guarda AST no 05-01).
- **Layout de entrada:** a saída do `nnUNetv2_predict -o` sobre o teste NÃO tem
  a árvore `validation/`, e é do fold e da base que vêm checkpoint, plano, logs
  e `debug.json`. Decisão consciente do 05-01: o chamador entrega o diretório
  JÁ no layout que `_pasta_execucao` espera, `<base>/fold_<N>/<pasta>` — no
  05-01, `-o <base>/fold_0/predicao_teste`. Um diretório fora desse layout é
  recusado por `_identificadores_da_execucao`, não adivinhado.
- **Probabilidade:** decidida por `inferencia.deve_gravar_probabilidade(split)`,
  a função única da U-Net. No teste ela não é gravada nem lida, mesmo que um
  `.npz` exista na origem — a decisão é do split, não do insumo. E `forcar` é
  recusado no teste: regravá-lo não pode ser uma flag (T-05-02).

Uso
---
    source 01-ambiente/guarda_nnunet.sh && uv run python \\
        04-experimentos/nnunet_trilha_b/exportar_predicoes.py \\
        --raiz-validacao "$nnUNet_results/Dataset501_AVCTC2D/<trainer>__<plano>__2d/fold_0/validation" \\
        --conversao-csv "$nnUNet_raw/Dataset501_AVCTC2D/conversao.csv" \\
        --destino "$TCC_EXECUCAO_NNUNET" \\
        --config 04-experimentos/configuracoes/unet-base.yaml

    # Dataset502 (protocolo v2): o mesmo comando com os caminhos do 502 e
    # --config 04-experimentos/configuracoes/unet-base-v2.yaml

    # teste congelado (05-01): raiz no layout <base>/fold_0/<pasta>
    ... exportar_predicoes.py --split teste \\
        --raiz-predicoes "<base>/fold_0/predicao_teste" \\
        --conversao-csv "<raiz_saida>/nnunet/entrada-teste/conversao_teste.csv" \\
        --destino "<raiz da execução>" \\
        --config 04-experimentos/configuracoes/unet-base.yaml

`--config` é obrigatório (D-92): o YAML do treino diz qual split o modelo viu, e
é ele que vai para `caminho_split_interno` no `predicoes.json`.

AS CONSTANTES SÃO IMPORTADAS, NUNCA REDIGITADAS
------------------------------------------------
`COLUNAS_PREDICOES`, os nomes de subpasta e os de arquivo vêm de
`treinamento.inferencia`. A Phase 5 não pode saber de qual arquitetura veio uma
máscara — ela só lê o índice —, e duas listas de colunas que precisam ser
iguais, morando em arquivos diferentes, divergem.

O `predicoes.json` É SUPERCONJUNTO DO DA U-NET, E O CONTRATO É DE AUSÊNCIA
---------------------------------------------------------------------------
As 14 chaves de `inferencia.CHAVES_PREDICOES_JSON` são gravadas, na mesma
ordem, e **onze** chaves novas vêm por cima. Duas delas são instrução para a
Phase 5, e só o nnU-Net as grava:

    metodo = meta.get("metodo_de_decisao", "limiar")   # ausente => U-Net (legado)
    calibrado = meta.get("limiar_calibrado", True)     # ausente => limiar calibrado

`limiar` é `None` aqui, e **nunca 0,5**: o nnU-Net decide por `argmax`, não
houve calibração e a D-44 não se aplica. Gravar `0.5` afirmaria uma calibração
que não existiu. Um `float(meta["limiar"])` ingênuo do lado da Phase 5 levanta
`TypeError`, e um `meta["metodo_de_decisao"]` direto levanta `KeyError` sobre o
artefato da U-Net que já está em disco — daí o contrato ser por ausência: a
U-Net **não ganha** chave nova, porque isso criaria um segundo formato de
`predicoes.json` da U-Net, indistinguível do primeiro.

OS FLAGS DE DETERMINISMO DESCREVEM O TREINO, NÃO ESTE PROCESSO
---------------------------------------------------------------
`determinismo`, `cudnn_benchmark` e `cudnn_deterministic` são gravados a partir
de `FLAGS_TREINO_NNUNET`, que é o estado que `nnunetv2/run/run_training.py`
(linhas 195-197 da 2.8.1) impõe ao processo de treino — não o estado deste
processo de exportação, que não treinou nada. Ler os flags aqui descreveria o
exportador e não a rodada, e é a rodada que a Phase 5 precisa saber como foi
produzida. Pela mesma razão `epoca_do_checkpoint`, `patch_size`, `batch_size` e
`device` são **lidos** dos artefatos do treino, nunca digitados.

Falha fechada (D-18): nenhum `try/except` largo. **Param** a exportação, com o
valor recebido na mensagem: `.npz` ausente; `case_id` fora do `conversao.csv`;
caso cujo split no índice não é `validacao` (WR-04); conjunto exportado
diferente do conjunto de validação do índice — validação interrompida ou
sobrando caso (WR-04), conferido ANTES de gravar qualquer arquivo;
`checkpoint_final.pth` ausente (WR-05); `torch_version` ausente do
`debug.json` (IN-01); dtype ou forma inesperados; e máscara que não é
`probabilidade > 0,5` (IN-02).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

# Rodado como script, o Python põe `04-experimentos/nnunet_trilha_b/` em
# sys.path[0] e `from treinamento...` não resolve. Mesma consequência da D-16
# já tratada nos outros scripts: `04-experimentos` começa com dígito e nunca
# pode ser um pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import caminhos  # noqa: E402
from nnunet_trilha_b.conversao import par_do_case_id  # noqa: E402
from preprocessamento.materializar import escrever_csv  # noqa: E402
from treinamento import inferencia  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    carregar_configuracao,
    resolver_contido,
)
from treinamento.dados import SPLIT_TESTE  # noqa: E402
from treinamento.proveniencia import commit_git  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

# Sem configuração padrão (D-92): o `caminho_split_interno` que vai para o
# `predicoes.json` é o split do TREINO, e um padrão v1 silencioso marcaria como
# v1 as predições de um treino v2, que a guarda do `avaliar.py` recusaria depois
# de as reservas de leitura já terem sido consumidas.

# Chave do `.npz` do nnU-Net 2.8.1 e o canal da classe de hemorragia dentro
# dele. O array tem forma (n_classes, 1, H, W) — a dimensão 1 é o eixo z de um
# caso 2D promovido a 3D pelo framework.
CHAVE_PROBABILIDADES = "probabilities"
CANAL_HEMORRAGIA = 1

ARQUIVO_PLANS = "plans.json"
ARQUIVO_DEBUG = "debug.json"
PADRAO_LOG_TREINO = "training_log_*.txt"
NOME_CHECKPOINT = "checkpoint_final.pth"

# Estado que `nnunetv2/run/run_training.py:195-197` impõe ao processo de
# TREINO. Ver o bloco em caixa alta da docstring: estes três valores descrevem
# a rodada, não este processo.
# Splits que este exportador rotula. Nomes importados, nunca literais: o do
# teste vem de `treinamento.dados`, que só o nomeia e continua recusando lê-lo.
SPLITS_EXPORTAVEIS: frozenset[str] = frozenset(
    {inferencia.SPLIT_COM_PROBABILIDADE, SPLIT_TESTE}
)

FLAGS_TREINO_NNUNET = {
    "determinismo": False,
    "cudnn_deterministic": False,
    "cudnn_benchmark": True,
}


def _ler_indice_conversao(caminho: Path) -> dict[str, dict[str, str]]:
    """`conversao.csv` indexado por `case_id`.

    A tradução `case_id` → (`grupo`, `id`) passa pelo ÍNDICE e não só por
    `par_do_case_id`: o índice é a fonte auditável, já traz `classe` e `split`,
    e é ele que prova que o caso exportado é um caso convertido por nós.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(
            f"índice de conversão ausente em {caminho}; ele é gerado por "
            "nnunet_trilha_b/conversao.py junto do dataset"
        )
    with caminho.open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    indice: dict[str, dict[str, str]] = {}
    for linha in linhas:
        indice[linha["case_id"]] = linha
    if not indice:
        raise ValueError(f"o índice de conversão {caminho} está vazio")
    return indice


def _pasta_execucao(raiz_validacao: Path) -> tuple[Path, Path]:
    """`(fold, base)` a partir de `<base>/fold_<N>/<pasta>`.

    `<pasta>` é `validation` na validação e, no teste, o `-o` do
    `nnUNetv2_predict` posto DENTRO do fold pelo chamador (ver a docstring do
    módulo). A função não muda entre os dois: muda quem entrega o diretório.
    """
    fold = raiz_validacao.parent
    return fold, fold.parent


def _identificadores_da_execucao(raiz_validacao: Path) -> dict[str, Any]:
    """`trainer`, `plans_identifier`, `configuration` e `fold` do caminho.

    O nnU-Net codifica os três primeiros no nome do diretório de resultados
    (`<trainer>__<plano>__<config>`) e o fold no subdiretório. Lê-los daqui é
    o que impede o artefato de declarar um plano e ter sido treinado com outro.
    """
    fold, base = _pasta_execucao(raiz_validacao)
    partes = base.name.split("__")
    if len(partes) != 3:
        raise ValueError(
            f"o diretório de resultados {base.name!r} não tem a forma "
            "<trainer>__<plano>__<configuracao> esperada do nnU-Net v2"
        )
    if not fold.name.startswith("fold_"):
        raise ValueError(
            f"o diretório {fold.name!r} não tem a forma fold_<N>; a raiz das "
            "predições deve ser <...>/fold_<N>/validation (validação) ou "
            "<...>/fold_<N>/<pasta> com a saída do nnUNetv2_predict (teste)"
        )
    trainer, plano, configuracao = partes
    return {
        "trainer": trainer,
        "plans_identifier": plano,
        "configuration": configuracao,
        "fold": int(fold.name.removeprefix("fold_")),
    }


def _ler_plans(base: Path, configuracao: str) -> dict[str, Any]:
    """`patch_size`/`batch_size` EFETIVOS, lidos do plano da própria execução."""
    caminho = base / ARQUIVO_PLANS
    if not caminho.is_file():
        raise FileNotFoundError(
            f"{ARQUIVO_PLANS} ausente em {caminho}; o nnUNetTrainer o grava na "
            "raiz da execução ao iniciar o treino"
        )
    plans = json.loads(caminho.read_text(encoding="utf-8"))
    if configuracao not in plans.get("configurations", {}):
        raise ValueError(
            f"a configuração {configuracao!r} não existe em {caminho}; "
            f"presentes: {sorted(plans.get('configurations', {}))}"
        )
    bloco = plans["configurations"][configuracao]
    return {
        "patch_size": bloco["patch_size"],
        "batch_size": bloco["batch_size"],
    }


def _epoca_do_checkpoint(fold: Path) -> int:
    """Épocas efetivamente executadas, LIDAS — nunca a constante 250 digitada.

    O log é a fonte preferida porque registra o que aconteceu; o `debug.json`
    registra o que foi pedido (`num_epochs`) e entra só como segunda opção.
    Nenhuma das duas presentes é erro: um número inventado aqui seria
    proveniência falsa, que é pior que exportação recusada.

    TODOS os logs são lidos, e vale o maior `Epoch` (WR-03). Escolher "o
    último log" por nome não serve: o nnU-Net 2.8.1 nomeia o arquivo
    `training_log_%d_%d_%d_...` com mês/dia SEM zero à esquerda, então
    `..._11_9_...` ordena depois de `..._11_16_...`; e cada retomada com `--c`
    abre um log novo, espalhando as épocas por vários arquivos — a rodada do
    04-03 deixou quatro. Um log sem nenhuma linha `Epoch` (reexecução `--val`)
    simplesmente não contribui.
    """
    numeros: list[int] = []
    for log in fold.glob(PADRAO_LOG_TREINO):
        # A linha real tem CARIMBO DE TEMPO e espaço à direita
        # (`2026-11-15 20:11:16.573020: Epoch 0 `), e não `Epoch 0` sozinho —
        # conferido sobre a saída real da rodada de 1 época, não suposto. Uma
        # âncora `^Epoch` nunca casaria, e o módulo cairia sempre no
        # `debug.json`, que registra o que foi PEDIDO e não o que correu.
        numeros.extend(
            int(achado)
            for achado in re.findall(
                r"Epoch (\d+)\s*$",
                log.read_text(encoding="utf-8", errors="replace"),
                flags=re.MULTILINE,
            )
        )
    if numeros:
        # O nnU-Net numera a partir de zero: a última linha `Epoch 249` são
        # 250 épocas executadas.
        return max(numeros) + 1

    caminho_debug = fold / ARQUIVO_DEBUG
    if caminho_debug.is_file():
        debug = json.loads(caminho_debug.read_text(encoding="utf-8"))
        if "num_epochs" in debug:
            return int(debug["num_epochs"])

    raise ValueError(
        f"não foi possível LER a época do checkpoint em {fold}: nem "
        f"{PADRAO_LOG_TREINO} com linhas 'Epoch <n>' nem {ARQUIVO_DEBUG} com "
        "'num_epochs'. Digitar o número aqui seria proveniência falsa."
    )


def _device_do_treino(fold: Path) -> str:
    """Dispositivo da RODADA, do `debug.json` ou dos logs. Ausência é erro.

    Os logs são lidos TODOS, sem depender da ordem dos nomes (mesmo motivo da
    `_epoca_do_checkpoint`, WR-03). Dois devices diferentes entre retomadas
    também é erro: o artefato só tem lugar para um.
    """
    caminho_debug = fold / ARQUIVO_DEBUG
    if caminho_debug.is_file():
        debug = json.loads(caminho_debug.read_text(encoding="utf-8"))
        if debug.get("device"):
            return str(debug["device"])

    devices = {
        achado
        for log in fold.glob(PADRAO_LOG_TREINO)
        for achado in re.findall(
            r"Using device:\s*(\S+)",
            log.read_text(encoding="utf-8", errors="replace"),
        )
    }
    if len(devices) == 1:
        return devices.pop()
    if len(devices) > 1:
        raise ValueError(
            f"os logs de {fold} registram devices diferentes: {sorted(devices)}"
        )

    raise ValueError(
        f"não foi possível ler o device da rodada em {fold} (nem "
        f"{ARQUIVO_DEBUG} com 'device', nem 'Using device:' no log)"
    )


def _torch_da_rodada(fold: Path) -> str:
    """Versão do torch da RODADA, do `debug.json["torch_version"]` (IN-01).

    `torch.__version__` deste processo descreveria o exportador, não o treino.
    Ausência é erro: proveniência inventada é pior que exportação recusada.
    """
    caminho_debug = fold / ARQUIVO_DEBUG
    if caminho_debug.is_file():
        debug = json.loads(caminho_debug.read_text(encoding="utf-8"))
        if debug.get("torch_version"):
            return str(debug["torch_version"])
    raise ValueError(
        f"não foi possível ler 'torch_version' de {caminho_debug}; o "
        f"{ARQUIVO_DEBUG} da rodada é a única fonte da versão do torch do treino"
    )


def _exigir_checkpoint(fold: Path) -> Path:
    """`fold/checkpoint_final.pth` existe, ou a rodada não terminou (WR-05, D-56)."""
    caminho = fold / NOME_CHECKPOINT
    if not caminho.is_file():
        raise FileNotFoundError(
            f"checkpoint ausente em {caminho}; o nnUNetTrainer só o grava ao "
            "fim do treino, e a D-56 fixa o checkpoint final como o avaliado"
        )
    return caminho


def _exigir_coerencia(
    mascara: np.ndarray, probabilidade: np.ndarray, case_id: str
) -> None:
    """Máscara == `probabilidade > 0,5`, salvo empate exato em 0,5 (IN-02).

    Com duas classes, o `argmax` do nnU-Net é `p1 > 0,5` exceto em `p1 == 0,5`,
    onde qualquer lado é legítimo. Guarda contra probabilidade transposta ou de
    outro caso, que passa na checagem de forma em 512×512.
    """
    divergentes = ((probabilidade > 0.5) != mascara.astype(bool)) & (
        probabilidade != 0.5
    )
    quantidade = int(divergentes.sum())
    if quantidade:
        raise ValueError(
            f"o caso {case_id!r} tem {quantidade} pixels em que a máscara "
            "exportada não é probabilidade > 0,5; máscara e .npz não descrevem "
            "a mesma predição"
        )


def _ler_mascara(caminho: Path) -> np.ndarray:
    """NIfTI do nnU-Net → `uint8` 2D em {0,1}, com validação fechada."""
    arranjo = sitk.GetArrayFromImage(sitk.ReadImage(str(caminho)))
    arranjo = np.squeeze(arranjo)
    if arranjo.ndim != 2:
        raise ValueError(
            f"a predição {caminho} tem forma {arranjo.shape} após remover eixos "
            "unitários; esperava-se uma imagem 2D"
        )
    valores = set(np.unique(arranjo).tolist())
    if not valores.issubset({0, 1}):
        raise ValueError(
            f"a predição {caminho} tem valores {sorted(valores)}; a máscara "
            "binária da Trilha B só pode conter 0 e 1"
        )
    return arranjo.astype(np.uint8)


def _ler_probabilidade(caminho: Path, forma: tuple[int, int]) -> np.ndarray:
    """`.npz` do nnU-Net → `float32` 2D da classe hemorragia."""
    if not caminho.is_file():
        raise FileNotFoundError(
            f"mapa de probabilidade ausente em {caminho}; a rodada precisa ter "
            "sido lançada com --npz, ou a Phase 5 fica sem curva ROC/PR"
        )
    with np.load(caminho) as arquivo:
        if CHAVE_PROBABILIDADES not in arquivo:
            raise ValueError(
                f"{caminho} não tem a chave {CHAVE_PROBABILIDADES!r}; "
                f"presentes: {sorted(arquivo.files)}"
            )
        bruto = arquivo[CHAVE_PROBABILIDADES]

    if bruto.ndim < 3 or bruto.shape[0] <= CANAL_HEMORRAGIA:
        raise ValueError(
            f"{caminho} tem forma {bruto.shape}; esperava-se "
            "(n_classes, 1, H, W) com ao menos duas classes"
        )
    probabilidade = np.squeeze(bruto[CANAL_HEMORRAGIA])
    if probabilidade.shape != forma:
        raise ValueError(
            f"{caminho} tem probabilidade de forma {probabilidade.shape}, mas a "
            f"máscara correspondente tem {forma}"
        )
    return probabilidade.astype(np.float32)


def _gravar_npy(caminho: Path, arranjo: np.ndarray) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.save(caminho, arranjo, allow_pickle=False)


def _metadados(
    raiz_validacao: Path,
    *,
    split: str,
    n_imagens: int,
    caminho_split: Path,
    caminho_checkpoint: Path,
) -> dict[str, Any]:
    """As 14 chaves da U-Net, na ordem, mais as onze do nnU-Net."""
    fold, base = _pasta_execucao(raiz_validacao)
    identificadores = _identificadores_da_execucao(raiz_validacao)
    plans = _ler_plans(base, identificadores["configuration"])

    herdadas = {
        # NUNCA 0,5: ver o bloco em caixa alta da docstring do módulo.
        "limiar": None,
        # Caminho COMPLETO, mesma semântica da U-Net (WR-05).
        "checkpoint": str(caminho_checkpoint),
        "epoca_do_checkpoint": _epoca_do_checkpoint(fold),
        "commit_git": commit_git(RAIZ_REPOSITORIO)["commit"],
        "versao_torch": _torch_da_rodada(fold),
        "split": split,
        "n_imagens": n_imagens,
        "device": _device_do_treino(fold),
        **FLAGS_TREINO_NNUNET,
        # `None`, e NÃO `os.environ.get(...)`: importar `treinamento.inferencia`
        # define `CUBLAS_WORKSPACE_CONFIG` por `setdefault` neste processo, de
        # modo que ler o ambiente aqui gravaria `":4096:8"` — um valor do
        # exportador, atribuído a uma rodada de treino que nunca o teve. O
        # `nnunetv2` não define a variável em ponto algum do caminho de treino
        # (coerente com `determinismo: false`), então o valor honesto é a
        # ausência. A CHAVE existe, que é o que a Phase 5 lê.
        "cublas_workspace_config": None,
        "caminho_split_interno": str(caminho_split),
        # A mesma função que decidiu gravar ou não: a Phase 5 não precisa
        # adivinhar pelo disco.
        "probabilidade_gravada": inferencia.deve_gravar_probabilidade(split),
    }
    # A ordem das 14 é contrato (ver `inferencia.CHAVES_PREDICOES_JSON`), e o
    # `**FLAGS_TREINO_NNUNET` acima só casa com ela por coincidência de
    # escrita. Reordenar explicitamente torna a coincidência desnecessária.
    metadados = {chave: herdadas[chave] for chave in inferencia.CHAVES_PREDICOES_JSON}
    metadados.update(identificadores)
    metadados.update(plans)
    metadados.update(
        {
            "nnunetv2_versao": metadata.version("nnunetv2"),
            # D-45: "desligar o pós-processamento" significa literalmente não
            # rodar `nnUNetv2_apply_postprocessing`.
            "pos_processamento": False,
            # D-55: o nnU-Net valida com espelhamento; a U-Net não.
            "tta_espelhamento": True,
            # A instrução que o `limiar: null` sozinho não daria.
            "limiar_calibrado": False,
            "metodo_de_decisao": "argmax",
        }
    )
    return metadados


def exportar(
    raiz_predicoes: Path,
    destino: Path,
    *,
    conversao_csv: Path,
    caminho_config: Path,
    split: str = inferencia.SPLIT_COM_PROBABILIDADE,
    forcar: bool = False,
) -> int:
    """Converte as predições do nnU-Net para a árvore de predições da Phase 5.

    `raiz_predicoes` é `<base>/fold_<N>/validation` na validação e
    `<base>/fold_<N>/<pasta>` no teste (ver a docstring do módulo). O nome do
    primeiro parâmetro mudou no 05-01; a chamada posicional segue compatível.

    `caminho_config` é o YAML do treino (D-92, obrigatório): dele vem o split
    gravado em `predicoes.json`. Relativo, resolve contra o repositório, nunca
    contra o cwd.

    Devolve o número de casos exportados.
    """
    # Antes de qualquer leitura ou escrita: split desconhecido é erro, sem
    # normalizar (`Teste` não vira `teste`; mesma regra de
    # `deve_gravar_probabilidade`).
    if split not in SPLITS_EXPORTAVEIS:
        raise ValueError(
            f"split {split!r} não é exportável; aceitos: {sorted(SPLITS_EXPORTAVEIS)}"
        )
    if forcar and split == SPLIT_TESTE:
        raise ValueError(
            f"o split {split!r} não aceita forçar: regravar as predições do "
            "teste congelado não pode ser uma flag (T-05-02). Apagar o destino "
            "à mão é decisão da pesquisadora."
        )

    raiz_predicoes = Path(raiz_predicoes)
    if not raiz_predicoes.is_dir():
        raise FileNotFoundError(
            f"raiz das predições ausente em {raiz_predicoes}; na validação ela é "
            "criada pelo próprio nnUNetv2_train ao fim do treino, no teste pelo "
            "nnUNetv2_predict -o"
        )
    destino = Path(destino)
    indice = _ler_indice_conversao(Path(conversao_csv))
    grava_probabilidade = inferencia.deve_gravar_probabilidade(split)

    raiz_split = destino / inferencia.SUBPASTA_PREDICOES / split
    inferencia.exigir_predicoes_ausentes(raiz_split, forcar)
    # Antes do laço: falhar cedo, sem nenhum `.npy` gravado.
    caminho_checkpoint = _exigir_checkpoint(_pasta_execucao(raiz_predicoes)[0])
    _torch_da_rodada(_pasta_execucao(raiz_predicoes)[0])

    niftis = sorted(raiz_predicoes.glob("*.nii.gz"))
    if not niftis:
        raise ValueError(
            f"nenhum .nii.gz encontrado em {raiz_predicoes}; não há o que exportar"
        )
    preditos: dict[str, Path] = {}
    for caminho_nifti in niftis:
        case_id = caminho_nifti.name.removesuffix(".nii.gz")
        registro = indice.get(case_id)
        if registro is None:
            raise ValueError(
                f"o case_id {case_id!r}, predito em {caminho_nifti}, não existe "
                f"no índice de conversão {conversao_csv}. A costura entre o nome "
                "do arquivo e o par (grupo, id) do split congelado está rompida."
            )
        # WR-04: gravar `split=validacao` para um caso de treino seria rotular
        # como validação uma imagem que o modelo viu. No teste, o mesmo vale
        # para um índice de validação passado por engano.
        if registro["split"] != split:
            raise ValueError(
                f"o case_id {case_id!r}, predito em {caminho_nifti}, está no "
                f"split {registro['split']!r} do índice {conversao_csv}; só "
                f"casos de {split!r} podem ser exportados"
            )
        preditos[case_id] = caminho_nifti

    # WR-04: a exportação é o split INTEIRO do índice, ou nada. Conferido
    # antes de gravar qualquer arquivo, para que nenhum índice/JSON descreva
    # uma predição interrompida como se fosse a rodada.
    esperados = {
        case_id for case_id, linha in indice.items() if linha["split"] == split
    }
    faltam = sorted(esperados - set(preditos))
    sobram = sorted(set(preditos) - esperados)
    if faltam or sobram:
        raise ValueError(
            f"as predições de {split!r} em {raiz_predicoes} não são as do índice "
            f"{conversao_csv}: faltam {len(faltam)} casos (ex.: {faltam[:5]}) e "
            f"sobram {len(sobram)} (ex.: {sobram[:5]}), de {len(esperados)} esperados"
        )

    linhas: list[dict[str, str]] = []
    for case_id, caminho_nifti in preditos.items():
        registro = indice[case_id]
        grupo, identificador = par_do_case_id(case_id)
        if (grupo, identificador) != (registro["grupo"], registro["id"]):
            raise ValueError(
                f"o case_id {case_id!r} decompõe em {(grupo, identificador)}, mas "
                f"o índice registra {(registro['grupo'], registro['id'])}"
            )

        mascara = _ler_mascara(caminho_nifti)

        # Barra LITERAL, nunca `os.path.join`: no Windows ele gravaria `\` no
        # índice e a Phase 5 não abriria o arquivo.
        relativo_mascara = (
            f"{inferencia.SUBPASTA_PREDICOES}/{split}/"
            f"{inferencia.SUBPASTA_MASCARA}/{grupo}/{identificador}.npy"
        )
        # `resolver_contido` e não concatenação: um `id` como `../../melhor`
        # escreveria fora do destino (mesma guarda do `inferencia.py`).
        _gravar_npy(
            resolver_contido(
                destino,
                relativo_mascara,
                descricao=f"a máscara predita do caso {case_id!r}",
            ),
            mascara,
        )

        # Fora da validação o `.npz` nem é aberto: o que protege o teste é o
        # float32 não existir no destino, e lê-lo "só para conferir" seria o
        # primeiro passo para gravá-lo.
        relativo_probabilidade = ""
        if grava_probabilidade:
            probabilidade = _ler_probabilidade(
                caminho_nifti.with_name(f"{case_id}.npz"), mascara.shape
            )
            _exigir_coerencia(mascara, probabilidade, case_id)
            relativo_probabilidade = (
                f"{inferencia.SUBPASTA_PREDICOES}/{split}/"
                f"{inferencia.SUBPASTA_PROBABILIDADE}/{grupo}/{identificador}.npy"
            )
            _gravar_npy(
                resolver_contido(
                    destino,
                    relativo_probabilidade,
                    descricao=f"a probabilidade do caso {case_id!r}",
                ),
                probabilidade,
            )

        linhas.append(
            {
                "id": registro["id"],
                "grupo": registro["grupo"],
                "classe": registro["classe"],
                "split": split,
                "caminho_predicao": relativo_mascara,
                "caminho_probabilidade": relativo_probabilidade,
                "area_predita_px": str(int(mascara.sum())),
            }
        )

    caminho_config = Path(caminho_config)
    if not caminho_config.is_absolute():
        caminho_config = RAIZ_REPOSITORIO / caminho_config
    config = carregar_configuracao(str(caminho_config), [])
    caminho_split = Path(config.preprocessamento.caminho_split_interno)
    if not caminho_split.is_absolute():
        caminho_split = RAIZ_REPOSITORIO / caminho_split

    raiz_split.mkdir(parents=True, exist_ok=True)
    escrever_csv(
        raiz_split / inferencia.ARQUIVO_INDICE_PREDICOES,
        inferencia.COLUNAS_PREDICOES,
        linhas,
    )
    metadados = _metadados(
        raiz_predicoes,
        split=split,
        n_imagens=len(linhas),
        caminho_split=caminho_split,
        caminho_checkpoint=caminho_checkpoint,
    )
    # `newline="\n"` explícito: no Windows o padrão gravaria `\r\n` e o
    # artefato de proveniência ficaria sujo para diff.
    with (raiz_split / inferencia.ARQUIVO_METADADOS_PREDICOES).open(
        "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n")

    return len(linhas)


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Exporta as predições do nnU-Net (validação ou teste congelado) para "
            "o mesmo formato das da U-Net, que é o que a Phase 5 lê (SEG-03, SEG-04b)."
        )
    )
    parser.add_argument(
        "--raiz-predicoes",
        "--raiz-validacao",
        dest="raiz_predicoes",
        required=True,
        help=(
            "<nnUNet_results>/<dataset>/<trainer>__<plano>__2d/fold_0/validation "
            "na validação; <...>/fold_0/<pasta> com a saída do nnUNetv2_predict no teste"
        ),
    )
    parser.add_argument(
        "--conversao-csv",
        default=None,
        help=(
            "índice da conversão; por padrão, "
            f"$nnUNet_raw/{caminhos.NOME_DATASET}/{caminhos.ARQUIVO_INDICE_CONVERSAO}"
        ),
    )
    parser.add_argument(
        "--destino",
        required=True,
        help="raiz das predições; na fase, $TCC_EXECUCAO_NNUNET (nome fixo)",
    )
    parser.add_argument(
        "--split",
        default=inferencia.SPLIT_COM_PROBABILIDADE,
        help=(
            f"split a exportar, entre {sorted(SPLITS_EXPORTAVEIS)}; o padrão "
            "preserva todo comando já documentado no 04-03"
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "YAML do experimento que TREINOU o modelo (D-92, sem padrão): dele "
            "vem o caminho_split_interno gravado em predicoes.json. v1: "
            "04-experimentos/configuracoes/unet-base.yaml; v2: unet-base-v2.yaml"
        ),
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        default=False,
        help="regerar predições já exportadas no destino (recusado no teste)",
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)

    conversao_csv = (
        Path(opcoes.conversao_csv)
        if opcoes.conversao_csv
        else caminhos.pasta_dataset(caminhos.raiz_raw())
        / caminhos.ARQUIVO_INDICE_CONVERSAO
    )
    quantidade = exportar(
        Path(opcoes.raiz_predicoes),
        Path(opcoes.destino),
        conversao_csv=conversao_csv,
        caminho_config=Path(opcoes.config),
        split=opcoes.split,
        forcar=opcoes.forcar,
    )
    print(f"exportar_predicoes: {quantidade} casos de {opcoes.split!r} em {opcoes.destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
