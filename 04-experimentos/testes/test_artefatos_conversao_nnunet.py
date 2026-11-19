"""O dataset nnU-Net REAL não tem pixel de hemorragia fora das `Bleeding` (CR-01).

Este é o teste que teria pegado o CR-01. A conversão do plano 04-02 filtrava
por classe só o treino; a validação, que entra inteira, levou as 171 `Ischemia`
para `labelsTr` com a lesão isquêmica como rótulo 1 (937.290 px). O fingerprint
do nnU-Net amostra intensidade onde `label > 0`, então a janela da
`CTNormalization` saiu calculada em parte sobre isquemia — e nenhum teste
afirmava "label zero para não-`Bleeding`". Os testes unitários de
`test_conversao_nnunet.py` afirmam isso sobre dados sintéticos; este arquivo
afirma sobre o que está de fato no disco.

Também confere o que a reconversão do plano 04-07 precisa provar: nenhum órfão
de conversão anterior em `imagesTr`/`labelsTr` (WR-02), `gt_segmentations` do
preprocessed igual ao `labelsTr` (o `copy_file` do nnU-Net só copia arquivos
mais novos, e um gt antigo faria o `summary.json` medir contra o rótulo
errado), e as cópias versionadas em `04-experimentos/configuracoes/nnunet/`
idênticas às do disco.

MODO ESTRITO (`--exigir-execucao`)
-----------------------------------
O dataset é localizado por `nnUNet_raw` e `nnUNet_preprocessed`, exportadas
pela `01-ambiente/guarda_nnunet.sh`. Por padrão os testes pulam quando o
diretório não existe, para que a suíte continue verde numa máquina sem
`tcc-runs`. Com `--exigir-execucao`, o pulo vira ERRO citando a variável e o
caminho procurado.

As contagens esperadas são DERIVADAS do CSV congelado, nunca digitadas: um
número literal aqui seria uma segunda fonte de verdade sobre a partição.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import caminhos  # noqa: E402
from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    carregar_configuracao,
    resolver_raiz_saida,
)
from treinamento.conjunto_dados import CLASSE_POSITIVA  # noqa: E402
from treinamento.dados import carregar_split  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
CONFIGURACAO = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base.yaml"
PASTA_VERSIONADA = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "nnunet"
SUBPASTA_GT = "gt_segmentations"
MAXIMO_DE_EXEMPLOS = 5


def _ausente(caminho, variavel: str, exigir: bool, o_que: str):
    """Pula, ou ERRA quando `--exigir-execucao` está ligada."""
    mensagem = (
        f"{o_que} não encontrado: {variavel}={caminho}. Converta e planeje o "
        "dataset (plano 04-07) com a guarda_nnunet.sh antes de exigir estes testes."
    )
    if exigir:
        pytest.fail(mensagem)
    pytest.skip(mensagem)


def _pasta_da_variavel(variavel: str, exigir: bool, o_que: str) -> Path:
    valor = os.environ.get(variavel)
    caminho = Path(valor) / caminhos.NOME_DATASET if valor else None
    if caminho is None or not caminho.is_dir():
        _ausente(caminho, variavel, exigir, o_que)
    return caminho


@pytest.fixture
def pasta_raw(exigir_execucao) -> Path:
    return _pasta_da_variavel(caminhos.VAR_RAW, exigir_execucao, "dataset nnU-Net raw")


@pytest.fixture
def pasta_preprocessed(exigir_execucao) -> Path:
    return _pasta_da_variavel(
        caminhos.VAR_PREPROCESSED, exigir_execucao, "dataset nnU-Net preprocessed"
    )


@pytest.fixture
def indice(pasta_raw) -> list[dict[str, str]]:
    caminho = pasta_raw / caminhos.ARQUIVO_INDICE_CONVERSAO
    assert caminho.is_file(), f"conversao.csv ausente em {caminho}"
    with caminho.open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    assert linhas, f"conversao.csv vazio em {caminho}"
    return linhas


@pytest.fixture
def configuracao():
    return carregar_configuracao(str(CONFIGURACAO), [])


@pytest.fixture
def caminho_csv_congelado(configuracao) -> Path:
    caminho = Path(configuracao.preprocessamento.caminho_split_interno)
    return caminho if caminho.is_absolute() else (RAIZ_REPOSITORIO / caminho).resolve()


@pytest.fixture
def raiz_cache(configuracao, exigir_execucao) -> Path:
    raiz = raiz_do_cache(
        resolver_raiz_saida(configuracao.saida.raiz),
        configuracao.preprocessamento.versao_cache,
    )
    if not raiz.is_dir():
        _ausente(raiz, "saida.raiz", exigir_execucao, "cache da Phase 2")
    return raiz


def _ler_label(pasta: Path, case_id: str) -> np.ndarray:
    return sitk.GetArrayFromImage(
        sitk.ReadImage(str(caminhos.caminho_label(pasta, case_id)))
    )


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


# --- raw ---------------------------------------------------------------------


def test_raw_nenhum_nao_bleeding_tem_pixel_de_hemorragia(pasta_raw, indice):
    """CR-01: contra o dataset do 04-02 este teste falha citando 171 casos."""
    nao_bleeding = [linha for linha in indice if linha["classe"] != CLASSE_POSITIVA]
    assert nao_bleeding, "o índice não tem caso não-Bleeding; o teste não prova nada"
    violadores = [
        linha["case_id"]
        for linha in nao_bleeding
        if _ler_label(pasta_raw, linha["case_id"]).max() != 0
    ]
    assert not violadores, (
        f"{len(violadores)} casos não-{CLASSE_POSITIVA} com pixel de hemorragia no "
        f"labelsTr (CR-01), por exemplo {violadores[:MAXIMO_DE_EXEMPLOS]}"
    )


def test_raw_bleeding_preserva_a_mascara_do_cache(
    pasta_raw, indice, raiz_cache, caminho_csv_congelado
):
    registros = {
        (r.grupo, r.id): r
        for split in ("treino", "validacao")
        for r in carregar_split(caminho_csv_congelado, split)
    }
    bleeding = [linha for linha in indice if linha["classe"] == CLASSE_POSITIVA]
    assert bleeding
    divergentes = []
    for linha in bleeding:
        registro = registros[(linha["grupo"], linha["id"])]
        esperado = np.load(raiz_cache / registro.caminho_mascara)
        if not np.array_equal(_ler_label(pasta_raw, linha["case_id"]), esperado):
            divergentes.append(linha["case_id"])
    assert not divergentes, (
        f"{len(divergentes)} Bleeding com label diferente da máscara do cache, "
        f"por exemplo {divergentes[:MAXIMO_DE_EXEMPLOS]}"
    )


def test_raw_disco_bate_com_o_indice(pasta_raw, indice, caminho_csv_congelado):
    case_ids = {linha["case_id"] for linha in indice}
    assert len(case_ids) == len(indice), "case_id repetido no conversao.csv"

    imagens = {p.name for p in caminhos.pasta_imagens_tr(pasta_raw).iterdir()}
    labels = {p.name for p in caminhos.pasta_labels_tr(pasta_raw).iterdir()}
    esperadas = {f"{c}{caminhos.SUFIXO_CANAL}{caminhos.EXTENSAO}" for c in case_ids}
    esperados = {f"{c}{caminhos.EXTENSAO}" for c in case_ids}
    assert imagens == esperadas, (
        f"imagesTr difere do índice (WR-02): órfãos {sorted(imagens - esperadas)[:5]}, "
        f"faltando {sorted(esperadas - imagens)[:5]}"
    )
    assert labels == esperados, (
        f"labelsTr difere do índice (WR-02): órfãos {sorted(labels - esperados)[:5]}, "
        f"faltando {sorted(esperados - labels)[:5]}"
    )

    bleeding_de_treino = [
        r for r in carregar_split(caminho_csv_congelado, "treino")
        if r.classe == CLASSE_POSITIVA
    ]
    validacao = carregar_split(caminho_csv_congelado, "validacao")
    por_split = {
        nome: sum(1 for linha in indice if linha["split"] == nome)
        for nome in ("treino", "validacao")
    }
    assert por_split["treino"] == 2 * len(bleeding_de_treino)
    assert por_split["validacao"] == len(validacao)

    documento = json.loads(
        (pasta_raw / caminhos.ARQUIVO_DATASET_JSON).read_text(encoding="utf-8")
    )
    assert documento["numTraining"] == len(indice)
    assert not (pasta_raw / "imagesTs").exists()


# --- preprocessed ---------------------------------------------------------------


def test_preprocessed_gt_segmentations_bate_com_labelsTr(
    pasta_raw, pasta_preprocessed, indice
):
    pasta_gt = pasta_preprocessed / SUBPASTA_GT
    divergentes = []
    for linha in indice:
        case_id = linha["case_id"]
        gt = pasta_gt / f"{case_id}{caminhos.EXTENSAO}"
        if not gt.is_file() or _sha256(gt) != _sha256(
            caminhos.caminho_label(pasta_raw, case_id)
        ):
            divergentes.append(case_id)
    assert not divergentes, (
        f"{len(divergentes)} gt_segmentations ausentes ou diferentes do labelsTr, "
        f"por exemplo {divergentes[:MAXIMO_DE_EXEMPLOS]}"
    )


def test_preprocessed_copias_versionadas_batem(pasta_raw, pasta_preprocessed):
    plans_versionado = PASTA_VERSIONADA / "plans.json"
    # O identificador vem do próprio arquivo versionado, não é digitado aqui.
    nome_plano = json.loads(plans_versionado.read_text(encoding="utf-8"))["plans_name"]
    pares = (
        (plans_versionado, pasta_preprocessed / f"{nome_plano}.json"),
        (
            PASTA_VERSIONADA / "dataset_fingerprint.json",
            pasta_preprocessed / "dataset_fingerprint.json",
        ),
        (
            PASTA_VERSIONADA / caminhos.ARQUIVO_DATASET_JSON,
            pasta_raw / caminhos.ARQUIVO_DATASET_JSON,
        ),
    )
    # Fim de linha não é conteúdo: o .gitattributes fixa *.json em LF no repositório,
    # enquanto o nnU-Net no Windows grava em CRLF (modo texto do Python). O resto é
    # comparado byte a byte.
    def _sem_crlf(caminho):
        return caminho.read_bytes().replace(b"\r\n", b"\n")

    for versionado, no_disco in pares:
        assert no_disco.is_file(), f"{no_disco} ausente"
        assert _sem_crlf(versionado) == _sem_crlf(no_disco), (
            f"{versionado.name} versionado difere de {no_disco}"
        )


# --- o próprio modo estrito --------------------------------------------------


def test_exigir_execucao_vale_para_a_conversao(tmp_path):
    """Controle negativo DO MECANISMO, por subprocesso.

    `--exigir-execucao` é opção de SESSÃO: dentro desta sessão o teste não
    consegue ligá-la para si mesmo, e escrito in-process ele acabaria pulando.
    """
    inexistente = tmp_path / "nao-existe"
    ambiente = {
        **os.environ,
        caminhos.VAR_RAW: str(inexistente),
        caminhos.VAR_PREPROCESSED: str(inexistente),
    }
    processo = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(Path(__file__).resolve()),
            "-k",
            "not vale_para_a_conversao",
            "--exigir-execucao",
        ],
        cwd=RAIZ_REPOSITORIO,
        env=ambiente,
        capture_output=True,
        text=True,
        timeout=300,
    )
    saida = processo.stdout + processo.stderr
    # `returncode != 0` sozinho não distingue "o modo estrito funcionou" de "o
    # pytest quebrou por outro motivo": a saída tem de citar a variável e o
    # caminho procurado.
    assert processo.returncode != 0, saida
    assert caminhos.VAR_RAW in saida, saida
    assert str(inexistente) in saida, saida
