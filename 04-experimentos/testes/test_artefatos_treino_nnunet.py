"""Camada 3 da verificação da D-52: o que o TREINO deixou no disco (plano 04-03).

As camadas 1 e 2 (o `splits_final.json` derivado do CSV congelado e a cópia
byte a byte em `nnUNet_preprocessed`) provam que o arquivo certo está no lugar
certo. Elas **não** provam que o nnU-Net o usou: `fold >= len(splits)` não é
erro no framework — ele imprime que está criando uma partição aleatória (ainda
que semeada) e treina noutra coisa, com o nosso `splits_final.json` intacto no
disco o tempo todo. A prova de que a partição congelada foi usada só existe no
`training_log_*.txt` que o próprio framework escreveu, e é o que este arquivo
confere.

MODO ESTRITO (`--exigir-execucao`)
-----------------------------------
Os testes localizam a execução por `TCC_EXECUCAO_NNUNET`, exportada com **nome
fixo** pela `01-ambiente/guarda_nnunet.sh`. Por padrão pulam quando o diretório
não existe, para que a suíte continue verde numa máquina sem `tcc-runs`. Com
`--exigir-execucao`, o pulo vira ERRO: um `verify` que não distingue "passou"
de "não rodou" não é verificação, e uma suíte de 100% de skips fica verde.

GARANTIA POR OMISSÃO, CONVERTIDA EM GARANTIA POR CONSTRUÇÃO (D-45)
-------------------------------------------------------------------
"Desligar o pós-processamento" significa, na 2.8.1, literalmente **não rodar**
`nnUNetv2_find_best_configuration` nem `nnUNetv2_apply_postprocessing`. Rodar o
primeiro "só para ver" não aplica nada, mas grava `postprocessing.pkl` e
`inference_instructions.txt` — e a próxima pessoa segue as instruções. O que
protege é o arquivo **não existir**, e é isso que
`test_sem_artefato_de_pos_processamento` afirma.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import caminhos  # noqa: E402
from treinamento import inferencia  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

VAR_EXECUCAO_UNET = "TCC_EXECUCAO_UNET"

N_TREINO = 1500
N_VALIDACAO = 997

LINHA_SPLIT_EXISTENTE = "Using splits from existing split file"
LINHA_CONTAGEM = (
    f"This split has {N_TREINO} training and {N_VALIDACAO} validation cases."
)
# Linhas que DENUNCIAM um split próprio (F1/F2/F3 da pesquisa). Nenhuma delas
# pode aparecer no log da rodada.
LINHAS_PROIBIDAS = (
    "Creating new 5-fold",
    "I am now creating a random",
    "Some validation cases are also in the training set",
)

ARQUIVOS_DE_POS_PROCESSAMENTO = (
    "postprocessing.pkl",
    "postprocessing.json",
    "inference_instructions.txt",
)


def _ausente(caminho, variavel: str, exigir: bool):
    """Pula, ou ERRA quando `--exigir-execucao` está ligada."""
    mensagem = (
        f"execução real do nnU-Net não encontrada: {variavel}={caminho}. "
        "Rode a tarefa 2 do plano 04-03 (`nnUNetv2_train`) e exporte as "
        "predições antes de exigir estes testes."
    )
    if exigir:
        pytest.fail(mensagem)
    pytest.skip(mensagem)


@pytest.fixture
def execucao_nnunet(exigir_execucao) -> Path:
    """Raiz das predições exportadas, de nome FIXO (`execucao-referencia`)."""
    valor = os.environ.get(caminhos.VAR_EXECUCAO)
    caminho = Path(valor) if valor else None
    if caminho is None or not caminho.is_dir():
        _ausente(caminho, caminhos.VAR_EXECUCAO, exigir_execucao)
    return caminho


@pytest.fixture
def metadados_nnunet(execucao_nnunet) -> dict:
    caminho = (
        execucao_nnunet
        / inferencia.SUBPASTA_PREDICOES
        / inferencia.SPLIT_COM_PROBABILIDADE
        / inferencia.ARQUIVO_METADADOS_PREDICOES
    )
    assert caminho.is_file(), f"predicoes.json ausente em {caminho}"
    return json.loads(caminho.read_text(encoding="utf-8"))


@pytest.fixture
def pasta_dataset_results(exigir_execucao) -> Path:
    valor = os.environ.get(caminhos.VAR_RESULTS)
    caminho = Path(valor) / caminhos.NOME_DATASET if valor else None
    if caminho is None or not caminho.is_dir():
        _ausente(caminho, caminhos.VAR_RESULTS, exigir_execucao)
    return caminho


@pytest.fixture
def fold_nnunet(pasta_dataset_results, metadados_nnunet, exigir_execucao) -> Path:
    """O `fold_<N>` da rodada, montado a partir do que o artefato DECLARA.

    O nome do diretório não é digitado aqui: ele vem de `trainer`,
    `plans_identifier`, `configuration` e `fold` do `predicoes.json`. Assim o
    teste confere o log **da rodada que gerou estas predições**, e não o de uma
    rodada homônima que por acaso esteja no disco.
    """
    nome = "__".join(
        (
            metadados_nnunet["trainer"],
            metadados_nnunet["plans_identifier"],
            metadados_nnunet["configuration"],
        )
    )
    caminho = pasta_dataset_results / nome / f"fold_{metadados_nnunet['fold']}"
    if not caminho.is_dir():
        _ausente(caminho, caminhos.VAR_RESULTS, exigir_execucao)
    return caminho


@pytest.fixture
def log_de_treino(fold_nnunet) -> str:
    logs = sorted(fold_nnunet.glob("training_log_*.txt"))
    assert logs, f"nenhum training_log_*.txt em {fold_nnunet}"
    return "\n".join(log.read_text(encoding="utf-8", errors="replace") for log in logs)


def _linhas_predicoes(raiz: Path) -> list[dict[str, str]]:
    caminho = (
        raiz
        / inferencia.SUBPASTA_PREDICOES
        / inferencia.SPLIT_COM_PROBABILIDADE
        / inferencia.ARQUIVO_INDICE_PREDICOES
    )
    with caminho.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _pares(linhas: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {(linha["grupo"], linha["id"]) for linha in linhas}


def test_log_declara_o_uso_do_split_existente(log_de_treino):
    assert LINHA_SPLIT_EXISTENTE in log_de_treino


def test_log_declara_1500_e_997(log_de_treino):
    """A prova de que o treino rodou sobre a partição congelada (§2.4)."""
    assert LINHA_CONTAGEM in log_de_treino


def test_log_nao_declara_split_proprio(log_de_treino):
    for proibida in LINHAS_PROIBIDAS:
        assert proibida not in log_de_treino, proibida


def test_validacao_tem_997_casos(fold_nnunet):
    validacao = fold_nnunet / "validation"
    assert len(list(validacao.glob("*.nii.gz"))) == N_VALIDACAO
    assert len(list(validacao.glob("*.npz"))) == N_VALIDACAO


def test_sem_artefato_de_pos_processamento(pasta_dataset_results):
    """D-45: o que protege é o arquivo NÃO existir."""
    encontrados = [
        str(caminho)
        for caminho in pasta_dataset_results.rglob("*")
        if caminho.name in ARQUIVOS_DE_POS_PROCESSAMENTO
    ]
    assert not encontrados, encontrados


def test_predicoes_exportadas_batem_com_a_validacao(execucao_nnunet):
    linhas = _linhas_predicoes(execucao_nnunet)
    assert len(linhas) == N_VALIDACAO

    congelado = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"
    with congelado.open(encoding="utf-8", newline="") as fh:
        esperados = {
            (registro["grupo"], registro["id"])
            for registro in csv.DictReader(fh)
            if registro["split"] == inferencia.SPLIT_COM_PROBABILIDADE
        }
    assert _pares(linhas) == esperados


def test_pareamento_exato_com_as_predicoes_da_unet(execucao_nnunet, exigir_execucao):
    """A avaliação pareada da Phase 5 compara a MESMA imagem nas duas trilhas.

    Conferir cada arquitetura contra o CSV congelado provaria menos: provaria
    que cada uma é consistente consigo mesma, não que as duas listas são a
    mesma lista.
    """
    valor = os.environ.get(VAR_EXECUCAO_UNET)
    caminho = Path(valor) if valor else None
    if caminho is None or not caminho.is_dir():
        _ausente(caminho, VAR_EXECUCAO_UNET, exigir_execucao)
    assert _pares(_linhas_predicoes(execucao_nnunet)) == _pares(
        _linhas_predicoes(caminho)
    )


def test_nenhum_id_de_teste_nas_predicoes(execucao_nnunet):
    """D-22: o teste congelado não é alcançável por esta fase."""
    congelado = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"
    with congelado.open(encoding="utf-8", newline="") as fh:
        do_teste = {
            (registro["grupo"], registro["id"])
            for registro in csv.DictReader(fh)
            if registro["split"] == "teste"
        }
    assert not (_pares(_linhas_predicoes(execucao_nnunet)) & do_teste)


def test_predicoes_json_declara_o_plano_da_fase(metadados_nnunet):
    """O plano é contrato (04-02): o artefato tem de dizer qual foi usado."""
    assert metadados_nnunet["plans_identifier"] == "nnUNetPlans_6GB"
    assert metadados_nnunet["configuration"] == "2d"
    assert metadados_nnunet["fold"] == 0
    assert metadados_nnunet["limiar"] is None
    assert metadados_nnunet["pos_processamento"] is False


def test_exigir_execucao_transforma_skip_em_erro(tmp_path):
    """Controle negativo DO PRÓPRIO MECANISMO, por subprocesso.

    `--exigir-execucao` é opção de SESSÃO: dentro da sessão que o `-k` já
    iniciou, este teste não consegue ligá-la para si mesmo. Escrito
    in-process, ele acabaria pulando — e o controle negativo do mecanismo
    anti-skip seria, ele próprio, um skip.
    """
    inexistente = tmp_path / "nao-existe"
    ambiente = {
        **os.environ,
        caminhos.VAR_EXECUCAO: str(inexistente),
        "TCC_PYTEST_FILHO": "1",
    }
    processo = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-k",
            "artefatos_treino_nnunet and not transforma_skip",
            "--exigir-execucao",
        ],
        cwd=RAIZ_REPOSITORIO,
        env=ambiente,
        capture_output=True,
        text=True,
    )
    saida = processo.stdout + processo.stderr
    # `returncode != 0` sozinho não distingue "o modo estrito funcionou" de "o
    # pytest quebrou por outro motivo": a saída tem de citar a variável e o
    # caminho procurado.
    assert processo.returncode != 0, saida
    assert caminhos.VAR_EXECUCAO in saida, saida
    assert str(inexistente) in saida, saida
