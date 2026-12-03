"""Exportação das predições do nnU-Net para o contrato da Phase 5 (critério 3).

POR QUE NÃO EXISTE TESTE DE DETERMINISMO BYTE A BYTE AQUI (D-57)
-----------------------------------------------------------------
Não é esquecimento, é constatação. O `nnunetv2` 2.8.1 **não chama**
`manual_seed` nem `np.random.seed` em nenhum ponto do caminho de treino, e
`run_training.py:195-197` liga deliberadamente `cudnn.benchmark = True` e
`cudnn.deterministic = False`. A D-42, que a Phase 3 provou para a U-Net
(inferência idêntica bit a bit em CPU e CUDA), **não tem equivalente possível**
nesta fase: um teste de identidade byte a byte sobre a saída do nnU-Net seria
intermitente, e um teste intermitente é pior que nenhum — ele ensina a ignorar
falha vermelha. A proveniência da Trilha B é **documental** (`plans.json`,
`dataset_fingerprint.json`, `training_log_*.txt`, `debug.json`), não
reprodutiva, e essa diferença entre as duas trilhas é limitação declarada do
artigo, não defeito a esconder.

O `summary.json` DO nnU-Net É SANIDADE, NUNCA RESULTADO (P5)
-------------------------------------------------------------
O `validation/summary.json` que o framework escreve de graça é tentador e não
serve: ele usa definição de Dice, agregação e tratamento de caso vazio
próprios, não tem HD95 nem ASSD nem bootstrap, e a U-Net não tem equivalente
algum. **Todos** os números do artigo saem do módulo de avaliação da Phase 5,
lendo `predicoes/<split>/mascara/...` das duas arquiteturas pelo mesmo caminho.
É por isso que o artefato é versionado com o nome longo
`summary_validacao_nnunet.json`.

Os cenários abaixo montam um `validation/` sintético — `.nii.gz` e `.npz`
escritos à mão sobre os `case_id` reais da fixture `dataset_nnunet_sintetico` —
e rodam sem GPU e sem a base real.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b import exportar_predicoes  # noqa: E402
from nnunet_trilha_b.conversao import par_do_case_id  # noqa: E402
from treinamento import inferencia  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
# D-92: o exportador não tem mais configuração padrão; os casos do v1 passam o
# YAML do v1 explicitamente.
CONFIG_V1 = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base.yaml"
CONFIG_V2 = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base-v2.yaml"
SPLIT_V1 = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"
SPLIT_V2 = RAIZ_REPOSITORIO / "02-dados" / "splits" / "v2" / "split_interno.csv"

LADO = 512
NOME_EXECUCAO = "nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d"
EPOCAS = 250


def _escrever_caso(pasta: Path, case_id: str, semente: int) -> np.ndarray:
    """Um par `.nii.gz` + `.npz` no formato que o nnU-Net 2.8.1 escreve."""
    gerador = np.random.default_rng(semente)
    mascara = (gerador.random((LADO, LADO)) > 0.98).astype(np.uint8)

    imagem = sitk.GetImageFromArray(mascara)
    imagem.SetSpacing((1.0, 1.0))
    sitk.WriteImage(imagem, str(pasta / f"{case_id}.nii.gz"), True)

    # Shape do nnU-Net 2.8.1: (n_classes, 1, H, W) — a dimensão 1 é o eixo z de
    # um caso 2D promovido a 3D pelo framework.
    probabilidades = np.zeros((2, 1, LADO, LADO), dtype=np.float32)
    probabilidades[1, 0] = mascara.astype(np.float32) * 0.9 + 0.05
    probabilidades[0, 0] = 1.0 - probabilidades[1, 0]
    np.savez_compressed(pasta / f"{case_id}.npz", probabilities=probabilidades)
    return mascara


@pytest.fixture
def execucao_sintetica(dataset_nnunet_sintetico, tmp_path):
    """Árvore `<trainer>__<plano>__2d/fold_0/validation` com os artefatos reais.

    Monta também `plans.json`, `debug.json` e `training_log_*.txt`, porque o
    exportador **lê** deles `patch_size`, `batch_size` e a época do checkpoint
    em vez de digitá-los — um valor digitado descreveria o plano, não a rodada.
    """
    conversao_csv = (
        dataset_nnunet_sintetico.pasta_dataset
        / "conversao.csv"
    )
    with conversao_csv.open(encoding="utf-8", newline="") as fh:
        linhas = [
            linha for linha in csv.DictReader(fh) if linha["split"] == "validacao"
        ]
    assert linhas, "a fixture precisa ter casos de validação"

    base = tmp_path / "results" / "Dataset501_AVCTC2D" / NOME_EXECUCAO
    fold = base / "fold_0"
    validacao = fold / "validation"
    validacao.mkdir(parents=True)

    mascaras = {
        linha["case_id"]: _escrever_caso(validacao, linha["case_id"], indice)
        for indice, linha in enumerate(linhas)
    }

    (base / "plans.json").write_text(
        json.dumps(
            {
                "plans_name": "nnUNetPlans_6GB",
                "configurations": {
                    "2d": {"patch_size": [512, 512], "batch_size": 8}
                },
            }
        ),
        encoding="utf-8",
    )
    # `num_epochs` DIVERGE do log de propósito (1000 é o default do
    # nnUNetTrainer; o log tem 250 épocas): se a leitura do log quebrar e o
    # exportador cair no `debug.json`, `epoca_do_checkpoint` vira 1000 e o
    # teste das chaves herdadas falha (WR-06).
    _escrever_debug(fold)
    _escrever_log(fold, "training_log_2026_11_16_0_0_0.txt", range(EPOCAS))
    # Bytes arbitrários: o exportador só confere que o checkpoint existe (WR-05).
    (fold / "checkpoint_final.pth").write_bytes(b"checkpoint sintetico")

    return {
        "validacao": validacao,
        "conversao_csv": conversao_csv,
        "mascaras": mascaras,
        "linhas": linhas,
    }


EPOCAS_PEDIDAS_DEBUG = 1000
TORCH_DA_RODADA = "2.14.1+cu130"


def _escrever_debug(fold: Path, **sobrescrever) -> None:
    conteudo = {
        # O default do nnUNetTrainer, e não as 250 do log (ver a fixture).
        "num_epochs": 1000,
        "device": "cuda:0",
        "torch_version": TORCH_DA_RODADA,
    }
    conteudo.update(sobrescrever)
    conteudo = {chave: valor for chave, valor in conteudo.items() if valor is not None}
    (fold / "debug.json").write_text(json.dumps(conteudo), encoding="utf-8")


def _escrever_log(fold: Path, nome: str, epocas) -> None:
    (fold / nome).write_text(
        "\n".join(
            [
                "Using splits from existing split file",
                "This split has 1500 training and 997 validation cases.",
                # Formato REAL, com carimbo de tempo e espaço à direita,
                # copiado da saída da rodada de 1 época do nnU-Net 2.8.1. Um
                # `Epoch 0` nu faria o teste descrever um log que o framework
                # não escreve.
                *[
                    f"2026-11-16 00:{numero // 60:02d}:{numero % 60:02d}.000000: "
                    f"Epoch {numero} "
                    for numero in epocas
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def exportado(execucao_sintetica, tmp_path):
    destino = tmp_path / "execucao-referencia"
    quantidade = exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=CONFIG_V1,
    )
    return destino, quantidade


def _raiz_split(destino: Path) -> Path:
    return (
        destino
        / inferencia.SUBPASTA_PREDICOES
        / inferencia.SPLIT_COM_PROBABILIDADE
    )


def _indice(destino: Path) -> list[dict[str, str]]:
    caminho = _raiz_split(destino) / inferencia.ARQUIVO_INDICE_PREDICOES
    with caminho.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _metadados(destino: Path) -> dict:
    caminho = _raiz_split(destino) / inferencia.ARQUIVO_METADADOS_PREDICOES
    return json.loads(caminho.read_text(encoding="utf-8"))


def test_arvore_de_saida_espelha_a_da_unet(exportado, execucao_sintetica):
    """A Phase 5 lê as duas arquiteturas pelo MESMO caminho, ou não lê."""
    destino, _ = exportado
    raiz = _raiz_split(destino)
    for case_id in execucao_sintetica["mascaras"]:
        grupo, identificador = par_do_case_id(case_id)
        assert (
            raiz / inferencia.SUBPASTA_MASCARA / grupo / f"{identificador}.npy"
        ).is_file()
        assert (
            raiz
            / inferencia.SUBPASTA_PROBABILIDADE
            / grupo
            / f"{identificador}.npy"
        ).is_file()


def test_colunas_na_ordem_exata(exportado):
    """Cabeçalho IMPORTADO de `inferencia`, e terminador `\\n`."""
    destino, _ = exportado
    caminho = _raiz_split(destino) / inferencia.ARQUIVO_INDICE_PREDICOES
    bruto = caminho.read_bytes()
    assert b"\r\n" not in bruto
    cabecalho = bruto.decode("utf-8").splitlines()[0]
    assert cabecalho.split(",") == list(inferencia.COLUNAS_PREDICOES)


def test_caminhos_relativos_com_barra_literal(exportado):
    """`os.path.join` gravaria `\\` no Windows e quebraria a Phase 5."""
    destino, _ = exportado
    for linha in _indice(destino):
        esperado = (
            f"{inferencia.SUBPASTA_PREDICOES}/"
            f"{inferencia.SPLIT_COM_PROBABILIDADE}/"
            f"{inferencia.SUBPASTA_MASCARA}/{linha['grupo']}/{linha['id']}.npy"
        )
        assert linha["caminho_predicao"] == esperado
        assert "\\" not in linha["caminho_predicao"]
        assert (destino / linha["caminho_predicao"]).is_file()


def test_coluna_de_probabilidade_sempre_existe(exportado):
    """Um CSV que mudasse de forma obrigaria a Phase 5 a farejar o cabeçalho."""
    destino, _ = exportado
    for linha in _indice(destino):
        assert "caminho_probabilidade" in linha
        assert linha["caminho_probabilidade"]
        assert (destino / linha["caminho_probabilidade"]).is_file()


def test_mascara_e_uint8_em_zero_um(exportado):
    destino, _ = exportado
    for linha in _indice(destino):
        mascara = np.load(destino / linha["caminho_predicao"])
        assert mascara.dtype == np.uint8
        assert set(np.unique(mascara)).issubset({0, 1})


def test_mascara_e_512x512(exportado):
    destino, _ = exportado
    for linha in _indice(destino):
        assert np.load(destino / linha["caminho_predicao"]).shape == (LADO, LADO)


def test_area_predita_bate_com_a_mascara(exportado):
    destino, _ = exportado
    for linha in _indice(destino):
        mascara = np.load(destino / linha["caminho_predicao"])
        assert linha["area_predita_px"] == str(int(mascara.sum()))


def test_probabilidade_e_float32_da_classe_hemorragia(
    exportado, execucao_sintetica
):
    """Simétrica à da U-Net, que grava o softmax da classe 1."""
    destino, _ = exportado
    for linha in _indice(destino):
        probabilidade = np.load(destino / linha["caminho_probabilidade"])
        assert probabilidade.dtype == np.float32
        assert probabilidade.shape == (LADO, LADO)
        case_id = f"{linha['grupo']}_{linha['id']}"
        esperada = (
            execucao_sintetica["mascaras"][case_id].astype(np.float32) * 0.9 + 0.05
        )
        assert np.allclose(probabilidade, esperada)


def test_predicoes_json_e_superconjunto_do_da_unet(exportado):
    """Asserção ESTRUTURAL. Uma lista literal divergiria em silêncio."""
    destino, _ = exportado
    assert set(inferencia.CHAVES_PREDICOES_JSON) <= set(_metadados(destino))


def test_predicoes_json_grava_limiar_nulo(exportado):
    """NUNCA 0,5: gravar um número afirmaria uma calibração que não houve."""
    destino, _ = exportado
    assert _metadados(destino)["limiar"] is None


def test_predicoes_json_diz_a_phase_5_como_tratar_o_limiar_nulo(exportado):
    """`limiar: null` sozinho é buraco; estas duas chaves são a instrução.

    O contrato é de **ausência**: a U-Net não grava nenhuma das duas, logo
    ausente significa "limiar calibrado, artefato legado da Phase 3", e a
    Phase 5 lê com `.get("metodo_de_decisao", "limiar")` e
    `.get("limiar_calibrado", True)`.
    """
    metadados = _metadados(exportado[0])
    assert metadados["limiar_calibrado"] is False
    assert metadados["metodo_de_decisao"] == "argmax"
    # A outra metade do contrato, afirmada aqui para que quebrar o lado da
    # U-Net quebre ESTE teste: as 14 chaves dela não incluem nenhuma das duas.
    assert "metodo_de_decisao" not in inferencia.CHAVES_PREDICOES_JSON
    assert "limiar_calibrado" not in inferencia.CHAVES_PREDICOES_JSON


def test_predicoes_json_declara_as_assimetrias(exportado):
    """As assimetrias ficam no artefato, não só no texto do artigo."""
    metadados = _metadados(exportado[0])
    assert metadados["pos_processamento"] is False
    assert metadados["tta_espelhamento"] is True
    assert metadados["determinismo"] is False
    assert metadados["cudnn_benchmark"] is True
    assert metadados["cudnn_deterministic"] is False
    assert metadados["trainer"] == "nnUNetTrainer_250epochs"
    assert metadados["plans_identifier"] == "nnUNetPlans_6GB"
    assert metadados["configuration"] == "2d"
    assert metadados["fold"] == 0
    assert metadados["patch_size"] == [512, 512]
    assert metadados["batch_size"] == 8
    assert metadados["nnunetv2_versao"]


def test_predicoes_json_preenche_as_chaves_herdadas(exportado):
    """As cinco que a Phase 5 lê sem saber de qual arquitetura veio o artefato."""
    destino, _ = exportado
    metadados = _metadados(destino)
    # Existe para a Phase 5 NÃO adivinhar pelo disco se a probabilidade está lá.
    assert metadados["probabilidade_gravada"] is True
    # Lida do log/`debug.json`, nunca constante digitada.
    assert metadados["epoca_do_checkpoint"] == EPOCAS
    assert metadados["device"]
    assert metadados["versao_torch"]
    assert metadados["commit_git"]
    assert metadados["caminho_split_interno"]
    # `None` é valor legítimo; a CHAVE é que tem de existir.
    assert "cublas_workspace_config" in metadados


def test_numero_de_casos_exportados(exportado, execucao_sintetica):
    destino, quantidade = exportado
    esperado = len(execucao_sintetica["mascaras"])
    assert quantidade == esperado
    assert len(_indice(destino)) == esperado
    assert _metadados(destino)["n_imagens"] == esperado
    assert _metadados(destino)["split"] == inferencia.SPLIT_COM_PROBABILIDADE


def test_case_id_desconhecido_falha(execucao_sintetica, tmp_path):
    """A costura ID↔arquivo falha RUIDOSAMENTE, citando o `case_id`."""
    intruso = "Bleeding_99999"
    _escrever_caso(execucao_sintetica["validacao"], intruso, 999)
    with pytest.raises(ValueError, match=intruso):
        exportar_predicoes.exportar(
            execucao_sintetica["validacao"],
            tmp_path / "saida-intruso",
            conversao_csv=execucao_sintetica["conversao_csv"],
            caminho_config=CONFIG_V1,
        )


def test_exportacao_recusa_sobrescrever(exportado, execucao_sintetica):
    destino, _ = exportado
    with pytest.raises(ValueError):
        exportar_predicoes.exportar(
            execucao_sintetica["validacao"],
            destino,
            conversao_csv=execucao_sintetica["conversao_csv"],
            caminho_config=CONFIG_V1,
        )
    exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=CONFIG_V1,
        forcar=True,
    )


def _fold_vazio(tmp_path: Path) -> Path:
    fold = tmp_path / "fold_0"
    fold.mkdir()
    return fold


def test_epoca_le_o_log_e_nao_o_debug(execucao_sintetica):
    """WR-06: com `debug.json` divergente, só o caminho do log dá 250."""
    fold = execucao_sintetica["validacao"].parent
    assert exportar_predicoes._epoca_do_checkpoint(fold) == EPOCAS
    assert EPOCAS != EPOCAS_PEDIDAS_DEBUG


def test_epoca_so_com_debug_json(tmp_path):
    """Sem nenhum log, o `debug.json` (o que foi PEDIDO) é o fallback."""
    fold = _fold_vazio(tmp_path)
    _escrever_debug(fold)
    assert exportar_predicoes._epoca_do_checkpoint(fold) == EPOCAS_PEDIDAS_DEBUG


def test_epoca_com_logs_de_retomada(tmp_path):
    """WR-03: o nome do log tem mês/dia SEM zero à esquerda.

    `..._11_9_...` ordena DEPOIS de `..._11_16_...` lexicograficamente, embora
    seja a rodada mais antiga. Ler só o último log por nome devolveria 185
    (a primeira parte, interrompida) em vez das 250 da rodada retomada com --c.
    """
    fold = _fold_vazio(tmp_path)
    _escrever_debug(fold)
    _escrever_log(fold, "training_log_2026_11_9_23_14_53.txt", range(0, 185))
    _escrever_log(fold, "training_log_2026_11_16_0_5_11.txt", range(150, 250))
    assert sorted(fold.glob("training_log_*.txt"))[-1].name.startswith(
        "training_log_2026_11_9_"
    )
    assert exportar_predicoes._epoca_do_checkpoint(fold) == 250


def test_epoca_ignora_log_sem_linhas_epoch(tmp_path):
    """Um log de reexecução `--val` não tem linha Epoch e não pode mascarar o do treino."""
    fold = _fold_vazio(tmp_path)
    _escrever_debug(fold)
    _escrever_log(fold, "training_log_2026_11_16_0_0_0.txt", range(EPOCAS))
    # Ordena DEPOIS do log de treino (`9` > `1`), como uma reexecução real.
    (fold / "training_log_2026_11_9_8_0_0.txt").write_text(
        "Using splits from existing split file\n", encoding="utf-8"
    )
    assert exportar_predicoes._epoca_do_checkpoint(fold) == EPOCAS


def test_epoca_sem_fonte_falha(tmp_path):
    fold = _fold_vazio(tmp_path)
    (fold / "training_log_2026_11_16_0_0_0.txt").write_text(
        "Using splits from existing split file\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as erro:
        exportar_predicoes._epoca_do_checkpoint(fold)
    assert exportar_predicoes.PADRAO_LOG_TREINO in str(erro.value)
    assert exportar_predicoes.ARQUIVO_DEBUG in str(erro.value)


def _exportar(execucao_sintetica, destino: Path) -> int:
    return exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=CONFIG_V1,
    )


def _nada_indexado(destino: Path) -> bool:
    raiz = _raiz_split(destino)
    return not (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).exists() and not (
        raiz / inferencia.ARQUIVO_METADADOS_PREDICOES
    ).exists()


def test_caso_de_treino_na_validacao_falha(execucao_sintetica, tmp_path):
    """WR-04: um caso de TREINO em `validation/` não vira 'validacao' no artefato."""
    with execucao_sintetica["conversao_csv"].open(
        encoding="utf-8", newline=""
    ) as fh:
        treino = next(
            linha["case_id"]
            for linha in csv.DictReader(fh)
            if linha["split"] == "treino"
        )
    _escrever_caso(execucao_sintetica["validacao"], treino, 777)
    destino = tmp_path / "saida-treino"
    with pytest.raises(ValueError, match=treino) as erro:
        _exportar(execucao_sintetica, destino)
    assert "treino" in str(erro.value).replace(treino, "")
    assert _nada_indexado(destino)


def test_validacao_incompleta_falha(execucao_sintetica, tmp_path):
    """WR-04: validação interrompida não é exportada como se fosse a rodada inteira."""
    ausente = execucao_sintetica["linhas"][0]["case_id"]
    (execucao_sintetica["validacao"] / f"{ausente}.nii.gz").unlink()
    (execucao_sintetica["validacao"] / f"{ausente}.npz").unlink()
    destino = tmp_path / "saida-incompleta"
    with pytest.raises(ValueError, match=ausente) as erro:
        _exportar(execucao_sintetica, destino)
    assert "faltam 1" in str(erro.value)
    assert _nada_indexado(destino)


def test_checkpoint_ausente_falha(execucao_sintetica, tmp_path):
    """WR-05: sem `checkpoint_final.pth`, a rodada não terminou."""
    caminho = execucao_sintetica["validacao"].parent / "checkpoint_final.pth"
    caminho.unlink()
    destino = tmp_path / "saida-sem-checkpoint"
    with pytest.raises(FileNotFoundError) as erro:
        _exportar(execucao_sintetica, destino)
    assert str(caminho) in str(erro.value)
    assert _nada_indexado(destino)


def test_checkpoint_e_caminho_completo(exportado, execucao_sintetica):
    """WR-05: mesma semântica da U-Net, que grava o caminho completo na chave."""
    esperado = execucao_sintetica["validacao"].parent / "checkpoint_final.pth"
    assert _metadados(exportado[0])["checkpoint"] == str(esperado)


def test_versao_torch_vem_do_debug(exportado, execucao_sintetica, tmp_path):
    """IN-01: o torch da RODADA, não o do processo exportador.

    O valor da fixture coincide com o torch do ambiente do projeto; por isso a
    segunda metade grava uma versão que nenhum processo daqui tem.
    """
    assert _metadados(exportado[0])["versao_torch"] == TORCH_DA_RODADA
    _escrever_debug(
        execucao_sintetica["validacao"].parent, torch_version="0.0.0+rodada"
    )
    destino = tmp_path / "saida-outro-torch"
    _exportar(execucao_sintetica, destino)
    assert _metadados(destino)["versao_torch"] == "0.0.0+rodada"


def test_versao_torch_ausente_falha(execucao_sintetica, tmp_path):
    _escrever_debug(execucao_sintetica["validacao"].parent, torch_version=None)
    with pytest.raises(ValueError, match=exportar_predicoes.ARQUIVO_DEBUG):
        _exportar(execucao_sintetica, tmp_path / "saida-sem-torch")


def _regravar_probabilidade(validacao: Path, case_id: str, canal1: np.ndarray):
    probabilidades = np.zeros((2, 1, LADO, LADO), dtype=np.float32)
    probabilidades[1, 0] = canal1
    probabilidades[0, 0] = 1.0 - canal1
    np.savez_compressed(validacao / f"{case_id}.npz", probabilities=probabilidades)


def test_probabilidade_incoerente_com_mascara_falha(execucao_sintetica, tmp_path):
    """IN-02: probabilidade transposta passa na checagem de forma em 512×512."""
    case_id, mascara = next(iter(execucao_sintetica["mascaras"].items()))
    assert not np.array_equal(mascara, mascara.T)
    canal1 = (mascara.astype(np.float32) * 0.9 + 0.05).T
    _regravar_probabilidade(execucao_sintetica["validacao"], case_id, canal1)
    divergentes = int(((canal1 > 0.5) != mascara.astype(bool)).sum())
    destino = tmp_path / "saida-transposta"
    with pytest.raises(ValueError, match=case_id) as erro:
        _exportar(execucao_sintetica, destino)
    assert str(divergentes) in str(erro.value)
    assert _nada_indexado(destino)


def test_empate_exato_em_meio_e_tolerado(execucao_sintetica, tmp_path):
    """Com p == 0,5 o argmax pode cair em qualquer classe: não é divergência."""
    case_id, mascara = next(iter(execucao_sintetica["mascaras"].items()))
    canal1 = mascara.astype(np.float32) * 0.9 + 0.05
    canal1[:8, :] = 0.5  # empate sobre pixels de fundo e de lesão
    canal1[mascara.astype(bool)] = 0.5
    _regravar_probabilidade(execucao_sintetica["validacao"], case_id, canal1)
    assert _exportar(execucao_sintetica, tmp_path / "saida-empate") == len(
        execucao_sintetica["mascaras"]
    )


def test_cli_responde(execucao_sintetica, tmp_path, capsys):
    codigo = exportar_predicoes.principal(
        [
            "--raiz-validacao",
            str(execucao_sintetica["validacao"]),
            "--conversao-csv",
            str(execucao_sintetica["conversao_csv"]),
            "--destino",
            str(tmp_path / "via-cli"),
            "--config",
            str(CONFIG_V1),
        ]
    )
    assert codigo == 0
    assert (tmp_path / "via-cli").is_dir()


# --- Plano 05-01: exportação parametrizada por split --------------------------
#
# A saída de `nnUNetv2_predict -i` sobre o teste NÃO tem a árvore `validation/`
# que o treino cria. Decisão do 05-01: o chamador entrega o diretório já no
# layout que `_pasta_execucao` espera — `<base>/fold_<N>/<pasta>` —, porque é
# do fold e da base que vêm checkpoint, plano, logs e `debug.json`. Os testes
# abaixo montam o teste sintético exatamente assim, ao lado de `validation/`.

PASTA_PREDICAO_TESTE = "predicao_teste"


@pytest.fixture
def execucao_teste_sintetica(execucao_sintetica, tmp_path):
    """`<base>/fold_0/predicao_teste/` com `.nii.gz` E `.npz`, e o índice de teste.

    O `.npz` existe de propósito: a decisão de não gravar probabilidade é do
    split, não do insumo, e o teste só prova isso se o insumo a oferecer.
    """
    fold = execucao_sintetica["validacao"].parent
    pasta = fold / PASTA_PREDICAO_TESTE
    pasta.mkdir()
    linhas = [dict(linha, split="teste") for linha in execucao_sintetica["linhas"]]
    for linha in linhas:
        linha["caminho_label"] = ""
    indice = tmp_path / "conversao_teste.csv"
    with indice.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(linhas[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    mascaras = {
        linha["case_id"]: _escrever_caso(pasta, linha["case_id"], 100 + numero)
        for numero, linha in enumerate(linhas)
    }
    return {"pasta": pasta, "conversao_csv": indice, "mascaras": mascaras}


def _exportar_teste(execucao_teste, destino: Path, **extras) -> int:
    return exportar_predicoes.exportar(
        execucao_teste["pasta"],
        destino,
        conversao_csv=execucao_teste["conversao_csv"],
        caminho_config=CONFIG_V1,
        split="teste",
        **extras,
    )


def test_exporta_teste_no_layout_da_unet(execucao_teste_sintetica, tmp_path):
    destino = tmp_path / "exportado-teste"
    quantidade = _exportar_teste(execucao_teste_sintetica, destino)
    assert quantidade == len(execucao_teste_sintetica["mascaras"])

    raiz = destino / inferencia.SUBPASTA_PREDICOES / "teste"
    for case_id, mascara in execucao_teste_sintetica["mascaras"].items():
        grupo, identificador = par_do_case_id(case_id)
        gravada = np.load(raiz / inferencia.SUBPASTA_MASCARA / grupo / f"{identificador}.npy")
        assert gravada.dtype == np.uint8
        assert np.array_equal(gravada, mascara)

    with (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).open(
        encoding="utf-8", newline=""
    ) as fh:
        linhas = list(csv.DictReader(fh))
    assert tuple(linhas[0]) == inferencia.COLUNAS_PREDICOES
    assert all(linha["split"] == "teste" for linha in linhas)
    assert all(
        linha["caminho_predicao"].startswith("predicoes/teste/mascara/")
        for linha in linhas
    )

    metadados = json.loads(
        (raiz / inferencia.ARQUIVO_METADADOS_PREDICOES).read_text(encoding="utf-8")
    )
    assert metadados["split"] == "teste"
    assert metadados["n_imagens"] == quantidade
    assert list(metadados)[: len(inferencia.CHAVES_PREDICOES_JSON)] == list(
        inferencia.CHAVES_PREDICOES_JSON
    )
    # O contrato de ausência do nnU-Net segue intacto no teste.
    assert metadados["limiar"] is None
    assert metadados["metodo_de_decisao"] == "argmax"


def test_teste_nao_recebe_probabilidade(execucao_teste_sintetica, tmp_path):
    """Mesmo com `.npz` na origem: quem decide é `deve_gravar_probabilidade`."""
    destino = tmp_path / "exportado-sem-prob"
    _exportar_teste(execucao_teste_sintetica, destino)
    raiz = destino / inferencia.SUBPASTA_PREDICOES / "teste"
    assert not (raiz / inferencia.SUBPASTA_PROBABILIDADE).exists()
    assert not list(destino.rglob(inferencia.SUBPASTA_PROBABILIDADE))
    assert all(np.load(c).dtype == np.uint8 for c in destino.rglob("*.npy"))

    with (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).open(
        encoding="utf-8", newline=""
    ) as fh:
        assert all(linha["caminho_probabilidade"] == "" for linha in csv.DictReader(fh))
    metadados = json.loads(
        (raiz / inferencia.ARQUIVO_METADADOS_PREDICOES).read_text(encoding="utf-8")
    )
    assert metadados["probabilidade_gravada"] is False


def test_validacao_continua_identica(exportado, execucao_sintetica):
    """O default segue `validacao`, com máscara E probabilidade por caso."""
    destino, _ = exportado
    raiz = _raiz_split(destino)
    no_disco = {c.relative_to(raiz).as_posix() for c in raiz.rglob("*.npy")}
    esperado = set()
    for case_id in execucao_sintetica["mascaras"]:
        grupo, identificador = par_do_case_id(case_id)
        for subpasta in (inferencia.SUBPASTA_MASCARA, inferencia.SUBPASTA_PROBABILIDADE):
            esperado.add(f"{subpasta}/{grupo}/{identificador}.npy")
    assert no_disco == esperado
    cabecalho = (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).read_text(
        encoding="utf-8"
    ).splitlines()[0]
    assert cabecalho.split(",") == list(inferencia.COLUNAS_PREDICOES)
    assert _metadados(destino)["probabilidade_gravada"] is True


@pytest.mark.parametrize("split", ["treino", "externo", "Teste", "validacao "])
def test_split_desconhecido_e_erro(execucao_sintetica, tmp_path, split):
    with pytest.raises(ValueError, match=repr(split).replace("\\", "\\\\")):
        exportar_predicoes.exportar(
            execucao_sintetica["validacao"],
            tmp_path / "nunca",
            conversao_csv=execucao_sintetica["conversao_csv"],
            caminho_config=CONFIG_V1,
            split=split,
        )
    assert not (tmp_path / "nunca").exists()


def test_teste_recusa_forcar(execucao_teste_sintetica, tmp_path):
    """T-05-02 vale também aqui: regravar o teste não pode ser uma flag."""
    with pytest.raises(ValueError, match="forçar"):
        _exportar_teste(execucao_teste_sintetica, tmp_path / "x", forcar=True)


def test_indice_de_validacao_nao_serve_ao_teste(
    execucao_sintetica, execucao_teste_sintetica, tmp_path
):
    """Casos do índice de validação exportados como teste: split errado, erro."""
    with pytest.raises(ValueError, match="'validacao'"):
        exportar_predicoes.exportar(
            execucao_teste_sintetica["pasta"],
            tmp_path / "misturado",
            conversao_csv=execucao_sintetica["conversao_csv"],
            caminho_config=CONFIG_V1,
            split="teste",
        )


def test_cli_exporta_teste(execucao_teste_sintetica, tmp_path):
    destino = tmp_path / "via-cli-teste"
    codigo = exportar_predicoes.principal(
        [
            "--raiz-predicoes",
            str(execucao_teste_sintetica["pasta"]),
            "--conversao-csv",
            str(execucao_teste_sintetica["conversao_csv"]),
            "--destino",
            str(destino),
            "--split",
            "teste",
            "--config",
            str(CONFIG_V1),
        ]
    )
    assert codigo == 0
    assert (destino / "predicoes" / "teste" / inferencia.ARQUIVO_INDICE_PREDICOES).is_file()


def test_cli_split_padrao_e_validacao():
    opcoes = exportar_predicoes.construir_parser().parse_args(
        ["--raiz-validacao", "x", "--destino", "y", "--config", "z.yaml"]
    )
    assert opcoes.split == inferencia.SPLIT_COM_PROBABILIDADE


# --- 06.1-18: --config obrigatório e split do config no predicoes.json (D-92) --


def test_exportar_config_obrigatorio(execucao_sintetica, tmp_path):
    assert not hasattr(exportar_predicoes, "CONFIGURACAO_PADRAO")
    with pytest.raises(SystemExit):
        exportar_predicoes.construir_parser().parse_args(
            ["--raiz-validacao", "x", "--destino", "y"]
        )
    with pytest.raises(TypeError):
        exportar_predicoes.exportar(
            execucao_sintetica["validacao"],
            tmp_path / "sem-config",
            conversao_csv=execucao_sintetica["conversao_csv"],
        )
    assert not (tmp_path / "sem-config").exists()


def test_exportar_v1_continua(exportado):
    destino, _ = exportado
    gravado = Path(_metadados(destino)["caminho_split_interno"])
    assert gravado.resolve() == SPLIT_V1.resolve()


def test_exportar_grava_split_do_config(execucao_sintetica, tmp_path):
    destino = tmp_path / "execucao-v2"
    exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=CONFIG_V2,
    )
    gravado = Path(_metadados(destino)["caminho_split_interno"])
    assert gravado.resolve() == SPLIT_V2.resolve()
    assert gravado.resolve() != SPLIT_V1.resolve()


def test_exportar_config_relativo_resolve_contra_o_repositorio(
    execucao_sintetica, tmp_path, monkeypatch
):
    """Rodado de outra pasta, o mesmo comando grava o mesmo split."""
    monkeypatch.chdir(tmp_path)
    destino = tmp_path / "execucao-relativa"
    exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=Path("04-experimentos/configuracoes/unet-base-v2.yaml"),
    )
    gravado = Path(_metadados(destino)["caminho_split_interno"])
    assert gravado.resolve() == SPLIT_V2.resolve()


def test_exportar_cli_grava_split_do_config(execucao_sintetica, tmp_path):
    destino = tmp_path / "via-cli-v2"
    codigo = exportar_predicoes.principal(
        [
            "--raiz-validacao", str(execucao_sintetica["validacao"]),
            "--conversao-csv", str(execucao_sintetica["conversao_csv"]),
            "--destino", str(destino),
            "--config", str(CONFIG_V2),
        ]
    )
    assert codigo == 0
    assert Path(_metadados(destino)["caminho_split_interno"]).resolve() == SPLIT_V2.resolve()


def test_exportar_compativel_com_a_guarda_do_avaliar(execucao_sintetica, tmp_path):
    """As predições exportadas com o config de X passam na guarda D-92; as de
    outro split não."""
    from avaliacao.registro_leituras import (
        CheckpointDeOutroSplit,
        exigir_checkpoint_treinado_neste_split,
    )

    destino = tmp_path / "execucao-guarda"
    exportar_predicoes.exportar(
        execucao_sintetica["validacao"],
        destino,
        conversao_csv=execucao_sintetica["conversao_csv"],
        caminho_config=CONFIG_V2,
    )
    gravado = _metadados(destino)["caminho_split_interno"]
    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=SPLIT_V2,
        caminho_split_checkpoint=gravado,
        repositorio=RAIZ_REPOSITORIO,
    )
    with pytest.raises(CheckpointDeOutroSplit):
        exigir_checkpoint_treinado_neste_split(
            caminho_split_config=SPLIT_V1,
            caminho_split_checkpoint=gravado,
            repositorio=RAIZ_REPOSITORIO,
        )
