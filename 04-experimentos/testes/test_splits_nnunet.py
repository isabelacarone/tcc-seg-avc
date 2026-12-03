"""`splits_final.json` a partir do CSV congelado (Phase 4, critério 2, camada 1).

O QUE ESTES TESTES **NÃO** PROVAM
---------------------------------
Que o treino de fato usou esta partição. Os três modos de falha da pesquisa
(§2.4) — arquivo ausente no momento do treino, `fold >= len(splits)` e
`fold == "all"` — produzem um `splits_final.json` perfeito no disco e um treino
em outra partição. Esta é a **camada 1** de três: a camada 2 é o `assert`
nativo do `ExperimentPlanner` ao copiar o arquivo para `nnUNet_preprocessed`, e
a camada 3 é a conferência do log pós-treino, no plano 04-03.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import pytest

from nnunet_trilha_b import caminhos
from nnunet_trilha_b import splits as modulo_splits
from nnunet_trilha_b.conversao import case_id_de, selecionar_casos
from nnunet_trilha_b.splits import escrever_splits, gerar_splits
from treinamento.dados import carregar_split, ler_registros

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
PASTA_FASE = RAIZ_REPOSITORIO / "04-experimentos" / "nnunet_trilha_b"
CONFIGURACAO = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base.yaml"
CAMINHO_SPLIT_REAL = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"


def _casos_reais():
    treino = carregar_split(CAMINHO_SPLIT_REAL, "treino")
    validacao = carregar_split(CAMINHO_SPLIT_REAL, "validacao")
    selecionados = selecionar_casos(treino, validacao)
    return selecionados, validacao


def _casos_sinteticos(cache_sintetico):
    treino = carregar_split(cache_sintetico.caminho_csv, "treino")
    validacao = carregar_split(cache_sintetico.caminho_csv, "validacao")
    selecionados = selecionar_casos(treino, validacao)
    return (
        [r for r in selecionados if r.split == "treino"],
        [r for r in selecionados if r.split == "validacao"],
    )


def test_splits_tem_uma_unica_entrada(cache_sintetico):
    """Uma entrada é o que torna `fold != 0` detectável.

    `fold >= len(splits)` **não é erro** no nnU-Net: ele faz um 80:20
    aleatório e segue. Com uma única entrada, `0` é o único fold correto.
    """
    treino, validacao = _casos_sinteticos(cache_sintetico)
    splits = gerar_splits(treino, validacao)
    assert isinstance(splits, list)
    assert len(splits) == 1
    assert set(splits[0]) == {"train", "val"}


@pytest.mark.base
def test_splits_batem_com_o_csv():
    selecionados, validacao = _casos_reais()
    de_treino = [r for r in selecionados if r.split == "treino"]
    de_validacao = [r for r in selecionados if r.split == "validacao"]
    splits = gerar_splits(de_treino, de_validacao)

    assert set(splits[0]["train"]) == {case_id_de(r.grupo, r.id) for r in de_treino}
    assert set(splits[0]["val"]) == {case_id_de(r.grupo, r.id) for r in validacao}
    # D-51: o treino é 1:1 e a validação entra inteira.
    assert len(splits[0]["val"]) == len(validacao)


def test_splits_sem_intersecao(cache_sintetico):
    """O trainer só AVISA quando train ∩ val ≠ ∅, e continua treinando."""
    treino, validacao = _casos_sinteticos(cache_sintetico)
    splits = gerar_splits(treino, validacao)
    assert not set(splits[0]["train"]) & set(splits[0]["val"])


@pytest.mark.base
def test_nenhum_id_de_teste_nos_artefatos(cache_sintetico, dataset_nnunet_sintetico):
    """D-22: o teste congelado não aparece em nenhum artefato desta fase."""
    ids_de_teste = {
        case_id_de(r.grupo, r.id)
        for r in ler_registros(CAMINHO_SPLIT_REAL, "teste")
    }
    assert ids_de_teste, "o CSV real não tem split `teste`; o teste não prova nada"

    selecionados, validacao = _casos_reais()
    splits = gerar_splits(
        [r for r in selecionados if r.split == "treino"], validacao
    )
    assert not ids_de_teste & set(splits[0]["train"])
    assert not ids_de_teste & set(splits[0]["val"])

    # Nos artefatos materializados: todo case_id gravado vem de treino ou
    # validação, e `imagesTs` não existe.
    pasta = dataset_nnunet_sintetico.pasta_dataset
    with (pasta / "conversao.csv").open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    assert linhas
    assert {linha["split"] for linha in linhas} <= {"treino", "validacao"}
    assert not (pasta / "imagesTs").exists()

    gravados = {
        caminho.name.split(".nii")[0]
        for caminho in pasta.rglob("*.nii.gz")
    }
    permitidos = {linha["case_id"] for linha in linhas}
    permitidos |= {f"{case_id}_0000" for case_id in permitidos}
    assert gravados <= permitidos


def test_modulos_da_fase_nao_importam_a_avaliacao():
    """A guarda que não depende de ninguém ler a docstring (D-22)."""
    modulos = sorted(PASTA_FASE.glob("*.py"))
    assert modulos, f"nenhum modulo em {PASTA_FASE}"
    for modulo in modulos:
        texto = modulo.read_text(encoding="utf-8")
        arvore = ast.parse(texto, filename=str(modulo))
        for no in ast.walk(arvore):
            if isinstance(no, ast.Import):
                nomes = [alias.name for alias in no.names]
            elif isinstance(no, ast.ImportFrom):
                nomes = [no.module or ""]
            else:
                continue
            for nome in nomes:
                assert nome.split(".")[0] != "avaliacao", (
                    f"{modulo.name} importa {nome!r}: o teste congelado ficaria a "
                    "uma linha de distância do código desta fase (D-22)"
                )
        # O import indireto escapa da checagem de `ast.Import` acima, então é
        # barrado pelo nome da chamada. `importlib.metadata.version` NÃO entra
        # aqui de propósito: ela lê metadados de pacote instalado e não importa
        # módulo nenhum, logo não contorna coisa alguma — barrá-la só obrigaria
        # a digitar a versão do nnunetv2 à mão, que é pior para a proveniência.
        for no in ast.walk(arvore):
            if not isinstance(no, ast.Call):
                continue
            alvo = no.func
            nome_chamado = (
                alvo.attr if isinstance(alvo, ast.Attribute)
                else alvo.id if isinstance(alvo, ast.Name)
                else ""
            )
            assert nome_chamado not in {"import_module", "__import__"}, (
                f"{modulo.name} chama {nome_chamado}: um import dinâmico "
                "contorna a guarda de AST (D-22)"
            )
        for no in ast.walk(arvore):
            if isinstance(no, ast.ImportFrom) and (no.module or "") == "importlib":
                importados = {alias.name for alias in no.names}
                assert importados <= {"metadata"}, (
                    f"{modulo.name} importa {sorted(importados - {'metadata'})} de "
                    "importlib: só `metadata` é permitido (D-22)"
                )
            if isinstance(no, ast.Import):
                for alias in no.names:
                    assert alias.name.split(".")[0] != "importlib" or alias.name == "importlib.metadata", (
                        f"{modulo.name} importa {alias.name!r}: só "
                        "`importlib.metadata` é permitido (D-22)"
                    )
        # IN-04: `ler_registros` é a função SEM a guarda da D-22 — ela lê
        # `teste` sem reclamar. Nos módulos da fase só `carregar_split` serve.
        for no in ast.walk(arvore):
            if isinstance(no, ast.ImportFrom):
                importados = {alias.name for alias in no.names}
                assert "ler_registros" not in importados, (
                    f"{modulo.name} importa ler_registros de {no.module!r}: ela "
                    "contorna a guarda de carregar_split e alcança o teste "
                    "congelado (D-22)"
                )
            if isinstance(no, ast.Call):
                alvo = no.func
                nome_chamado = (
                    alvo.attr if isinstance(alvo, ast.Attribute)
                    else alvo.id if isinstance(alvo, ast.Name)
                    else ""
                )
                assert nome_chamado != "ler_registros", (
                    f"{modulo.name} chama ler_registros: ela contorna a guarda de "
                    "carregar_split e alcança o teste congelado (D-22)"
                )


def test_splits_e_idempotente(cache_sintetico, tmp_path):
    treino, validacao = _casos_sinteticos(cache_sintetico)
    bytes_gravados = []
    for nome in ("um", "dois"):
        destino = tmp_path / nome / "splits_final.json"
        escrever_splits(destino, gerar_splits(treino, validacao))
        bytes_gravados.append(destino.read_bytes())
    assert bytes_gravados[0] == bytes_gravados[1]

    documento = json.loads(bytes_gravados[0].decode("utf-8"))
    assert len(documento) == 1
    assert documento[0]["train"] == sorted(documento[0]["train"])
    assert documento[0]["val"] == sorted(documento[0]["val"])


def test_splits_recusa_lista_vazia(cache_sintetico):
    treino, validacao = _casos_sinteticos(cache_sintetico)
    with pytest.raises(ValueError, match="train"):
        gerar_splits([], validacao)
    with pytest.raises(ValueError, match="val"):
        gerar_splits(treino, [])


# --- WR-01: splits.py lê a mesma fonte da conversão e confere o índice --------


@pytest.fixture
def versionado_desviado(monkeypatch, tmp_path) -> Path:
    """Desvia a cópia versionada para tmp.

    Obrigatório em todo teste que chama `principal()`: sem isto, o teste
    sobrescreveria `02-dados/splits/nnunet/splits_final.json`, que é artefato
    versionado do critério 2.
    """
    destino = tmp_path / "versionado" / "splits_final.json"
    monkeypatch.setattr(modulo_splits, "CAMINHO_VERSIONADO", destino)
    return destino


def _csv_com_mais_normais(cache, destino: Path, extras: int = 10) -> Path:
    """CSV sintético com Normal de treino suficientes para o sorteio importar.

    O `cache_sintetico` tem 2 Bleeding e 2 Normal no treino: escolher 2 de 2
    dá o mesmo resultado com qualquer semente, e o teste da semente passaria
    vazio. As linhas extras reaproveitam os arquivos do cache — a seleção não
    os lê.
    """
    with Path(cache.caminho_csv).open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        colunas = list(leitor.fieldnames or [])
        linhas = list(leitor)
    modelo = next(
        linha for linha in linhas
        if linha["classe"] == "Normal" and linha["split"] == "treino"
    )
    for indice in range(extras):
        extra = dict(modelo)
        extra["id"] = f"9{indice + 100:04d}"
        linhas.append(extra)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return destino


def _treino_esperado(caminho_csv: Path, semente: int) -> list[str]:
    selecionados = selecionar_casos(
        carregar_split(caminho_csv, "treino"),
        carregar_split(caminho_csv, "validacao"),
        semente=semente,
    )
    return sorted(case_id_de(r.grupo, r.id) for r in selecionados if r.split == "treino")


def test_splits_usa_a_semente_da_configuracao(
    cache_sintetico, tmp_path, versionado_desviado
):
    caminho_csv = _csv_com_mais_normais(cache_sintetico, tmp_path / "csv" / "split.csv")
    com_7 = _treino_esperado(caminho_csv, 7)
    com_42 = _treino_esperado(caminho_csv, 42)
    assert com_7 != com_42, "as duas sementes sorteiam igual; o teste não distinguiria"

    modulo_splits.principal(
        [
            "--config", str(CONFIGURACAO),
            "--csv", str(caminho_csv),
            "--set", "semente=7",
            "--sem-raw",
        ]
    )
    documento = json.loads(versionado_desviado.read_text(encoding="utf-8"))
    assert documento[0]["train"] == com_7


def _ler_indice(pasta: Path) -> tuple[list[str], list[dict[str, str]]]:
    with (pasta / caminhos.ARQUIVO_INDICE_CONVERSAO).open(
        encoding="utf-8", newline=""
    ) as fh:
        leitor = csv.DictReader(fh)
        return list(leitor.fieldnames or []), list(leitor)


def test_splits_recusa_divergencia_com_o_conversao_csv(
    dataset_nnunet_sintetico, versionado_desviado
):
    pasta = dataset_nnunet_sintetico.pasta_dataset
    colunas, linhas = _ler_indice(pasta)
    adulterada = next(linha for linha in linhas if linha["split"] == "treino")
    adulterada["split"] = "validacao"
    with (pasta / caminhos.ARQUIVO_INDICE_CONVERSAO).open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)

    with pytest.raises(ValueError, match="conversao.csv"):
        modulo_splits.principal(
            [
                "--csv", str(dataset_nnunet_sintetico.cache.caminho_csv),
                "--destino-raw", str(pasta),
            ]
        )
    assert not versionado_desviado.exists()
    assert not (pasta / caminhos.ARQUIVO_SPLITS).exists()


def test_splits_exige_conversao_csv_no_modo_raw(
    cache_sintetico, tmp_path, versionado_desviado
):
    pasta = tmp_path / "sem-conversao"
    pasta.mkdir()
    procurado = pasta / caminhos.ARQUIVO_INDICE_CONVERSAO
    with pytest.raises(ValueError, match="conversao.csv") as erro:
        modulo_splits.principal(
            ["--csv", str(cache_sintetico.caminho_csv), "--destino-raw", str(pasta)]
        )
    assert str(procurado) in str(erro.value)
    assert not versionado_desviado.exists()
    assert not (pasta / caminhos.ARQUIVO_SPLITS).exists()


def test_splits_bate_com_o_conversao_csv(dataset_nnunet_sintetico, versionado_desviado):
    pasta = dataset_nnunet_sintetico.pasta_dataset
    modulo_splits.principal(
        [
            "--csv", str(dataset_nnunet_sintetico.cache.caminho_csv),
            "--destino-raw", str(pasta),
        ]
    )
    documento = json.loads((pasta / caminhos.ARQUIVO_SPLITS).read_text(encoding="utf-8"))
    do_json = {case_id: "treino" for case_id in documento[0]["train"]}
    do_json |= {case_id: "validacao" for case_id in documento[0]["val"]}
    _, linhas = _ler_indice(pasta)
    assert do_json == {linha["case_id"]: linha["split"] for linha in linhas}
    assert versionado_desviado.read_bytes() == (pasta / caminhos.ARQUIVO_SPLITS).read_bytes()


# --- 06.1-18: Dataset502 sem tocar o splits_final.json do v1 -----------------


def _sha256(caminho: Path) -> str:
    import hashlib

    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_caminhos_dataset_v2():
    assert caminhos.NOME_DATASET == "Dataset501_AVCTC2D"
    assert caminhos.NOME_DATASET_V2 == "Dataset502_AVCTC2D"
    pasta = caminhos.pasta_dataset(Path("raiz"), caminhos.NOME_DATASET_V2)
    assert pasta.name == "Dataset502_AVCTC2D"


def test_splits_destino_versionado_explicito(cache_sintetico, tmp_path):
    v1 = modulo_splits.CAMINHO_VERSIONADO_V1
    antes = _sha256(v1)
    destino = tmp_path / "v2" / "nnunet" / "splits_final.json"

    modulo_splits.principal(
        [
            "--csv", str(cache_sintetico.caminho_csv),
            "--sem-raw",
            "--destino-versionado", str(destino),
        ]
    )

    assert destino.is_file()
    assert _sha256(v1) == antes, "o splits_final.json do v1 foi tocado"


def test_splits_v2_sem_destino_versionado_recusado(cache_sintetico):
    v1 = modulo_splits.CAMINHO_VERSIONADO_V1
    antes = _sha256(v1)
    with pytest.raises(ValueError, match="--destino-versionado"):
        modulo_splits.principal(
            ["--csv", str(cache_sintetico.caminho_csv), "--sem-raw"]
        )
    assert _sha256(v1) == antes


def test_splits_v2_recusado_tambem_pelo_config(tmp_path):
    """O split v2 vindo do YAML (e não de --csv) também exige destino explícito."""
    v1 = modulo_splits.CAMINHO_VERSIONADO_V1
    antes = _sha256(v1)
    config_v2 = RAIZ_REPOSITORIO / "04-experimentos" / "configuracoes" / "unet-base-v2.yaml"
    if not config_v2.is_file():
        pytest.skip("YAML v2 ausente")
    with pytest.raises(ValueError, match="--destino-versionado"):
        modulo_splits.principal(["--config", str(config_v2), "--sem-raw"])
    assert _sha256(v1) == antes


def test_splits_v2_recusa_antes_de_gravar_o_raw(cache_sintetico, tmp_path):
    pasta = tmp_path / "raw502"
    pasta.mkdir()
    with pytest.raises(ValueError, match="--destino-versionado"):
        modulo_splits.principal(
            ["--csv", str(cache_sintetico.caminho_csv), "--destino-raw", str(pasta)]
        )
    assert not (pasta / caminhos.ARQUIVO_SPLITS).exists()


def test_splits_padrao_v1_destino_versionado_inalterado():
    assert modulo_splits.CAMINHO_VERSIONADO == modulo_splits.CAMINHO_VERSIONADO_V1
    assert modulo_splits.CAMINHO_VERSIONADO_V1.parts[-4:] == (
        "02-dados", "splits", "nnunet", "splits_final.json",
    )
