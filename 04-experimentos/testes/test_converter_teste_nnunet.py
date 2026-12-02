"""Testes da conversão do teste congelado para a entrada do nnU-Net — SEG-04b.

A ponte entre o teste congelado e o nnU-Net é construída do lado que tem
permissão de ler o split: `avaliacao/converter_teste_nnunet.py`. A guarda da
Phase 4 continua intacta e é verificada aqui também — nenhum módulo de
`nnunet_trilha_b` usa o literal do split de teste nem importa `avaliacao`.

O cache sintético só tem `treino` e `validacao`; um CSV-cópia remarca três
linhas como `teste` (uma com lesão hemorrágica, duas sem), e é sobre ele que a
conversão roda. Nenhum teste aqui lê a base real nem precisa de GPU.

Phase 06.1 (D-80, D-91, D-92): a conversão É a leitura do teste no caminho do
nnU-Net, então passa pelo registro global (etapa `conversao`) e só roda com um
checkpoint do dataset que o split do `--config` pede. O `.pth` aqui é um arquivo
de bytes quaisquer: a CLI só o hasheia e olha o NOME do caminho, e não o abre.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from avaliacao import converter_teste_nnunet as modulo
from avaliacao import registro_leituras
from avaliacao.registro_leituras import CheckpointDeOutroSplit, LeituraJaRegistrada
from nnunet_trilha_b import caminhos
from nnunet_trilha_b.conversao import COLUNAS_CONVERSAO, case_id_de, par_do_case_id
from preprocessamento.materializar import escrever_csv

SCRIPT = Path(modulo.__file__).resolve()
PACOTE_NNUNET = Path(caminhos.__file__).resolve().parent

IDS_REMARCADOS = ("90003", "90007", "90008")

# O YAML v1 é sempre explícito (D-92): nenhuma CLI de avaliação o tem como padrão.
YAML_V1 = "04-experimentos/configuracoes/unet-base.yaml"
SPLIT_V1 = "02-dados/splits/split_interno.csv"
SPLIT_V2 = "02-dados/splits/v2/split_interno.csv"
DATASET_V1 = "Dataset501_AVCTC2D"
DATASET_V2 = "Dataset502_AVCTC2D"


@pytest.fixture
def csv_com_teste(cache_sintetico, tmp_path) -> Path:
    with cache_sintetico.caminho_csv.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        colunas = list(leitor.fieldnames or [])
        linhas = list(leitor)
    for linha in linhas:
        if linha["id"] in IDS_REMARCADOS:
            linha["split"] = "teste"
    destino = tmp_path / "split-com-teste.csv"
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return destino


@pytest.fixture
def contexto_nnunet(tmp_path) -> SimpleNamespace:
    """Checkpoint sob `Dataset501_AVCTC2D` e um registro global só deste teste.

    Nunca o `tcc-runs` real: o registro de verdade não pode ganhar reserva de
    teste nenhum.
    """
    checkpoint = (
        tmp_path
        / "results"
        / DATASET_V1
        / "nnUNetTrainer__nnUNetPlans__2d"
        / "fold_0"
        / "checkpoint_final.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint-sintetico-do-nnunet")
    return SimpleNamespace(
        checkpoint=checkpoint, raiz_registro=tmp_path / "registro-leituras"
    )


def _converter(
    cache_sintetico,
    csv_com_teste,
    destino,
    repositorio,
    contexto,
    *,
    dataset_esperado=DATASET_V1,
    **extras,
):
    return modulo.converter_teste(
        caminho_csv=csv_com_teste,
        raiz_cache=cache_sintetico.raiz_cache,
        destino=destino,
        repositorio=repositorio,
        caminho_checkpoint=extras.pop("caminho_checkpoint", contexto.checkpoint),
        dataset_esperado=dataset_esperado,
        raiz_registro=contexto.raiz_registro,
        **extras,
    )


def _espiar_ordem(monkeypatch) -> list[str]:
    """Ordem real entre a reserva e a leitura do teste (espiões que CHAMAM o original)."""
    ordem: list[str] = []
    reservar_original = modulo.reservar_leitura
    carregar_original = modulo.carregar_split_de_avaliacao

    def reservar(*argumentos, **nomeados):
        ordem.append("reserva")
        return reservar_original(*argumentos, **nomeados)

    def carregar(*argumentos, **nomeados):
        ordem.append("leitura")
        return carregar_original(*argumentos, **nomeados)

    monkeypatch.setattr(modulo, "reservar_leitura", reservar)
    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", carregar)
    return ordem


def _escrever_conversao_do_dataset(destino: Path, ids_por_split: dict[str, str]) -> Path:
    """`conversao.csv` de um dataset nnU-Net: id -> split, com o grupo do cache sintético."""
    grupos = {
        "90001": "Bleeding",
        "90002": "Bleeding",
        "90003": "Bleeding",
        "90004": "Ischemia",
        "90005": "Normal",
        "90006": "Normal",
        "90007": "Normal",
        "90008": "Normal",
    }
    linhas = []
    for identificador, split in ids_por_split.items():
        linha = {coluna: "" for coluna in COLUNAS_CONVERSAO}
        linha.update(
            {
                "id": identificador,
                "grupo": grupos[identificador],
                "classe": grupos[identificador],
                "split": split,
                "case_id": case_id_de(grupos[identificador], identificador),
            }
        )
        linhas.append(linha)
    destino.parent.mkdir(parents=True, exist_ok=True)
    escrever_csv(destino, COLUNAS_CONVERSAO, linhas)
    return destino


def _indice(destino: Path) -> list[dict[str, str]]:
    with (destino / modulo.ARQUIVO_INDICE_TESTE).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_converte_as_994_do_teste(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """Um NIfTI por registro de teste, com o HU do cache intacto (D-49, D-54)."""
    destino = tmp_path / "entrada-teste"
    quantidade = _converter(
        cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet
    )
    assert quantidade == len(IDS_REMARCADOS)

    arquivos = sorted(destino.glob(f"*{caminhos.EXTENSAO}"))
    assert len(arquivos) == len(IDS_REMARCADOS)
    for linha in _indice(destino):
        caminho = destino / f"{linha['case_id']}{caminhos.SUFIXO_CANAL}{caminhos.EXTENSAO}"
        assert caminho.is_file()
        imagem = sitk.ReadImage(str(caminho))
        assert imagem.GetSpacing() == caminhos.SPACING_UNIFORME
        arranjo = sitk.GetArrayFromImage(imagem)
        assert arranjo.dtype == np.int16
        origem = np.load(
            cache_sintetico.raiz_cache / "hu" / linha["grupo"] / f"{linha['id']}.npy"
        )
        assert np.array_equal(arranjo, origem)


def test_indice_reversivel(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    destino = tmp_path / "entrada-indice"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet)
    linhas = _indice(destino)
    assert tuple(linhas[0]) == COLUNAS_CONVERSAO
    assert sorted(linha["id"] for linha in linhas) == sorted(IDS_REMARCADOS)
    for linha in linhas:
        assert linha["split"] == "teste"
        assert par_do_case_id(linha["case_id"]) == (linha["grupo"], linha["id"])
        assert linha["classe"]
        assert float(linha["spacing_efetivo_linha"]) > 0
        assert float(linha["spacing_efetivo_coluna"]) > 0
        assert (destino / linha["caminho_imagem"]).is_file()
    assert b"\r\n" not in (destino / modulo.ARQUIVO_INDICE_TESTE).read_bytes()


def test_sem_labels(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """O teste congelado entrega imagem ao framework, nunca máscara."""
    destino = tmp_path / "entrada-sem-label"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet)
    niftis = list(destino.rglob(f"*{caminhos.EXTENSAO}"))
    assert niftis
    assert all(
        caminho.name.endswith(f"{caminhos.SUFIXO_CANAL}{caminhos.EXTENSAO}")
        for caminho in niftis
    )
    assert all(caminho.parent == destino for caminho in niftis)
    assert all(linha["caminho_label"] == "" for linha in _indice(destino))


def _chamadas_e_imports(caminho: Path) -> tuple[set[str], set[str], set[str]]:
    arvore = ast.parse(caminho.read_text(encoding="utf-8"))
    chamados: set[str] = set()
    referenciados: set[str] = set()
    modulos: set[str] = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Call):
            if isinstance(no.func, ast.Name):
                chamados.add(no.func.id)
            elif isinstance(no.func, ast.Attribute):
                chamados.add(no.func.attr)
        if isinstance(no, ast.Name):
            referenciados.add(no.id)
        elif isinstance(no, ast.Attribute):
            referenciados.add(no.attr)
        elif isinstance(no, ast.Import):
            modulos.update(alias.name for alias in no.names)
        elif isinstance(no, ast.ImportFrom):
            modulos.add(no.module or "")
            referenciados.update(alias.name for alias in no.names)
    return chamados, referenciados, modulos


def test_split_vem_de_dados_avaliacao():
    """Nenhuma leitura crua do CSV de split: é por ali que o congelamento vazaria."""
    chamados, referenciados, modulos = _chamadas_e_imports(SCRIPT)
    assert "carregar_split_de_avaliacao" in chamados
    for proibido in ("carregar_split", "ler_registros", "DictReader", "read_csv"):
        assert proibido not in chamados, proibido
        assert proibido not in referenciados, proibido
    assert not any(nome.split(".")[0] in {"pandas", "csv"} for nome in modulos)


def test_nnunet_trilha_b_nao_le_o_teste():
    """A guarda da Phase 4 intacta: a ponte foi construída do outro lado."""
    modulos_nnunet = sorted(PACOTE_NNUNET.glob("*.py"))
    assert modulos_nnunet
    for caminho in modulos_nnunet:
        arvore = ast.parse(caminho.read_text(encoding="utf-8"))
        literais = {
            no.value
            for no in ast.walk(arvore)
            if isinstance(no, ast.Constant) and isinstance(no.value, str)
        }
        assert "teste" not in literais, caminho.name
        chamados, referenciados, modulos = _chamadas_e_imports(caminho)
        assert not any(nome.split(".")[0] == "avaliacao" for nome in modulos), caminho.name
        for proibido in ("carregar_split_de_avaliacao", "ler_registros"):
            assert proibido not in chamados, (caminho.name, proibido)


def test_destino_fora_de_nnunet_raw(tmp_path):
    """`imagesTs` dentro do dataset é o convite a um predict meses depois (P6/D-22)."""
    raiz_saida = tmp_path / "tcc-runs"
    padrao = modulo.destino_padrao(raiz_saida)
    relativo = padrao.relative_to(raiz_saida)
    assert caminhos.NOME_DATASET not in relativo.parts
    assert "raw" not in relativo.parts
    assert padrao.name != "imagesTs"
    assert padrao == raiz_saida / "nnunet" / modulo.NOME_DIRETORIO_ENTRADA


@pytest.mark.parametrize(
    "relativo",
    [
        "qualquer/imagesTs",
        f"nnunet/raw/{caminhos.NOME_DATASET}/entrada",
        # T-06.1-16: QUALQUER `Dataset<NNN>_*`, não só o 501 — o v2 tem o 502.
        f"nnunet/raw/{DATASET_V2}/entrada",
        "nnunet/raw/Dataset999_X/entrada",
    ],
)
def test_destino_proibido_e_recusado(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet, relativo
):
    destino = tmp_path / relativo
    with pytest.raises(ValueError) as erro:
        _converter(
            cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet
        )
    assert str(destino) in str(erro.value)
    assert not destino.exists()
    assert registro_leituras.listar_reservas(contexto_nnunet.raiz_registro) == []


def test_recusa_qualquer_dataset_no_destino():
    """A regra é o PADRÃO do nnU-Net, e não uma lista de nomes conhecidos."""
    for parte in ("Dataset502_AVCTC2D", "Dataset999_X", "Dataset001_Outro"):
        with pytest.raises(ValueError, match="dataset"):
            modulo._exigir_destino_permitido(Path("raiz") / parte / "entrada")
    # Controle negativo: nome parecido, mas que não é um dataset do framework.
    modulo._exigir_destino_permitido(Path("raiz") / "MeuDataset501" / "entrada")
    modulo._exigir_destino_permitido(Path("raiz") / "Dataset50_curto" / "entrada")


def test_segunda_conversao_e_barrada(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    destino = tmp_path / "entrada-dupla"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet)
    with pytest.raises(ValueError, match=modulo.ARQUIVO_INDICE_TESTE):
        _converter(
            cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet
        )


def test_arvore_suja_e_recusada(
    cache_sintetico, csv_com_teste, repositorio_git, monkeypatch, tmp_path, contexto_nnunet
):
    """D-13 também no caminho do nnU-Net: a conversão É a leitura do teste."""
    (repositorio_git / "pendente.txt").write_text("x\n", encoding="utf-8")
    ordem = _espiar_ordem(monkeypatch)
    destino = tmp_path / "entrada-suja"
    with pytest.raises(RuntimeError, match="pendente.txt"):
        _converter(
            cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet
        )
    assert ordem == []
    assert not destino.exists()
    assert not contexto_nnunet.raiz_registro.exists()


def test_cli_sem_forcar():
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", YAML_V1, "--checkpoint", "x.pth", "--forcar"])


# --- Phase 06.1: registro global e guarda de split (D-80, D-91, D-92) ----------


def test_config_e_obrigatorio():
    """D-92: esquecer o `--config` lia o teste v1; agora a CLI nem inicia."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth"])
    assert not hasattr(modulo, "CONFIGURACAO_PADRAO")


def test_converter_exige_checkpoint():
    """O checkpoint dá a identidade do modelo (sha256) e o dataset: sem ele não há chave."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", YAML_V1])
    opcoes = parser.parse_args(["--config", YAML_V1, "--checkpoint", "x.pth"])
    assert opcoes.checkpoint == "x.pth"


def test_tabelas_de_dataset_por_split():
    assert modulo.DATASETS_POR_SPLIT == {SPLIT_V1: DATASET_V1, SPLIT_V2: DATASET_V2}
    assert modulo.DESTINOS_POR_DATASET == {
        DATASET_V1: "entrada-teste",
        DATASET_V2: "entrada-teste-v2",
    }
    # O destino v1 é o que já existe em disco e serve de trava; o v2 é novo.
    assert modulo.DESTINOS_POR_DATASET[DATASET_V1] == modulo.NOME_DIRETORIO_ENTRADA
    assert set(modulo.DESTINOS_POR_DATASET) == set(modulo.DATASETS_POR_SPLIT.values())


def test_dataset_esperado_pelo_split_do_config():
    assert modulo.dataset_esperado_do_split(SPLIT_V1) == DATASET_V1
    assert modulo.dataset_esperado_do_split(SPLIT_V2) == DATASET_V2
    # Absoluto dentro do repositório, e separador do Windows: mesma resposta.
    assert (
        modulo.dataset_esperado_do_split(str(modulo.RAIZ_REPOSITORIO / SPLIT_V2)) == DATASET_V2
    )
    assert modulo.dataset_esperado_do_split(SPLIT_V1.replace("/", "\\")) == DATASET_V1


def test_split_fora_da_tabela_e_erro(tmp_path):
    """Sem dataset conhecido para o split, não há como conferir o checkpoint: recusa."""
    with pytest.raises(ValueError, match="split"):
        modulo.dataset_esperado_do_split("02-dados/splits/outro_split.csv")
    with pytest.raises(ValueError, match="split"):
        modulo.dataset_esperado_do_split(str(tmp_path / "split_interno.csv"))


def test_destino_padrao_por_dataset(tmp_path):
    raiz = tmp_path / "tcc-runs"
    assert modulo.destino_padrao(raiz) == raiz / "nnunet" / "entrada-teste"
    assert (
        modulo.destino_padrao(raiz, DATASET_V2) == raiz / "nnunet" / "entrada-teste-v2"
    )
    with pytest.raises(ValueError, match="Dataset999_X"):
        modulo.destino_padrao(raiz, "Dataset999_X")


def test_checkpoint_do_dataset_esperado_passa(tmp_path):
    caminho = tmp_path / "results" / DATASET_V2 / "fold_0" / "checkpoint_final.pth"
    modulo.exigir_checkpoint_do_dataset(caminho, DATASET_V2)


def test_converter_dataset_do_checkpoint_diferente_recusado(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """Checkpoint do 501 não converte o teste do split que pede o 502 (D-92)."""
    destino = tmp_path / "entrada-outro-dataset"
    with pytest.raises(CheckpointDeOutroSplit, match=DATASET_V1):
        _converter(
            cache_sintetico,
            csv_com_teste,
            destino,
            repositorio_git,
            contexto_nnunet,
            dataset_esperado=DATASET_V2,
        )
    assert not destino.exists()
    assert registro_leituras.listar_reservas(contexto_nnunet.raiz_registro) == []


def test_converter_checkpoint_sem_dataset_recusado(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """Falha fechada: um caminho sem parte `Dataset<NNN>_` NÃO é 'sem dataset = aceito'."""
    solto = tmp_path / "solto" / "fold_0" / "checkpoint_final.pth"
    solto.parent.mkdir(parents=True)
    solto.write_bytes(b"checkpoint-sem-dataset")
    destino = tmp_path / "entrada-sem-dataset"
    with pytest.raises(CheckpointDeOutroSplit, match="Dataset"):
        _converter(
            cache_sintetico,
            csv_com_teste,
            destino,
            repositorio_git,
            contexto_nnunet,
            caminho_checkpoint=solto,
        )
    assert not destino.exists()
    assert registro_leituras.listar_reservas(contexto_nnunet.raiz_registro) == []


def test_converter_checkpoint_com_dois_datasets_no_caminho_recusado(tmp_path):
    """Ambiguidade também é falha fechada: uma parte igual e outra diferente."""
    ambiguo = tmp_path / DATASET_V1 / "copia" / DATASET_V2 / "checkpoint_final.pth"
    with pytest.raises(CheckpointDeOutroSplit):
        modulo.exigir_checkpoint_do_dataset(ambiguo, DATASET_V1)


def test_converter_checkpoint_ausente_e_erro_antes_da_reserva(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    fantasma = contexto_nnunet.checkpoint.with_name("nao_existe.pth")
    with pytest.raises(FileNotFoundError, match="nao_existe.pth"):
        _converter(
            cache_sintetico,
            csv_com_teste,
            tmp_path / "entrada-fantasma",
            repositorio_git,
            contexto_nnunet,
            caminho_checkpoint=fantasma,
        )
    assert registro_leituras.listar_reservas(contexto_nnunet.raiz_registro) == []


def test_converter_reserva_antes_de_ler(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet, monkeypatch
):
    ordem = _espiar_ordem(monkeypatch)
    destino = tmp_path / "entrada-ordem"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git, contexto_nnunet)

    assert ordem == ["reserva", "leitura"]
    reservas = registro_leituras.listar_reservas(contexto_nnunet.raiz_registro)
    assert len(reservas) == 1
    corpo = reservas[0][1]
    assert corpo["etapa"] == "conversao"
    assert corpo["split"] == "teste"
    assert corpo["sha256_checkpoint"] == registro_leituras.sha256_de_arquivo(
        contexto_nnunet.checkpoint
    )
    assert corpo["destino"] == str(destino)


def test_converter_segunda_leitura_outro_destino_recusada(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """O furo WR-01 no caminho do nnU-Net: outro `--destino` não reabre a leitura."""
    _converter(
        cache_sintetico, csv_com_teste, tmp_path / "entrada-um", repositorio_git, contexto_nnunet
    )
    segundo = tmp_path / "entrada-dois"
    with pytest.raises(LeituraJaRegistrada):
        _converter(
            cache_sintetico, csv_com_teste, segundo, repositorio_git, contexto_nnunet
        )
    assert not segundo.exists()
    assert len(registro_leituras.listar_reservas(contexto_nnunet.raiz_registro)) == 1


def test_converter_ids_do_teste_no_treino_do_dataset(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """Defesa em profundidade (T-06.1-13): se um id do teste está no treino do
    dataset do checkpoint, o modelo já o viu, e nenhuma imagem é gravada.

    Aqui a reserva JÁ foi consumida (a leitura do split aconteceu), e a mensagem
    tem de dizer isso e dizer por quê.
    """
    conversao = _escrever_conversao_do_dataset(
        tmp_path / "raw" / DATASET_V1 / caminhos.ARQUIVO_INDICE_CONVERSAO,
        {"90001": "treino", "90003": "treino", "90004": "validacao"},
    )
    destino = tmp_path / "entrada-vazada"
    with pytest.raises(ValueError, match="90003") as erro:
        _converter(
            cache_sintetico,
            csv_com_teste,
            destino,
            repositorio_git,
            contexto_nnunet,
            caminho_conversao_treino=conversao,
        )
    assert "reserva" in str(erro.value)
    # Nada foi gravado: a conferência acontece antes do `mkdir`.
    assert not destino.exists()
    assert len(registro_leituras.listar_reservas(contexto_nnunet.raiz_registro)) == 1


def test_converter_sem_ids_do_teste_no_treino_converte(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    conversao = _escrever_conversao_do_dataset(
        tmp_path / "raw" / DATASET_V1 / caminhos.ARQUIVO_INDICE_CONVERSAO,
        {
            "90001": "treino",
            "90002": "treino",
            "90004": "treino",
            "90005": "validacao",
            "90006": "validacao",
        },
    )
    destino = tmp_path / "entrada-limpa"
    quantidade = _converter(
        cache_sintetico,
        csv_com_teste,
        destino,
        repositorio_git,
        contexto_nnunet,
        caminho_conversao_treino=conversao,
    )
    assert quantidade == len(IDS_REMARCADOS)


def test_converter_conversao_do_dataset_ausente_e_erro_antes_da_reserva(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, contexto_nnunet
):
    """Sem o `conversao.csv` não há como conferir: falha fechada, sem consumir a reserva."""
    with pytest.raises(ValueError, match="conversao.csv"):
        _converter(
            cache_sintetico,
            csv_com_teste,
            tmp_path / "entrada-sem-indice",
            repositorio_git,
            contexto_nnunet,
            caminho_conversao_treino=tmp_path / "raw" / DATASET_V1 / "conversao.csv",
        )
    assert registro_leituras.listar_reservas(contexto_nnunet.raiz_registro) == []


def test_principal_liga_split_dataset_destino_e_registro(
    cache_sintetico, monkeypatch, tmp_path
):
    """Fiação do `principal` (sem ler nada): dataset pelo split do config, destino
    padrão por dataset, registro na raiz de saída e `conversao.csv` do dataset."""
    from testes.test_inferencia import _escrever_yaml

    monkeypatch.setenv(caminhos.VAR_RAW, str(tmp_path / "raw"))
    yaml_v1 = _escrever_yaml(
        tmp_path / "config-principal.yaml",
        cache_sintetico,
        **{"preprocessamento.caminho_split_interno": SPLIT_V1},
    )
    capturado: dict = {}

    def dubla(**nomeados):
        capturado.update(nomeados)
        return 0

    monkeypatch.setattr(modulo, "converter_teste", dubla)
    argumentos = ["--config", str(yaml_v1), "--checkpoint", str(tmp_path / "ck.pth")]
    assert modulo.principal(argumentos) == 0

    raiz_saida = cache_sintetico.raiz_saida.resolve()
    assert capturado["dataset_esperado"] == DATASET_V1
    assert capturado["destino"] == raiz_saida / "nnunet" / "entrada-teste"
    assert capturado["raiz_registro"] == registro_leituras.raiz_do_registro(raiz_saida)
    assert capturado["caminho_checkpoint"] == tmp_path / "ck.pth"
    assert (
        capturado["caminho_conversao_treino"]
        == (tmp_path / "raw").resolve() / DATASET_V1 / caminhos.ARQUIVO_INDICE_CONVERSAO
    )
    assert capturado["caminho_csv"] == modulo.RAIZ_REPOSITORIO / SPLIT_V1
