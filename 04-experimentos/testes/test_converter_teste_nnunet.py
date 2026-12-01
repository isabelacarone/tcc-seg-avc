"""Testes da conversão do teste congelado para a entrada do nnU-Net — SEG-04b.

A ponte entre o teste congelado e o nnU-Net é construída do lado que tem
permissão de ler o split: `avaliacao/converter_teste_nnunet.py`. A guarda da
Phase 4 continua intacta e é verificada aqui também — nenhum módulo de
`nnunet_trilha_b` usa o literal do split de teste nem importa `avaliacao`.

O cache sintético só tem `treino` e `validacao`; um CSV-cópia remarca três
linhas como `teste` (uma com lesão hemorrágica, duas sem), e é sobre ele que a
conversão roda. Nenhum teste aqui lê a base real nem precisa de GPU.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from avaliacao import converter_teste_nnunet as modulo
from nnunet_trilha_b import caminhos
from nnunet_trilha_b.conversao import COLUNAS_CONVERSAO, par_do_case_id

SCRIPT = Path(modulo.__file__).resolve()
PACOTE_NNUNET = Path(caminhos.__file__).resolve().parent

IDS_REMARCADOS = ("90003", "90007", "90008")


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


def _converter(cache_sintetico, csv_com_teste, destino, repositorio):
    return modulo.converter_teste(
        caminho_csv=csv_com_teste,
        raiz_cache=cache_sintetico.raiz_cache,
        destino=destino,
        repositorio=repositorio,
    )


def _indice(destino: Path) -> list[dict[str, str]]:
    with (destino / modulo.ARQUIVO_INDICE_TESTE).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_converte_as_994_do_teste(cache_sintetico, csv_com_teste, repositorio_git, tmp_path):
    """Um NIfTI por registro de teste, com o HU do cache intacto (D-49, D-54)."""
    destino = tmp_path / "entrada-teste"
    quantidade = _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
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


def test_indice_reversivel(cache_sintetico, csv_com_teste, repositorio_git, tmp_path):
    destino = tmp_path / "entrada-indice"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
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


def test_sem_labels(cache_sintetico, csv_com_teste, repositorio_git, tmp_path):
    """O teste congelado entrega imagem ao framework, nunca máscara."""
    destino = tmp_path / "entrada-sem-label"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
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
    ],
)
def test_destino_proibido_e_recusado(
    cache_sintetico, csv_com_teste, repositorio_git, tmp_path, relativo
):
    destino = tmp_path / relativo
    with pytest.raises(ValueError) as erro:
        _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
    assert str(destino) in str(erro.value)
    assert not destino.exists()


def test_segunda_conversao_e_barrada(cache_sintetico, csv_com_teste, repositorio_git, tmp_path):
    destino = tmp_path / "entrada-dupla"
    _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
    with pytest.raises(ValueError, match=modulo.ARQUIVO_INDICE_TESTE):
        _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)


def test_arvore_suja_e_recusada(
    cache_sintetico, csv_com_teste, repositorio_git, monkeypatch, tmp_path
):
    """D-13 também no caminho do nnU-Net: a conversão É a leitura do teste."""
    (repositorio_git / "pendente.txt").write_text("x\n", encoding="utf-8")
    chamadas: list[str] = []

    def espiao(caminho, split):
        chamadas.append(split)
        raise AssertionError("o teste congelado foi lido com a árvore suja")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", espiao)
    destino = tmp_path / "entrada-suja"
    with pytest.raises(RuntimeError, match="pendente.txt"):
        _converter(cache_sintetico, csv_com_teste, destino, repositorio_git)
    assert chamadas == []
    assert not destino.exists()


def test_cli_sem_forcar():
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--forcar"])
