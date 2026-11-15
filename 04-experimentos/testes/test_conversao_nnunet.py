"""Conversão do cache da Phase 2 para o formato nnU-Net (Phase 4, critério 1).

Tudo aqui roda sobre o `cache_sintetico` e sobre o `split_interno.csv`
versionado: nenhum teste desta fase exige GPU nem a base real de 5 GiB.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from nnunet_trilha_b import caminhos
from nnunet_trilha_b.conversao import (
    case_id_de,
    converter,
    par_do_case_id,
    selecionar_casos,
)
from treinamento.dados import RegistroSplit, carregar_split, ler_registros

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
CAMINHO_SPLIT_REAL = RAIZ_REPOSITORIO / "02-dados" / "splits" / "split_interno.csv"


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def _registro(identificador: str, grupo: str, classe: str, split: str) -> RegistroSplit:
    """Registro mínimo para os testes de seleção; só os campos usados importam."""
    return RegistroSplit(
        id=identificador,
        grupo=grupo,
        classe=classe,
        rotulo=1 if classe != "Normal" else 0,
        caminho_hu=f"hu/{grupo}/{identificador}.npy",
        caminho_mascara=f"mascara/{grupo}/{identificador}.npy",
        split=split,
        tercil=0,
        estrato=f"{classe}_t0",
        area_px=0,
        area_mm2=0.0,
        fracao_area=0.0,
        linhas_validas=512,
        colunas_validas=512,
        spacing_efetivo_linha=0.5,
        spacing_efetivo_coluna=0.5,
        alvo_trilha_b=False,
        avaliacao_trilha_b=False,
        sha256_pixeldata=f"pixel{identificador}",
    )


# --- case_id: a costura entre o CSV e o nome de arquivo no disco -------------


@pytest.mark.base
def test_case_id_e_bijetivo_no_csv_real():
    """Afirmação sobre os DADOS, não sobre o código: nenhum `grupo`/`id` tem `_`.

    Se um deles tivesse, `par_do_case_id` não conseguiria desfazer a
    composição, e o `conversao.csv` deixaria de ser reversível — que é o que
    torna o critério 1 do ROADMAP verificável.
    """
    linhas = []
    for split in ("treino", "validacao", "teste"):
        linhas.extend(ler_registros(CAMINHO_SPLIT_REAL, split))
    assert linhas, f"split_interno.csv vazio em {CAMINHO_SPLIT_REAL}"

    vistos: set[str] = set()
    for registro in linhas:
        case_id = case_id_de(registro.grupo, registro.id)
        assert par_do_case_id(case_id) == (registro.grupo, registro.id)
        assert case_id not in vistos, f"case_id repetido: {case_id}"
        vistos.add(case_id)


def test_par_do_case_id_recusa_ambiguidade():
    with pytest.raises(ValueError, match="Blee_ding"):
        case_id_de("Blee_ding", "10002")
    with pytest.raises(ValueError, match="100_02"):
        case_id_de("Bleeding", "100_02")
    with pytest.raises(ValueError, match="semparte"):
        par_do_case_id("semparte")


# --- seleção das negativas (D-51) -------------------------------------------


def _lista_sintetica(n_positivas: int, n_negativas: int) -> list[RegistroSplit]:
    registros = [
        _registro(f"1{i:04d}", "Bleeding", "Bleeding", "treino")
        for i in range(n_positivas)
    ]
    registros += [
        _registro(f"2{i:04d}", "Normal", "Normal", "treino") for i in range(n_negativas)
    ]
    # Uma isquêmica com lesão: a armadilha da D-35. Filtrar por `alvo_trilha_b`
    # em vez de `classe` a arrastaria para dentro da Trilha B em silêncio.
    registros.append(_registro("30001", "Ischemia", "Ischemia", "treino"))
    return registros


def test_selecao_de_negativas_e_reproduzivel():
    treino = _lista_sintetica(5, 40)
    validacao = [_registro("40001", "Bleeding", "Bleeding", "validacao")]
    primeira = selecionar_casos(treino, validacao, semente=42)
    segunda = selecionar_casos(treino, validacao, semente=42)
    assert [r.id for r in primeira] == [r.id for r in segunda]


def test_selecao_tem_750_de_cada():
    treino = _lista_sintetica(5, 40)
    validacao = [
        _registro("40001", "Bleeding", "Bleeding", "validacao"),
        _registro("40002", "Normal", "Normal", "validacao"),
    ]
    escolhidos = selecionar_casos(treino, validacao, semente=42)

    de_treino = [r for r in escolhidos if r.split == "treino"]
    positivas = [r for r in de_treino if r.classe == "Bleeding"]
    negativas = [r for r in de_treino if r.classe == "Normal"]

    assert len(positivas) == 5
    assert {r.id for r in positivas} == {r.id for r in treino if r.classe == "Bleeding"}
    assert len(negativas) == len(positivas)
    assert len({r.id for r in negativas}) == len(negativas)  # sem reposição
    # D-35: a isquêmica NÃO entra na Trilha B.
    assert all(r.classe != "Ischemia" for r in de_treino)
    # Os de validação entram inteiros.
    assert {r.id for r in escolhidos if r.split == "validacao"} == {"40001", "40002"}


def test_selecao_recusa_negativas_insuficientes():
    treino = _lista_sintetica(10, 3)
    validacao = [_registro("40001", "Bleeding", "Bleeding", "validacao")]
    with pytest.raises(ValueError, match="10.*3|3.*10"):
        selecionar_casos(treino, validacao, semente=42)


# --- conversão ---------------------------------------------------------------


def test_conversao_e_idempotente_byte_a_byte(cache_sintetico, tmp_path):
    destinos = []
    for nome in ("primeira", "segunda"):
        pasta = caminhos.pasta_dataset(tmp_path / nome / "raw")
        converter(
            caminho_csv=cache_sintetico.caminho_csv,
            raiz_cache=cache_sintetico.raiz_cache,
            pasta_dataset=pasta,
        )
        destinos.append(pasta)

    uma, outra = destinos
    relativos = sorted(
        p.relative_to(uma).as_posix() for p in uma.rglob("*") if p.is_file()
    )
    assert relativos, "a conversão não gravou nada"
    assert relativos == sorted(
        p.relative_to(outra).as_posix() for p in outra.rglob("*") if p.is_file()
    )
    for relativo in relativos:
        assert _sha256(uma / relativo) == _sha256(outra / relativo), (
            f"{relativo} difere entre duas conversões da mesma entrada"
        )
    assert "dataset.json" in relativos
    assert "conversao.csv" in relativos


def test_nifti_tem_spacing_uniforme(dataset_nnunet_sintetico):
    arquivos = sorted(dataset_nnunet_sintetico.pasta_dataset.rglob("*.nii.gz"))
    assert arquivos
    for caminho in arquivos:
        imagem = sitk.ReadImage(str(caminho))
        assert imagem.GetDimension() == 2, caminho.name
        assert imagem.GetSpacing() == (1.0, 1.0), caminho.name


def test_imagem_preserva_hu_int16(dataset_nnunet_sintetico):
    cache = dataset_nnunet_sintetico.cache
    for registro in dataset_nnunet_sintetico.registros:
        case_id = case_id_de(registro.grupo, registro.id)
        caminho = caminhos.caminho_imagem(dataset_nnunet_sintetico.pasta_dataset, case_id)
        relido = sitk.GetArrayFromImage(sitk.ReadImage(str(caminho)))
        esperado = np.load(cache.raiz_cache / registro.caminho_hu)
        assert relido.dtype == np.int16
        assert np.array_equal(relido, esperado), case_id


def test_label_e_uint8_em_zero_um(dataset_nnunet_sintetico):
    for registro in dataset_nnunet_sintetico.registros:
        case_id = case_id_de(registro.grupo, registro.id)
        caminho = caminhos.caminho_label(dataset_nnunet_sintetico.pasta_dataset, case_id)
        relido = sitk.GetArrayFromImage(sitk.ReadImage(str(caminho)))
        assert relido.dtype == np.uint8
        assert set(np.unique(relido)).issubset({0, 1}), case_id


def test_dataset_json_declara_ct(dataset_nnunet_sintetico):
    """Espelho validado: `"CT scan"` ou `"HU"` não é erro no nnU-Net.

    Um valor diferente de `"CT"` cai em `ZScoreNormalization` por imagem, que é
    OUTRO método de normalização — e o treino segue, em silêncio, com um
    pré-processamento que o artigo não descreve. Este teste é o que impede.
    """
    documento = json.loads(
        (dataset_nnunet_sintetico.pasta_dataset / "dataset.json").read_text(
            encoding="utf-8"
        )
    )
    assert documento["channel_names"] == {"0": "CT"}


def test_dataset_json_tem_o_schema_da_v2(dataset_nnunet_sintetico):
    documento = json.loads(
        (dataset_nnunet_sintetico.pasta_dataset / "dataset.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(documento) == {
        "channel_names",
        "labels",
        "numTraining",
        "file_ending",
        "overwrite_image_reader_writer",
    }
    # Sem a chave `dataset`: segunda fonte de verdade sobre quais casos existem
    # é o anti-padrão que a D-47 já recusou.
    assert "dataset" not in documento
    assert documento["file_ending"] == ".nii.gz"
    assert documento["labels"]["background"] == 0
    assert all(isinstance(valor, int) for valor in documento["labels"].values())
    imagens = sorted(
        caminhos.pasta_imagens_tr(dataset_nnunet_sintetico.pasta_dataset).glob(
            "*.nii.gz"
        )
    )
    assert documento["numTraining"] == len(imagens)


def test_imagesTs_nao_e_criado(dataset_nnunet_sintetico):
    """P6/D-22: um diretório que existe é o convite para `-i imagesTs`."""
    assert not (dataset_nnunet_sintetico.pasta_dataset / "imagesTs").exists()


def test_conversao_recusa_sobrescrever(cache_sintetico, tmp_path):
    pasta = caminhos.pasta_dataset(tmp_path / "raw")
    comum = {
        "caminho_csv": cache_sintetico.caminho_csv,
        "raiz_cache": cache_sintetico.raiz_cache,
        "pasta_dataset": pasta,
    }
    converter(**comum)
    with pytest.raises(ValueError, match="conversao.csv"):
        converter(**comum)
    # Com --forcar a reexecução é permitida, e continua idempotente.
    converter(**comum, forcar=True)


def test_conversao_nao_le_o_split_teste(cache_sintetico):
    """A guarda da D-22 tem de vir de `carregar_split`, não de disciplina."""
    with pytest.raises(ValueError, match="teste"):
        carregar_split(cache_sintetico.caminho_csv, "teste")
