"""Testes da deduplicação por hash de `PixelData` (PREP-03; D-23, D-24, D-26, D-30).

A mini-base é construída em `tmp_path` com DICOMs sintéticos: a resposta certa
é conhecida por construção, e o teste não depende da base real nem de anotação
humana. O único teste que lê a base está marcado `base`.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from preprocessamento.deduplicar import (
    COLUNAS_EXCLUSOES,
    ESCOPO_TOTAL,
    ESCOPO_TRILHA_B,
    MOTIVO_DUPLICATA,
    MOTIVO_HU_IMPLAUSIVEL,
    MOTIVO_MASCARA_VAZIA,
    escrever_exclusoes,
    gerar_exclusoes,
    sha256_do_pixel_data,
)

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
EXCLUSOES_REAIS = RAIZ_REPOSITORIO / "02-dados" / "splits" / "exclusoes.csv"

# Medição da pesquisa (D-30): os 5 pares cuja anotação diverge materialmente.
DICE_DIVERGENTES_ESPERADOS = ("0.8365", "0.8692", "0.8770", "0.9127", "0.9749")

LADO = 32


def _gravar_dicom(destino: Path, pixels: np.ndarray) -> None:
    """DICOM mínimo, explícito e não comprimido — só o que a dedup lê."""
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()

    conjunto = Dataset()
    conjunto.file_meta = meta
    conjunto.SOPInstanceUID = pydicom.uid.generate_uid()
    conjunto.Rows, conjunto.Columns = pixels.shape
    conjunto.SamplesPerPixel = 1
    conjunto.PhotometricInterpretation = "MONOCHROME2"
    conjunto.BitsAllocated = 16
    conjunto.BitsStored = 16
    conjunto.HighBit = 15
    conjunto.PixelRepresentation = 1
    conjunto.PixelData = pixels.astype(np.int16).tobytes()
    destino.parent.mkdir(parents=True, exist_ok=True)
    conjunto.save_as(destino, enforce_file_format=True)


def _gravar_par_png(
    raiz: Path, grupo: str, id_imagem: int, lesao: tuple[int, int, int, int] | None
) -> None:
    """PNG cinza e OVERLAY com (ou sem) retângulo de lesão em posição conhecida."""
    base = np.full((LADO, LADO, 4), 90, dtype=np.uint8)
    base[..., 3] = 255
    overlay = base.copy()
    if lesao is not None:
        l0, l1, c0, c1 = lesao
        overlay[l0:l1, c0:c1, 0] = 255
    for subpasta, array in (("PNG", base), ("OVERLAY", overlay)):
        destino = raiz / grupo / subpasta / f"{id_imagem}.png"
        destino.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array, mode="RGBA").save(destino)


def _escrever_rotulos(raiz: Path, rotulos: dict[int, int]) -> None:
    destino = raiz / "External_Test" / "labels.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(("image_id", "Stroke"))
        for id_imagem, rotulo in sorted(rotulos.items()):
            escritor.writerow((id_imagem, rotulo))


@pytest.fixture
def base_sintetica(tmp_path):
    """Mini-base com todos os casos que as decisões do protocolo preveem.

    - `Bleeding` 100/200/300: três cópias idênticas no pixel (D-24).
    - `Bleeding` 400 ≡ `External_Test` 900: o par que atravessa pastas (D-23).
    - `Bleeding` 500: rótulo positivo com OVERLAY idêntico ao PNG (D-26).
    - `Ischemia` 600: imagem única e anotada, que não pode ser excluída.
    - As cópias de 100/200/300 recebem anotações diferentes, para que
      `dice_entre_anotacoes` tenha valor não trivial (D-30).
    """
    raiz = tmp_path / "base"
    gerador = np.random.default_rng(42)
    repetido = gerador.integers(-1000, 1000, size=(LADO, LADO), dtype=np.int16)
    cruzado = gerador.integers(-1000, 1000, size=(LADO, LADO), dtype=np.int16)

    for id_imagem in (100, 200, 300):
        _gravar_dicom(raiz / "Bleeding" / "DICOM" / f"{id_imagem}.dcm", repetido)
    _gravar_dicom(raiz / "Bleeding" / "DICOM" / "400.dcm", cruzado)
    _gravar_dicom(raiz / "External_Test" / "DICOM" / "900.dcm", cruzado)
    _gravar_dicom(
        raiz / "Bleeding" / "DICOM" / "500.dcm",
        gerador.integers(-1000, 1000, size=(LADO, LADO), dtype=np.int16),
    )
    _gravar_dicom(
        raiz / "Ischemia" / "DICOM" / "600.dcm",
        gerador.integers(-1000, 1000, size=(LADO, LADO), dtype=np.int16),
    )

    # Anotações deliberadamente divergentes entre as três cópias.
    _gravar_par_png(raiz, "Bleeding", 100, (4, 12, 4, 12))
    _gravar_par_png(raiz, "Bleeding", 200, (4, 12, 4, 10))
    _gravar_par_png(raiz, "Bleeding", 300, (4, 12, 4, 12))
    _gravar_par_png(raiz, "Bleeding", 400, (20, 24, 20, 24))
    _gravar_par_png(raiz, "External_Test", 900, (20, 24, 20, 24))
    _gravar_par_png(raiz, "Bleeding", 500, None)
    _gravar_par_png(raiz, "Ischemia", 600, (8, 16, 8, 16))
    _escrever_rotulos(raiz, {900: 1})
    return raiz


def _linhas(destino: Path) -> list[dict[str, str]]:
    with destino.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_sobrevive_a_copia_de_menor_id(base_sintetica, tmp_path):
    """D-24: entre três cópias idênticas, sobrevive o menor ID."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    duplicatas = {
        linha["id"]: linha
        for linha in _linhas(destino)
        if linha["motivo"] == MOTIVO_DUPLICATA and linha["grupo"] == "Bleeding"
    }
    assert "100" not in duplicatas
    assert duplicatas["200"]["sobrevivente"] == "100"
    assert duplicatas["300"]["sobrevivente"] == "100"


def test_par_que_atravessa_pastas_exclui_a_copia_interna(base_sintetica, tmp_path):
    """D-23: sai a cópia de `Bleeding`; a `External_Test` permanece intacta."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    linhas = _linhas(destino)
    excluidos = {(linha["grupo"], linha["id"]) for linha in linhas}
    assert ("Bleeding", "400") in excluidos
    assert ("External_Test", "900") not in excluidos
    cruzada = next(linha for linha in linhas if linha["id"] == "400")
    assert cruzada["sobrevivente"] == "900"
    assert "External_Test" in cruzada["detalhe"]


def test_csv_registra_motivo_escopo_chave_e_sobrevivente(base_sintetica, tmp_path):
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    linhas = _linhas(destino)
    assert linhas
    assert list(linhas[0]) == list(COLUNAS_EXCLUSOES)
    assert all(linha["motivo"] for linha in linhas)
    for linha in linhas:
        if linha["motivo"] == MOTIVO_DUPLICATA:
            assert linha["escopo"] == ESCOPO_TOTAL
            assert len(linha["chave"]) == 64
            assert linha["sobrevivente"]


def test_mascara_vazia_tem_escopo_trilha_b(base_sintetica, tmp_path):
    """D-26: rótulo positivo sem anotação sai da Trilha B, não da base."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    vazias = [
        linha for linha in _linhas(destino) if linha["motivo"] == MOTIVO_MASCARA_VAZIA
    ]
    assert [linha["id"] for linha in vazias] == ["500"]
    assert vazias[0]["escopo"] == ESCOPO_TRILHA_B
    assert vazias[0]["chave"] == ""
    # Imagem anotada, ainda que pequena, permanece: o critério é estrito.
    assert "600" not in {linha["id"] for linha in _linhas(destino)}


def test_caso_limite_de_area_minima_e_registrado(base_sintetica, tmp_path):
    """A menor lesão anotada aparece no detalhe, e NÃO é excluída."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    vazia = next(
        linha for linha in _linhas(destino) if linha["motivo"] == MOTIVO_MASCARA_VAZIA
    )
    assert "caso-limite observado" in vazia["detalhe"]
    assert "16 px" in vazia["detalhe"]  # Bleeding/400: retângulo 4x4


def test_dice_entre_anotacoes_e_gravado_quando_ha_overlay_nos_dois_lados(
    base_sintetica, tmp_path
):
    """D-30: o Dice entre as duas anotações da mesma imagem é medido e gravado."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    por_id = {linha["id"]: linha for linha in _linhas(destino)}
    # 300 tem anotação idêntica à de 100.
    assert por_id["300"]["dice_entre_anotacoes"] == "1.0000"
    # 200 anota 8x6=48 px contra os 8x8=64 px de 100: 2*48/(48+64).
    assert por_id["200"]["dice_entre_anotacoes"] == f"{2 * 48 / (48 + 64):.4f}"


def test_execucao_e_idempotente(base_sintetica, tmp_path):
    primeiro = tmp_path / "um.csv"
    segundo = tmp_path / "dois.csv"
    gerar_exclusoes(base_sintetica, primeiro)
    gerar_exclusoes(base_sintetica, segundo)
    assert primeiro.read_bytes() == segundo.read_bytes()
    # Reexecutar sobre o MESMO destino também não pode mudar o conteúdo.
    anterior = primeiro.read_bytes()
    gerar_exclusoes(base_sintetica, primeiro)
    assert primeiro.read_bytes() == anterior


def test_reexecucao_preserva_hu_implausivel(base_sintetica, tmp_path):
    """Decisão aprovada pela usuária no plano 02-05 não pode sumir em silêncio."""
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    aprovada = {
        "id": "600",
        "grupo": "Ischemia",
        "caminho": "Ischemia/DICOM/600.dcm",
        "motivo": MOTIVO_HU_IMPLAUSIVEL,
        "escopo": ESCOPO_TOTAL,
        "chave": "",
        "sobrevivente": "",
        "dice_entre_anotacoes": "",
        "detalhe": "aprovada pela usuaria no checkpoint do plano 02-05",
    }
    escrever_exclusoes(destino, _linhas(destino) + [aprovada])

    gerar_exclusoes(base_sintetica, destino)
    preservadas = [
        linha for linha in _linhas(destino) if linha["motivo"] == MOTIVO_HU_IMPLAUSIVEL
    ]
    assert len(preservadas) == 1
    assert preservadas[0]["detalhe"] == aprovada["detalhe"]


def test_motivo_desconhecido_no_csv_existente_e_erro(base_sintetica, tmp_path):
    destino = tmp_path / "exclusoes.csv"
    gerar_exclusoes(base_sintetica, destino)
    with destino.open("a", encoding="utf-8", newline="") as fh:
        fh.write("600,Ischemia,x.dcm,motivo_inventado,total,,,,sem procedencia\n")
    with pytest.raises(ValueError, match="motivo_inventado"):
        gerar_exclusoes(base_sintetica, destino)


def test_hash_e_do_pixel_data_e_nao_do_arquivo(tmp_path):
    """Cabeçalhos diferentes, mesmo pixel: a dedup tem de enxergar duplicata."""
    pixels = np.arange(LADO * LADO, dtype=np.int16).reshape(LADO, LADO)
    primeiro = tmp_path / "a.dcm"
    segundo = tmp_path / "b.dcm"
    _gravar_dicom(primeiro, pixels)
    _gravar_dicom(segundo, pixels)  # UIDs novos a cada chamada
    assert primeiro.read_bytes() != segundo.read_bytes()
    assert sha256_do_pixel_data(primeiro) == sha256_do_pixel_data(segundo)


@pytest.mark.base
def test_exclusoes_reais_cobrem_20_grupos_e_40_imagens():
    """Asserção sobre o `exclusoes.csv` commitado, CONTADA POR MOTIVO.

    Nunca sobre o total de linhas: o plano 02-05 acrescenta linhas
    `hu_implausivel` depois, e uma asserção sobre o total passaria aqui e
    quebraria lá por mudança legítima.
    """
    if not EXCLUSOES_REAIS.is_file():
        pytest.skip(f"exclusoes.csv ausente em {EXCLUSOES_REAIS}")
    linhas = _linhas(EXCLUSOES_REAIS)
    assert all(linha["motivo"] for linha in linhas)

    duplicatas = [linha for linha in linhas if linha["motivo"] == MOTIVO_DUPLICATA]
    # 20 grupos de duplicata, 40 imagens: 20 excluídas + 20 sobreviventes.
    assert len(duplicatas) == 20
    assert len({linha["chave"] for linha in duplicatas}) == 20
    envolvidas = {(linha["grupo"], linha["id"]) for linha in duplicatas}
    envolvidas |= {(linha["grupo"], linha["sobrevivente"]) for linha in duplicatas}
    assert len(envolvidas) == 40

    # D-23: a cópia de Bleeding sai, a da External_Test fica.
    cruzada = next(linha for linha in duplicatas if linha["sobrevivente"] == "15325")
    assert (cruzada["grupo"], cruzada["id"]) == ("Bleeding", "12002")
    assert not any(linha["grupo"] == "External_Test" for linha in duplicatas)

    # D-30: os 5 pares com anotação materialmente divergente.
    dices = sorted(
        linha["dice_entre_anotacoes"]
        for linha in duplicatas
        if linha["dice_entre_anotacoes"] and linha["dice_entre_anotacoes"] != "1.0000"
    )
    assert tuple(dices) == DICE_DIVERGENTES_ESPERADOS

    vazias = [linha for linha in linhas if linha["motivo"] == MOTIVO_MASCARA_VAZIA]
    assert vazias
    assert all(linha["escopo"] == ESCOPO_TRILHA_B for linha in vazias)
