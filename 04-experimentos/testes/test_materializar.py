"""Contrato do cache de pré-processamento (PREP-01, PREP-02, PREP-04; D-27, D-28).

A mini-base é construída em `tmp_path` com DICOMs sintéticos: a resposta certa
é conhecida por construção e o teste não depende da base real. Os testes que a
leem estão em `test_base_real.py`, com o marcador `base`.

Um dos grupos da mini-base é deliberadamente **não-quadrado e maior que 512**
(640×512), porque é o único caso em que o resize de D-27 realmente acontece —
uma mini-base só de 512×512 passaria por `fator = 1,0` e não provaria nada
sobre o alinhamento imagem/máscara, que é o ponto do módulo.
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

from preprocessamento.deduplicar import COLUNAS_EXCLUSOES, ESCOPO_TOTAL, ESCOPO_TRILHA_B
from preprocessamento.materializar import (
    AMOSTRAS_AR_MINIMO,
    AR_HU_MAXIMO,
    AR_HU_MINIMO,
    COLUNAS_AFERICAO,
    COLUNAS_CANDIDATAS,
    COLUNAS_INDICE,
    FRACAO_MINIMA_PARENQUIMA,
    NOME_INDICE,
    PARENQUIMA_HU_MAXIMO,
    PARENQUIMA_HU_MINIMO,
    VEREDITO_AR_FORA,
    VEREDITO_INDETERMINADO,
    candidata_de,
    materializar,
    rotulo_da_imagem,
)
from treinamento.geometria import LADO_ALVO

SPACING_LINHA = 0.488
SPACING_COLUNA = 0.488

# Lesão retangular em posição e tamanho conhecidos, nas imagens anotadas.
LESAO = (40, 70, 90, 140)


def _gravar_dicom(destino: Path, linhas: int, colunas: int) -> None:
    """DICOM mínimo com Slope/Intercept e PixelSpacing — o que a materialização lê.

    O conteúdo é determinístico e depende do shape, para que duas imagens de
    tamanhos diferentes nunca colidam por acaso no hash de `PixelData`.
    """
    grade_linha, grade_coluna = np.meshgrid(
        np.arange(linhas), np.arange(colunas), indexing="ij"
    )
    pixels = ((grade_linha * 7 + grade_coluna * 3) % 2048).astype(np.int16)

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()

    conjunto = Dataset()
    conjunto.file_meta = meta
    conjunto.SOPInstanceUID = pydicom.uid.generate_uid()
    conjunto.Rows, conjunto.Columns = linhas, colunas
    conjunto.SamplesPerPixel = 1
    conjunto.PhotometricInterpretation = "MONOCHROME2"
    conjunto.BitsAllocated = 16
    conjunto.BitsStored = 16
    conjunto.HighBit = 15
    conjunto.PixelRepresentation = 1
    conjunto.RescaleSlope = 1.0
    conjunto.RescaleIntercept = -1024.0
    conjunto.RescaleType = "HU"
    conjunto.PixelSpacing = [SPACING_LINHA, SPACING_COLUNA]
    conjunto.PixelData = pixels.tobytes()
    destino.parent.mkdir(parents=True, exist_ok=True)
    conjunto.save_as(destino, enforce_file_format=True)


def _gravar_par_png(raiz: Path, grupo: str, id_imagem: int, linhas: int, colunas: int, com_lesao: bool) -> None:
    base = np.full((linhas, colunas, 4), 90, dtype=np.uint8)
    base[..., 3] = 255
    overlay = base.copy()
    if com_lesao:
        l0, l1, c0, c1 = LESAO
        overlay[l0:l1, c0:c1, 0] = 255
    for subpasta, array in (("PNG", base), ("OVERLAY", overlay)):
        destino = raiz / grupo / subpasta / f"{id_imagem}.png"
        destino.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array, mode="RGBA").save(destino)


def _escrever_exclusoes(destino: Path, linhas: list[dict[str, str]]) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_EXCLUSOES, lineterminator="\n")
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow({coluna: linha.get(coluna, "") for coluna in COLUNAS_EXCLUSOES})


# Shapes de cada imagem da mini-base. `Bleeding/300` é o caso não-quadrado de
# D-27; `Bleeding/301` é quadrado mas maior que 512 (downscale isotrópico).
MINI_BASE = {
    ("Normal", 100): (256, 256),
    ("Normal", 101): (512, 512),
    ("Bleeding", 300): (640, 512),
    ("Bleeding", 301): (600, 600),
    ("Ischemia", 400): (512, 512),
    ("External_Test", 500): (512, 512),
    ("External_Test", 501): (512, 512),
}

ROTULOS_EXTERNOS = {500: 1, 501: 0}


@pytest.fixture
def base_sintetica(tmp_path):
    """Mini-base completa: DICOM, PNG/OVERLAY, labels.csv e exclusoes.csv."""
    raiz = tmp_path / "base"
    for (grupo, id_imagem), (linhas, colunas) in MINI_BASE.items():
        _gravar_dicom(raiz / grupo / "DICOM" / f"{id_imagem}.dcm", linhas, colunas)
        if grupo != "Normal":
            com_lesao = not (grupo == "External_Test" and ROTULOS_EXTERNOS[id_imagem] == 0)
            _gravar_par_png(raiz, grupo, id_imagem, linhas, colunas, com_lesao)

    destino_rotulos = raiz / "External_Test" / "labels.csv"
    with destino_rotulos.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(("image_id", "Stroke"))
        for id_imagem, rotulo in sorted(ROTULOS_EXTERNOS.items()):
            escritor.writerow((id_imagem, rotulo))

    exclusoes = tmp_path / "exclusoes.csv"
    _escrever_exclusoes(exclusoes, [])
    return raiz, tmp_path / "cache", exclusoes


def _indice(destino):
    with (destino / NOME_INDICE).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_hu_e_int16_e_mascara_e_uint8_no_shape_alvo(base_sintetica):
    """Os dtypes do cache são contrato: `float64` dobraria 5 GiB para 20 GiB."""
    raiz, destino, exclusoes = base_sintetica
    linhas, _ = materializar(raiz, destino, exclusoes)
    assert len(linhas) == len(MINI_BASE)

    for linha in linhas:
        hu = np.load(destino / linha["caminho_hu"])
        mascara = np.load(destino / linha["caminho_mascara"])
        assert hu.dtype == np.int16, f"{linha['id']}: HU em {hu.dtype}"
        assert mascara.dtype == np.uint8, f"{linha['id']}: máscara em {mascara.dtype}"
        assert hu.shape == (LADO_ALVO, LADO_ALVO) == mascara.shape


def test_mascara_reamostrada_so_tem_0_e_1(base_sintetica):
    """T-02-18: interpolação de ordem > 0 inventaria rótulo fracionário na borda."""
    raiz, destino, exclusoes = base_sintetica
    for linha in materializar(raiz, destino, exclusoes)[0]:
        valores = set(np.unique(np.load(destino / linha["caminho_mascara"])).tolist())
        assert valores <= {0, 1}, f"{linha['grupo']}/{linha['id']}: valores {sorted(valores)}"


def test_normal_recebe_mascara_zero_sem_abrir_overlay(base_sintetica):
    """`Normal` não tem pasta OVERLAY: a máscara zero é construída, não deduzida.

    A ausência da pasta é verificada aqui de propósito — se a materialização
    tentasse abrir o arquivo inexistente, o teste quebraria em vez de passar
    por um `try/except` que também engoliria um OVERLAY perdido de verdade.
    """
    raiz, destino, exclusoes = base_sintetica
    assert not (raiz / "Normal" / "OVERLAY").exists()

    linhas, _ = materializar(raiz, destino, exclusoes)
    normais = [linha for linha in linhas if linha["grupo"] == "Normal"]
    assert len(normais) == 2
    for linha in normais:
        assert int(linha["area_px"]) == 0
        assert not np.load(destino / linha["caminho_mascara"]).any()


def test_indice_tem_geometria_e_area_completas(base_sintetica):
    """Sem geometria no índice a Phase 5 não reconstrói a região válida (T-02-08)."""
    raiz, destino, exclusoes = base_sintetica
    materializar(raiz, destino, exclusoes)
    linhas = _indice(destino)

    assert list(linhas[0]) == list(COLUNAS_INDICE)
    obrigatorias = (
        "linhas_originais",
        "colunas_originais",
        "linhas_validas",
        "colunas_validas",
        "spacing_linha_nativo",
        "spacing_coluna_nativo",
        "spacing_efetivo_linha",
        "spacing_efetivo_coluna",
        "area_px",
        "area_mm2",
        "fracao_area",
        "sha256_pixeldata",
    )
    for linha in linhas:
        for coluna in obrigatorias:
            assert linha[coluna] != "", f"{linha['grupo']}/{linha['id']}: {coluna} vazio"

    por_id = {int(linha["id"]): linha for linha in linhas}
    # A não-quadrada 640×512: o maior lado cai em 512 e o menor acompanha o fator.
    assert int(por_id[300]["linhas_validas"]) == LADO_ALVO
    assert int(por_id[300]["colunas_validas"]) == round(512 * LADO_ALVO / 640)


def test_spacing_efetivo_preserva_a_identidade_fisica(base_sintetica):
    """`spacing_efetivo × 512 == spacing_nativo × max(lado_nativo)`.

    É a identidade que mantém HD95/ASSD em milímetros depois do resize. Quebrá-la
    não altera shape nenhum e não dispara nenhuma asserção de forma — o erro
    apareceria só como métrica errada no artigo.
    """
    raiz, destino, exclusoes = base_sintetica
    materializar(raiz, destino, exclusoes)
    for linha in _indice(destino):
        maior = max(int(linha["linhas_originais"]), int(linha["colunas_originais"]))
        for eixo in ("linha", "coluna"):
            nativo = float(linha[f"spacing_{eixo}_nativo"])
            efetivo = float(linha[f"spacing_efetivo_{eixo}"])
            assert efetivo * LADO_ALVO == pytest.approx(nativo * maior, rel=1e-6), (
                f"{linha['grupo']}/{linha['id']}: extensão física do eixo {eixo} "
                f"mudou no resize ({efetivo} × {LADO_ALVO} vs {nativo} × {maior})"
            )


def test_area_e_medida_na_resolucao_nativa(base_sintetica):
    """A área em mm² é a física real: o resize não pode alterá-la.

    `Bleeding/300` é 640×512 e sofre downscale; se a área fosse medida depois,
    ela cairia pelo quadrado do fator e os tercis do plano 02-06 sairiam de um
    número que não existe no mundo.
    """
    raiz, destino, exclusoes = base_sintetica
    materializar(raiz, destino, exclusoes)
    por_id = {int(linha["id"]): linha for linha in _indice(destino)}

    l0, l1, c0, c1 = LESAO
    esperado_px = (l1 - l0) * (c1 - c0)
    for id_imagem in (300, 301, 400, 500):
        linha = por_id[id_imagem]
        assert int(linha["area_px"]) == esperado_px, f"{id_imagem}: área nativa errada"
        assert float(linha["area_mm2"]) == pytest.approx(
            esperado_px * SPACING_LINHA * SPACING_COLUNA, rel=1e-6
        )
    # A negativa da External_Test tem OVERLAY idêntico ao PNG: diferença vazia.
    assert int(por_id[501]["area_px"]) == 0


def test_rodar_duas_vezes_sem_forcar_recusa(base_sintetica):
    """Regerar por cima em silêncio mistura duas versões do código no mesmo cache."""
    raiz, destino, exclusoes = base_sintetica
    materializar(raiz, destino, exclusoes)
    with pytest.raises(ValueError, match="já existe cache materializado"):
        materializar(raiz, destino, exclusoes)
    materializar(raiz, destino, exclusoes, forcar=True)


def test_exclusao_total_sai_do_cache_e_trilha_b_permanece(base_sintetica):
    """`escopo` decide a remoção, não o motivo.

    `total` tira do pool inteiro; `trilha_b` (rótulo positivo sem anotação, D-26)
    continua na Trilha A e portanto continua precisando de cache. Filtrar por
    motivo removeria do classificador imagens que o classificador usa.
    """
    raiz, destino, exclusoes = base_sintetica
    _escrever_exclusoes(
        exclusoes,
        [
            {"id": "301", "grupo": "Bleeding", "motivo": "duplicata_exata", "escopo": ESCOPO_TOTAL},
            {"id": "500", "grupo": "External_Test", "motivo": "mascara_vazia", "escopo": ESCOPO_TRILHA_B},
        ],
    )
    linhas, _ = materializar(raiz, destino, exclusoes)
    identificadores = {int(linha["id"]) for linha in linhas}
    assert 301 not in identificadores
    assert 500 in identificadores


def test_arquivo_indecodificavel_para_o_script(base_sintetica):
    """Falha fechada (D-29): e sem deixar `indice_cache.csv` parcial.

    O índice parcial é o perigo real — ele seria lido por uma execução seguinte
    como se fosse a base inteira, e o estudo seguiria com menos imagens do que
    pensa, sem ninguém notar.
    """
    raiz, destino, exclusoes = base_sintetica
    (raiz / "Bleeding" / "DICOM" / "300.dcm").write_bytes(b"isto nao e um DICOM")
    with pytest.raises(pydicom.errors.InvalidDicomError):
        materializar(raiz, destino, exclusoes)
    assert not (destino / NOME_INDICE).is_file()


def test_rotulo_externo_ausente_no_labels_para_o_script():
    """Rótulo faltando não vira 0: 0 é uma afirmação, não um default."""
    assert rotulo_da_imagem("Normal", 1, {}) == 0
    assert rotulo_da_imagem("Bleeding", 1, {}) == 1
    assert rotulo_da_imagem("External_Test", 500, {500: 1}) == 1
    assert rotulo_da_imagem("External_Test", 501, {501: 0}) == 0
    with pytest.raises(ValueError, match="não está em labels.csv"):
        rotulo_da_imagem("External_Test", 999, {500: 1})


def test_afericao_cobre_toda_imagem_materializada(base_sintetica, tmp_path):
    """Cobertura, não amostragem: um conjunto aferido menor que o materializado
    tornaria a afirmação do artigo ("a conversão está correta na base") falsa
    por omissão, e nada no pipeline acusaria."""
    raiz, destino, exclusoes = base_sintetica
    afericao_csv = tmp_path / "afericao.csv"
    candidatas_csv = tmp_path / "candidatas.csv"
    linhas, afericoes = materializar(
        raiz,
        destino,
        exclusoes,
        destino_afericao=afericao_csv,
        destino_candidatas=candidatas_csv,
    )

    with afericao_csv.open("r", encoding="utf-8", newline="") as fh:
        gravadas = list(csv.DictReader(fh))
    assert list(gravadas[0]) == list(COLUNAS_AFERICAO)
    assert {(l["grupo"], l["id"]) for l in gravadas} == {
        (l["grupo"], l["id"]) for l in linhas
    }
    assert len(gravadas) == len(linhas) == len(afericoes)


def test_indeterminado_nao_vira_candidata(base_sintetica, tmp_path):
    """Ausência de medida não é evidência de defeito (T-02-10).

    A mini-base é sintética e não tem anatomia: nenhuma imagem dela tem ar nem
    parênquima medíveis, então TODAS saem `indeterminado` — e é exatamente por
    isso que ela é o caso-limite certo para este teste. Se `indeterminado`
    virasse candidata, o arquivo teria 7 linhas aqui, e na base real o script
    proporia excluir toda fatia de vértice.
    """
    raiz, destino, exclusoes = base_sintetica
    candidatas_csv = tmp_path / "candidatas.csv"
    _, afericoes = materializar(
        raiz, destino, exclusoes, destino_candidatas=candidatas_csv
    )
    assert {a["veredito"] for a in afericoes} == {VEREDITO_INDETERMINADO}
    for afericao in afericoes:
        assert afericao["ar_mediana_hu"] == "" or afericao["parenquima_moda_hu"] == ""

    with candidatas_csv.open("r", encoding="utf-8", newline="") as fh:
        gravadas = list(csv.DictReader(fh))
    assert gravadas == [], f"indeterminado virou candidata: {gravadas}"


def test_candidata_nasce_sem_aprovacao():
    """A coluna `aprovada` nasce vazia: é a decisão da usuária que a preenche."""
    afericao = {
        "id": "1",
        "grupo": "Bleeding",
        "rescale_intercept": "-1024",
        "bits_stored": "16",
        "pixel_representation": "1",
        "ar_mediana_hu": "-1200.0",
        "parenquima_moda_hu": "35.0",
        "veredito": VEREDITO_AR_FORA,
    }
    candidata = candidata_de(afericao, "Bleeding/DICOM/1.dcm")
    assert list(candidata) == list(COLUNAS_CANDIDATAS)
    assert candidata["aprovada"] == ""
    assert candidata["motivo"] == VEREDITO_AR_FORA


def test_tolerancias_do_script_e_dos_testes_sao_as_mesmas():
    """Espelho validado: duas cópias das tolerâncias que divergissem em silêncio
    fariam a suíte aprovar uma base que o artefato reprova, e vice-versa."""
    from testes import test_base_real as reais

    assert (AR_HU_MINIMO, AR_HU_MAXIMO) == (reais.AR_HU_MINIMO, reais.AR_HU_MAXIMO)
    assert (PARENQUIMA_HU_MINIMO, PARENQUIMA_HU_MAXIMO) == (
        reais.PARENQUIMA_HU_MINIMO,
        reais.PARENQUIMA_HU_MAXIMO,
    )
    assert AMOSTRAS_AR_MINIMO == reais.PIXELS_DE_AR_MINIMO
    assert FRACAO_MINIMA_PARENQUIMA == reais.FRACAO_MINIMA_PARENQUIMA
