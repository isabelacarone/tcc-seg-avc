"""Testes do grafo de pseudo-pacientes (PREP-05, D-84, D-85, D-82).

Estes testes existem porque as arestas que `pseudo_pacientes.py` produz são a
matéria-prima de tudo o que a Phase 06.1 decide depois: o τ calibrado, a
exclusão do externo e o split v2. Uma aresta a mais ou a menos aqui contamina o
protocolo inteiro sem quebrar nada, e só apareceria quando alguém tentasse
reproduzir.

O Pearson esperado vem do `np.corrcoef` da fixture `cache_sintetico_com_gemeos`,
calculado sobre uma implementação PRÓPRIA da representação (laço explícito de
blocos), nunca importada do módulo. Sem GPU e sem a base real.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import UID, CTImageStorage, ExplicitVRLittleEndian

from preprocessamento.materializar import COLUNAS_INDICE, raiz_do_cache
from preprocessamento.pseudo_pacientes import (
    CAMPOS_ASSINATURA,
    CASAS_R,
    R_MINIMO_ARESTA,
    arestas_candidatas,
    assinatura_de_aquisicao,
    componentes,
    formatar_assinatura,
    ler_arestas,
    principal,
    representacao,
)

LADO = 512

# Campos DICOM válidos de uma imagem típica da base; os testes sobrescrevem só o
# que querem exercitar.
CAMPOS_BASE = {
    "Rows": 512,
    "Columns": 512,
    "PixelSpacing": [0.4883, 0.4883],
    "SliceThickness": "5",
    "RescaleIntercept": -1024,
}


def _conjunto(**sobrescritas) -> Dataset:
    """Dataset pydicom mínimo, com `CAMPOS_BASE` e as sobrescritas pedidas."""
    conjunto = Dataset()
    for nome, valor in {**CAMPOS_BASE, **sobrescritas}.items():
        setattr(conjunto, nome, valor)
    return conjunto


def _textura(semente: int) -> np.ndarray:
    """HU int16 512x512 com textura, parte dentro e parte fora da janela 0-80."""
    gerador = np.random.default_rng(semente)
    return gerador.integers(-50, 130, size=(LADO, LADO)).astype(np.int16)


def _nos_da_fixture(fixture: dict) -> tuple[list[str], np.ndarray, list[str]]:
    """(ids, representacoes, assinaturas) na ordem do índice: (grupo, int(id))."""
    raiz_cache = raiz_do_cache(fixture["raiz_saida"], fixture["versao"])
    with fixture["caminho_indice"].open("r", encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    linhas.sort(key=lambda linha: (linha["grupo"], int(linha["id"])))
    ids = [linha["id"] for linha in linhas]
    matriz = np.stack(
        [representacao(np.load(raiz_cache / linha["caminho_hu"])) for linha in linhas]
    )
    assinaturas = [fixture["assinaturas"][identificador] for identificador in ids]
    return ids, matriz, assinaturas


# --- assinatura de aquisição (D-84) -------------------------------------------


def test_assinatura_normaliza_espessura():
    """As espessuras "5", "5.000000" e 5.0 coincidem; ruído < 1e-4 mm no espaçamento some."""
    tuplas = {
        assinatura_de_aquisicao(_conjunto(SliceThickness=valor))
        for valor in ("5", "5.000000", 5.0)
    }
    assert tuplas == {(512, 512, 0.4883, 0.4883, 5.0, -1024.0)}

    ruidoso = assinatura_de_aquisicao(_conjunto(PixelSpacing=[0.48828125, 0.48828126]))
    arredondado = assinatura_de_aquisicao(_conjunto(PixelSpacing=[0.4883, 0.4883]))
    assert ruidoso == arredondado


def test_assinatura_preserva_linha_coluna():
    """DICOM PS3.3 C.7.6.3.1.4: PixelSpacing é [linha, coluna]; trocar muda a assinatura."""
    linha_menor = assinatura_de_aquisicao(_conjunto(PixelSpacing=[0.4, 0.5]))
    coluna_menor = assinatura_de_aquisicao(_conjunto(PixelSpacing=[0.5, 0.4]))
    assert linha_menor != coluna_menor
    assert linha_menor[2:4] == (0.4, 0.5)


@pytest.mark.parametrize("campo", CAMPOS_ASSINATURA)
def test_assinatura_campo_ausente_e_erro(campo):
    """Campo ausente é erro que cita o campo; nunca um default silencioso."""
    conjunto = _conjunto()
    delattr(conjunto, campo)
    with pytest.raises(ValueError, match=campo):
        assinatura_de_aquisicao(conjunto)


def test_assinatura_pixel_spacing_com_tres_valores_e_erro():
    with pytest.raises(ValueError, match="PixelSpacing"):
        assinatura_de_aquisicao(_conjunto(PixelSpacing=[0.4, 0.5, 0.6]))


def test_formatar_assinatura_e_canonica():
    texto = formatar_assinatura((512, 512, 0.4883, 0.4883, 5.0, -1024.0))
    assert texto == "512|512|0.4883|0.4883|5.0|-1024.0"
    # Mesma tupla -> mesmo texto; é a chave de igualdade do grafo.
    assert formatar_assinatura((512, 512, 0.4883, 0.4883, 5.0, -1024.0)) == texto


# --- representação 64x64 (D-84) -----------------------------------------------


def test_representacao_e_unitaria_e_centrada():
    vetor = representacao(_textura(1))
    assert vetor.shape == (4096,)
    assert vetor.dtype == np.float64
    assert abs(float(vetor.mean())) < 1e-12
    assert abs(float(np.linalg.norm(vetor)) - 1.0) < 1e-12


def _imagem_com_extremos(valor_alto: int, valor_baixo: int) -> np.ndarray:
    """Textura dentro da janela, com dois quadrados forçados a valores extremos."""
    hu = np.tile(np.linspace(10, 70, LADO), (LADO, 1)).astype(np.int16)
    hu[:128, :128] = valor_alto
    hu[384:, 384:] = valor_baixo
    return hu


def test_representacao_janela_40_80():
    """WL 40/WW 80: HU 80 e HU 500 saturam em 1; HU 0 e HU -1000 saturam em 0."""
    comparavel = representacao(_imagem_com_extremos(80, 0))
    extremos = representacao(_imagem_com_extremos(500, -1000))
    np.testing.assert_allclose(extremos, comparavel, rtol=0, atol=1e-12)
    # A janela não satura cedo demais: HU 40 (meio da janela) é diferente de 80.
    assert not np.allclose(representacao(_imagem_com_extremos(40, 0)), comparavel)


def test_representacao_constante_levanta():
    with pytest.raises(ValueError, match="variância zero"):
        representacao(np.full((LADO, LADO), 30, dtype=np.int16))
    # Tudo acima da janela também vira constante (todos recortados em 1).
    with pytest.raises(ValueError, match="variância zero"):
        representacao(np.full((LADO, LADO), 500, dtype=np.int16))


def test_representacao_forma_invalida():
    with pytest.raises(ValueError, match=r"\(500, 512\)"):
        representacao(np.zeros((500, 512), dtype=np.int16))
    with pytest.raises(ValueError, match=r"\(512, 512, 3\)"):
        representacao(np.zeros((512, 512, 3), dtype=np.int16))


# --- arestas (D-84) -----------------------------------------------------------


def test_arestas_exigem_mesma_assinatura(cache_sintetico_com_gemeos):
    """Pixels idênticos com assinaturas diferentes NÃO formam aresta."""
    fixture = cache_sintetico_com_gemeos
    ids, matriz, assinaturas = _nos_da_fixture(fixture)
    arestas = arestas_candidatas(matriz, assinaturas)
    pares = {frozenset({ids[i], ids[j]}) for i, j, _ in arestas}

    copia = fixture["ids"]["copia_assinatura_distinta"]
    original = fixture["ids"]["base"]
    # O pré-requisito do teste: a fixture tem mesmo um par de pixels idênticos.
    assert fixture["r_referencia"][frozenset({original, copia})] > 0.999999
    assert fixture["assinaturas"][original] != fixture["assinaturas"][copia]
    assert not any(copia in par for par in pares)


def test_arestas_batem_com_corrcoef(cache_sintetico_com_gemeos):
    """O conjunto é exatamente {r_referencia >= 0,90 e mesma assinatura}."""
    fixture = cache_sintetico_com_gemeos
    ids, matriz, assinaturas = _nos_da_fixture(fixture)
    assinatura_de = fixture["assinaturas"]
    esperado = {
        par
        for par, r in fixture["r_referencia"].items()
        if r >= R_MINIMO_ARESTA and len({assinatura_de[i] for i in par}) == 1
    }
    # A fixture tem de produzir arestas de verdade, senão o teste passaria vazio.
    assert len(esperado) >= 4

    arestas = arestas_candidatas(matriz, assinaturas)
    obtido = {frozenset({ids[i], ids[j]}): r for i, j, r in arestas}
    assert set(obtido) == esperado
    for par, r in obtido.items():
        referencia = fixture["r_referencia"][par]
        # r sai arredondado a CASAS_R; a conta em si bate com o corrcoef a 1e-9.
        assert abs(r - round(referencia, CASAS_R)) < 1e-9
        assert abs(r - referencia) <= 0.5 * 10.0**-CASAS_R + 1e-9


def test_arestas_ordenadas_i_menor_j(cache_sintetico_com_gemeos):
    _, matriz, assinaturas = _nos_da_fixture(cache_sintetico_com_gemeos)
    arestas = arestas_candidatas(matriz, assinaturas)
    assert arestas
    assert all(i < j for i, j, _ in arestas)
    chaves = [(i, j) for i, j, _ in arestas]
    assert chaves == sorted(chaves)
    assert len(set(chaves)) == len(chaves)


def test_arestas_em_blocos_independem_do_tamanho_do_bloco(cache_sintetico_com_gemeos):
    _, matriz, assinaturas = _nos_da_fixture(cache_sintetico_com_gemeos)
    pequeno = arestas_candidatas(matriz, assinaturas, tamanho_bloco=2)
    um = arestas_candidatas(matriz, assinaturas, tamanho_bloco=1)
    grande = arestas_candidatas(matriz, assinaturas, tamanho_bloco=1024)
    assert pequeno
    assert pequeno == grande
    assert um == grande


def test_arestas_respeitam_r_minimo(cache_sintetico_com_gemeos):
    """Com r_minimo 0,95 só sobram os gêmeos fortes; o piso é parâmetro, não constante."""
    fixture = cache_sintetico_com_gemeos
    ids, matriz, assinaturas = _nos_da_fixture(fixture)
    arestas = arestas_candidatas(matriz, assinaturas, r_minimo=0.95)
    pares = {frozenset({ids[i], ids[j]}) for i, j, _ in arestas}
    grupo_ids = fixture["ids"]
    assert pares == {
        frozenset({grupo_ids["base"], grupo_ids["gemeo_forte"]}),
        frozenset({grupo_ids["independente"], grupo_ids["externo_gemeo"]}),
    }
    assert all(r >= 0.95 for _, _, r in arestas)


def test_arestas_tamanho_de_assinaturas_invalido():
    matriz = np.eye(3, 4096, dtype=np.float64)
    with pytest.raises(ValueError, match="3.*2"):
        arestas_candidatas(matriz, ["a", "b"])


# --- componentes (D-84, τ calibrado depois) -----------------------------------


def test_componentes_por_tau():
    """Cadeia a-b (0,96) e b-c (0,92): o τ decide se c entra; d é componente unitário."""
    arestas = [(0, 1, 0.96), (1, 2, 0.92)]

    alto = componentes(4, arestas, tau=0.95)
    assert alto[0] == alto[1]
    assert alto[2] != alto[0]
    assert alto[3] not in {alto[0], alto[2]}
    assert len(set(alto.tolist())) == 3

    baixo = componentes(4, arestas, tau=0.90)
    assert baixo[0] == baixo[1] == baixo[2]
    assert baixo[3] != baixo[0]
    assert len(set(baixo.tolist())) == 2


def test_componentes_sem_arestas_sao_todos_unitarios():
    rotulos = componentes(3, [], tau=0.95)
    assert sorted(rotulos.tolist()) == [0, 1, 2]


def test_componentes_recusa_tau_abaixo_do_piso():
    """As arestas só existem para r >= 0,90; um τ menor daria componentes errados."""
    with pytest.raises(ValueError, match="abaixo do piso"):
        componentes(2, [(0, 1, 0.92)], tau=0.85)


def test_componentes_aceita_tau_igual_a_r():
    """r >= tau inclui a aresta com r exatamente igual ao τ."""
    rotulos = componentes(2, [(0, 1, 0.95)], tau=0.95)
    assert rotulos[0] == rotulos[1]


# --- leitura do CSV de arestas ------------------------------------------------


def test_ler_arestas_converte_r_em_float(tmp_path):
    destino = tmp_path / "arestas.csv"
    destino.write_text(
        "grupo_a,id_a,grupo_b,id_b,r\n"
        "Bleeding,90101,Bleeding,90102,0.988670\n"
        "Ischemia,90105,External_Test,90106,0.988760\n",
        encoding="utf-8",
        newline="\n",
    )
    arestas = ler_arestas(destino)
    assert arestas == [
        {"grupo_a": "Bleeding", "id_a": "90101", "grupo_b": "Bleeding", "id_b": "90102", "r": 0.98867},
        {"grupo_a": "Ischemia", "id_a": "90105", "grupo_b": "External_Test", "id_b": "90106", "r": 0.98876},
    ]
    assert isinstance(arestas[0]["r"], float)


# --- CLI: subcomandos `assinaturas` e `arestas` ---------------------------------

COLUNAS_ASSINATURAS = (
    "id,grupo,rows,columns,espacamento_linha,espacamento_coluna,"
    "espessura,intercepto,assinatura"
)


def _gravar_dicom(destino: Path, **sobrescritas) -> None:
    """DICOM mínimo (só cabeçalho, sem PixelData) com os campos da assinatura."""
    conjunto = _conjunto(**sobrescritas)
    conjunto.file_meta = FileMetaDataset()
    conjunto.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    conjunto.file_meta.MediaStorageSOPClassUID = CTImageStorage
    conjunto.file_meta.MediaStorageSOPInstanceUID = UID("1.2.826.0.1.3680043.8.498.1")
    destino.parent.mkdir(parents=True, exist_ok=True)
    conjunto.save_as(destino, enforce_file_format=True)


def _gravar_indice(destino: Path, linhas: list[dict[str, str]]) -> None:
    """CSV com o cabeçalho completo do índice do cache; colunas não usadas ficam vazias."""
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_INDICE, lineterminator="\n")
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow({coluna: linha.get(coluna, "") for coluna in COLUNAS_INDICE})


def _ler_linhas(caminho: Path) -> list[dict[str, str]]:
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_cli_assinaturas_le_dicom(tmp_path):
    raiz = tmp_path / "dataset"
    _gravar_dicom(
        raiz / "Normal/DICOM/20002.dcm",
        PixelSpacing=[0.4883, 0.4883],
        SliceThickness="5.000000",
    )
    _gravar_dicom(raiz / "Bleeding/DICOM/10033.dcm", PixelSpacing=[0.5, 0.5])
    _gravar_dicom(
        raiz / "Bleeding/DICOM/10002.dcm",
        PixelSpacing=[0.4, 0.5],
        SliceThickness=5.0,
        RescaleIntercept=-8192,
    )
    indice = tmp_path / "indice_cache.csv"
    # Fora de ordem de propósito: a saída tem de sair ordenada por (grupo, int(id)).
    _gravar_indice(
        indice,
        [
            {"id": "20002", "grupo": "Normal", "caminho_origem": "Normal/DICOM/20002.dcm"},
            {"id": "10033", "grupo": "Bleeding", "caminho_origem": "Bleeding/DICOM/10033.dcm"},
            {"id": "10002", "grupo": "Bleeding", "caminho_origem": "Bleeding/DICOM/10002.dcm"},
        ],
    )
    destino = tmp_path / "v2" / "assinaturas.csv"

    codigo = principal(
        ["assinaturas", "--indice", str(indice), "--raiz-dataset", str(raiz), "--destino", str(destino)]
    )

    assert codigo == 0
    conteudo = destino.read_bytes()
    assert b"\r" not in conteudo and conteudo.endswith(b"\n")
    assert conteudo.decode("utf-8").splitlines()[0] == COLUNAS_ASSINATURAS
    linhas = _ler_linhas(destino)
    assert [(linha["grupo"], linha["id"]) for linha in linhas] == [
        ("Bleeding", "10002"),
        ("Bleeding", "10033"),
        ("Normal", "20002"),
    ]
    assert linhas[0] == {
        "id": "10002",
        "grupo": "Bleeding",
        "rows": "512",
        "columns": "512",
        "espacamento_linha": "0.4",
        "espacamento_coluna": "0.5",
        "espessura": "5.0",
        "intercepto": "-8192.0",
        "assinatura": "512|512|0.4|0.5|5.0|-8192.0",
    }
    assert linhas[2]["assinatura"] == "512|512|0.4883|0.4883|5.0|-1024.0"


def test_cli_assinaturas_recusa_caminho_origem_fora_da_raiz(tmp_path):
    """T-06.1-01: `caminho_origem` vem de CSV e não pode escapar da raiz do dataset."""
    raiz = tmp_path / "dataset"
    raiz.mkdir()
    indice = tmp_path / "indice_cache.csv"
    _gravar_indice(
        indice,
        [{"id": "1", "grupo": "Normal", "caminho_origem": "../fora.dcm"}],
    )
    with pytest.raises(ValueError, match="escaparia da raiz"):
        principal(
            ["assinaturas", "--indice", str(indice), "--raiz-dataset", str(raiz),
             "--destino", str(tmp_path / "saida.csv")]
        )


def _argumentos_arestas(fixture: dict, destino: Path) -> list[str]:
    return [
        "arestas",
        "--indice", str(fixture["caminho_indice"]),
        "--raiz-saida", str(fixture["raiz_saida"]),
        "--versao-cache", fixture["versao"],
        "--assinaturas", str(fixture["caminho_assinaturas"]),
        "--destino", str(destino),
    ]


def test_cli_arestas_sobre_a_fixture(cache_sintetico_com_gemeos, tmp_path):
    fixture = cache_sintetico_com_gemeos
    destino = tmp_path / "v2" / "arestas.csv"

    assert principal(_argumentos_arestas(fixture, destino)) == 0

    assert destino.read_text(encoding="utf-8").splitlines()[0] == "grupo_a,id_a,grupo_b,id_b,r"
    arestas = ler_arestas(destino)
    assinatura_de = fixture["assinaturas"]
    esperado = {
        par
        for par, r in fixture["r_referencia"].items()
        if r >= R_MINIMO_ARESTA and len({assinatura_de[i] for i in par}) == 1
    }
    obtido = {frozenset({a["id_a"], a["id_b"]}): a for a in arestas}
    assert set(obtido) == esperado
    assert len(arestas) == len(obtido)
    for par, aresta in obtido.items():
        assert aresta["grupo_a"] == fixture["grupos"][aresta["id_a"]]
        assert aresta["grupo_b"] == fixture["grupos"][aresta["id_b"]]
        assert abs(aresta["r"] - fixture["r_referencia"][par]) <= 0.5e-6 + 1e-9
    # Ordem dos nós = (grupo, int(id)); `a` vem antes de `b` e as linhas saem em ordem.
    chaves = [
        ((a["grupo_a"], int(a["id_a"])), (a["grupo_b"], int(a["id_b"]))) for a in arestas
    ]
    assert all(origem < alvo for origem, alvo in chaves)
    assert chaves == sorted(chaves)
    # O par que cruza interno/externo (D-85) aparece como aresta.
    assert any("External_Test" in (a["grupo_a"], a["grupo_b"]) for a in arestas)


def test_cli_arestas_byte_identica(cache_sintetico_com_gemeos, tmp_path):
    fixture = cache_sintetico_com_gemeos
    primeiro = tmp_path / "primeiro" / "arestas.csv"
    segundo = tmp_path / "segundo" / "arestas.csv"
    assert principal(_argumentos_arestas(fixture, primeiro)) == 0
    assert principal(_argumentos_arestas(fixture, segundo)) == 0

    bytes_primeiro = primeiro.read_bytes()
    assert (
        hashlib.sha256(bytes_primeiro).hexdigest()
        == hashlib.sha256(segundo.read_bytes()).hexdigest()
    )
    assert b"\r" not in bytes_primeiro and bytes_primeiro.endswith(b"\n")


def test_cli_arestas_usa_tcc_raiz_saida_na_ausencia_da_flag(
    cache_sintetico_com_gemeos, tmp_path, monkeypatch
):
    """D-12: `--raiz-saida` ausente cai em TCC_RAIZ_SAIDA; sem as duas, erro (sem default)."""
    fixture = cache_sintetico_com_gemeos
    com_flag = tmp_path / "com_flag.csv"
    assert principal(_argumentos_arestas(fixture, com_flag)) == 0

    argumentos = _argumentos_arestas(fixture, tmp_path / "sem_flag.csv")
    posicao = argumentos.index("--raiz-saida")
    sem_flag = argumentos[:posicao] + argumentos[posicao + 2 :]

    monkeypatch.setenv("TCC_RAIZ_SAIDA", str(fixture["raiz_saida"]))
    assert principal(sem_flag) == 0
    assert (tmp_path / "sem_flag.csv").read_bytes() == com_flag.read_bytes()

    monkeypatch.delenv("TCC_RAIZ_SAIDA")
    with pytest.raises(ValueError, match="raiz de saída"):
        principal(sem_flag)


def test_cli_recusa_id_duplicado(cache_sintetico_com_gemeos, tmp_path):
    """Os ids são únicos na base; dois grupos com o mesmo id é índice corrompido."""
    fixture = cache_sintetico_com_gemeos
    linhas = _ler_linhas(fixture["caminho_indice"])
    duplicada = dict(next(linha for linha in linhas if linha["id"] == "90101"))
    duplicada["grupo"] = "Ischemia"
    _gravar_indice(fixture["caminho_indice"], linhas + [duplicada])

    with pytest.raises(ValueError, match="90101"):
        principal(_argumentos_arestas(fixture, tmp_path / "arestas.csv"))


def test_cli_recusa_assinatura_faltante(cache_sintetico_com_gemeos, tmp_path):
    """Imagem do índice sem linha em assinaturas.csv: falha fechada, citando (grupo, id)."""
    fixture = cache_sintetico_com_gemeos
    linhas = [
        linha for linha in _ler_linhas(fixture["caminho_assinaturas"]) if linha["id"] != "90102"
    ]
    with fixture["caminho_assinaturas"].open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(linhas[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)

    with pytest.raises(ValueError, match=r"Bleeding.*90102"):
        principal(_argumentos_arestas(fixture, tmp_path / "arestas.csv"))


def test_cli_arestas_recusa_caminho_hu_fora_da_raiz(cache_sintetico_com_gemeos, tmp_path):
    """T-06.1-01: `caminho_hu` vem de CSV e não pode escapar da raiz do cache."""
    fixture = cache_sintetico_com_gemeos
    linhas = _ler_linhas(fixture["caminho_indice"])
    linhas[0]["caminho_hu"] = "../../fora.npy"
    _gravar_indice(fixture["caminho_indice"], linhas)

    with pytest.raises(ValueError, match="escaparia da raiz"):
        principal(_argumentos_arestas(fixture, tmp_path / "arestas.csv"))
