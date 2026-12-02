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

import numpy as np
import pytest
from pydicom.dataset import Dataset

from preprocessamento.materializar import raiz_do_cache
from preprocessamento.pseudo_pacientes import (
    CAMPOS_ASSINATURA,
    CASAS_R,
    R_MINIMO_ARESTA,
    arestas_candidatas,
    assinatura_de_aquisicao,
    componentes,
    formatar_assinatura,
    ler_arestas,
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
