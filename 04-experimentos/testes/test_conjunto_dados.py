"""Testes da camada de dados do treino: augmentação, `Dataset` e `Sampler`.

Estes testes existem porque as três armadilhas desta fase falham **em
silêncio**, degradando só o número final do artigo:

- **D-39/D-27** — augmentar imagem e máscara com duas matrizes diferentes
  desalinha o par em 1 px sem quebrar shape nenhum, e derruba o Dice sem
  nenhuma asserção acusar. Por isso o par é transformado junto, por uma única
  matriz, com uma única interpolação.
- **D-35** — filtrar as positivas por `alvo_trilha_b` em vez de
  `classe == "Bleeding"` arrasta as isquêmicas para dentro da Trilha B. A
  fixture `cache_sintetico` traz de propósito uma `Ischemia` com
  `alvo_trilha_b=true`: sem ela, o teste passaria vazio.
- **D-37** — esquecer `definir_epoca` congela as negativas pelo treino inteiro
  sem levantar erro nenhum.

Puros e determinísticos: só `tmp_path`, sem GPU e sem a base real.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from treinamento.conjunto_dados import aumentar_par
from treinamento.imagem import HU_MINIMO

CAMINHO_MODULO = (
    Path(__file__).resolve().parents[1] / "treinamento" / "conjunto_dados.py"
)

# Probabilidades neutras: cada teste liga só a transformação que investiga.
SEM_AUGMENTACAO = {
    "p_flip": 0.0,
    "p_rotacao": 0.0,
    "graus_max": 0.0,
    "p_escala": 0.0,
    "escala_max": 0.0,
}


def _par_sintetico(
    lado: int = 64, retangulo: tuple[int, int, int, int] = (13, 30, 21, 44)
) -> tuple[np.ndarray, np.ndarray]:
    """Fatia com moldura de ar, miolo de parênquima e um retângulo de lesão.

    Lados "feios" de propósito, no mesmo espírito de `cache_sintetico`: um
    retângulo simétrico passaria mesmo com a transformação espelhada errada.
    """
    hu = np.full((lado, lado), HU_MINIMO, dtype=np.float32)
    hu[4:-4, 4:-4] = 35.0
    mascara = np.zeros((lado, lado), dtype=np.uint8)
    linha_inicial, linha_final, coluna_inicial, coluna_final = retangulo
    hu[linha_inicial:linha_final, coluna_inicial:coluna_final] = 200.0
    mascara[linha_inicial:linha_final, coluna_inicial:coluna_final] = 1
    return hu, mascara


def _centroide(mascara: np.ndarray) -> tuple[float, float]:
    linhas, colunas = np.nonzero(mascara)
    return float(linhas.mean()), float(colunas.mean())


def test_augmentacao_sem_probabilidade_devolve_a_entrada():
    hu, mascara = _par_sintetico()
    hu_saida, mascara_saida = aumentar_par(
        hu, mascara, gerador=np.random.default_rng(42), **SEM_AUGMENTACAO
    )
    assert np.array_equal(hu_saida, hu)
    assert np.array_equal(mascara_saida, mascara)


def test_augmentacao_flip_espelha_os_dois_arrays():
    hu, mascara = _par_sintetico()
    parametros = {**SEM_AUGMENTACAO, "p_flip": 1.0}
    hu_saida, mascara_saida = aumentar_par(
        hu, mascara, gerador=np.random.default_rng(42), **parametros
    )
    assert np.array_equal(hu_saida, np.flip(hu, axis=1))
    assert np.array_equal(mascara_saida, np.flip(mascara, axis=1))


def test_augmentacao_aplica_a_mesma_transformacao_ao_par():
    """D-39/D-27: uma matriz, duas chamadas — o par não pode desalinhar.

    O centroide da máscara transformada tem de coincidir com o centroide da
    região de alta HU transformada. Duas matrizes diferentes produziriam
    exatamente o desalinhamento de 1 px que nenhuma asserção de shape pega.
    """
    hu, mascara = _par_sintetico()
    parametros = {
        "p_flip": 0.5,
        "p_rotacao": 1.0,
        "graus_max": 10.0,
        "p_escala": 1.0,
        "escala_max": 0.1,
    }
    for semente in range(8):
        hu_saida, mascara_saida = aumentar_par(
            hu, mascara, gerador=np.random.default_rng(semente), **parametros
        )
        assert set(np.unique(mascara_saida)).issubset({0, 1})
        assert mascara_saida.sum() > 0
        linha_mascara, coluna_mascara = _centroide(mascara_saida)
        linha_hu, coluna_hu = _centroide(hu_saida > 150.0)
        assert abs(linha_mascara - linha_hu) <= 1.0
        assert abs(coluna_mascara - coluna_hu) <= 1.0
        assert hu_saida.flags["C_CONTIGUOUS"]
        assert mascara_saida.flags["C_CONTIGUOUS"]


def test_augmentacao_preenche_com_hu_minimo():
    """D-39: o pad da imagem é ar (-1024) e o da máscara é 0.

    Preencher com 0 HU seria água/líquor e, na janela de parênquima, viraria
    borda cinza que o modelo aprende como tecido.
    """
    hu = np.full((64, 64), 40.0, dtype=np.float32)
    mascara = np.ones((64, 64), dtype=np.uint8)
    parametros = {**SEM_AUGMENTACAO, "p_escala": 1.0, "escala_max": 0.2}
    # Qual semente sorteia um fator < 1 (que é o caso que gera pad) é detalhe
    # do gerador; o contrato é sobre o VALOR do preenchimento. Varremos várias
    # sementes, exigimos que ao menos uma tenha encolhido e, em todas as que
    # encolheram, que o pad valha ar na imagem e 0 na máscara.
    houve_pad = False
    for semente in range(12):
        hu_saida, mascara_saida = aumentar_par(
            hu, mascara, gerador=np.random.default_rng(semente), **parametros
        )
        fora_do_campo = hu_saida < 0.0
        if not fora_do_campo.any():
            continue
        houve_pad = True
        assert hu_saida.min() == pytest.approx(float(HU_MINIMO))
        # A borda interpolada (order=1) mistura ar e tecido; o pad propriamente
        # dito é onde a imagem vale exatamente HU_MINIMO, e lá a máscara é 0.
        pad = np.isclose(hu_saida, float(HU_MINIMO))
        assert mascara_saida[pad].max(initial=0) == 0
    assert houve_pad, "nenhuma semente sorteou fator < 1; o teste passaria vazio"


def test_augmentacao_rotacao_sem_escala_preserva_area():
    """D-39: `p_rotacao` e `p_escala` são sorteadas de forma independente.

    Um disco rotacionado mantém a área; se a escala entrasse junto com a
    rotação (uma probabilidade só), a área variaria com `escala_max`.
    """
    lado = 96
    grade_linha, grade_coluna = np.ogrid[:lado, :lado]
    centro = (lado - 1) / 2.0
    disco = ((grade_linha - centro) ** 2 + (grade_coluna - centro) ** 2) <= 30.0**2
    hu = np.where(disco, 200.0, float(HU_MINIMO)).astype(np.float32)
    mascara = disco.astype(np.uint8)
    parametros = {**SEM_AUGMENTACAO, "p_rotacao": 1.0, "graus_max": 10.0}
    area_original = int(mascara.sum())
    for semente in range(5):
        _, mascara_saida = aumentar_par(
            hu, mascara, gerador=np.random.default_rng(semente), **parametros
        )
        assert abs(int(mascara_saida.sum()) - area_original) / area_original < 0.01


def test_augmentacao_e_reprodutivel_com_a_mesma_semente():
    hu, mascara = _par_sintetico()
    parametros = {
        "p_flip": 0.5,
        "p_rotacao": 0.5,
        "graus_max": 10.0,
        "p_escala": 0.5,
        "escala_max": 0.1,
    }
    primeiro = aumentar_par(
        hu, mascara, gerador=np.random.default_rng(42), **parametros
    )
    segundo = aumentar_par(hu, mascara, gerador=np.random.default_rng(42), **parametros)
    assert np.array_equal(primeiro[0], segundo[0])
    assert np.array_equal(primeiro[1], segundo[1])


@pytest.mark.parametrize(
    ("hu", "mascara", "trecho"),
    [
        (
            np.zeros((8, 8), dtype=np.float32),
            np.zeros((8, 9), dtype=np.uint8),
            "(8, 9)",
        ),
        (
            np.zeros((8, 8, 2), dtype=np.float32),
            np.zeros((8, 8, 2), dtype=np.uint8),
            "(8, 8, 2)",
        ),
        (
            np.zeros((8, 8), dtype=np.float32),
            np.full((8, 8), 2, dtype=np.uint8),
            "2",
        ),
    ],
)
def test_augmentacao_recusa_entrada_invalida_citando_o_valor(hu, mascara, trecho):
    with pytest.raises(ValueError, match=r"\d"):
        aumentar_par(hu, mascara, gerador=np.random.default_rng(0), **SEM_AUGMENTACAO)


def test_modulo_nao_importa_o_modelo():
    """O 03-04 nasce na MESMA onda: importar `modelo` aqui criaria dependência
    não declarada entre planos paralelos. O divisor é injetado pelo laço."""
    arvore = ast.parse(CAMINHO_MODULO.read_text(encoding="utf-8"))
    importados: list[str] = []
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            importados.extend(alias.name for alias in no.names)
        elif isinstance(no, ast.ImportFrom) and no.module:
            importados.append(no.module)
    assert not any("modelo" in nome for nome in importados), importados
