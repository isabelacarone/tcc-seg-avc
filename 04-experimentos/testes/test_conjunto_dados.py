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
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

import torch

from treinamento.configuracao import ConfiguracaoAugmentacao, ConfiguracaoJanelas, Janela
from treinamento.conjunto_dados import (
    AmostradorBalanceado,
    ConjuntoSegmentacao,
    aumentar_par,
    indices_por_classe,
)
from treinamento.dados import carregar_split
from treinamento.imagem import HU_MINIMO

# Janelas do protocolo (Seção 2.4), montadas aqui como configuração pelo mesmo
# motivo de `test_imagem.py`: o teste falha se o conjunto embutir janela própria.
JANELAS_DO_PROTOCOLO = ConfiguracaoJanelas(
    parenquima=Janela(centro=40, largura=80),
    ampla=Janela(centro=80, largura=200),
)

# Divisor exigido pela U-Net de 5 níveis do protocolo. Repetido aqui, e não
# importado de `modelo`, porque é o laço (03-05) que amarra os dois lados — o
# conjunto recebe o valor injetado.
MULTIPLO_DE_LADO = 32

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


# --------------------------------------------------------------------------
# ConjuntoSegmentacao
# --------------------------------------------------------------------------


def _conjunto_de(cache, split="treino", **extras):
    registros = carregar_split(cache.caminho_csv, split)
    return registros, ConjuntoSegmentacao(
        registros,
        cache.raiz_cache,
        JANELAS_DO_PROTOCOLO,
        multiplo_de_lado=MULTIPLO_DE_LADO,
        **extras,
    )


def test_conjunto_dados_devolve_dois_canais_e_mascara_int64(cache_sintetico):
    registros, conjunto = _conjunto_de(cache_sintetico)
    assert len(conjunto) == len(registros)

    imagem, alvo = conjunto[0]
    lado = cache_sintetico.esperado["lado"]
    assert imagem.shape == (2, lado, lado)
    assert imagem.dtype is torch.float32
    assert alvo.shape == (lado, lado)
    assert alvo.dtype is torch.int64
    assert set(torch.unique(alvo).tolist()).issubset({0, 1})

    # Os dois canais são janelas DIFERENTES (D-28): num pixel de parênquima
    # (não saturado em nenhuma das duas) os valores têm de divergir. Se o
    # conjunto empilhasse a mesma janela duas vezes, isto passaria despercebido
    # — shape, dtype e faixa continuariam corretos.
    parenquima = (imagem[0] > 0.0) & (imagem[0] < 1.0)
    assert bool(parenquima.any()), "fatia sem pixel de parênquima; teste vazio"
    assert not torch.allclose(imagem[0][parenquima], imagem[1][parenquima])


def test_conjunto_dados_sem_augmentacao_e_deterministico(cache_sintetico):
    _, conjunto = _conjunto_de(cache_sintetico)
    primeira_imagem, primeiro_alvo = conjunto[0]
    segunda_imagem, segundo_alvo = conjunto[0]
    assert torch.equal(primeira_imagem, segunda_imagem)
    assert torch.equal(primeiro_alvo, segundo_alvo)


def test_conjunto_dados_com_augmentacao_mantem_o_par_alinhado(cache_sintetico):
    """O `Dataset` entrega o par à MESMA chamada de `aumentar_par` (D-39).

    SEMENTE FIXADA DE PROPÓSITO. O RNG da augmentação do `Dataset` é derivado
    de `torch.initial_seed()` (ver `ConjuntoSegmentacao._gerador`): dentro de um
    worker do DataLoader isso é uma semente derivada do `generator` do laço,
    mas aqui, no processo principal, é a semente global do torch — que nenhum
    teste fixava. O sorteio mudava a cada sessão do pytest e com a ordem de
    coleta, e este teste era intermitente por isso. `aumentar_par` é
    determinística: o não-determinismo era do teste, não da augmentação.

    A ASSERÇÃO ANTERIOR ERA FALSA POR CONSTRUÇÃO. Ela exigia o canal de
    parênquima saturado em TODO pixel de máscara. A imagem é reamostrada com
    `order=1` e a máscara com `order=0` — assimetria deliberada da D-27 —, e a
    janela de parênquima satura em 80 HU. Um pixel de BORDA pode ter a máscara
    em 1 (o vizinho mais próximo é lesão) enquanto a interpolação bilinear
    mistura os 200 HU da lesão com os 30 HU do parênquima: basta o peso do
    vizinho mais próximo ficar abaixo de (80-30)/(200-30) = 0,294, e o mínimo
    garantido desse peso em 2D é 0,25. Medido: 11 de 400 sorteios violavam a
    asserção, sempre em exatamente 1 pixel de borda, com o canal entre 0,94 e
    0,999. Afrouxar a comparação esconderia o defeito; o que se faz aqui é
    afirmar o que é exato.

    O MIOLO da máscara (erosão) é exato: ali os quatro vizinhos da bilinear são
    lesão, e o canal vale 1,0 sempre. O centroide usa o mesmo critério já
    aceito em `test_augmentacao_aplica_a_mesma_transformacao_ao_par`, que é
    onde o alinhamento de 1 px é provado — esta função só transporta o par até
    lá, e é esse transporte que o teste cobre.
    """
    registros, conjunto = _conjunto_de(
        cache_sintetico,
        augmentacao=ConfiguracaoAugmentacao(
            p_flip=1.0, p_rotacao=1.0, graus_max=10.0, p_escala=1.0, escala_max=0.1
        ),
    )
    com_lesao = next(indice for indice, reg in enumerate(registros) if reg.area_px > 0)

    for semente in range(12):
        torch.manual_seed(semente)
        imagem, alvo = conjunto[com_lesao]

        assert set(torch.unique(alvo).tolist()).issubset({0, 1})
        assert int(alvo.sum()) > 0

        mascara = alvo.numpy().astype(bool)
        saturado = (imagem[0] == 1.0).numpy()
        miolo = ndimage.binary_erosion(mascara)
        assert miolo.any(), f"lesão sem miolo na semente {semente}: teste vazio"
        assert saturado[miolo].all(), semente

        linha_mascara, coluna_mascara = _centroide(mascara)
        linha_imagem, coluna_imagem = _centroide(saturado)
        assert abs(linha_mascara - linha_imagem) <= 1.0, semente
        assert abs(coluna_mascara - coluna_imagem) <= 1.0, semente

        # Fixada a semente do torch, o par é reprodutível — a propriedade que
        # a intermitência deste teste estava escondendo.
        torch.manual_seed(semente)
        de_novo_imagem, de_novo_alvo = conjunto[com_lesao]
        assert torch.equal(imagem, de_novo_imagem), semente
        assert torch.equal(alvo, de_novo_alvo), semente


@pytest.mark.parametrize("lado", [60, 48 + 1])
def test_conjunto_dados_recusa_lado_nao_divisivel_citando_o_shape(
    cache_sintetico, lado
):
    registros, conjunto = _conjunto_de(cache_sintetico)
    caminho = cache_sintetico.raiz_cache / registros[0].caminho_hu
    np.save(caminho, np.zeros((lado, lado), dtype=np.int16))
    with pytest.raises(ValueError, match=str(lado)):
        conjunto[0]


def test_conjunto_dados_recusa_shape_nao_quadrado_citando_o_shape(cache_sintetico):
    registros, conjunto = _conjunto_de(cache_sintetico)
    caminho = cache_sintetico.raiz_cache / registros[0].caminho_hu
    np.save(caminho, np.zeros((64, 32), dtype=np.int16))
    with pytest.raises(ValueError, match=r"\(64, 32\)"):
        conjunto[0]


@pytest.mark.parametrize(
    "escapatoria",
    [
        "../../fora/0001.npy",
        # Caminho absoluto de Windows: só é absoluto em win32; no Linux vira um nome
        # relativo comum, que fica dentro do cache e não escapa de nada.
        pytest.param(
            "C:/Windows/temp/0001.npy",
            marks=pytest.mark.skipif(
                sys.platform != "win32", reason="caminho absoluto de Windows"
            ),
        ),
    ],
)
def test_conjunto_dados_recusa_caminho_que_escapa_do_cache(
    cache_sintetico, escapatoria
):
    """WR-06: `raiz_cache / registro.caminho_hu` confiava no conteúdo do CSV.

    O CSV real é versionado, mas o caminho dele é parâmetro de linha de comando
    (`--set preprocessamento.caminho_split_interno=...`) e o smoke test já o
    usa assim — o conteúdo não é confiável por construção. O repositório já
    aplica esta guarda em `versao_cache` e em `resolver_diretorio_execucao`.
    """
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    adulterado = dataclasses.replace(registros[0], caminho_hu=escapatoria)
    conjunto = ConjuntoSegmentacao(
        [adulterado],
        cache_sintetico.raiz_cache,
        JANELAS_DO_PROTOCOLO,
        multiplo_de_lado=MULTIPLO_DE_LADO,
    )
    with pytest.raises(ValueError) as erro:
        conjunto[0]
    assert "escaparia" in str(erro.value)
    assert adulterado.id in str(erro.value)


@pytest.mark.parametrize("valor", [0, -32, 48])
def test_conjunto_dados_recusa_multiplo_invalido_citando_o_valor(
    cache_sintetico, valor
):
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    with pytest.raises(ValueError, match=str(valor)):
        ConjuntoSegmentacao(
            registros,
            cache_sintetico.raiz_cache,
            JANELAS_DO_PROTOCOLO,
            multiplo_de_lado=valor,
        )


def test_indices_por_classe_ignora_alvo_trilha_b(cache_sintetico):
    """D-35: `alvo_trilha_b` marca "tem máscara", não "é alvo desta fase"."""
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    positivos, negativos = indices_por_classe(registros)

    assert {registros[i].classe for i in positivos} == {"Bleeding"}
    assert {registros[i].classe for i in negativos} == {"Normal"}
    # A fixture traz uma Ischemia com `alvo_trilha_b=true` de propósito.
    isquemicas = [i for i, reg in enumerate(registros) if reg.classe == "Ischemia"]
    assert isquemicas, "fixture sem Ischemia: o teste da D-35 passaria vazio"
    assert all(reg.alvo_trilha_b for reg in (registros[i] for i in isquemicas))
    assert not set(isquemicas) & set(positivos)
    assert not set(isquemicas) & set(negativos)


# --------------------------------------------------------------------------
# AmostradorBalanceado
# --------------------------------------------------------------------------


def test_sampler_usa_apenas_classe_bleeding_como_positiva(cache_sintetico):
    """D-35: a Ischemia da fixture tem `alvo_trilha_b=true` e mesmo assim não
    pode entrar como positiva — filtrar pela coluna errada arrastaria as
    isquêmicas para dentro da Trilha B sem erro nenhum."""
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    positivos, negativos = indices_por_classe(registros)
    amostrador = AmostradorBalanceado(
        positivos, negativos, proporcao_negativas=1.0, semente_base=42
    )
    sorteados = list(amostrador)
    classes = {registros[i].classe for i in sorteados}
    assert "Ischemia" not in classes
    assert classes <= {"Bleeding", "Normal"}
    # Todas as positivas entram em toda época (D-36).
    assert set(positivos) <= set(sorteados)


def test_sampler_resorteia_entre_epocas_e_repete_a_mesma_epoca(cache_sintetico):
    """D-37: negativas diferentes a cada época, e a mesma época reproduzível.

    Esquecer `definir_epoca` congelaria as negativas pelo treino inteiro sem
    levantar erro nenhum — é por isso que a reprodutibilidade vem da semente
    derivada da época, e não de um gerador com estado.
    """
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    positivos, _ = indices_por_classe(registros)
    # Negativas sintéticas em quantidade suficiente para o sorteio ter o que
    # variar; derivadas do número de positivas, nunca literais (D-48).
    negativos = list(range(1000, 1000 + 10 * len(positivos)))
    amostrador = AmostradorBalanceado(
        positivos, negativos, proporcao_negativas=1.0, semente_base=42
    )

    amostrador.definir_epoca(0)
    epoca_zero = list(amostrador)
    amostrador.definir_epoca(1)
    epoca_um = list(amostrador)
    amostrador.definir_epoca(0)
    epoca_zero_de_novo = list(amostrador)

    negativas_zero = {i for i in epoca_zero if i in set(negativos)}
    negativas_um = {i for i in epoca_um if i in set(negativos)}
    assert negativas_zero != negativas_um
    assert epoca_zero == epoca_zero_de_novo


def test_sampler_tem_tamanho_derivado_dos_indices(cache_sintetico):
    registros = carregar_split(cache_sintetico.caminho_csv, "treino")
    positivos, _ = indices_por_classe(registros)
    negativos = list(range(1000, 1000 + 10 * len(positivos)))
    for proporcao in (0.5, 1.0, 2.0):
        amostrador = AmostradorBalanceado(
            positivos, negativos, proporcao_negativas=proporcao, semente_base=42
        )
        esperado = len(positivos) + round(len(positivos) * proporcao)
        assert len(amostrador) == esperado
        assert len(list(amostrador)) == esperado


def test_sampler_recusa_negativas_insuficientes_citando_os_dois_numeros():
    positivos = [0, 1, 2, 3]
    negativos = [10, 11]
    amostrador = AmostradorBalanceado(
        positivos, negativos, proporcao_negativas=1.0, semente_base=42
    )
    with pytest.raises(ValueError) as erro:
        list(amostrador)
    mensagem = str(erro.value)
    assert str(len(positivos)) in mensagem and str(len(negativos)) in mensagem


# ---------------------------------------------------------------------------
# Trilha A (Phase 6, plano 06-02): rótulos por tarefa e Dataset de alvo escalar.
# ---------------------------------------------------------------------------

import inspect as _inspect  # noqa: E402

from treinamento.conjunto_dados import (  # noqa: E402
    ConjuntoClassificacao,
    pesos_de_classe,
    rotulos_da_tarefa,
)
from treinamento.configuracao import ConfiguracaoJanelas as _Janelas, Janela as _Janela  # noqa: E402
from treinamento.dados import carregar_split as _carregar_split  # noqa: E402
from treinamento.modelo_classificacao import normalizar_imagenet as _normalizar  # noqa: E402

_JANELAS_3 = _Janelas(
    parenquima=_Janela(centro=40, largura=80),
    ampla=_Janela(centro=80, largura=200),
    terceira=_Janela(centro=100, largura=50),
)


def _registros_de_treino(cache):
    return _carregar_split(cache.caminho_csv, "treino")


def test_rotulos_da_tarefa_binaria(cache_sintetico_classificacao):
    regs = _registros_de_treino(cache_sintetico_classificacao)
    selecionados, rotulos, nomes = rotulos_da_tarefa(regs, "binaria")
    assert selecionados == regs
    assert rotulos == [r.rotulo for r in regs]
    assert nomes == ("Normal", "AVC")


def test_rotulos_da_tarefa_ternaria(cache_sintetico_classificacao):
    regs = _registros_de_treino(cache_sintetico_classificacao)
    selecionados, rotulos, nomes = rotulos_da_tarefa(regs, "ternaria")
    mapa = {"Normal": 0, "Ischemia": 1, "Bleeding": 2}
    assert len(selecionados) == len(regs)
    assert rotulos == [mapa[r.classe] for r in selecionados]
    assert nomes == ("Normal", "Ischemia", "Bleeding")


def test_rotulos_da_tarefa_subtipo_exclui_normal(cache_sintetico_classificacao):
    regs = _registros_de_treino(cache_sintetico_classificacao)
    selecionados, rotulos, nomes = rotulos_da_tarefa(regs, "subtipo")
    assert all(r.classe != "Normal" for r in selecionados)
    assert len(selecionados) == len(rotulos) == sum(r.classe != "Normal" for r in regs)
    assert rotulos == [{"Ischemia": 0, "Bleeding": 1}[r.classe] for r in selecionados]
    assert nomes == ("Ischemia", "Bleeding")


def test_tarefa_desconhecida_e_erro(cache_sintetico_classificacao):
    regs = _registros_de_treino(cache_sintetico_classificacao)
    with pytest.raises(ValueError, match=r"'subtipos'.*|.*binaria.*ternaria.*subtipo"):
        rotulos_da_tarefa(regs, "subtipos")


def _conjunto(cache, tarefa="ternaria"):
    regs, rotulos, _ = rotulos_da_tarefa(_registros_de_treino(cache), tarefa)
    return ConjuntoClassificacao(
        regs, rotulos, cache.raiz_cache, _JANELAS_3, normalizar=_normalizar
    )


def test_conjunto_classificacao_devolve_canais_e_escalar(cache_sintetico_classificacao):
    conjunto = _conjunto(cache_sintetico_classificacao)
    canais, alvo = conjunto[0]
    lado = cache_sintetico_classificacao.esperado["lado"]
    assert canais.shape == (3, lado, lado) and canais.dtype == torch.float32
    assert alvo.dtype == torch.int64 and alvo.ndim == 0
    # Normalizado pelo ImageNet: o ar (0 em todas as janelas) vira -média/desvio.
    assert float(canais[0, 0, 0]) == pytest.approx(-0.485 / 0.229, rel=1e-5)


def test_conjunto_classificacao_sem_mascara(cache_sintetico_classificacao):
    cache = cache_sintetico_classificacao
    conjunto = _conjunto(cache)
    for mascara in (cache.raiz_cache / "mascara").rglob("*.npy"):
        mascara.unlink()
    for indice in range(len(conjunto)):
        conjunto[indice]


def test_conjunto_classificacao_com_augmentacao(cache_sintetico_classificacao):
    from treinamento.configuracao import ConfiguracaoAugmentacao

    cache = cache_sintetico_classificacao
    regs, rotulos, _ = rotulos_da_tarefa(_registros_de_treino(cache), "binaria")
    conjunto = ConjuntoClassificacao(
        regs, rotulos, cache.raiz_cache, _JANELAS_3,
        normalizar=_normalizar, augmentacao=ConfiguracaoAugmentacao(p_flip=1.0),
    )
    canais, _ = conjunto[2]
    assert canais.shape[0] == 3


def test_pesos_inversos_so_do_treino():
    pesos = pesos_de_classe([0, 0, 0, 1], 2)
    assert pesos[1] / pesos[0] == pytest.approx(3.0)
    assert sum(pesos) / 2 == pytest.approx(1.0)
    assert list(_inspect.signature(pesos_de_classe).parameters) == ["rotulos_de_treino", "n_classes"]
    with pytest.raises(ValueError, match=r"\[3, 0\]"):
        pesos_de_classe([0, 0, 0], 2)
