"""Testes do bootstrap percentil da avaliação (AVAL-04, D-66, D-67).

Casos de resultado **analítico** ou reproduzido por fora com o mesmo gerador:
um IC só pode ser conferido contra um número que não saiu da própria função.
O caso que prova a D-66 é `test_pareado_e_mais_estreito_que_independente`; o
que pega qualquer erro de reamostragem pareada é
`test_diferenca_constante_tem_ic_de_largura_zero`.

A Phase 6 (plano 06-04, CLS-04) acrescenta casos a este arquivo para as
métricas de classificação; não cria um segundo.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from avaliacao.bootstrap import (
    METODO,
    N_REAMOSTRAGENS,
    NIVEL_CONFIANCA,
    SEMENTE_PADRAO,
    UNIDADE_DE_REAMOSTRAGEM,
    ResultadoIC,
    ic_de_metrica,
    ic_de_razao,
    ic_percentil,
    ic_percentil_pareado,
)
from treinamento.metricas_classificacao import (
    auc_binaria,
    matriz_de_confusao,
    sensibilidade,
)


def _valores_variaveis(n: int = 20) -> np.ndarray:
    """Valores de 0,1 a 0,9 em ordem embaralhada, deterministicamente."""
    valores = np.linspace(0.1, 0.9, n)
    return np.random.default_rng(7).permutation(valores)


def test_constantes_do_protocolo():
    assert N_REAMOSTRAGENS == 2000
    assert NIVEL_CONFIANCA == 0.95
    assert METODO == "percentil"
    assert UNIDADE_DE_REAMOSTRAGEM == "imagem"
    assert SEMENTE_PADRAO == 42


def test_ic_percentil_reproduz_o_algoritmo_declarado():
    valores = _valores_variaveis()
    resultado = ic_percentil(valores, semente=3, n_reamostragens=500)

    rng = np.random.default_rng(3)
    indices = rng.integers(0, len(valores), size=(500, len(valores)))
    inferior, superior = np.percentile(valores[indices].mean(axis=1), [2.5, 97.5])

    assert isinstance(resultado, ResultadoIC)
    assert resultado.estimativa == pytest.approx(float(valores.mean()))
    assert resultado.inferior == inferior
    assert resultado.superior == superior
    assert resultado.n == len(valores)
    assert resultado.n_reamostragens == 500
    assert resultado.semente == 3
    assert resultado.metodo == "percentil"
    assert resultado.nivel_confianca == 0.95
    assert resultado.n_descartes == 0


def test_diferenca_constante_tem_ic_de_largura_zero():
    a = _valores_variaveis(50)
    b = a + 0.05
    resultado = ic_percentil_pareado(a, b)
    assert resultado.estimativa == pytest.approx(0.05, abs=1e-12)
    assert resultado.inferior == pytest.approx(0.05, abs=1e-12)
    assert resultado.superior == pytest.approx(0.05, abs=1e-12)


def test_n_igual_a_um():
    resultado = ic_percentil_pareado(np.array([0.4]), np.array([0.9]))
    assert resultado.n == 1
    assert resultado.inferior == pytest.approx(0.5)
    assert resultado.superior == pytest.approx(0.5)


def test_determinismo_pela_semente():
    a = _valores_variaveis()
    b = np.random.default_rng(11).uniform(0.0, 1.0, size=len(a))
    primeiro = ic_percentil_pareado(a, b, semente=123)
    segundo = ic_percentil_pareado(a, b, semente=123)
    outro = ic_percentil_pareado(a, b, semente=124)
    assert primeiro == segundo
    assert (primeiro.inferior, primeiro.superior) != (outro.inferior, outro.superior)
    assert ic_percentil(a, semente=5) == ic_percentil(a, semente=5)


def test_antissimetria():
    a = _valores_variaveis()
    b = np.random.default_rng(11).uniform(0.0, 1.0, size=len(a))
    ab = ic_percentil_pareado(a, b)
    ba = ic_percentil_pareado(b, a)
    assert ab.estimativa == pytest.approx(-ba.estimativa)
    assert ab.inferior == pytest.approx(-ba.superior, abs=1e-12)
    assert ab.superior == pytest.approx(-ba.inferior, abs=1e-12)


def test_pareado_e_mais_estreito_que_independente():
    # D-66: as imagens variam muito em dificuldade; o pareamento remove essa
    # variabilidade do erro. Aqui ela é TODA a variabilidade, e o IC pareado
    # colapsa enquanto os independentes mal se distinguem.
    a = _valores_variaveis(20)
    b = a + 0.05
    pareado = ic_percentil_pareado(a, b)
    ic_a = ic_percentil(a)
    ic_b = ic_percentil(b)

    assert pareado.superior - pareado.inferior == pytest.approx(0.0, abs=1e-12)
    assert pareado.inferior == pytest.approx(0.05, abs=1e-12)

    sobreposicao = min(ic_a.superior, ic_b.superior) - max(ic_a.inferior, ic_b.inferior)
    largura = ic_a.superior - ic_a.inferior
    assert sobreposicao > 0.6 * largura
    assert ic_b.inferior < ic_a.superior


def test_pareado_usa_um_unico_sorteio_de_indices():
    a = _valores_variaveis()
    b = np.random.default_rng(11).uniform(0.0, 1.0, size=len(a))
    resultado = ic_percentil_pareado(a, b, semente=9, n_reamostragens=300)

    rng = np.random.default_rng(9)
    indices = rng.integers(0, len(a), size=(300, len(a)))
    replicas = b[indices].mean(axis=1) - a[indices].mean(axis=1)
    inferior, superior = np.percentile(replicas, [2.5, 97.5])
    assert resultado.inferior == pytest.approx(inferior, abs=1e-15)
    assert resultado.superior == pytest.approx(superior, abs=1e-15)


def test_vetores_desalinhados_levantam():
    with pytest.raises(ValueError, match="3.*2"):
        ic_percentil_pareado(np.zeros(3), np.zeros(2))


def test_entradas_invalidas_levantam():
    with pytest.raises(ValueError, match="vazi"):
        ic_percentil(np.array([]))
    with pytest.raises(ValueError, match="finit"):
        ic_percentil(np.array([0.1, float("nan")]))
    with pytest.raises(ValueError, match="n_reamostragens"):
        ic_percentil(np.array([0.1, 0.2]), n_reamostragens=0)
    with pytest.raises(ValueError, match="1D"):
        ic_percentil(np.zeros((2, 2)))


def test_ic_de_razao_nao_e_media_de_razoes():
    # Dice agregado = soma de 2|P∩R| / soma de (|P| + |R|). Uma lesão grande
    # bem segmentada e duas pequenas mal segmentadas: a razão de somas fica
    # perto de 0,9, a média das razões perto de 0,4.
    numeradores = np.array([1800.0, 20.0, 10.0, 900.0, 15.0])
    denominadores = np.array([2000.0, 100.0, 100.0, 1000.0, 100.0])
    resultado = ic_de_razao(numeradores, denominadores, semente=4, n_reamostragens=1000)

    assert resultado.estimativa == pytest.approx(numeradores.sum() / denominadores.sum())

    rng = np.random.default_rng(4)
    indices = rng.integers(0, len(numeradores), size=(1000, len(numeradores)))
    replicas = numeradores[indices].sum(axis=1) / denominadores[indices].sum(axis=1)
    inferior, superior = np.percentile(replicas, [2.5, 97.5])
    assert resultado.inferior == pytest.approx(inferior, abs=1e-15)
    assert resultado.superior == pytest.approx(superior, abs=1e-15)

    da_media = ic_percentil(numeradores / denominadores, semente=4, n_reamostragens=1000)
    assert resultado.estimativa != pytest.approx(da_media.estimativa, abs=0.1)
    # O limite inferior pode coincidir: a réplica só de lesões pequenas tem a
    # mesma razão pelas duas contas. É no superior, puxado pela lesão grande,
    # que a razão de somas se separa da média das razões.
    assert resultado.superior != pytest.approx(da_media.superior, abs=0.05)


def test_ic_de_razao_valida_entradas():
    with pytest.raises(ValueError, match="3.*2"):
        ic_de_razao(np.ones(3), np.ones(2))
    with pytest.raises(ValueError, match="denominador"):
        ic_de_razao(np.zeros(3), np.zeros(3))


def test_ic_de_metrica_coincide_com_ic_percentil():
    valores = _valores_variaveis(40)
    generico = ic_de_metrica(valores, np.mean, semente=17, n_reamostragens=700)
    especifico = ic_percentil(valores, semente=17, n_reamostragens=700)
    assert generico.estimativa == especifico.estimativa
    assert generico.inferior == especifico.inferior
    assert generico.superior == especifico.superior
    assert generico.n_descartes == 0


def test_ic_de_metrica_aceita_sequencia_opaca():
    unidades = [{"rotulo": i % 2, "escore": i / 10} for i in range(10)]

    def media_dos_escores(subconjunto):
        return float(np.mean([u["escore"] for u in subconjunto]))

    resultado = ic_de_metrica(unidades, media_dos_escores, n_reamostragens=200)
    assert resultado.estimativa == pytest.approx(0.45)
    assert resultado.inferior <= resultado.estimativa <= resultado.superior


def test_ic_de_metrica_estratificado_preserva_as_classes():
    # Um positivo em 30: sem estratificação, ~36% das réplicas não o contêm.
    rotulos = np.array([0] * 29 + [1])
    minimo_de_classes = []

    def classes_presentes(subconjunto):
        presentes = len(set(np.asarray(subconjunto).tolist()))
        minimo_de_classes.append(presentes)
        return float(presentes)

    resultado = ic_de_metrica(
        rotulos, classes_presentes, n_reamostragens=500, estratificar_por=rotulos
    )
    assert min(minimo_de_classes) == 2
    assert resultado.n_descartes == 0
    assert resultado.inferior == resultado.superior == 2.0


def test_ic_de_metrica_estratificado_valida_tamanho():
    with pytest.raises(ValueError, match="estratificar_por"):
        ic_de_metrica(np.zeros(4), np.mean, estratificar_por=[0, 1])


def test_ic_de_metrica_descarta_e_conta():
    rotulos = np.array([0] * 29 + [1])
    rng = np.random.default_rng(SEMENTE_PADRAO)
    indices = rng.integers(0, len(rotulos), size=(N_REAMOSTRAGENS, len(rotulos)))
    esperado = int((~(rotulos[indices] == 1).any(axis=1)).sum())
    assert esperado > 0

    def levanta_sem_positivo(subconjunto):
        if not np.asarray(subconjunto).any():
            raise ValueError("métrica indefinida sem positivo")
        return float(np.mean(subconjunto))

    def nan_sem_positivo(subconjunto):
        if not np.asarray(subconjunto).any():
            return float("nan")
        return float(np.mean(subconjunto))

    for metrica in (levanta_sem_positivo, nan_sem_positivo):
        resultado = ic_de_metrica(rotulos, metrica)
        assert resultado.n_descartes == esperado
        assert resultado.n_reamostragens == N_REAMOSTRAGENS
        assert math.isfinite(resultado.inferior) and math.isfinite(resultado.superior)


def test_ic_de_metrica_sem_replica_valida_levanta():
    def sempre_nan(subconjunto):
        return float("nan")

    with pytest.raises(ValueError):
        ic_de_metrica(np.array([0.1, 0.2]), sempre_nan, n_reamostragens=10)


def test_resultado_serializa():
    dicionario = ic_percentil(_valores_variaveis(), n_reamostragens=50).como_dicionario()
    assert dicionario["semente"] == SEMENTE_PADRAO
    assert dicionario["metodo"] == "percentil"
    assert set(dicionario) == {
        "estimativa",
        "inferior",
        "superior",
        "n",
        "n_reamostragens",
        "semente",
        "metodo",
        "nivel_confianca",
        "n_descartes",
    }


# ---------------------------------------------------------------------------
# Trilha A (Phase 6, plano 06-04, CLS-04): `ic_de_metrica` sobre métricas de
# classificação. A máquina é a única do repositório, a do plano 05-02; estes
# casos provam o que a classificação exige dela, sem reimplementar nada.
# ---------------------------------------------------------------------------


def _escores_de_separador_perfeito(n_por_classe: int = 40):
    """Rótulos 0/1 e escores que separam as classes sem sobreposição."""
    rotulos = np.array([0] * n_por_classe + [1] * n_por_classe)
    escores = np.concatenate(
        [np.linspace(0.01, 0.40, n_por_classe), np.linspace(0.60, 0.99, n_por_classe)]
    )
    return rotulos, escores


def test_ic_de_metrica_com_auc_binaria():
    rotulos, escores = _escores_de_separador_perfeito()
    unidades = np.column_stack([rotulos, escores])

    def metrica(subconjunto):
        return auc_binaria(subconjunto[:, 0].astype(int), subconjunto[:, 1])

    resultado = ic_de_metrica(
        unidades, metrica, semente=SEMENTE_PADRAO, n_reamostragens=300,
        estratificar_por=rotulos,
    )
    assert resultado.inferior <= 1.0 <= resultado.superior
    assert resultado.estimativa == pytest.approx(1.0)
    assert resultado.n_descartes == 0


def test_ic_de_metrica_com_sensibilidade_conhecida():
    # p = 0,7 em 1.000 unidades: 700 acertos entre os positivos.
    verdadeiros = np.ones(1000, dtype=int)
    preditos = np.array([1] * 700 + [0] * 300)
    unidades = np.column_stack([verdadeiros, preditos])

    def sensibilidade_da_amostra(subconjunto):
        matriz = matriz_de_confusao(
            subconjunto[:, 0], subconjunto[:, 1], 2
        )
        return sensibilidade(matriz, 1)

    resultado = ic_de_metrica(unidades, sensibilidade_da_amostra, n_reamostragens=500)
    assert resultado.estimativa == pytest.approx(0.7)
    assert resultado.inferior <= 0.7 <= resultado.superior
    assert resultado.inferior < resultado.superior


def test_semente_fixa_reproduz_o_ic_de_classificacao():
    rotulos, escores = _escores_de_separador_perfeito(30)
    # Embaralhar os escores tira a separação perfeita e abre o IC.
    escores = np.random.default_rng(3).permutation(escores)
    unidades = np.column_stack([rotulos, escores])

    def metrica(subconjunto):
        return auc_binaria(subconjunto[:, 0].astype(int), subconjunto[:, 1])

    um = ic_de_metrica(unidades, metrica, semente=11, n_reamostragens=200,
                       estratificar_por=rotulos)
    outro = ic_de_metrica(unidades, metrica, semente=11, n_reamostragens=200,
                          estratificar_por=rotulos)
    diferente = ic_de_metrica(unidades, metrica, semente=12, n_reamostragens=200,
                              estratificar_por=rotulos)
    assert (um.inferior, um.superior) == (outro.inferior, outro.superior)
    assert (um.inferior, um.superior) != (diferente.inferior, diferente.superior)


def test_estratificacao_evita_auc_indefinida():
    # Conjunto pequeno e muito desbalanceado: 2 positivos em 40.
    rotulos = np.array([0] * 38 + [1] * 2)
    escores = np.concatenate([np.linspace(0.05, 0.5, 38), [0.7, 0.9]])
    unidades = np.column_stack([rotulos, escores])

    def metrica(subconjunto):
        return auc_binaria(subconjunto[:, 0].astype(int), subconjunto[:, 1])

    sem = ic_de_metrica(unidades, metrica, n_reamostragens=500)
    com = ic_de_metrica(unidades, metrica, n_reamostragens=500, estratificar_por=rotulos)
    assert sem.n_descartes > 0
    assert com.n_descartes == 0


def test_parametros_sao_os_da_d67():
    # Contra as constantes importadas do módulo, nunca literais locais: a
    # Trilha A e a Trilha B não podem divergir sem que este teste fale.
    from avaliacao import bootstrap as modulo

    assert modulo.N_REAMOSTRAGENS == N_REAMOSTRAGENS
    assert modulo.METODO == METODO
    assert modulo.UNIDADE_DE_REAMOSTRAGEM == UNIDADE_DE_REAMOSTRAGEM
    assert modulo.NIVEL_CONFIANCA == NIVEL_CONFIANCA
    resultado = ic_de_metrica(
        np.array([0.1, 0.4, 0.6, 0.9]), np.mean, n_reamostragens=N_REAMOSTRAGENS
    )
    assert resultado.n_reamostragens == N_REAMOSTRAGENS
    assert resultado.metodo == METODO
    assert resultado.nivel_confianca == NIVEL_CONFIANCA
