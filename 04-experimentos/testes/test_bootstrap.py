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


# ---------------------------------------------------------------------------
# Pseudo-pacientes (Phase 06.1, plano 06.1-03, D-79): `grupos=` reamostra
# GRUPOS em vez de imagens, estratificado pela classe do grupo (D-74). É a
# análise de sensibilidade das tabelas v2; o IC principal por imagem (D-67) não
# pode mudar um bit. A máquina continua sendo a única do repositório.
# ---------------------------------------------------------------------------

# Resultados do módulo ANTES de `grupos=` existir (hexadecimal, sem perda), para
# as mesmas entradas de `_entradas_de_referencia`. Valem como oráculo externo:
# `grupos=None` comparado só com a chamada sem o argumento seria uma tautologia.
_OURO_SEM_GRUPOS = {
    "percentil": ("0x1.0000000000000p-1", "0x1.9aad8a826cde0p-2", "0x1.33bd2ba79cd57p-1"),
    "pareado": ("-0x1.ed6c6fbc85400p-6", "-0x1.7cba1d7238a3dp-3", "0x1.294aadad03fd4p-3"),
    "razao": ("0x1.a9e4129e4129ep-1", "0x1.32b020c49ba5fp-3", "0x1.c7643c931c1fcp-1"),
    "metrica": ("0x1.0000000000000p-1", "0x1.8b7ac5af96cc2p-2", "0x1.3c5cb2ee36f8fp-1"),
    "metrica_estratificada": (
        "0x1.0000000000000p-1", "0x1.920e033bd2ba8p-2", "0x1.3561fb0aabd11p-1",
    ),
}


def _entradas_de_referencia():
    valores = _valores_variaveis(20)
    outros = np.random.default_rng(11).uniform(0.0, 1.0, size=20)
    numeradores = np.array([1800.0, 20.0, 10.0, 900.0, 15.0])
    denominadores = np.array([2000.0, 100.0, 100.0, 1000.0, 100.0])
    rotulos = np.array([0] * 12 + [1] * 8)
    return valores, outros, numeradores, denominadores, rotulos


def _como_hex(resultado):
    return (
        float(resultado.estimativa).hex(),
        float(resultado.inferior).hex(),
        float(resultado.superior).hex(),
    )


def _par_razao(n: int):
    """Numeradores e denominadores positivos por imagem, deterministicamente."""
    denominadores = np.random.default_rng(5).uniform(50.0, 100.0, size=n)
    numeradores = denominadores * np.random.default_rng(6).uniform(0.2, 0.9, size=n)
    return numeradores, denominadores


def test_unidade_de_reamostragem_do_grupo_e_o_ic_principal_nao_mudou():
    from avaliacao.bootstrap import UNIDADE_DE_REAMOSTRAGEM_GRUPO

    assert UNIDADE_DE_REAMOSTRAGEM_GRUPO == "pseudo_paciente"
    assert UNIDADE_DE_REAMOSTRAGEM == "imagem"


def test_grupos_none_identico_bit_a_bit():
    valores, outros, numeradores, denominadores, _ = _entradas_de_referencia()

    percentil = ic_percentil(valores, semente=3, n_reamostragens=500, grupos=None)
    pareado = ic_percentil_pareado(valores, outros, semente=9, n_reamostragens=300, grupos=None)
    razao = ic_de_razao(numeradores, denominadores, semente=4, n_reamostragens=1000, grupos=None)

    assert percentil == ic_percentil(valores, semente=3, n_reamostragens=500)
    assert pareado == ic_percentil_pareado(valores, outros, semente=9, n_reamostragens=300)
    assert razao == ic_de_razao(numeradores, denominadores, semente=4, n_reamostragens=1000)

    assert _como_hex(percentil) == _OURO_SEM_GRUPOS["percentil"]
    assert _como_hex(pareado) == _OURO_SEM_GRUPOS["pareado"]
    assert _como_hex(razao) == _OURO_SEM_GRUPOS["razao"]
    assert (percentil.n, pareado.n, razao.n) == (20, 20, 5)
    assert percentil.n_descartes == pareado.n_descartes == razao.n_descartes == 0


def test_grupos_singleton_reproduz_imagem():
    # Cada imagem é um grupo e não há estratos: o sorteio de grupos é o MESMO
    # `rng.integers(0, n, size=(B, n))` do caminho por imagem.
    valores = _valores_variaveis(30)
    outros = np.random.default_rng(11).uniform(0.0, 1.0, size=30)
    numeradores, denominadores = _par_razao(30)
    grupos = np.arange(30)

    pares = [
        (
            ic_percentil(valores, semente=8, n_reamostragens=400),
            ic_percentil(valores, semente=8, n_reamostragens=400, grupos=grupos),
        ),
        (
            ic_percentil_pareado(valores, outros, semente=8, n_reamostragens=400),
            ic_percentil_pareado(valores, outros, semente=8, n_reamostragens=400, grupos=grupos),
        ),
        (
            ic_de_razao(numeradores, denominadores, semente=8, n_reamostragens=400),
            ic_de_razao(
                numeradores, denominadores, semente=8, n_reamostragens=400, grupos=grupos
            ),
        ),
    ]
    for por_imagem, por_grupo in pares:
        assert por_grupo.estimativa == por_imagem.estimativa
        assert por_grupo.inferior == pytest.approx(por_imagem.inferior, abs=1e-12)
        assert por_grupo.superior == pytest.approx(por_imagem.superior, abs=1e-12)
        assert por_grupo.n == por_imagem.n == 30


def test_grupos_aceitam_rotulos_textuais():
    # O rótulo de grupo é opaco (o pseudo-paciente é uma assinatura, não um inteiro).
    valores = _valores_variaveis(12)
    numericos = np.repeat(np.arange(4), 3)
    textuais = np.array([f"pp-{g}" for g in numericos])
    a = ic_percentil(valores, semente=2, n_reamostragens=300, grupos=numericos)
    b = ic_percentil(valores, semente=2, n_reamostragens=300, grupos=textuais)
    # `pp-0..pp-3` e `0..3` ordenam igual, então a codificação e o sorteio coincidem.
    assert a == b


def test_grupos_alarga_ic_com_unidades_correlacionadas():
    # 20 pseudo-pacientes de 10 imagens cada, com valor constante por paciente:
    # por imagem o IC trata 200 observações independentes e subestima a largura;
    # por grupo há só 20 unidades reais.
    por_paciente = _valores_variaveis(20)
    valores = np.repeat(por_paciente, 10)
    grupos = np.repeat(np.arange(20), 10)

    por_imagem = ic_percentil(valores)
    por_grupo = ic_percentil(valores, grupos=grupos)

    largura_imagem = por_imagem.superior - por_imagem.inferior
    largura_grupo = por_grupo.superior - por_grupo.inferior
    assert largura_grupo > 2.0 * largura_imagem
    assert por_grupo.estimativa == por_imagem.estimativa


def test_grupos_desalinhados_levanta():
    valores = np.linspace(0.1, 0.9, 5)
    grupos = np.zeros(3)
    with pytest.raises(ValueError, match="5 e 3"):
        ic_percentil(valores, grupos=grupos)
    with pytest.raises(ValueError, match="5 e 3"):
        ic_percentil_pareado(valores, valores + 0.1, grupos=grupos)
    with pytest.raises(ValueError, match="5 e 3"):
        ic_de_razao(valores, valores + 1.0, grupos=grupos)


def test_grupos_nao_unidimensional_levanta():
    with pytest.raises(ValueError, match="1D"):
        ic_percentil(np.linspace(0.1, 0.9, 4), grupos=np.zeros((2, 2)))


def test_razao_por_grupo_usa_somas():
    numeradores, denominadores = _par_razao(18)
    grupos = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5])
    n_grupos = 6
    resultado = ic_de_razao(
        numeradores, denominadores, semente=4, n_reamostragens=400, grupos=grupos
    )
    sem_grupos = ic_de_razao(numeradores, denominadores, semente=4, n_reamostragens=400)
    assert resultado.estimativa == sem_grupos.estimativa
    assert resultado.estimativa == pytest.approx(numeradores.sum() / denominadores.sum())

    # Reprodução por fora: sorteio de grupos, contagens por réplica, razão de somas.
    rng = np.random.default_rng(4)
    sorteio = rng.integers(0, n_grupos, size=(400, n_grupos))
    contagens = np.stack([np.bincount(linha, minlength=n_grupos) for linha in sorteio])
    soma_num = np.array([numeradores[grupos == g].sum() for g in range(n_grupos)])
    soma_den = np.array([denominadores[grupos == g].sum() for g in range(n_grupos)])
    replicas = (contagens @ soma_num) / (contagens @ soma_den)
    inferior, superior = np.percentile(replicas, [2.5, 97.5])
    assert resultado.inferior == pytest.approx(inferior, abs=1e-12)
    assert resultado.superior == pytest.approx(superior, abs=1e-12)
    assert resultado.n == 18
    assert resultado.n_descartes == 0


def test_razao_por_grupo_descarta_replica_de_denominador_zero():
    # Só o grupo 0 tem denominador; toda réplica que o perde fica indefinida.
    numeradores = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    denominadores = np.array([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    grupos = np.array([0, 0, 1, 1, 2, 2])
    resultado = ic_de_razao(
        numeradores, denominadores, semente=1, n_reamostragens=300, grupos=grupos
    )
    assert resultado.n_descartes > 0
    assert resultado.n_reamostragens == 300
    assert resultado.inferior == resultado.superior == pytest.approx(0.5)


def test_pareado_por_grupo_usa_um_unico_sorteio_de_grupos():
    # Diferença constante: com um único vetor de contagens para os dois modelos o
    # IC colapsa, como no caso por imagem. Sorteios independentes por modelo
    # abririam a largura.
    a = np.repeat(_valores_variaveis(12), 3)
    b = a + 0.05
    grupos = np.repeat(np.arange(12), 3)
    resultado = ic_percentil_pareado(a, b, grupos=grupos, n_reamostragens=300)
    assert resultado.estimativa == pytest.approx(0.05, abs=1e-12)
    assert resultado.inferior == pytest.approx(0.05, abs=1e-12)
    assert resultado.superior == pytest.approx(0.05, abs=1e-12)


def test_estratificar_por_exige_grupos():
    # Estratificar por imagem seria um modo novo e sem justificativa no protocolo:
    # a estratificação por classe só existe para a reamostragem de grupos.
    valores = np.linspace(0.1, 0.9, 6)
    rotulos = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="grupos"):
        ic_percentil(valores, estratificar_por=rotulos)
    with pytest.raises(ValueError, match="grupos"):
        ic_percentil_pareado(valores, valores + 0.1, estratificar_por=rotulos)
    with pytest.raises(ValueError, match="grupos"):
        ic_de_razao(valores, valores + 1.0, estratificar_por=rotulos)


def test_estrato_constante_por_grupo():
    valores = np.linspace(0.1, 0.9, 6)
    grupos = np.array([7, 7, 7, 8, 8, 8])
    estratos = np.array([0, 1, 0, 1, 1, 1])  # o grupo 7 mistura as duas classes
    with pytest.raises(ValueError, match="grupo 7"):
        ic_percentil(valores, grupos=grupos, estratificar_por=estratos)
    with pytest.raises(ValueError, match="grupo 7"):
        ic_percentil_pareado(valores, valores + 0.1, grupos=grupos, estratificar_por=estratos)
    with pytest.raises(ValueError, match="grupo 7"):
        ic_de_razao(valores, valores + 1.0, grupos=grupos, estratificar_por=estratos)


def test_estratificar_por_desalinhado_com_grupos_levanta():
    with pytest.raises(ValueError, match="estratificar_por"):
        ic_percentil(
            np.linspace(0.1, 0.9, 4), grupos=np.array([0, 0, 1, 1]), estratificar_por=[0, 1]
        )


def test_estratificado_preserva_numero_de_grupos_por_estrato():
    # 15 pseudo-pacientes de 2 imagens: 10 da classe 0 e 5 da classe 1; o valor da
    # imagem é a própria classe. A média da réplica é a fração de grupos da classe
    # 1, que só é constante se TODA réplica sortear exatamente 5 grupos da classe 1.
    estrato_do_grupo = np.array([0] * 10 + [1] * 5)
    grupos = np.repeat(np.arange(15), 2)
    estratos = np.repeat(estrato_do_grupo, 2)
    valores = estratos.astype(float)

    estratificado = ic_percentil(valores, grupos=grupos, estratificar_por=estratos)
    livre = ic_percentil(valores, grupos=grupos)
    assert estratificado.inferior == pytest.approx(1 / 3, abs=1e-12)
    assert estratificado.superior == pytest.approx(1 / 3, abs=1e-12)
    assert livre.inferior < 1 / 3 < livre.superior

    from avaliacao.bootstrap import _contagens_de_grupos

    rng = np.random.default_rng(42)
    contagens = _contagens_de_grupos(rng, 15, estrato_do_grupo, 200)
    assert contagens.shape == (200, 15)
    assert (contagens[:, estrato_do_grupo == 0].sum(axis=1) == 10).all()
    assert (contagens[:, estrato_do_grupo == 1].sum(axis=1) == 5).all()


def test_grupos_sao_deterministicos_pela_semente():
    valores = np.repeat(_valores_variaveis(10), 4)
    grupos = np.repeat(np.arange(10), 4)
    um = ic_percentil(valores, semente=5, grupos=grupos)
    outro = ic_percentil(valores, semente=5, grupos=grupos)
    diferente = ic_percentil(valores, semente=6, grupos=grupos)
    assert um == outro
    assert (um.inferior, um.superior) != (diferente.inferior, diferente.superior)


# ---------------------------------------------------------------------------
# `grupos=` em `ic_de_metrica` (Trilha A, CLS-04) e o campo `n_grupos` do
# `ResultadoIC`. A réplica é a concatenação dos membros dos grupos sorteados,
# de tamanho variável; a métrica é opaca, como no caminho por imagem.
# ---------------------------------------------------------------------------


def _grupos_de_tamanhos_diferentes():
    tamanhos = [1, 2, 3, 4, 5, 6]
    grupos = np.repeat(np.arange(len(tamanhos)), tamanhos)
    return grupos, tamanhos


def test_ic_de_metrica_grupos_none_identico():
    valores, _, _, _, rotulos = _entradas_de_referencia()

    livre = ic_de_metrica(valores, np.mean, semente=17, n_reamostragens=700, grupos=None)
    estratificado = ic_de_metrica(
        valores, np.mean, semente=17, n_reamostragens=700,
        estratificar_por=rotulos, grupos=None,
    )
    assert livre == ic_de_metrica(valores, np.mean, semente=17, n_reamostragens=700)
    assert estratificado == ic_de_metrica(
        valores, np.mean, semente=17, n_reamostragens=700, estratificar_por=rotulos
    )
    assert _como_hex(livre) == _OURO_SEM_GRUPOS["metrica"]
    assert _como_hex(estratificado) == _OURO_SEM_GRUPOS["metrica_estratificada"]
    assert livre.n_descartes == estratificado.n_descartes == 0


def test_ic_de_metrica_grupos_singleton():
    valores = _valores_variaveis(30)
    por_imagem = ic_de_metrica(valores, np.mean, semente=21, n_reamostragens=400)
    por_grupo = ic_de_metrica(
        valores, np.mean, semente=21, n_reamostragens=400, grupos=np.arange(30)
    )
    assert por_grupo.estimativa == por_imagem.estimativa
    assert por_grupo.inferior == pytest.approx(por_imagem.inferior, abs=1e-12)
    assert por_grupo.superior == pytest.approx(por_imagem.superior, abs=1e-12)
    assert por_grupo.n == 30


def test_ic_de_metrica_grupos_coincide_com_ic_percentil_por_grupo():
    # Mesma máquina de grupos nas duas funções: com a média como métrica, o IC
    # genérico por grupo é o de `ic_percentil` por grupo, estratificado ou não.
    grupos, tamanhos = _grupos_de_tamanhos_diferentes()
    valores = _valores_variaveis(len(grupos))
    estrato_do_grupo = np.array([0, 0, 0, 1, 1, 1])
    estratos = estrato_do_grupo[grupos]
    for kwargs in ({}, {"estratificar_por": estratos}):
        generico = ic_de_metrica(
            valores, np.mean, semente=33, n_reamostragens=300, grupos=grupos, **kwargs
        )
        especifico = ic_percentil(
            valores, semente=33, n_reamostragens=300, grupos=grupos, **kwargs
        )
        assert generico.estimativa == pytest.approx(especifico.estimativa, abs=1e-12)
        assert generico.inferior == pytest.approx(especifico.inferior, abs=1e-12)
        assert generico.superior == pytest.approx(especifico.superior, abs=1e-12)


def test_ic_de_metrica_replica_de_tamanho_variavel():
    # A unidade é o próprio rótulo do grupo, para a métrica poder conferir que cada
    # grupo entra INTEIRO (contagem do rótulo g é múltipla do tamanho do grupo g).
    grupos, tamanhos = _grupos_de_tamanhos_diferentes()
    tamanhos_vistos = []

    def espiao(subconjunto):
        rotulos, contagens = np.unique(np.asarray(subconjunto), return_counts=True)
        for rotulo, contagem in zip(rotulos, contagens):
            assert contagem % tamanhos[int(rotulo)] == 0
        tamanhos_vistos.append(len(subconjunto))
        return float(len(subconjunto))

    resultado = ic_de_metrica(grupos, espiao, n_reamostragens=200, grupos=grupos)
    assert len(set(tamanhos_vistos)) >= 2
    assert resultado.n == len(grupos)
    assert resultado.n_descartes == 0


def test_ic_de_metrica_replica_de_grupos_aceita_unidades_em_lista():
    grupos, _ = _grupos_de_tamanhos_diferentes()
    unidades = [{"g": int(g)} for g in grupos]

    def conta(subconjunto):
        assert isinstance(subconjunto, list)
        return float(len(subconjunto))

    resultado = ic_de_metrica(unidades, conta, n_reamostragens=100, grupos=grupos)
    assert resultado.n_descartes == 0


def test_ic_de_metrica_grupos_estratificado_exige_constancia():
    # O rótulo verdadeiro por imagem varia dentro do pseudo-paciente: não serve de
    # estrato. O estrato, com grupos, é a classe do grupo.
    grupos = np.array([0, 0, 1, 1, 2, 2])
    por_imagem = np.array([0, 1, 0, 0, 1, 1])
    with pytest.raises(ValueError, match="com grupos, o estrato é a classe do grupo"):
        ic_de_metrica(
            np.zeros(6), np.mean, n_reamostragens=10,
            grupos=grupos, estratificar_por=por_imagem,
        )


def test_ic_de_metrica_grupos_desalinhados_levanta():
    with pytest.raises(ValueError, match="6 e 4"):
        ic_de_metrica(np.zeros(6), np.mean, grupos=np.zeros(4))
    with pytest.raises(ValueError, match="estratificar_por"):
        ic_de_metrica(
            np.zeros(4), np.mean, grupos=np.array([0, 0, 1, 1]), estratificar_por=[0, 1]
        )


def _auc_de_grupos(n_grupos_por_classe: tuple[int, int], imagens_por_grupo: int = 3):
    """Unidades `[rótulo, escore]` de pseudo-pacientes, e o rótulo/estrato de cada grupo."""
    rng = np.random.default_rng(13)
    rotulos_dos_grupos = np.array([0] * n_grupos_por_classe[0] + [1] * n_grupos_por_classe[1])
    grupos = np.repeat(np.arange(rotulos_dos_grupos.size), imagens_por_grupo)
    rotulos = rotulos_dos_grupos[grupos]
    escores = np.clip(0.3 + 0.4 * rotulos + rng.normal(0.0, 0.25, size=rotulos.size), 0.0, 1.0)
    return np.column_stack([rotulos, escores]), grupos, rotulos


def _metrica_auc(subconjunto):
    return auc_binaria(subconjunto[:, 0].astype(int), subconjunto[:, 1])


def test_ic_de_metrica_grupos_auc_sem_descartes():
    # 27 grupos da classe 0 e 3 da classe 1: sem estratificar, ~4% das réplicas
    # perdem a classe 1 inteira e a AUC fica indefinida.
    unidades, grupos, rotulos = _auc_de_grupos((27, 3))

    sem = ic_de_metrica(unidades, _metrica_auc, n_reamostragens=500, grupos=grupos)
    com = ic_de_metrica(
        unidades, _metrica_auc, n_reamostragens=500, grupos=grupos, estratificar_por=rotulos
    )
    assert sem.n_descartes > 0
    assert com.n_descartes == 0
    assert com.inferior <= com.estimativa <= com.superior
    assert com.n == len(unidades)


def test_ic_de_metrica_grupos_descarta_pelo_mesmo_motivo_que_por_imagem():
    # Sem estratificar, a réplica sem nenhum grupo positivo levanta ValueError na
    # métrica: conta em `n_descartes`, o mesmo número que um sorteio refeito por fora.
    unidades, grupos, rotulos = _auc_de_grupos((27, 3))
    rotulo_do_grupo = np.array([0] * 27 + [1] * 3)
    rng = np.random.default_rng(SEMENTE_PADRAO)
    sorteio = rng.integers(0, 30, size=(N_REAMOSTRAGENS, 30))
    esperado = int((~(rotulo_do_grupo[sorteio] == 1).any(axis=1)).sum())
    assert esperado > 0

    def levanta_sem_positivo(subconjunto):
        if not np.asarray(subconjunto)[:, 0].any():
            raise ValueError("métrica indefinida sem positivo")
        return float(np.asarray(subconjunto)[:, 1].mean())

    resultado = ic_de_metrica(unidades, levanta_sem_positivo, grupos=grupos)
    assert resultado.n_descartes == esperado
    assert resultado.n_reamostragens == N_REAMOSTRAGENS


def test_n_grupos_omitido_quando_none():
    valores = _valores_variaveis(12)
    chaves_v1 = {
        "estimativa", "inferior", "superior", "n", "n_reamostragens",
        "semente", "metodo", "nivel_confianca", "n_descartes",
    }
    for resultado in (
        ic_percentil(valores, n_reamostragens=50),
        ic_percentil_pareado(valores, valores + 0.1, n_reamostragens=50),
        ic_de_razao(valores, valores + 1.0, n_reamostragens=50),
        ic_de_metrica(valores, np.mean, n_reamostragens=50),
        ic_de_metrica(valores, np.mean, n_reamostragens=50, estratificar_por=[0, 1] * 6),
    ):
        assert resultado.n_grupos is None
        assert "n_grupos" not in resultado.como_dicionario()
        assert set(resultado.como_dicionario()) == chaves_v1


def test_n_grupos_preenchido_nas_quatro_funcoes():
    valores = _valores_variaveis(12)
    grupos = np.repeat(np.arange(4), 3)  # 4 grupos de 3 imagens
    resultados = (
        ic_percentil(valores, n_reamostragens=50, grupos=grupos),
        ic_percentil_pareado(valores, valores + 0.1, n_reamostragens=50, grupos=grupos),
        ic_de_razao(valores, valores + 1.0, n_reamostragens=50, grupos=grupos),
        ic_de_metrica(valores, np.mean, n_reamostragens=50, grupos=grupos),
    )
    for resultado in resultados:
        assert resultado.n_grupos == 4
        assert resultado.como_dicionario()["n_grupos"] == 4
        assert resultado.n == 12  # `n` continua sendo o número de imagens
        assert set(resultado.como_dicionario()) == {
            "estimativa", "inferior", "superior", "n", "n_reamostragens",
            "semente", "metodo", "nivel_confianca", "n_descartes", "n_grupos",
        }


def test_n_grupos_conta_grupos_distintos_e_nao_rotulos_repetidos():
    valores = _valores_variaveis(10)
    grupos = np.array(["a", "b", "a", "c", "b", "a", "c", "d", "d", "a"])
    resultado = ic_percentil(valores, n_reamostragens=50, grupos=grupos)
    assert resultado.n_grupos == 4
