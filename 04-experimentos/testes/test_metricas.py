"""Testes das métricas puras da Trilha B (AVAL-01, D-38, D-43, D-44).

Este módulo é o contrato de NÚMERO com a Phase 5: a métrica que escolhe o
checkpoint no treino e a métrica que o artigo reporta têm de ser a mesma
chamada de função. Por isso os testes são de valores conhecidos, calculados à
mão — um teste que só comparasse a função consigo mesma não travaria nada.

Puros, em CPU, exceto `test_dice_amp_igual_a_fp32_para_lesao_minima`, marcado
`gpu`.
"""

from __future__ import annotations

import numpy as np
import pytest

from treinamento.metricas import (
    GRADE_LIMIARES_PADRAO,
    REGRA_DESEMPATE,
    ResultadoCalibracao,
    area_predita_px,
    calibrar_limiar,
    componentes_conexos,
    componentes_do_dice,
    dice_agregado,
    dice_binario,
    dice_medio_por_imagem,
    erro_de_area_mm2,
    taxa_falso_positivo,
)


def _mascara(shape, fatia):
    m = np.zeros(shape, dtype=np.uint8)
    m[fatia] = 1
    return m


def test_metricas_dice_por_imagem_valores_conhecidos():
    forma = (8, 8)
    # Sobreposição total.
    cheia = _mascara(forma, (slice(0, 4), slice(None)))
    assert dice_binario(cheia, cheia) == pytest.approx(1.0)

    # Disjuntas: interseção zero.
    outra = _mascara(forma, (slice(4, 8), slice(None)))
    assert dice_binario(cheia, outra) == pytest.approx(0.0)

    # Sobreposição parcial calculada à mão: predita 32 px, referência 32 px,
    # interseção 16 px -> 2*16 / (32+32) = 0,5.
    meia = _mascara(forma, (slice(2, 6), slice(None)))
    assert dice_binario(cheia, meia) == pytest.approx(0.5)


def test_dice_de_duas_vazias_devolve_o_valor_declarado():
    vazia = np.zeros((4, 4), dtype=np.uint8)
    lesao = _mascara((4, 4), (slice(0, 2), slice(None)))
    assert dice_binario(vazia, vazia) == pytest.approx(1.0)
    assert dice_binario(vazia, vazia, vazio_vazio=0.0) == pytest.approx(0.0)
    # Só uma vazia é erro total, não caso degenerado.
    assert dice_binario(vazia, lesao) == pytest.approx(0.0)
    assert dice_binario(lesao, vazia) == pytest.approx(0.0)


def test_dice_agregado_declara_o_caso_vazio_vazio_como_o_por_imagem():
    """WR-09: o agregado embutia `1.0` enquanto o por-imagem o declarava.

    Duas métricas publicadas lado a lado não podem usar convenções opostas
    para o mesmo caso degenerado. O default é o mesmo dos dois lados — esta
    mudança não move número nenhum já medido.
    """
    vazias = [np.zeros((4, 4), dtype=np.uint8)] * 3
    assert dice_agregado(vazias, vazias) == pytest.approx(1.0)
    assert dice_agregado(vazias, vazias) == pytest.approx(
        dice_medio_por_imagem(vazias, vazias)
    )
    assert dice_agregado(vazias, vazias, vazio_vazio=0.0) == pytest.approx(0.0)
    assert dice_agregado(vazias, vazias, vazio_vazio=0.0) == pytest.approx(
        dice_medio_por_imagem(vazias, vazias, vazio_vazio=0.0)
    )


def test_dice_nao_usa_o_epsilon_da_perda():
    """`EPSILON_DICE` é de `perdas.py`, da perda diferenciável.

    Usá-lo aqui introduziria um viés minúsculo e inexplicável no número do
    artigo: o Dice perfeito tem de ser exatamente 1,0, não 1,0 - 1e-6.
    """
    lesao = _mascara((4, 4), (slice(0, 2), slice(None)))
    assert dice_binario(lesao, lesao) == 1.0


def test_dice_medio_por_imagem_difere_do_agregado():
    """A divergência entre os dois é a razão de a calibração existir."""
    forma = (10, 10)
    grande_ref = _mascara(forma, (slice(0, 8), slice(None)))  # 80 px
    grande_pred = _mascara(forma, (slice(0, 8), slice(None)))  # acerto total
    pequena_ref = _mascara(forma, (slice(0, 1), slice(0, 4)))  # 4 px
    pequena_pred = np.zeros(forma, dtype=np.uint8)  # erro total

    medio = dice_medio_por_imagem(
        [grande_pred, pequena_pred], [grande_ref, pequena_ref]
    )
    agregado = dice_agregado([grande_pred, pequena_pred], [grande_ref, pequena_ref])
    # Média por imagem: (1,0 + 0,0) / 2 = 0,5.
    assert medio == pytest.approx(0.5)
    # Agregado: 2*80 / (80 + 84) — a lesão pequena quase não pesa.
    assert agregado == pytest.approx(160 / 164)
    assert medio != pytest.approx(agregado)


def test_componentes_do_dice_valores_conhecidos_e_uma_conta_so():
    """Numerador 2|P∩R| e denominador |P|+|R|, os mesmos que o Dice usa.

    É o que o IC do Dice agregado (Phase 5) reamostra: se viessem de outra
    conta, o IC cercaria um número diferente do que `dice_agregado` publica.
    """
    forma = (10, 10)
    ref = _mascara(forma, (slice(0, 4), slice(0, 5)))  # 20 px
    pred = _mascara(forma, (slice(2, 6), slice(0, 5)))  # 20 px, 10 em comum
    assert componentes_do_dice(pred, ref) == (20, 40)
    assert componentes_do_dice(np.zeros(forma), np.zeros(forma)) == (0, 0)
    numerador, denominador = componentes_do_dice(pred, ref)
    assert dice_binario(pred, ref) == numerador / denominador

    preditas = [pred, np.zeros(forma, dtype=np.uint8)]
    referencias = [ref, _mascara(forma, (slice(9, 10), slice(0, 3)))]
    pares = [componentes_do_dice(p, r) for p, r in zip(preditas, referencias)]
    assert dice_agregado(preditas, referencias) == (
        sum(n for n, _ in pares) / sum(d for _, d in pares)
    )
    with pytest.raises(ValueError, match="shape"):
        componentes_do_dice(np.zeros((2, 2)), np.zeros((3, 3)))


def test_taxa_falso_positivo_conta_imagens_com_ao_menos_um_pixel():
    forma = (6, 6)
    vazia = np.zeros(forma, dtype=np.uint8)
    um_pixel = _mascara(forma, (0, 0))
    varios = _mascara(forma, (slice(0, 3), slice(None)))
    # 2 de 4 imagens têm ao menos 1 px predito.
    assert taxa_falso_positivo([vazia, um_pixel, vazia, varios]) == pytest.approx(0.5)
    assert taxa_falso_positivo([vazia, vazia]) == pytest.approx(0.0)
    assert taxa_falso_positivo([]) == pytest.approx(0.0)


def test_falso_positivo_nao_aplica_limiar_de_tamanho():
    """1 px predito já é falso positivo.

    "≥ k pixels" seria a D-45 pela porta dos fundos, aplicada na contagem em
    vez de na máscara, e apagaria justamente a menor lesão da base (56 px).
    """
    um_pixel = _mascara((64, 64), (10, 10))
    assert area_predita_px(um_pixel) == 1
    assert taxa_falso_positivo([um_pixel]) == pytest.approx(1.0)


def test_componentes_conexos_descreve_sem_filtrar():
    forma = (10, 10)
    duas = np.zeros(forma, dtype=np.uint8)
    duas[0:2, 0:2] = 1
    duas[7:9, 7:9] = 1
    assert componentes_conexos(duas) == 2
    assert componentes_conexos(np.zeros(forma, dtype=np.uint8)) == 0
    # Continua descritivo: a área não muda por haver dois componentes.
    assert area_predita_px(duas) == 8


def test_erro_de_area_usa_o_espacamento_recebido():
    forma = (8, 8)
    predita = _mascara(forma, (slice(0, 2), slice(0, 2)))  # 4 px
    referencia = np.zeros(forma, dtype=np.uint8)
    # 1 px não é 1 mm²: a área física depende dos dois espaçamentos.
    erro_1mm = erro_de_area_mm2(
        predita, referencia, spacing_linha=1.0, spacing_coluna=1.0
    )
    erro_meio_mm = erro_de_area_mm2(
        predita, referencia, spacing_linha=0.5, spacing_coluna=0.5
    )
    assert erro_1mm == pytest.approx(4.0)
    assert erro_meio_mm == pytest.approx(1.0)
    assert erro_1mm != pytest.approx(erro_meio_mm)
    # Subestimar devolve erro negativo: o sinal é informação, não ruído.
    assert erro_de_area_mm2(
        referencia, predita, spacing_linha=1.0, spacing_coluna=1.0
    ) == pytest.approx(-4.0)


def test_grade_padrao_tem_91_pontos_de_005_a_095():
    assert len(GRADE_LIMIARES_PADRAO) == 91
    assert GRADE_LIMIARES_PADRAO[0] == pytest.approx(0.05)
    assert GRADE_LIMIARES_PADRAO[-1] == pytest.approx(0.95)
    assert isinstance(GRADE_LIMIARES_PADRAO, tuple)


def test_calibracao_devolve_a_curva_inteira():
    forma = (8, 8)
    referencia = _mascara(forma, (slice(0, 4), slice(None)))
    prob = np.where(referencia == 1, 0.8, 0.1).astype(np.float32)

    resultado = calibrar_limiar([prob], [referencia])
    assert isinstance(resultado, ResultadoCalibracao)
    assert len(resultado.grade) == len(GRADE_LIMIARES_PADRAO)
    assert len(resultado.dice_medio) == len(resultado.grade)
    assert len(resultado.dice_agregado) == len(resultado.grade)
    assert resultado.n_imagens_positivas == 1
    # Qualquer limiar em (0,1; 0,8] separa perfeitamente; o critério é o Dice
    # médio por imagem.
    assert resultado.criterio == "dice_medio_por_imagem"
    assert max(resultado.dice_medio) == pytest.approx(1.0)
    assert resultado.limiar <= 0.8


def test_calibracao_desempata_pelo_maior_limiar():
    """Sem regra explícita, `argmax` pegaria o primeiro e o resultado
    dependeria da ordem do array."""
    forma = (8, 8)
    referencia = _mascara(forma, (slice(0, 4), slice(None)))
    # Probabilidade saturada: 0,3 e 0,7 dão exatamente o mesmo Dice.
    prob = np.where(referencia == 1, 0.9, 0.0).astype(np.float32)
    resultado = calibrar_limiar([prob], [referencia], grade=(0.3, 0.5, 0.7))
    assert resultado.dice_medio == pytest.approx((1.0, 1.0, 1.0))
    assert resultado.limiar == pytest.approx(0.7)
    assert resultado.regra_desempate == REGRA_DESEMPATE == "maior limiar"


def test_calibracao_registra_as_negativas_sem_deixar_que_decidam():
    """As negativas entram na curva como diagnóstico, não no critério.

    Se a taxa de FP participasse do critério, o limiar ótimo migraria para 0,95
    em qualquer base desbalanceada — predizer nada tem FP zero.
    """
    forma = (8, 8)
    referencia = _mascara(forma, (slice(0, 4), slice(None)))
    prob = np.where(referencia == 1, 0.8, 0.1).astype(np.float32)
    negativa = np.full(forma, 0.4, dtype=np.float32)

    resultado = calibrar_limiar(
        [prob], [referencia], prob_negativas=[negativa], grade=(0.2, 0.6)
    )
    # Em 0,2 a negativa inteira vira falso positivo; em 0,6 ela some.
    assert resultado.taxa_fp_negativas == pytest.approx((1.0, 0.0))
    assert resultado.area_media_predita_px_negativas == pytest.approx((64.0, 0.0))
    # Mesmo assim o limiar escolhido é o do melhor Dice, não o de FP zero:
    # ambos separam a positiva, então vence o desempate pelo maior.
    assert resultado.limiar == pytest.approx(0.6)


def test_resultado_da_calibracao_serializa_em_json_puro():
    import json

    forma = (8, 8)
    referencia = _mascara(forma, (slice(0, 4), slice(None)))
    prob = np.where(referencia == 1, 0.8, 0.1).astype(np.float32)
    dicionario = calibrar_limiar([prob], [referencia]).como_dicionario()
    # `json.dumps` sem `default=`: qualquer np.float32 sobrevivente quebra aqui.
    recarregado = json.loads(json.dumps(dicionario))
    assert recarregado["regra_desempate"] == REGRA_DESEMPATE
    assert len(recarregado["grade"]) == len(GRADE_LIMIARES_PADRAO)


def test_calibracao_exige_o_mesmo_numero_de_preditas_e_referencias():
    forma = (4, 4)
    prob = np.zeros(forma, dtype=np.float32)
    with pytest.raises(ValueError) as erro:
        calibrar_limiar([prob, prob], [np.zeros(forma, dtype=np.uint8)])
    assert "recebido 2 e 1" in str(erro.value)


@pytest.mark.gpu
def test_dice_amp_igual_a_fp32_para_lesao_minima():
    """Trava uma MEDIÇÃO da política do autocast, não corrige um problema.

    `softmax` e `cross_entropy` estão na lista fp32 do autocast do PyTorch: é
    por isso que `PerdaCombinada` NÃO precisa de alteração nem de ser chamada
    fora do autocast. Envolvê-la em `autocast(enabled=False)` seria código
    defensivo contra algo que a biblioteca já resolve, e esconderia a razão.

    Se uma versão futura do torch mudar essa política, é aqui que o projeto
    fica sabendo — em vez de o Dice da menor lesão da base degradar em
    silêncio, que é o modo de falha caro.
    """
    import torch
    import torch.nn.functional as F

    from treinamento.perdas import PerdaCombinada

    torch.manual_seed(42)
    # Menor lesão da base: 56 px. É o caso em que uma degradação numérica
    # apareceria primeiro, porque o termo Dice é dominado por poucos pixels.
    alvo = torch.zeros(1, 64, 64, dtype=torch.long, device="cuda")
    alvo.view(1, -1)[:, :56] = 1
    logits = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float32)

    perda = PerdaCombinada()
    referencia = perda(logits, alvo)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        assert F.softmax(logits, dim=1).dtype == torch.float32
        sob_amp = perda(logits, alvo)

    assert sob_amp.item() == pytest.approx(referencia.item(), abs=1e-5)
