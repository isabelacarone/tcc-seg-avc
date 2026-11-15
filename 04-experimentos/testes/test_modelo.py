"""Testes da U-Net de referência da Trilha B (D-31, D-33, D-34).

Testes puros, em CPU: a arquitetura é a mesma em CPU e em GPU, e um teste que
exigisse CUDA não poderia rodar na verificação da suíte.

O que estes testes travam não é "a rede funciona" — é o **contrato**: o shape
de saída que `PerdaCombinada` já exige (logits crus, (N, 2, H, W)), a contagem
de parâmetros que foi MEDIDA nesta máquina junto com o pico de VRAM, e o ciclo
`descrever_arquitetura` → `construir_modelo` de que a Phase 5 depende para
reconstruir o modelo só a partir do checkpoint.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from treinamento.modelo import (
    CANAIS_POR_NIVEL,
    N_NIVEIS,
    UNet,
    construir_modelo,
    descrever_arquitetura,
)
from treinamento.perdas import PerdaCombinada

# Contagem medida na RTX 2060 junto com o pico de 1,92 GiB (03-RESEARCH §8).
# A tolerância é de 0,5%: existe para absorver uma eventual diferença de
# contagem de parâmetros afins, não uma mudança de profundidade ou de canais —
# qualquer uma dessas move a contagem em milhões.
N_PARAMETROS_MEDIDO = 20_612_450
TOLERANCIA_PARAMETROS = 0.005


def test_modelo_preserva_o_shape_espacial_em_512():
    modelo = UNet()
    with torch.no_grad():
        saida = modelo(torch.zeros(1, 2, 512, 512))
    assert saida.shape == (1, 2, 512, 512)


def test_modelo_roda_em_64_sem_ramificacao_de_codigo():
    """O smoke test da D-46 usa 64×64 e precisa exercitar ESTE caminho."""
    modelo = UNet()
    with torch.no_grad():
        saida = modelo(torch.zeros(2, 2, 64, 64))
    assert saida.shape == (2, 2, 64, 64)


def test_modelo_tem_a_contagem_de_parametros_medida():
    n = sum(p.numel() for p in UNet().parameters())
    assert n == pytest.approx(
        N_PARAMETROS_MEDIDO, rel=TOLERANCIA_PARAMETROS
    ), f"a arquitetura mudou: {n} parâmetros contra {N_PARAMETROS_MEDIDO} medidos"


def test_modelo_devolve_logits_crus_que_a_perda_aceita():
    """Saída sem ativação: é o contrato declarado por `perdas.PerdaCombinada`."""
    modelo = UNet()
    with torch.no_grad():
        logits = modelo(torch.randn(2, 2, 64, 64))
    # Logits crus têm valores negativos e positivos; uma softmax/sigmoid
    # aplicada por engano prenderia tudo em [0, 1].
    assert logits.min().item() < 0.0
    perda = PerdaCombinada()(logits, torch.zeros(2, 64, 64, dtype=torch.long))
    assert torch.isfinite(perda)


def test_convolucoes_3x3_nao_tem_bias_e_a_saida_1x1_tem():
    modelo = UNet()
    for nome, modulo in modelo.named_modules():
        if isinstance(modulo, nn.Conv2d) and modulo.kernel_size == (3, 3):
            assert modulo.bias is None, f"{nome} tem bias antes de uma norma"
    saida = [
        m
        for m in modelo.modules()
        if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1)
    ]
    assert len(saida) == 1
    assert saida[0].bias is not None


def test_normas_sao_instance_norm_afim_sem_estatistica_global():
    modelo = UNet()
    normas = [m for m in modelo.modules() if isinstance(m, nn.InstanceNorm2d)]
    assert normas, "nenhuma InstanceNorm2d no modelo"
    for norma in normas:
        assert norma.affine is True
        assert norma.track_running_stats is False


@pytest.mark.parametrize(
    ("shape", "trecho"),
    [
        ((1, 3, 64, 64), "recebido (1, 3, 64, 64)"),
        ((1, 2, 60, 64), "recebido (1, 2, 60, 64)"),
        ((1, 2, 64, 100), "recebido (1, 2, 64, 100)"),
    ],
)
def test_entrada_invalida_levanta_value_error_citando_o_shape(shape, trecho):
    modelo = UNet()
    with pytest.raises(ValueError) as erro:
        modelo(torch.zeros(*shape))
    assert trecho in str(erro.value)


def test_descrever_arquitetura_so_tem_tipos_primitivos():
    """É o que permite carregar o checkpoint com `weights_only=True`."""
    arquitetura = descrever_arquitetura(UNet())
    assert arquitetura["canais_entrada"] == 2
    assert arquitetura["n_classes"] == 2
    assert arquitetura["canais_por_nivel"] == list(CANAIS_POR_NIVEL)
    assert arquitetura["norma"] == "instance_affine"
    assert arquitetura["upsampling"] == "transposta"
    for valor in arquitetura.values():
        assert isinstance(valor, (int, str, list))
        if isinstance(valor, list):
            assert all(isinstance(item, int) for item in valor)


def test_ciclo_descrever_construir_reproduz_o_state_dict():
    original = UNet(canais_entrada=2, n_classes=2)
    reconstruido = construir_modelo(descrever_arquitetura(original))
    assert isinstance(reconstruido, UNet)
    esperado = {k: tuple(v.shape) for k, v in original.state_dict().items()}
    obtido = {k: tuple(v.shape) for k, v in reconstruido.state_dict().items()}
    assert obtido == esperado
    # O teste de verdade: os pesos entram sem `strict=False`.
    reconstruido.load_state_dict(original.state_dict())


def test_arquitetura_alternativa_atravessa_o_ciclo():
    """A rede rasa do smoke test também tem de ser reconstruível."""
    raso = UNet(canais_entrada=1, n_classes=2, canais_por_nivel=(8, 16))
    arquitetura = descrever_arquitetura(raso)
    assert arquitetura["canais_por_nivel"] == [8, 16]
    reconstruido = construir_modelo(arquitetura)
    reconstruido.load_state_dict(raso.state_dict())
    with torch.no_grad():
        # Dois níveis = dois max-pools: o divisor cai para 4, não é 32 fixo.
        assert reconstruido(torch.zeros(1, 1, 8, 8)).shape == (1, 2, 8, 8)


def test_n_niveis_concorda_com_canais_por_nivel():
    assert N_NIVEIS == len(CANAIS_POR_NIVEL)
    assert CANAIS_POR_NIVEL == (32, 64, 128, 256, 512)
