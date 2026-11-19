"""Testes da ResNet-50 da Trilha A (D-62, D-64). CPU, pesos aleatórios, sem base."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from treinamento.configuracao import (
    ConfiguracaoDescongelamento,
    carregar_configuracao,
    carregar_yaml,
)
from treinamento.modelo_classificacao import (
    DESVIO_IMAGENET,
    GRUPOS_RESNET50,
    MEDIA_IMAGENET,
    aplicar_descongelamento,
    construir_otimizador,
    construir_resnet50,
    grupos_de_parametros,
    normalizar_imagenet,
    preparar_epoca,
)

PASTA = Path(__file__).resolve().parents[1]
YAML_UNET = PASTA / "configuracoes" / "unet-base.yaml"
MODULO = PASTA / "treinamento" / "modelo_classificacao.py"

TAXAS = {"conv1": 1e-5, "layer1": 1e-5, "layer2": 1e-5, "layer3": 3e-5, "layer4": 1e-4, "fc": 1e-3}
CRONOGRAMA = [
    ConfiguracaoDescongelamento(epoca=0, grupos=["fc"]),
    ConfiguracaoDescongelamento(epoca=3, grupos=["layer4"]),
    ConfiguracaoDescongelamento(epoca=6, grupos=["layer3"]),
]


def bloco_classificacao(tarefa: str = "binaria", n_classes: int = 2) -> dict:
    bloco = {
        "tarefa": tarefa,
        "pesos": None,
        "n_classes": n_classes,
        "congelar_bn": True,
        "descongelamento": [
            {"epoca": 0, "grupos": ["fc"]},
            {"epoca": 3, "grupos": ["layer4"]},
        ],
        "taxas_por_grupo": dict(TAXAS),
        "pesos_classe": "inversa",
        "normalizacao_media": list(MEDIA_IMAGENET),
        "normalizacao_desvio": list(DESVIO_IMAGENET),
    }
    if tarefa != "ternaria":
        bloco["grade_limiares"] = {"inicio": 0.05, "fim": 0.95, "passo": 0.01}
    return bloco


def gravar_yaml_classificacao(tmp_path, tarefa="binaria", n_classes=2) -> Path:
    dados = carregar_yaml(YAML_UNET)
    dados["nome_experimento"] = f"resnet50-{tarefa}-teste"
    dados["modelo"] = {"arquitetura": "resnet50", "canais_entrada": 3, "n_classes": n_classes}
    dados["janela"]["terceira"] = {"centro": 100, "largura": 50}
    dados["classificacao"] = bloco_classificacao(tarefa, n_classes)
    caminho = tmp_path / f"resnet50-{tarefa}.yaml"
    caminho.write_text(yaml.safe_dump(dados, sort_keys=False), encoding="utf-8")
    return caminho


@pytest.fixture(scope="module")
def modelo2():
    torch.manual_seed(0)
    return construir_resnet50(2, None)


def _treinaveis(modelo) -> set[str]:
    return {nome for nome, p in modelo.named_parameters() if p.requires_grad}


def _nomes_dos_grupos(modelo, grupos) -> set[str]:
    ids = {id(p) for g in grupos for p in grupos_de_parametros(modelo)[g]}
    return {nome for nome, p in modelo.named_parameters() if id(p) in ids}


@pytest.mark.parametrize("n_classes", [2, 3])
def test_logits_tem_forma_esperada(n_classes):
    modelo = construir_resnet50(n_classes, None).eval()
    with torch.no_grad():
        saida = modelo(torch.zeros(2, 3, 512, 512))
    assert saida.shape == (2, n_classes)


def test_cabeca_trocada(modelo2):
    assert modelo2.fc.out_features == 2
    assert modelo2.fc.in_features == 2048


def test_todo_parametro_tem_grupo(modelo2):
    grupos = grupos_de_parametros(modelo2)
    assert tuple(grupos) == GRUPOS_RESNET50
    assert sum(len(v) for v in grupos.values()) == len(list(modelo2.parameters()))


def test_descongelamento_libera_exatamente_os_grupos(modelo2):
    assert aplicar_descongelamento(modelo2, 0, CRONOGRAMA) == {"fc"}
    assert _treinaveis(modelo2) == _nomes_dos_grupos(modelo2, ["fc"])
    assert aplicar_descongelamento(modelo2, 5, CRONOGRAMA) == {"fc", "layer4"}
    assert _treinaveis(modelo2) == _nomes_dos_grupos(modelo2, ["fc", "layer4"])


def test_descongelamento_nao_reconstroi_o_otimizador(modelo2):
    otimizador = construir_otimizador(modelo2, TAXAS)
    antes = (id(otimizador), len(otimizador.param_groups))
    aplicar_descongelamento(modelo2, 0, CRONOGRAMA)
    aplicar_descongelamento(modelo2, 7, CRONOGRAMA)
    assert (id(otimizador), len(otimizador.param_groups)) == antes
    assert len(otimizador.param_groups) == len(GRUPOS_RESNET50)
    assert [g["lr"] for g in otimizador.param_groups] == [TAXAS[g] for g in GRUPOS_RESNET50]


def test_otimizador_exige_todos_os_grupos(modelo2):
    with pytest.raises(ValueError, match=r"faltando \['fc'\]"):
        construir_otimizador(modelo2, {k: v for k, v in TAXAS.items() if k != "fc"})


@pytest.mark.parametrize("congelar_bn", [True, False])
def test_bn_congelada_fica_em_eval(modelo2, congelar_bn):
    ativos = aplicar_descongelamento(modelo2, 0, CRONOGRAMA)
    preparar_epoca(modelo2, ativos, congelar_bn=congelar_bn)
    bns_congeladas = [
        m for nome, m in modelo2.named_modules()
        if isinstance(m, nn.BatchNorm2d) and nome.startswith(("bn1", "layer"))
    ]
    assert bns_congeladas
    assert all(m.training is (not congelar_bn) for m in bns_congeladas)


def test_bn_do_grupo_ativo_treina(modelo2):
    ativos = aplicar_descongelamento(modelo2, 5, CRONOGRAMA)
    preparar_epoca(modelo2, ativos, congelar_bn=True)
    assert all(
        m.training for nome, m in modelo2.named_modules()
        if isinstance(m, nn.BatchNorm2d) and nome.startswith("layer4")
    )
    assert not modelo2.bn1.training


def test_normalizacao_imagenet_espelha_a_constante(tmp_path):
    canais = np.ones((3, 4, 4), dtype=np.float32) * 0.5
    saida = normalizar_imagenet(canais)
    for c in range(3):
        assert saida[c, 0, 0] == pytest.approx((0.5 - MEDIA_IMAGENET[c]) / DESVIO_IMAGENET[c])
    config = carregar_configuracao(gravar_yaml_classificacao(tmp_path))
    assert config.classificacao.normalizacao_media == MEDIA_IMAGENET
    assert config.classificacao.normalizacao_desvio == DESVIO_IMAGENET


def test_normalizacao_recusa_dois_canais():
    with pytest.raises(ValueError, match=r"\(2, 4, 4\)"):
        normalizar_imagenet(np.zeros((2, 4, 4), dtype=np.float32))


def test_transforms_do_enum_nao_e_usado():
    arvore = ast.parse(MODULO.read_text(encoding="utf-8"))
    chamadas = [
        no for no in ast.walk(arvore)
        if isinstance(no, ast.Call)
        and isinstance(no.func, ast.Attribute)
        and no.func.attr == "transforms"
    ]
    assert chamadas == [], "`.transforms()` reduziria 512 para 224 em silêncio"


def test_grupo_desconhecido_e_erro(modelo2):
    cronograma = [ConfiguracaoDescongelamento(epoca=0, grupos=["layer9"])]
    with pytest.raises(ValueError, match=r"layer9"):
        aplicar_descongelamento(modelo2, 0, cronograma)


def test_cronograma_vem_tipado_de_um_yaml_real(tmp_path):
    config = carregar_configuracao(gravar_yaml_classificacao(tmp_path))
    item = config.classificacao.descongelamento[0]
    assert isinstance(item, ConfiguracaoDescongelamento)
    assert type(item.epoca) is int
    assert config.janela.terceira.centro == 100


def test_aplicar_descongelamento_aceita_o_cronograma_do_yaml(tmp_path, modelo2):
    config = carregar_configuracao(gravar_yaml_classificacao(tmp_path))
    ativos = aplicar_descongelamento(modelo2, 4, config.classificacao.descongelamento)
    assert ativos == {"fc", "layer4"}


def test_override_atravessa_o_bloco_opcional(tmp_path):
    config = carregar_configuracao(
        gravar_yaml_classificacao(tmp_path), ["classificacao.congelar_bn=false"]
    )
    assert config.classificacao.congelar_bn is False


def test_ternaria_recusa_grade_de_limiares(tmp_path):
    caminho = gravar_yaml_classificacao(tmp_path, "ternaria", 3)
    dados = carregar_yaml(caminho)
    dados["classificacao"]["grade_limiares"] = {"inicio": 0.05, "fim": 0.95, "passo": 0.01}
    caminho.write_text(yaml.safe_dump(dados), encoding="utf-8")
    with pytest.raises(ValueError, match=r"ternaria"):
        carregar_configuracao(caminho)


def test_unet_base_sem_classificacao():
    assert carregar_configuracao(YAML_UNET).classificacao is None
