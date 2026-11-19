"""Os três YAMLs da Trilha A carregam, têm 3 canais e concordam no que é protocolo."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from treinamento.configuracao import ConfiguracaoExperimento, Janela, carregar_configuracao
from treinamento.imagem import montar_canais
from treinamento.modelo_classificacao import DESVIO_IMAGENET, MEDIA_IMAGENET

PASTA = Path(__file__).resolve().parents[1]
CONFIGURACOES = PASTA / "configuracoes"
MEDICAO_VRAM = PASTA / "medicoes" / "vram_resnet50_512.md"
TAREFAS = {"binaria": 2, "ternaria": 3, "subtipo": 2}


@pytest.fixture(scope="module")
def configs() -> dict[str, ConfiguracaoExperimento]:
    return {
        tarefa: carregar_configuracao(CONFIGURACOES / f"resnet50-{tarefa}.yaml")
        for tarefa in TAREFAS
    }


def test_os_tres_yamls_carregam(configs):
    for config in configs.values():
        assert isinstance(config, ConfiguracaoExperimento)
        assert config.classificacao is not None


def test_tres_canais_em_todos(configs):
    hu = np.linspace(-100, 200, 16, dtype=np.float32).reshape(4, 4)
    for config in configs.values():
        assert isinstance(config.janela.terceira, Janela)
        assert config.modelo.canais_entrada == 3
        assert montar_canais(hu, config.janela).shape[0] == 3


def test_terceira_janela_identica_nos_tres(configs):
    terceiras = {config.janela.terceira for config in configs.values()}
    # D-65A: stroke window de Lev et al. 1999.
    assert terceiras == {Janela(centro=32, largura=8)}


def test_n_classes_por_tarefa(configs):
    for tarefa, n_classes in TAREFAS.items():
        assert configs[tarefa].classificacao.tarefa == tarefa
        assert configs[tarefa].classificacao.n_classes == n_classes
        assert configs[tarefa].modelo.n_classes == n_classes


def test_subtipo_sem_ponderacao(configs):
    assert configs["subtipo"].classificacao.pesos_classe is None
    assert "pesos_classe: null" in (CONFIGURACOES / "resnet50-subtipo.yaml").read_text(encoding="utf-8")
    assert configs["binaria"].classificacao.pesos_classe == "inversa"
    assert configs["ternaria"].classificacao.pesos_classe == "inversa"


def test_limiar_so_nas_tarefas_de_duas_classes(configs):
    assert configs["ternaria"].classificacao.grade_limiares is None
    assert configs["binaria"].classificacao.grade_limiares is not None
    assert configs["subtipo"].classificacao.grade_limiares is not None


def test_batch_size_bate_com_a_medicao(configs):
    tabela = MEDICAO_VRAM.read_text(encoding="utf-8")
    aprovados = {
        int(m.group(1)) for m in re.finditer(r"^\| (\d+) \| \d+ \| \d+ \| cabe \|$", tabela, re.M)
    }
    assert aprovados
    tamanhos = {config.treino.batch_size for config in configs.values()}
    assert len(tamanhos) == 1
    assert tamanhos <= aprovados


def test_normalizacao_espelha_a_constante(configs):
    for config in configs.values():
        assert config.classificacao.normalizacao_media == MEDIA_IMAGENET
        assert config.classificacao.normalizacao_desvio == DESVIO_IMAGENET


def test_protocolo_comum_identico(configs):
    base = configs["binaria"]
    for config in configs.values():
        assert config.preprocessamento == base.preprocessamento
        assert config.janela == base.janela
        assert config.treino == base.treino
        assert config.classificacao.descongelamento == base.classificacao.descongelamento
        assert config.classificacao.taxas_por_grupo == base.classificacao.taxas_por_grupo


def test_unet_base_intacto():
    config = carregar_configuracao(CONFIGURACOES / "unet-base.yaml")
    assert config.classificacao is None and config.janela.terceira is None
    assert montar_canais(np.zeros((4, 4), dtype=np.float32), config.janela).shape[0] == 2
