"""Smoke de CPU do treino da Trilha A (D-46): uma época fim a fim, sem GPU e sem a base.

Pelo ponto de entrada real (`execucao_classificacao.principal`), sobre o cache
sintético de classificação, com pesos aleatórios (`classificacao.pesos=null`)
para não baixar nada. `n_workers=0` pelo mesmo motivo de `test_smoke_cpu.py`.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta

import pytest
import torch
import yaml

from testes.test_modelo_classificacao import gravar_yaml_classificacao
from treinamento.execucao_classificacao import principal
from treinamento.laco_classificacao import (
    ARQUIVO_CALIBRACAO,
    ARQUIVO_MELHOR,
    ARQUIVO_ULTIMO,
    deve_parar_por_auc,
    exigir_limiar_coerente,
    predizer_classes,
)
from treinamento.registro import ARQUIVO_CONFIGURACAO_EFETIVA, ARTEFATOS_D13
from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def sementes_fixadas():
    fixar_sementes(SEMENTE_PROTOCOLO)


def _rodar(cache, tmp_path, tarefa, n_classes, *extras):
    caminho_yaml = gravar_yaml_classificacao(tmp_path, tarefa, n_classes)
    argumentos = ["--config", str(caminho_yaml)]
    for override in (
        f"saida.raiz={cache.raiz_saida}",
        f"preprocessamento.versao_cache={cache.versao}",
        f"preprocessamento.caminho_split_interno={cache.caminho_csv}",
        "treino.epocas=1",
        "treino.device=cpu",
        "treino.usar_amp=false",
        "treino.n_workers=0",
        "treino.batch_size=3",
        *extras,
    ):
        argumentos.extend(("--set", override))
    assert principal(argumentos) == 0
    candidatos = sorted(cache.raiz_saida.glob(f"resnet50-{tarefa}-teste-*"))
    assert len(candidatos) == 1, candidatos
    return candidatos[0]


@pytest.fixture
def execucao_binaria(cache_sintetico_classificacao, tmp_path):
    return _rodar(cache_sintetico_classificacao, tmp_path, "binaria", 2)


def test_smoke_cpu_uma_epoca(execucao_binaria):
    assert (execucao_binaria / ARQUIVO_MELHOR).is_file()
    assert (execucao_binaria / ARQUIVO_ULTIMO).is_file()
    with (execucao_binaria / "metricas.csv").open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    assert [linha["epoca"] for linha in linhas] == ["1"]
    assert 0.0 <= float(linhas[0]["auc_validacao"]) <= 1.0
    assert linhas[0]["grupos_ativos"] == "fc"


def test_artefatos_de_proveniencia_gravados(execucao_binaria):
    for nome in ARTEFATOS_D13:
        assert (execucao_binaria / nome).is_file(), nome


def test_configuracao_efetiva_gravada(execucao_binaria):
    efetiva = yaml.safe_load(
        (execucao_binaria / ARQUIVO_CONFIGURACAO_EFETIVA).read_text(encoding="utf-8")
    )
    assert efetiva["classificacao"]["tarefa"] == "binaria"
    assert efetiva["treino"]["device"] == "cpu"
    assert efetiva["janela"]["terceira"] == {"centro": 100, "largura": 50}


def test_parada_por_auc_nao_por_dice():
    assert not deve_parar_por_auc([0.6, 0.7, 0.69], 2)
    assert deve_parar_por_auc([0.6, 0.7, 0.69, 0.7], 2)
    assert not deve_parar_por_auc([], 3)


def test_limiar_calibrado_so_nas_tarefas_de_duas_classes(execucao_binaria):
    ckpt = torch.load(execucao_binaria / ARQUIVO_MELHOR, weights_only=True)
    assert ckpt["n_classes"] == 2 and ckpt["tarefa"] == "binaria"
    assert 0.0 < float(ckpt["limiar"]) < 1.0
    calibracao = json.loads((execucao_binaria / ARQUIVO_CALIBRACAO).read_text(encoding="utf-8"))
    assert calibracao["limiar"] == pytest.approx(ckpt["limiar"])
    assert exigir_limiar_coerente(ckpt) == pytest.approx(ckpt["limiar"])
    with pytest.raises(ValueError, match=r"sem limiar"):
        exigir_limiar_coerente({**ckpt, "limiar": None})
    with pytest.raises(ValueError, match=r"exige limiar"):
        predizer_classes(torch.tensor([[0.3, 0.7]]).numpy(), limiar=None)


def _calibracao(diretorio):
    return json.loads((diretorio / ARQUIVO_CALIBRACAO).read_text(encoding="utf-8"))


def _acuracia_do_csv_na_melhor_epoca(diretorio, epoca):
    with (diretorio / "metricas.csv").open(encoding="utf-8", newline="") as fh:
        (linha,) = [l for l in csv.DictReader(fh) if int(l["epoca"]) == epoca]
    return float(linha["acuracia_validacao"])


def test_calibracao_declara_split_e_precisao(execucao_binaria):
    # A avaliação no teste precisa reproduzir a precisão da calibração: o ótimo de
    # Youden muda entre AMP e FP32 quando a curva é um platô (conferência de 2026-11-30).
    calibracao = _calibracao(execucao_binaria)
    assert calibracao["split"] == "validacao"
    assert calibracao["amp"] is False and calibracao["device"] == "cpu"
    ckpt = torch.load(execucao_binaria / ARQUIVO_MELHOR, weights_only=True)
    assert ckpt["split_calibracao"] == "validacao"
    assert ckpt["amp_calibracao"] is False and ckpt["device_calibracao"] == "cpu"


def test_calibracao_registra_as_duas_acuracias(execucao_binaria):
    # `acuracia_validacao` do CSV é por argmax; a do limiar calibrado é outra regra.
    calibracao = _calibracao(execucao_binaria)
    ckpt = torch.load(execucao_binaria / ARQUIVO_MELHOR, weights_only=True)
    assert calibracao["acuracia_argmax"] == pytest.approx(
        _acuracia_do_csv_na_melhor_epoca(execucao_binaria, ckpt["epoca"])
    )
    assert 0.0 <= calibracao["acuracia_no_limiar"] <= 1.0


def test_ternaria_nao_tem_limiar(cache_sintetico_classificacao, tmp_path):
    diretorio = _rodar(cache_sintetico_classificacao, tmp_path, "ternaria", 3)
    ckpt = torch.load(diretorio / ARQUIVO_MELHOR, weights_only=True)
    assert ckpt["limiar"] is None and ckpt["n_classes"] == 3
    assert exigir_limiar_coerente(ckpt) is None
    with pytest.raises(ValueError, match=r"argmax"):
        exigir_limiar_coerente({**ckpt, "limiar": 0.5})
    calibracao = _calibracao(diretorio)
    assert calibracao["decisao"] == "argmax" and calibracao["split"] == "validacao"
    assert calibracao["amp"] is False and calibracao["device"] == "cpu"
    assert "acuracia_no_limiar" not in calibracao
    assert calibracao["acuracia_argmax"] == pytest.approx(
        _acuracia_do_csv_na_melhor_epoca(diretorio, ckpt["epoca"])
    )


def test_subtipo_treina_sem_normal(cache_sintetico_classificacao, tmp_path):
    diretorio = _rodar(
        cache_sintetico_classificacao, tmp_path, "subtipo", 2, "classificacao.pesos_classe=null"
    )
    ckpt = torch.load(diretorio / ARQUIVO_MELHOR, weights_only=True)
    assert ckpt["nomes_classes"] == ["Ischemia", "Bleeding"]
    assert ckpt["configuracao"]["classificacao"]["pesos_classe"] is None


def test_prazo_vencido_para_antes_da_segunda_epoca(cache_sintetico_classificacao, tmp_path):
    prazo = (datetime.now() + timedelta(seconds=1)).isoformat(timespec="seconds")
    caminho_yaml = gravar_yaml_classificacao(tmp_path, "binaria", 2)
    cache = cache_sintetico_classificacao
    argumentos = ["--config", str(caminho_yaml), "--prazo", prazo]
    for override in (
        f"saida.raiz={cache.raiz_saida}",
        f"preprocessamento.versao_cache={cache.versao}",
        f"preprocessamento.caminho_split_interno={cache.caminho_csv}",
        "treino.epocas=3", "treino.device=cpu", "treino.usar_amp=false",
        "treino.n_workers=0", "treino.batch_size=3",
    ):
        argumentos.extend(("--set", override))
    assert principal(argumentos) == 0
    (diretorio,) = cache.raiz_saida.glob("resnet50-binaria-teste-*")
    with (diretorio / "metricas.csv").open(encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 1
    assert torch.load(diretorio / ARQUIVO_MELHOR, weights_only=True)["limiar"] is not None


def test_split_de_teste_e_recusado(tmp_path):
    caminho_yaml = gravar_yaml_classificacao(tmp_path)
    with pytest.raises(SystemExit):
        principal(["--config", str(caminho_yaml), "--split", "teste"])
