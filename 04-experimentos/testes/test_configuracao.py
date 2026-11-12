"""Testes de `treinamento.configuracao` (D-11, D-12, D-17; REPRO-03).

Sem GPU e sem a base real: só `tmp_path` e `monkeypatch`. O YAML de referência
do repositório é carregado de verdade, porque um schema que divergisse do
artefato citável seria o pior modo de falha possível deste módulo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from treinamento.configuracao import (
    VAR_AMBIENTE_RAIZ_SAIDA,
    ConfiguracaoDados,
    ConfiguracaoExperimento,
    ConfiguracaoPreprocessamento,
    aplicar_overrides,
    carregar_configuracao,
    carregar_yaml,
    construir_configuracao,
    resolver_diretorio_execucao,
    resolver_raiz_saida,
)
from treinamento.geometria import LADO_ALVO
from treinamento.imagem import HU_MAXIMO, HU_MINIMO
from treinamento.mascaras import LIMIAR_DIFERENCA

YAML_REFERENCIA = (
    Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
)


@pytest.fixture
def sem_variavel_de_raiz(monkeypatch):
    monkeypatch.delenv(VAR_AMBIENTE_RAIZ_SAIDA, raising=False)


def test_carrega_yaml_de_referencia():
    config = carregar_configuracao(YAML_REFERENCIA)
    assert isinstance(config, ConfiguracaoExperimento)
    assert config.nome_experimento == "unet-base"
    assert config.semente == 42
    assert config.treino.batch_size == 4
    assert config.treino.usar_amp is True
    assert config.modelo.n_classes == 2
    # Teste congelado: a chave não existe nem pode ser criada por override.
    assert not hasattr(config.dados, "split_teste")


def test_batch_size_invalido_cita_valor():
    with pytest.raises(ValueError, match=r"recebido -1"):
        carregar_configuracao(YAML_REFERENCIA, overrides=["treino.batch_size=-1"])


def test_override_preserva_tipo():
    dados = aplicar_overrides(
        carregar_yaml(YAML_REFERENCIA),
        ["treino.usar_amp=false", "treino.batch_size=2", "treino.peso_hemorragia=14.3"],
    )
    assert dados["treino"]["usar_amp"] is False
    assert dados["treino"]["batch_size"] == 2
    assert isinstance(dados["treino"]["batch_size"], int)
    assert dados["treino"]["peso_hemorragia"] == pytest.approx(14.3)

    config = construir_configuracao(dados)
    assert config.treino.usar_amp is False
    assert config.treino.batch_size == 2


def test_override_de_chave_inexistente_falha():
    dados = carregar_yaml(YAML_REFERENCIA)
    with pytest.raises(ValueError, match=r"não existe na configuração"):
        aplicar_overrides(dados, ["treino.bach_size=4"])
    with pytest.raises(ValueError, match=r"não existe na configuração"):
        aplicar_overrides(dados, ["dados.split_teste=qualquer.csv"])
    # Nada foi criado no dicionário original.
    assert "split_teste" not in dados["dados"]


def test_raiz_saida_ausente_falha(sem_variavel_de_raiz):
    with pytest.raises(ValueError, match=VAR_AMBIENTE_RAIZ_SAIDA):
        resolver_raiz_saida(None)


def test_raiz_saida_dentro_do_onedrive_falha(sem_variavel_de_raiz, tmp_path):
    caminho = tmp_path / "OneDrive" / "Desktop" / "tcc-runs"
    with pytest.raises(ValueError, match=r"OneDrive"):
        resolver_raiz_saida(str(caminho))
    assert not caminho.exists()  # recusa ANTES de escrever


def test_precedencia_da_raiz_de_saida(monkeypatch, tmp_path):
    do_ambiente = tmp_path / "ambiente"
    do_yaml = tmp_path / "yaml"
    do_set = tmp_path / "set"
    monkeypatch.setenv(VAR_AMBIENTE_RAIZ_SAIDA, str(do_ambiente))

    dados = carregar_yaml(YAML_REFERENCIA)
    assert dados["saida"]["raiz"] is None
    # 3º nível: nem --set nem YAML → variável de ambiente.
    assert resolver_raiz_saida(construir_configuracao(dados).saida.raiz) == do_ambiente

    # 2º nível: YAML vence a variável de ambiente.
    dados["saida"]["raiz"] = str(do_yaml)
    assert resolver_raiz_saida(construir_configuracao(dados).saida.raiz) == do_yaml

    # 1º nível: --set vence o YAML.
    efetivo = aplicar_overrides(dados, [f"saida.raiz={do_set}"])
    assert resolver_raiz_saida(construir_configuracao(efetivo).saida.raiz) == do_set


def test_yaml_nao_instancia_objetos(tmp_path):
    """Prova de comportamento de que `safe_load` está em uso."""
    malicioso = tmp_path / "malicioso.yaml"
    malicioso.write_text(
        "nome_experimento: ataque\n"
        "semente: !!python/object/apply:os.system ['echo invadido']\n",
        encoding="utf-8",
    )
    import yaml

    with pytest.raises(yaml.YAMLError):
        carregar_yaml(malicioso)


def test_diretorio_de_execucao_recusa_escapar_da_raiz(tmp_path):
    assert resolver_diretorio_execucao(tmp_path, "unet-base-20261111") == (
        tmp_path / "unet-base-20261111"
    ).resolve()
    with pytest.raises(ValueError, match=r"escaparia da raiz"):
        resolver_diretorio_execucao(tmp_path, "../fora-da-raiz")


def test_raiz_relativa_dentro_do_sync_e_recusada(tmp_path, monkeypatch):
    """WR-01: o marcador precisa ser testado no caminho RESOLVIDO.

    Um caminho relativo nunca contém "onedrive" no valor cru, e o cwd desta
    máquina fica dentro da pasta sincronizada por padrão.
    """
    sincronizada = tmp_path / "OneDrive" / "projeto"
    sincronizada.mkdir(parents=True)
    monkeypatch.chdir(sincronizada)

    with pytest.raises(ValueError, match=r"pasta sincronizada"):
        resolver_raiz_saida("saidas")


def test_configuracao_recusa_semente_fora_da_faixa():
    """WR-02: a config não pode aceitar o que `fixar_sementes` recusaria."""
    dados = carregar_yaml(YAML_REFERENCIA)
    dados["semente"] = 2**32
    with pytest.raises(ValueError, match=r"\[0, 4294967296\)"):
        construir_configuracao(dados)


def test_bloco_preprocessamento_do_yaml_real():
    """O YAML citável traz o bloco completo, com os valores do protocolo."""
    config = carregar_configuracao(YAML_REFERENCIA)
    prep = config.preprocessamento
    assert isinstance(prep, ConfiguracaoPreprocessamento)
    assert prep.versao_cache == "v1"
    assert prep.lado_alvo == 512
    assert prep.limiar_diferenca == 32
    assert prep.hu_minimo == -1024
    assert prep.hu_maximo == 3071
    assert prep.caminho_exclusoes == "02-dados/splits/exclusoes.csv"
    assert prep.caminho_split_interno == "02-dados/splits/split_interno.csv"


def test_config_espelha_as_constantes_do_modulo():
    """Espelho validado: YAML e constantes de módulo não podem divergir.

    As constantes são a fonte de verdade operacional; o YAML as declara para
    serem citáveis. Este teste é o que impede que as duas declarações virem
    duas verdades diferentes (ver docstring de `ConfiguracaoPreprocessamento`).
    """
    prep = carregar_configuracao(YAML_REFERENCIA).preprocessamento
    assert prep.limiar_diferenca == LIMIAR_DIFERENCA
    assert prep.hu_minimo == HU_MINIMO
    assert prep.hu_maximo == HU_MAXIMO
    assert prep.lado_alvo == LADO_ALVO


def test_override_de_preprocessamento_tipa_pelo_caminho_generico():
    dados = aplicar_overrides(
        carregar_yaml(YAML_REFERENCIA), ["preprocessamento.lado_alvo=256"]
    )
    assert dados["preprocessamento"]["lado_alvo"] == 256
    assert isinstance(dados["preprocessamento"]["lado_alvo"], int)


@pytest.mark.parametrize(
    ("override", "trecho"),
    [
        ("preprocessamento.limiar_diferenca=64", "recebido 64"),
        ("preprocessamento.limiar_diferenca=0", "recebido 0"),
        ("preprocessamento.lado_alvo=0", "recebido 0"),
        ("preprocessamento.hu_minimo=4000", "hu_minimo=4000"),
        ("preprocessamento.versao_cache=", "recebido ''"),
        ("preprocessamento.versao_cache=../fora", "recebido '../fora'"),
    ],
)
def test_precondicoes_do_preprocessamento_citam_o_valor(override, trecho):
    with pytest.raises(ValueError) as erro:
        carregar_configuracao(YAML_REFERENCIA, overrides=[override])
    assert trecho in str(erro.value)


def test_configuracao_dados_nao_aceita_split_teste():
    """Metade declarativa da guarda de D-22/PREP-06.

    A outra metade — a recusa no carregador de dados — vem no plano 02-06.
    """
    assert "split_teste" not in ConfiguracaoDados.__dataclass_fields__
    with pytest.raises(TypeError):
        ConfiguracaoDados(
            raiz_dataset="02-dados/dataset",
            split_treino="t.csv",
            split_validacao="v.csv",
            split_teste="teste.csv",
        )
    with pytest.raises(ValueError, match="split_teste"):
        carregar_configuracao(
            YAML_REFERENCIA, overrides=["dados.split_teste=02-dados/splits/teste.csv"]
        )
