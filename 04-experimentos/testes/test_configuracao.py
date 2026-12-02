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
    ConfiguracaoAgendador,
    ConfiguracaoAugmentacao,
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
from treinamento.metricas import GRADE_LIMIARES_PADRAO
from treinamento.modelo import CANAIS_POR_NIVEL, N_NIVEIS

YAML_REFERENCIA = (
    Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
)
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]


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


def test_config_espelha_os_canais_por_nivel_do_modelo():
    """Espelho validado de `modelo.CANAIS_POR_NIVEL` (D-34).

    Dívida deixada com prazo pelo plano 03-02: a chave nasceu declarativa sem
    espelho porque `modelo.py` ainda não existia. Enquanto ela ficou sem este
    teste, o YAML citável podia declarar uma arquitetura diferente da que roda.
    """
    modelo_cfg = carregar_configuracao(YAML_REFERENCIA).modelo
    assert tuple(modelo_cfg.canais_por_nivel) == CANAIS_POR_NIVEL
    assert len(modelo_cfg.canais_por_nivel) == N_NIVEIS


def test_config_espelha_a_grade_de_limiares_das_metricas():
    """Espelho validado de `metricas.GRADE_LIMIARES_PADRAO` (D-44).

    A segunda metade da dívida do 03-02. O YAML declara inicio/fim/passo e a
    constante é a grade materializada: comparar as pontas e o passo é o que
    impede que o artigo cite uma grade e a calibração varra outra.
    """
    grade_cfg = carregar_configuracao(YAML_REFERENCIA).treino.grade_limiares
    assert grade_cfg.inicio == pytest.approx(GRADE_LIMIARES_PADRAO[0])
    assert grade_cfg.fim == pytest.approx(GRADE_LIMIARES_PADRAO[-1])
    assert grade_cfg.passo == pytest.approx(
        GRADE_LIMIARES_PADRAO[1] - GRADE_LIMIARES_PADRAO[0]
    )
    n_esperado = round((grade_cfg.fim - grade_cfg.inicio) / grade_cfg.passo) + 1
    assert len(GRADE_LIMIARES_PADRAO) == n_esperado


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


@pytest.mark.parametrize(
    ("override", "chave"),
    [
        # Valores DENTRO das faixas válidas: quem recusa é a guarda declarativa,
        # não as pré-condições de faixa testadas acima.
        ("preprocessamento.limiar_diferenca=20", "limiar_diferenca"),
        ("preprocessamento.hu_minimo=-1000", "hu_minimo"),
        ("preprocessamento.hu_maximo=3000", "hu_maximo"),
    ],
)
def test_override_de_chave_declarativa_do_preprocessamento_e_recusado(override, chave):
    """WR-05 estendido às três chaves declarativas do pré-processamento.

    O pré-processamento usa as constantes de módulo, sem receber estes valores
    por parâmetro. Sem a guarda, o `--set` era aceito, gravado na configuração
    efetiva e no checkpoint, e não mudava nada: a proveniência do artigo
    registraria um valor que não foi usado.
    """
    with pytest.raises(ValueError) as erro:
        carregar_configuracao(YAML_REFERENCIA, overrides=[override])
    assert f"preprocessamento.{chave}" in str(erro.value)
    assert "declarativa" in str(erro.value)


def test_config_rejeita_chave_de_split_teste():
    """Metade declarativa da guarda de D-22/PREP-06.

    A outra metade — a recusa em `carregar_split` — é o que passou a carregar
    a garantia estrutural desde a D-47 (ver docstring de `ConfiguracaoDados`).
    """
    assert "split_teste" not in ConfiguracaoDados.__dataclass_fields__
    with pytest.raises(TypeError):
        ConfiguracaoDados(raiz_dataset="02-dados/dataset", split_teste="teste.csv")
    with pytest.raises(ValueError, match="split_teste"):
        carregar_configuracao(
            YAML_REFERENCIA, overrides=["dados.split_teste=02-dados/splits/teste.csv"]
        )


def test_config_split_tem_fonte_unica():
    """D-47: o caminho do split mora em UM lugar só, e esse lugar existe.

    `ConfiguracaoDados` não pode ter campo algum de split: duplicar o caminho
    criaria uma segunda fonte de verdade, e foi exatamente assim que o YAML
    passou a apontar para `treino.csv`/`validacao.csv`, que nunca existiram.
    """
    campos = set(ConfiguracaoDados.__dataclass_fields__)
    assert not [nome for nome in campos if "split" in nome]
    assert campos == {"raiz_dataset"}

    prep = carregar_configuracao(YAML_REFERENCIA).preprocessamento
    assert (RAIZ_REPOSITORIO / prep.caminho_split_interno).is_file()


def test_yaml_nao_declara_caminho_inexistente():
    """Nenhum caminho do artefato citável pode apontar para o vazio.

    Guarda de regressão do defeito que a D-47 corrigiu: a chave ficou dois
    planos no YAML sem que código nenhum a lesse, logo sem que nada acusasse.
    """
    dados = carregar_yaml(YAML_REFERENCIA)
    faltando = []
    for bloco in dados.values():
        if not isinstance(bloco, dict):
            continue
        for chave, valor in bloco.items():
            if not (isinstance(valor, str) and chave.startswith("caminho")):
                continue
            if not (RAIZ_REPOSITORIO / valor).exists():
                faltando.append(f"{chave}={valor}")
    assert not faltando, f"caminhos declarados e inexistentes: {faltando}"
    assert (RAIZ_REPOSITORIO / dados["dados"]["raiz_dataset"]).parent.is_dir()


def test_config_modelo_canais_entrada_igual_2():
    """D-32/D-28: uma janela por canal — parênquima e ampla, nesta ordem."""
    modelo = carregar_configuracao(YAML_REFERENCIA).modelo
    assert modelo.canais_entrada == 2
    assert modelo.canais_por_nivel == (32, 64, 128, 256, 512)
    # Lista no YAML, tupla no schema: a configuração é imutável por contrato.
    assert isinstance(modelo.canais_por_nivel, tuple)


def test_bloco_treino_novo_do_yaml_real():
    """Os hiperparâmetros da D-36/D-38/D-39 e do agendador são citáveis."""
    treino = carregar_configuracao(YAML_REFERENCIA).treino
    assert treino.device == "cuda"
    assert treino.proporcao_negativas == 1.0
    assert treino.limiar_validacao == 0.5
    assert isinstance(treino.augmentacao, ConfiguracaoAugmentacao)
    assert (treino.augmentacao.p_flip, treino.augmentacao.p_rotacao) == (0.5, 0.5)
    assert (treino.augmentacao.graus_max, treino.augmentacao.escala_max) == (10.0, 0.1)
    assert treino.augmentacao.p_escala == 0.5
    assert isinstance(treino.agendador, ConfiguracaoAgendador)
    assert treino.agendador.tipo == "reduce_lr_on_plateau"
    assert (treino.agendador.fator, treino.agendador.paciencia) == (0.5, 7)
    assert treino.grade_limiares.inicio == 0.05
    assert treino.grade_limiares.fim == 0.95
    assert treino.grade_limiares.passo == 0.01


def test_agendador_mais_paciente_que_a_parada_e_recusado():
    """Um agendador que só reage depois da parada nunca reage (discrição).

    A mensagem cita os DOIS valores porque o erro é da relação entre eles, não
    de nenhum isoladamente.
    """
    with pytest.raises(ValueError) as erro:
        carregar_configuracao(
            YAML_REFERENCIA, overrides=["treino.agendador.paciencia=15"]
        )
    mensagem = str(erro.value)
    assert "paciencia=15" in mensagem and "paciencia_parada=15" in mensagem


@pytest.mark.parametrize(
    ("override", "trecho"),
    [
        ("treino.proporcao_negativas=0", "recebido 0.0"),
        ("treino.proporcao_negativas=-1", "recebido -1.0"),
        ("treino.limiar_validacao=0", "recebido 0.0"),
        ("treino.limiar_validacao=1", "recebido 1.0"),
        ("treino.augmentacao.p_flip=1.5", "recebido 1.5"),
        ("treino.augmentacao.p_rotacao=-0.1", "recebido -0.1"),
        ("treino.augmentacao.p_escala=2", "recebido 2.0"),
        ("treino.augmentacao.graus_max=-1", "recebido -1.0"),
        ("treino.augmentacao.escala_max=-0.5", "recebido -0.5"),
        ("treino.agendador.fator=0", "recebido 0.0"),
        ("treino.agendador.paciencia=0", "recebido 0"),
        ("treino.grade_limiares.passo=0", "recebido 0.0"),
        ("modelo.canais_entrada=0", "recebido 0"),
    ],
)
def test_precondicoes_dos_blocos_novos_citam_o_valor(override, trecho):
    with pytest.raises(ValueError) as erro:
        carregar_configuracao(YAML_REFERENCIA, overrides=[override])
    assert trecho in str(erro.value)


# ---------------------------------------------------------------------------
# Phase 6 (D-62/D-63, D-64): recursão de `_construir` em Optional e em listas.
# Os valores de janela abaixo são arbitrários de propósito — a terceira janela
# do protocolo (D-65A) só entra em YAML no plano 06-03.
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dataclass  # noqa: E402

from treinamento.configuracao import Janela, _construir  # noqa: E402


@_dataclass(frozen=True)
class _Item:
    nome: str
    valor: int

    def __post_init__(self) -> None:
        if self.valor <= 0:
            raise ValueError(f"valor deve ser > 0; recebido {self.valor}")


@_dataclass(frozen=True)
class _ComLista:
    itens: list[_Item]
    numeros: list[int]
    opcionais: list[_Item] | None = None


def test_terceira_janela_vira_dataclass():
    dados = carregar_yaml(YAML_REFERENCIA)
    dados["janela"]["terceira"] = {"centro": 100, "largura": 50}
    config = construir_configuracao(dados)
    assert isinstance(config.janela.terceira, Janela)
    assert config.janela.terceira == Janela(centro=100, largura=50)


def test_terceira_janela_ausente_e_none():
    assert carregar_configuracao(YAML_REFERENCIA).janela.terceira is None


def test_terceira_janela_valida_largura():
    dados = carregar_yaml(YAML_REFERENCIA)
    dados["janela"]["terceira"] = {"centro": 100, "largura": 0}
    with pytest.raises(ValueError, match=r"recebido 0"):
        construir_configuracao(dados)


def _carregar_com_lista(tmp_path, texto):
    caminho = tmp_path / "lista.yaml"
    caminho.write_text(texto, encoding="utf-8")
    return _construir(_ComLista, carregar_yaml(caminho), "")


def test_lista_de_dataclasses_vira_dataclass(tmp_path):
    config = _carregar_com_lista(
        tmp_path,
        "itens:\n  - {nome: a, valor: 1}\n  - {nome: b, valor: 2}\n"
        "numeros: [1, 2]\nopcionais:\n  - {nome: c, valor: 3}\n",
    )
    assert all(isinstance(item, _Item) for item in config.itens)
    assert config.itens[1] == _Item(nome="b", valor=2)
    assert isinstance(config.opcionais[0], _Item)


def test_lista_de_dataclasses_valida_cada_item(tmp_path):
    with pytest.raises(ValueError, match=r"recebido -5"):
        _carregar_com_lista(
            tmp_path,
            "itens:\n  - {nome: a, valor: 1}\n  - {nome: b, valor: -5}\nnumeros: []\n",
        )
    with pytest.raises(ValueError, match=r"itens\[1\]"):
        _carregar_com_lista(
            tmp_path,
            "itens:\n  - {nome: a, valor: 1}\n  - {nome: b, extra: 1}\nnumeros: []\n",
        )


def test_lista_de_dataclasses_exige_lista(tmp_path):
    with pytest.raises(ValueError, match=r"recebido dict"):
        _carregar_com_lista(tmp_path, "itens: {nome: a, valor: 1}\nnumeros: []\n")


def test_lista_de_escalares_intacta(tmp_path):
    config = _carregar_com_lista(tmp_path, "itens: []\nnumeros: [3, 4]\n")
    assert config.numeros == [3, 4]
    assert all(type(n) is int for n in config.numeros)
    assert config.opcionais is None
