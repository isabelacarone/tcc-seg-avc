"""Testes de `treinamento.registro` e da CLI de `treinamento.execucao`
(D-13, D-14, D-17; REPRO-03).

Nenhum teste treina modelo nem exige GPU. `tmp_path` é a raiz de saída, e o
estado da árvore git vem sempre da fixture `repositorio_git` pelo parâmetro
`repositorio` — jamais do repositório real.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from treinamento.configuracao import (
    carregar_configuracao,
    carregar_yaml,
    construir_configuracao,
)
from treinamento import registro
from treinamento.execucao import RAIZ_REPOSITORIO, construir_parser, principal
from treinamento.registro import (
    ARTEFATOS_D13,
    criar_execucao,
    ler_metricas,
    registrar_metricas_da_epoca,
)
from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes

YAML_REFERENCIA = (
    Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
)


@pytest.fixture(autouse=True)
def sementes_fixadas():
    """`criar_execucao` exige que as sementes já estejam aplicadas (CR-04)."""
    fixar_sementes(SEMENTE_PROTOCOLO)


@pytest.fixture
def config_em(tmp_path):
    """Fabrica uma configuração de referência apontando para `tmp_path`."""

    def construir(nome_experimento: str = "unet-base"):
        dados = carregar_yaml(YAML_REFERENCIA)
        dados["saida"]["raiz"] = str(tmp_path)
        dados["nome_experimento"] = nome_experimento
        return construir_configuracao(dados)

    return construir


def test_execucao_grava_quatro_artefatos(config_em, repositorio_git):
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)

    for nome in ARTEFATOS_D13:
        artefato = execucao.diretorio / nome
        assert artefato.is_file(), nome
        assert artefato.read_text(encoding="utf-8").strip(), f"{nome} está vazio"

    efetiva = (execucao.diretorio / "configuracao_efetiva.yaml").read_text(
        encoding="utf-8"
    )
    assert "batch_size: 4" in efetiva
    assert "split_teste" not in efetiva
    # A semente vive no artefato (b): o (a) é configuração pura (CR-02).
    assert "semente_aplicada" not in efetiva

    git = (execucao.diretorio / "proveniencia_git.json").read_text(encoding="utf-8")
    assert '"commit"' in git and '"arvore_suja"' in git
    assert '"semente_aplicada": 42' in git


def test_configuracao_efetiva_e_recarregavel(config_em, repositorio_git):
    """CR-02: o YAML citado pelo artigo tem de re-executar o experimento.

    Falhava porque `criar_execucao` acrescentava `semente_aplicada` e
    `semente_padrao_do_protocolo` ao dicionário, e o loader recusa chaves
    desconhecidas — reproduzir exigia editar o artefato à mão.
    """
    config = config_em()
    execucao = criar_execucao(config, repositorio=repositorio_git)

    recarregada = carregar_configuracao(
        execucao.diretorio / "configuracao_efetiva.yaml"
    )
    assert recarregada == config

    ambiente = (execucao.diretorio / "ambiente.json").read_text(encoding="utf-8")
    assert '"torch"' in ambiente and '"python"' in ambiente


def test_metricas_csv_ida_e_volta(config_em, repositorio_git):
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    registrar_metricas_da_epoca(
        execucao,
        {"epoca": 1, "perda_treino": 0.51, "perda_validacao": 0.62, "dice_validacao": 0.71},
    )
    registrar_metricas_da_epoca(
        execucao,
        {"epoca": 2, "perda_treino": 0.33, "perda_validacao": 0.41, "dice_validacao": 0.78},
    )

    linhas = ler_metricas(execucao)
    assert [linha["epoca"] for linha in linhas] == ["1", "2"]
    assert [linha["dice_validacao"] for linha in linhas] == ["0.71", "0.78"]

    # Nenhum \r: sem newline="" + lineterminator="\n" o Windows grava \r\r\n.
    assert b"\r" not in execucao.metricas_csv.read_bytes()
    assert execucao.metricas_jsonl.read_text(encoding="utf-8").count("\n") == 2


def test_aviso_de_colunas_desconhecidas_sai_uma_vez_so(
    config_em, repositorio_git, capsys
):
    """IN-01: o laço manda as diagnósticas em TODA época.

    O aviso saía idêntico 100 vezes por rodada e afogava as linhas de
    progresso. Um aviso que aparece sempre deixa de ser aviso — mas sumir de
    vez esconderia uma métrica nova que nunca chegaria à tabela do artigo, por
    isso ele reaparece quando o conjunto de desconhecidas MUDA.
    """
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    base = {"epoca": 1, "perda_treino": 0.5, "dice_validacao": 0.7}

    for epoca in (1, 2, 3):
        registrar_metricas_da_epoca(execucao, {**base, "epoca": epoca, "segundos": 1.0})
    saida = capsys.readouterr().out
    assert saida.count("fora do cabeçalho do CSV") == 1
    assert "segundos" in saida

    # Conjunto novo -> o aviso volta, citando as duas.
    registrar_metricas_da_epoca(
        execucao, {**base, "epoca": 4, "segundos": 1.0, "passos_pulados": 0}
    )
    saida = capsys.readouterr().out
    assert saida.count("fora do cabeçalho do CSV") == 1
    assert "passos_pulados" in saida

    # O JSONL continua guardando TUDO: o aviso é ruído, o dado não.
    ultima = json.loads(
        execucao.metricas_jsonl.read_text(encoding="utf-8").splitlines()[-1]
    )
    assert ultima["passos_pulados"] == 0
    assert ultima["segundos"] == 1.0


def test_arvore_suja_apenas_avisa_por_padrao(config_em, repositorio_git, capsys):
    (repositorio_git / "pendente.py").write_text("# nao commitado\n", encoding="utf-8")

    execucao = criar_execucao(config_em(), repositorio=repositorio_git)

    assert execucao.arvore_suja is True
    assert execucao.diretorio.is_dir()  # concluiu
    # WR-06: o aviso vai para stderr para nao se perder no log de treino.
    assert "SUJA" in capsys.readouterr().err
    assert "aviso" in (execucao.diretorio / "proveniencia_git.json").read_text(
        encoding="utf-8"
    )


def test_exigir_arvore_limpa_falha_com_arvore_suja(config_em, repositorio_git):
    (repositorio_git / "pendente.py").write_text("# nao commitado\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"pendente\.py"):
        criar_execucao(
            config_em(), exigir_arvore_limpa=True, repositorio=repositorio_git
        )


def test_cli_expoe_exigir_arvore_limpa():
    parser = construir_parser()

    sem_flag = parser.parse_args(["--config", str(YAML_REFERENCIA)])
    assert sem_flag.exigir_arvore_limpa is False
    assert sem_flag.overrides == []

    com_flag = parser.parse_args(
        [
            "--config",
            str(YAML_REFERENCIA),
            "--set",
            "treino.batch_size=2",
            "--exigir-arvore-limpa",
        ]
    )
    assert com_flag.exigir_arvore_limpa is True
    assert com_flag.overrides == ["treino.batch_size=2"]


def test_diretorio_de_execucao_fica_dentro_da_raiz(config_em, repositorio_git, tmp_path):
    with pytest.raises(ValueError, match=r"escaparia da raiz"):
        criar_execucao(
            config_em(nome_experimento="../fuga"), repositorio=repositorio_git
        )
    assert not (tmp_path.parent / "fuga").exists()


def test_registro_nao_importa_servico_remoto():
    """D-14: nenhum metadado de experimento sai para a nuvem."""
    import treinamento.registro  # noqa: F401

    assert "torch.utils.tensorboard" not in sys.modules
    assert "wandb" not in sys.modules


def test_configuracao_de_referencia_segue_carregavel():
    assert carregar_configuracao(YAML_REFERENCIA).nome_experimento == "unet-base"


def test_cli_coleta_proveniencia_do_repositorio_do_projeto(
    tmp_path, monkeypatch, cache_sintetico
):
    """CR-01: a proveniência vem do repositório do código, não do cwd.

    Rodado de um diretório que NÃO é repositório git, `principal` precisa
    continuar registrando o commit do projeto: com `cwd=None` o git falhava ou,
    pior, registrava o commit de outro repositório.

    Desde o 03-05 a CLI treina de verdade, e por isso o teste aponta para o
    cache sintético: sem isso ele dependeria do cache real de 5 GiB e falharia
    na máquina de quem acabou de clonar, por um motivo que não é defeito do
    código.
    """
    monkeypatch.chdir(tmp_path)
    saida = cache_sintetico.raiz_saida

    codigo = principal(
        [
            "--config",
            str(YAML_REFERENCIA),
            "--set",
            f"saida.raiz={saida}",
            "--set",
            f"preprocessamento.versao_cache={cache_sintetico.versao}",
            "--set",
            f"preprocessamento.caminho_split_interno={cache_sintetico.caminho_csv}",
            "--set",
            "treino.epocas=1",
            "--set",
            "treino.batch_size=2",
            "--set",
            "treino.n_workers=0",
            "--set",
            "treino.usar_amp=false",
            "--set",
            "treino.device=cpu",
        ]
    )
    assert codigo == 0

    # A raiz de saída também hospeda `preproc/`, do cache sintético: filtrar
    # pelo nome do experimento é o que distingue a execução da infraestrutura.
    diretorios = sorted(saida.glob("unet-base-*"))
    assert len(diretorios) == 1
    git = json.loads(
        (diretorios[0] / "proveniencia_git.json").read_text(encoding="utf-8")
    )
    assert Path(git["raiz_arvore"]).resolve() == RAIZ_REPOSITORIO.resolve()


def test_colisao_de_carimbo_falha_em_vez_de_sobrescrever(
    config_em, repositorio_git, monkeypatch
):
    """CR-03: o carimbo tem resolução de 1 s; a colisão não pode ser silenciosa.

    O formato é fixado em algo constante para forçar, de modo determinístico, o
    mesmo diretório nas duas chamadas — o que antes truncava `metricas.csv`.
    """
    monkeypatch.setattr(registro, "FORMATO_CARIMBO", "carimbo-fixo")

    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    registrar_metricas_da_epoca(execucao, {"epoca": 1, "dice_validacao": 0.71})

    with pytest.raises(RuntimeError, match=r"já existe"):
        criar_execucao(config_em(), repositorio=repositorio_git)

    # As métricas da primeira execução seguem lá.
    assert [linha["epoca"] for linha in ler_metricas(execucao)] == ["1"]


def test_semente_nao_aplicada_e_erro(config_em, repositorio_git):
    """CR-04: `semente_aplicada` nao pode ser uma afirmacao nao verificada."""
    import torch

    torch.manual_seed(999)
    with pytest.raises(RuntimeError, match=r"fixar_sementes"):
        criar_execucao(config_em(), repositorio=repositorio_git)


def test_proveniencia_registra_semente_efetiva(config_em, repositorio_git):
    """A prova fica no artefato (b): o estado real do RNG, nao a config."""
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    git = json.loads(
        (execucao.diretorio / "proveniencia_git.json").read_text(encoding="utf-8")
    )
    assert git["torch_initial_seed"] == SEMENTE_PROTOCOLO
    assert git["semente_aplicada"] == SEMENTE_PROTOCOLO


def test_csv_de_metricas_vazio_e_erro_explicativo(config_em, repositorio_git):
    """WR-05: CSV de 0 byte levantava `StopIteration` nua."""
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    execucao.metricas_csv.write_bytes(b"")

    with pytest.raises(RuntimeError, match=r"sem cabeçalho"):
        registrar_metricas_da_epoca(execucao, {"epoca": 1})


def test_proveniencia_registra_o_instante_da_execucao(config_em, repositorio_git):
    """WR-07: o "quando" nao pode viver apenas no nome do diretorio."""
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    git = json.loads(
        (execucao.diretorio / "proveniencia_git.json").read_text(encoding="utf-8")
    )
    instante = datetime.fromisoformat(git["inicio_execucao"])
    assert instante.tzinfo is not None


def test_colunas_metricas_cobrem_fp_e_termos_separados():
    """O cabeçalho do CSV é a tabela de curvas do artigo (CLAIM 2024, item 25).

    A taxa de FP e os dois termos separados da `PerdaCombinada` participam da
    leitura do treino e por isso vivem no CSV, não só no JSONL: uma curva de
    perda total que cai pode esconder o termo de Dice estagnado.
    """
    esperadas = {
        "epoca",
        "perda_treino",
        "perda_validacao",
        "dice_validacao",
        "taxa_fp_validacao",
        "perda_ce_treino",
        "perda_dice_treino",
    }
    assert esperadas <= set(registro.COLUNAS_METRICAS)
    assert registro.COLUNAS_METRICAS[0] == "epoca"
    assert len(set(registro.COLUNAS_METRICAS)) == len(registro.COLUNAS_METRICAS)


def test_metrica_fora_do_cabecalho_segue_so_no_jsonl(config_em, repositorio_git, capsys):
    """Comportamento preservado: as diagnósticas da Phase 3 não renegociam o CSV."""
    execucao = criar_execucao(config_em(), repositorio=repositorio_git)
    registrar_metricas_da_epoca(
        execucao, {"epoca": 1, "dice_validacao": 0.5, "passos_pulados": 3}
    )

    linhas = ler_metricas(execucao)
    assert "passos_pulados" not in linhas[0]
    jsonl = [
        json.loads(linha)
        for linha in execucao.metricas_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert jsonl[0]["passos_pulados"] == 3
    assert "passos_pulados" in capsys.readouterr().out
