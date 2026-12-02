"""Testes da CLI de inferência no teste congelado (`avaliacao.inferir_teste`) — SEG-04b.

O que este módulo prova, e por que cada prova é estrutural
-----------------------------------------------------------
A Phase 5 lê o teste congelado UMA vez por modelo. Quatro propriedades sustentam
essa promessa, e cada uma tem teste aqui, porque instrução em README não é
guarda:

1. o split vem de `dados_avaliacao.carregar_split_de_avaliacao`, nunca de
   `treinamento.dados` (varredura AST, a recíproca da guarda da D-22);
2. o mapa de probabilidade do teste não vai ao disco (o que protege o teste é
   o arquivo não existir);
3. a segunda execução no mesmo destino é barrada por erro, e não existe opção
   que a libere;
4. árvore git suja é recusada ANTES de qualquer registro do teste ser lido
   (D-13): sem commit que descreva o código, a leitura única não teria rastro;
5. (Phase 06.1, D-80/D-91/D-92) a leitura é reservada no registro global ANTES
   de `carregar_split_de_avaliacao`, e um checkpoint treinado noutro split é
   recusado ANTES da reserva. A segunda leitura do mesmo checkpoint é recusada
   mesmo com outro `--destino` (o furo WR-01 do 05-REVIEW).

Por que o cache sintético ganha um CSV com linhas `teste`
---------------------------------------------------------
A fixture `cache_sintetico` só tem `treino` e `validacao`, de propósito. Um
CSV-cópia remarca duas linhas de treino como `teste`, e é com ELE que o treino
mínimo roda: a guarda da D-92 exige que o split do `--config` seja o mesmo que
o checkpoint registrou ao treinar, então treinar sobre o CSV original e inferir
sobre a cópia seria exatamente o que a guarda recusa. As linhas remarcadas
saem do TREINO e não da validação para que a validação (e, com ela, a
calibração do limiar) continue com uma hemorragia e dois normais.

Os testes que rodam a inferência chamam `fixar_determinismo` in-process, e por
isso passam pela fixture `flags_torch_restaurados` (ver conftest).
"""

from __future__ import annotations

import ast
import csv
import dataclasses
import json
from pathlib import Path

import pytest

from avaliacao import inferir_teste as modulo
from avaliacao import registro_leituras
from avaliacao.registro_leituras import CheckpointDeOutroSplit, LeituraJaRegistrada
from testes.test_inferencia import _escrever_yaml
from treinamento import execucao as modulo_execucao
from treinamento import inferencia, laco
from treinamento.configuracao import carregar_configuracao

SCRIPT = Path(modulo.__file__).resolve()

# O YAML v1 passou a ser sempre explícito (D-92): nenhuma CLI de avaliação o
# tem como padrão silencioso, e os testes que precisam dele o declaram.
YAML_V1 = "04-experimentos/configuracoes/unet-base.yaml"

# Linhas de TREINO do cache sintético remarcadas como `teste`: uma com lesão e
# uma sem, para que a máscara predita tenha os dois casos.
IDS_REMARCADOS = ("90002", "90006")


def _csv_com_teste(origem: Path, destino: Path) -> list[str]:
    """Cópia do split com `IDS_REMARCADOS` movidos para `teste`."""
    with origem.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        colunas = list(leitor.fieldnames or [])
        linhas = list(leitor)
    remarcados = []
    for linha in linhas:
        if linha["id"] in IDS_REMARCADOS:
            linha["split"] = "teste"
            remarcados.append(linha["id"])
    assert sorted(remarcados) == sorted(IDS_REMARCADOS)
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return remarcados


@pytest.fixture
def treino_com_teste(cache_sintetico, tmp_path, flags_torch_restaurados):
    """`(config, diretorio_da_execucao)` com um split que tem linhas `teste`.

    O checkpoint é produzido por um treino real de 1 época, como em
    `test_inferencia.py`: um `.pth` montado à mão provaria o formato que o
    teste inventou, não o contrato que o laço grava. O treino roda sobre o
    MESMO CSV que a inferência lerá, porque a guarda da D-92 compara o split
    gravado no checkpoint com o do `--config`.
    """
    csv_teste = tmp_path / "split-com-teste.csv"
    _csv_com_teste(cache_sintetico.caminho_csv, csv_teste)
    yaml_teste = _escrever_yaml(
        tmp_path / "config-teste.yaml",
        cache_sintetico,
        **{"preprocessamento.caminho_split_interno": str(csv_teste)},
    )
    assert modulo_execucao.principal(["--config", str(yaml_teste)]) == 0
    diretorios = sorted(cache_sintetico.raiz_saida.glob("inferencia-teste-*"))
    assert len(diretorios) == 1
    return carregar_configuracao(str(yaml_teste)), diretorios[0]


@pytest.fixture
def raiz_registro(tmp_path) -> Path:
    """Registro global só deste teste: nunca o `tcc-runs` real."""
    return tmp_path / "registro-leituras"


def _rodar(config, diretorio, destino, repositorio, raiz_registro):
    return modulo.inferir_teste(
        diretorio / laco.ARQUIVO_MELHOR,
        config,
        destino=destino,
        device="cpu",
        repositorio=repositorio,
        raiz_registro=raiz_registro,
    )


def _espiar_ordem(monkeypatch) -> list[str]:
    """Registra a ordem real entre a reserva e a leitura do teste.

    Os dois espiões CHAMAM a função verdadeira: o que se prova é a ordem de
    uma execução de verdade, não de dublês.
    """
    ordem: list[str] = []
    reservar_original = modulo.reservar_leitura
    carregar_original = modulo.carregar_split_de_avaliacao

    def reservar(*argumentos, **nomeados):
        ordem.append("reserva")
        return reservar_original(*argumentos, **nomeados)

    def carregar(*argumentos, **nomeados):
        ordem.append("leitura")
        return carregar_original(*argumentos, **nomeados)

    monkeypatch.setattr(modulo, "reservar_leitura", reservar)
    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", carregar)
    return ordem


def _nomes_chamados(caminho: Path) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
        if isinstance(no, ast.Call):
            if isinstance(no.func, ast.Name):
                nomes.add(no.func.id)
            elif isinstance(no.func, ast.Attribute):
                nomes.add(no.func.attr)
    return nomes


def _nomes_importados(caminho: Path) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
        if isinstance(no, ast.ImportFrom):
            nomes.update(alias.name for alias in no.names)
    return nomes


# --- D-22, no sentido avaliacao -> treinamento ---------------------------------


def test_split_vem_de_dados_avaliacao():
    """A recíproca da guarda da D-22: o único caminho ao teste é o de avaliacao/.

    `carregar_split` recusa `teste`, então chamá-lo aqui não vazaria nada — mas
    `ler_registros` vazaria, e as duas ausências juntas dizem que o módulo não
    conhece outro caminho além do autorizado.
    """
    chamados = _nomes_chamados(SCRIPT)
    assert "carregar_split_de_avaliacao" in chamados
    assert "carregar_split" not in chamados
    assert "ler_registros" not in chamados
    importados = _nomes_importados(SCRIPT)
    assert "carregar_split" not in importados
    assert "ler_registros" not in importados


# --- Contrato da CLI -----------------------------------------------------------


def test_split_padrao_e_teste():
    """`teste` é o único split desta CLI; `validacao` já tem porta própria."""
    parser = modulo.construir_parser()
    opcoes = parser.parse_args(["--checkpoint", "x.pth", "--config", YAML_V1])
    assert opcoes.split == "teste"
    assert modulo.SPLIT_DESTA_CLI == "teste"
    with pytest.raises(ValueError, match="'validacao'"):
        modulo.principal(
            ["--checkpoint", "x.pth", "--config", YAML_V1, "--split", "validacao"]
        )


def test_nao_existe_forcar():
    """Reinferir o teste exige apagar o diretório à mão: ato visível no shell."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth", "--config", YAML_V1, "--forcar"])


def test_cli_nao_aceita_limiar():
    """D-44: o limiar é artefato da execução, nunca argumento."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth", "--config", YAML_V1, "--limiar", "0.5"])


# --- D-13: árvore limpa antes da leitura única ---------------------------------


def test_config_e_obrigatorio():
    """D-92: nenhum YAML v1 como padrão silencioso.

    Esquecer o `--config` lia o teste v1 sem aviso; agora a CLI nem inicia, e
    o módulo não guarda nenhuma constante que a recoloque no lugar.
    """
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth"])
    assert not hasattr(modulo, "CONFIGURACAO_PADRAO")


def test_principal_calcula_o_registro_pela_raiz_de_saida(
    cache_sintetico, monkeypatch, tmp_path
):
    """O registro mora em `<raiz_saida>/registro-leituras`, a raiz do `--config`.

    `inferir_teste` é trocada por um dublê que só captura os argumentos: o que
    se confere aqui é a fiação do `principal`, e o teste não lê nada.
    """
    yaml_teste = _escrever_yaml(tmp_path / "config-principal.yaml", cache_sintetico)
    capturado: dict = {}

    def dubla(caminho_checkpoint, config, **nomeados):
        capturado.update(nomeados)
        return tmp_path / "predicoes" / "teste"

    monkeypatch.setattr(modulo, "inferir_teste", dubla)
    assert modulo.principal(["--checkpoint", "x.pth", "--config", str(yaml_teste)]) == 0
    assert capturado["raiz_registro"] == registro_leituras.raiz_do_registro(
        cache_sintetico.raiz_saida.resolve()
    )


def test_arvore_suja_e_recusada(repositorio_git, monkeypatch, tmp_path):
    """Árvore suja para a execução ANTES de qualquer registro do teste ser lido.

    O checkpoint aqui nem existe: se o erro viesse do checkpoint, a ordem
    estaria errada e o teste o diria pela mensagem.
    """
    (repositorio_git / "nao_rastreado.py").write_text("x = 1\n", encoding="utf-8")
    chamadas: list[str] = []

    def espiao(caminho, split):
        chamadas.append(split)
        raise AssertionError("o teste congelado foi lido com a árvore suja")

    def espiao_reserva(*argumentos, **nomeados):
        chamadas.append("reserva")
        raise AssertionError("a leitura foi reservada com a árvore suja")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", espiao)
    monkeypatch.setattr(modulo, "reservar_leitura", espiao_reserva)
    config = carregar_configuracao(str(modulo.RAIZ_REPOSITORIO / YAML_V1))
    destino = tmp_path / "saida-suja"
    raiz_registro = tmp_path / "registro-sujo"

    with pytest.raises(RuntimeError) as erro:
        modulo.inferir_teste(
            tmp_path / "inexistente.pth",
            config,
            destino=destino,
            device="cpu",
            repositorio=repositorio_git,
            raiz_registro=raiz_registro,
        )
    assert "nao_rastreado.py" in str(erro.value)
    assert chamadas == []
    assert not destino.exists()
    assert not raiz_registro.exists()


# --- Execução sobre o cache sintético ------------------------------------------


def test_probabilidade_nao_e_gravada(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro
):
    config, diretorio = treino_com_teste
    destino = tmp_path / "saida-prob"
    raiz_split = _rodar(config, diretorio, destino, repositorio_git, raiz_registro)

    assert raiz_split == destino / "predicoes" / "teste"
    assert not (raiz_split / "probabilidade").exists()
    assert not list(destino.rglob(f"{inferencia.SUBPASTA_PROBABILIDADE}"))

    metadados = json.loads(
        (raiz_split / inferencia.ARQUIVO_METADADOS_PREDICOES).read_text(encoding="utf-8")
    )
    assert metadados["probabilidade_gravada"] is False
    assert metadados["split"] == "teste"
    assert metadados["n_imagens"] == len(IDS_REMARCADOS)

    with (raiz_split / inferencia.ARQUIVO_INDICE_PREDICOES).open(
        encoding="utf-8", newline=""
    ) as fh:
        linhas = list(csv.DictReader(fh))
    assert tuple(linhas[0]) == inferencia.COLUNAS_PREDICOES
    assert sorted(linha["id"] for linha in linhas) == sorted(IDS_REMARCADOS)
    assert all(linha["split"] == "teste" for linha in linhas)
    assert all(linha["caminho_probabilidade"] == "" for linha in linhas)
    for linha in linhas:
        assert (destino / linha["caminho_predicao"]).is_file()


def test_segunda_execucao_e_barrada(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro
):
    """A trava local por diretório continua valendo, e não há opção que a
    desligue nesta CLI. Ela vem ANTES do registro, então a segunda tentativa no
    mesmo destino nem chega a consultá-lo."""
    config, diretorio = treino_com_teste
    destino = tmp_path / "saida-dupla"
    _rodar(config, diretorio, destino, repositorio_git, raiz_registro)
    with pytest.raises(ValueError, match=inferencia.ARQUIVO_INDICE_PREDICOES):
        _rodar(config, diretorio, destino, repositorio_git, raiz_registro)


def test_limiar_ausente_e_erro(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro
):
    """`ultimo.pth` grava `limiar=None`: nunca um 0,5 implícito (D-44)."""
    config, diretorio = treino_com_teste
    with pytest.raises(ValueError, match="limiar"):
        modulo.inferir_teste(
            diretorio / laco.ARQUIVO_ULTIMO,
            config,
            destino=tmp_path / "saida-sem-limiar",
            device="cpu",
            repositorio=repositorio_git,
            raiz_registro=raiz_registro,
        )
    assert not raiz_registro.exists()


def test_predicoes_json_tem_as_14_chaves_na_ordem(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro
):
    """Contrato da U-Net nas 14 primeiras chaves, por asserção contra a
    constante importada — uma lista literal aqui envelheceria sozinha."""
    from treinamento.proveniencia import commit_git

    config, diretorio = treino_com_teste
    raiz_split = _rodar(
        config, diretorio, tmp_path / "saida-json", repositorio_git, raiz_registro
    )
    metadados = json.loads(
        (raiz_split / inferencia.ARQUIVO_METADADOS_PREDICOES).read_text(encoding="utf-8")
    )
    chaves = list(inferencia.CHAVES_PREDICOES_JSON)
    assert list(metadados)[: len(chaves)] == chaves
    assert metadados["commit_git"]
    # Proveniência da INFERÊNCIA, por cima do contrato: o commit do código que
    # leu o teste e a prova de que a árvore estava limpa nesse instante.
    assert metadados["commit_git_inferencia"] == commit_git(repositorio_git)["commit"]
    assert metadados["arvore_suja_inferencia"] is False


# --- Phase 06.1: registro global e guarda de split (D-80, D-91, D-92) ----------


def test_inferir_reserva_antes_de_ler(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro, monkeypatch
):
    """A reserva vem ANTES da leitura do teste, e grava a etapa `inferencia`."""
    config, diretorio = treino_com_teste
    ordem = _espiar_ordem(monkeypatch)
    _rodar(config, diretorio, tmp_path / "saida-ordem", repositorio_git, raiz_registro)

    assert ordem == ["reserva", "leitura"]
    reservas = registro_leituras.listar_reservas(raiz_registro)
    assert len(reservas) == 1
    corpo = reservas[0][1]
    assert corpo["etapa"] == "inferencia"
    assert corpo["split"] == "teste"
    assert corpo["origem"] == registro_leituras.ORIGEM_CLI
    assert corpo["sha256_checkpoint"] == registro_leituras.sha256_de_arquivo(
        diretorio / laco.ARQUIVO_MELHOR
    )
    assert corpo["destino"] == str((tmp_path / "saida-ordem").resolve())
    assert corpo["commit_git"]


def test_inferir_config_incompativel_nao_reserva_nem_le(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro, monkeypatch
):
    """Um checkpoint incompatível com o `--config` não consome a reserva: corrigir
    o comando e repetir é legítimo, e a leitura do teste nem começa."""
    config, diretorio = treino_com_teste
    incompativel = dataclasses.replace(
        config,
        preprocessamento=dataclasses.replace(
            config.preprocessamento, versao_cache="outra-versao"
        ),
    )
    ordem = _espiar_ordem(monkeypatch)
    with pytest.raises(ValueError, match="preprocessamento"):
        _rodar(
            incompativel,
            diretorio,
            tmp_path / "saida-incompativel",
            repositorio_git,
            raiz_registro,
        )
    assert ordem == []
    assert not raiz_registro.exists()


def test_inferir_segunda_leitura_outro_destino_recusada(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro, monkeypatch
):
    """O furo WR-01: a trava por diretório deixava reler o teste com outro
    `--destino`. A do registro é por (split, modelo, etapa), então a segunda
    inferência é recusada ANTES de ler o teste, e nada novo é gravado."""
    config, diretorio = treino_com_teste
    _rodar(config, diretorio, tmp_path / "saida-um", repositorio_git, raiz_registro)
    reservas_antes = registro_leituras.listar_reservas(raiz_registro)

    ordem = _espiar_ordem(monkeypatch)
    segundo = tmp_path / "saida-dois"
    with pytest.raises(LeituraJaRegistrada):
        _rodar(config, diretorio, segundo, repositorio_git, raiz_registro)
    assert "leitura" not in ordem
    assert not segundo.exists()
    assert registro_leituras.listar_reservas(raiz_registro) == reservas_antes


def test_inferir_checkpoint_de_outro_split_recusado(
    treino_com_teste, repositorio_git, tmp_path, raiz_registro, monkeypatch
):
    """D-92: um checkpoint treinado no split A não lê o teste do split B.

    As checagens de compatibilidade ignoram o caminho do split de propósito;
    sem a guarda, o `--config` apontando para outro CSV passaria em silêncio.
    """
    config, diretorio = treino_com_teste
    outro_csv = tmp_path / "outro-split.csv"
    outro_csv.write_bytes(Path(config.preprocessamento.caminho_split_interno).read_bytes())
    outro_config = dataclasses.replace(
        config,
        preprocessamento=dataclasses.replace(
            config.preprocessamento, caminho_split_interno=str(outro_csv)
        ),
    )
    ordem = _espiar_ordem(monkeypatch)
    with pytest.raises(CheckpointDeOutroSplit):
        _rodar(
            outro_config,
            diretorio,
            tmp_path / "saida-outro-split",
            repositorio_git,
            raiz_registro,
        )
    assert ordem == []
    # O diretório do registro não ganhou arquivo (nem existe): recusa de
    # pré-condição não consome reserva.
    assert registro_leituras.listar_reservas(raiz_registro) == []
