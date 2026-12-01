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
   (D-13): sem commit que descreva o código, a leitura única não teria rastro.

Por que o cache sintético ganha um CSV com linhas `teste`
---------------------------------------------------------
A fixture `cache_sintetico` só tem `treino` e `validacao`, de propósito. O
treino mínimo roda sobre ela inalterada; depois, um CSV-cópia remarca duas
linhas de validação como `teste` e um YAML aponta para ele. A troca é legítima
porque `caminho_split_interno` está fora da comparação com o checkpoint
(`inferencia.CHAVES_FORA_DA_COMPARACAO`): muda QUAIS imagens são inferidas, não
o pré-processamento.

Os testes que rodam a inferência chamam `fixar_determinismo` in-process, e por
isso passam pela fixture `flags_torch_restaurados` (ver conftest).
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import pytest

from avaliacao import inferir_teste as modulo
from testes.test_inferencia import _escrever_yaml
from treinamento import execucao as modulo_execucao
from treinamento import inferencia, laco
from treinamento.configuracao import carregar_configuracao

SCRIPT = Path(modulo.__file__).resolve()

# Linhas de validação do cache sintético remarcadas como `teste`: uma com
# lesão e uma sem, para que a máscara predita tenha os dois casos.
IDS_REMARCADOS = ("90003", "90008")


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
    teste inventou, não o contrato que o laço grava.
    """
    caminho_yaml = _escrever_yaml(tmp_path / "config.yaml", cache_sintetico)
    assert modulo_execucao.principal(["--config", str(caminho_yaml)]) == 0
    diretorios = sorted(cache_sintetico.raiz_saida.glob("inferencia-teste-*"))
    assert len(diretorios) == 1

    csv_teste = tmp_path / "split-com-teste.csv"
    _csv_com_teste(cache_sintetico.caminho_csv, csv_teste)
    yaml_teste = _escrever_yaml(
        tmp_path / "config-teste.yaml",
        cache_sintetico,
        **{"preprocessamento.caminho_split_interno": str(csv_teste)},
    )
    return carregar_configuracao(str(yaml_teste)), diretorios[0]


def _rodar(config, diretorio, destino, repositorio):
    return modulo.inferir_teste(
        diretorio / laco.ARQUIVO_MELHOR,
        config,
        destino=destino,
        device="cpu",
        repositorio=repositorio,
    )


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
    assert parser.parse_args(["--checkpoint", "x.pth"]).split == "teste"
    assert modulo.SPLIT_DESTA_CLI == "teste"
    with pytest.raises(ValueError, match="'validacao'"):
        modulo.principal(["--checkpoint", "x.pth", "--split", "validacao"])


def test_nao_existe_forcar():
    """Reinferir o teste exige apagar o diretório à mão: ato visível no shell."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth", "--forcar"])


def test_cli_nao_aceita_limiar():
    """D-44: o limiar é artefato da execução, nunca argumento."""
    parser = modulo.construir_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--checkpoint", "x.pth", "--limiar", "0.5"])


# --- D-13: árvore limpa antes da leitura única ---------------------------------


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

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", espiao)
    config = carregar_configuracao(str(modulo.RAIZ_REPOSITORIO / modulo.CONFIGURACAO_PADRAO))
    destino = tmp_path / "saida-suja"

    with pytest.raises(RuntimeError) as erro:
        modulo.inferir_teste(
            tmp_path / "inexistente.pth",
            config,
            destino=destino,
            device="cpu",
            repositorio=repositorio_git,
        )
    assert "nao_rastreado.py" in str(erro.value)
    assert chamadas == []
    assert not destino.exists()


# --- Execução sobre o cache sintético ------------------------------------------


def test_probabilidade_nao_e_gravada(treino_com_teste, repositorio_git, tmp_path):
    config, diretorio = treino_com_teste
    destino = tmp_path / "saida-prob"
    raiz_split = _rodar(config, diretorio, destino, repositorio_git)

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


def test_segunda_execucao_e_barrada(treino_com_teste, repositorio_git, tmp_path):
    """A trava de execução única é `exigir_predicoes_ausentes`, e não há opção
    que a desligue nesta CLI."""
    config, diretorio = treino_com_teste
    destino = tmp_path / "saida-dupla"
    _rodar(config, diretorio, destino, repositorio_git)
    with pytest.raises(ValueError, match=inferencia.ARQUIVO_INDICE_PREDICOES):
        _rodar(config, diretorio, destino, repositorio_git)


def test_limiar_ausente_e_erro(treino_com_teste, repositorio_git, tmp_path):
    """`ultimo.pth` grava `limiar=None`: nunca um 0,5 implícito (D-44)."""
    config, diretorio = treino_com_teste
    with pytest.raises(ValueError, match="limiar"):
        modulo.inferir_teste(
            diretorio / laco.ARQUIVO_ULTIMO,
            config,
            destino=tmp_path / "saida-sem-limiar",
            device="cpu",
            repositorio=repositorio_git,
        )


def test_predicoes_json_tem_as_14_chaves_na_ordem(
    treino_com_teste, repositorio_git, tmp_path
):
    """Contrato da U-Net nas 14 primeiras chaves, por asserção contra a
    constante importada — uma lista literal aqui envelheceria sozinha."""
    from treinamento.proveniencia import commit_git

    config, diretorio = treino_com_teste
    raiz_split = _rodar(config, diretorio, tmp_path / "saida-json", repositorio_git)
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
