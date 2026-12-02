"""Inferência da U-Net no teste congelado: a leitura única da SEG-04b.

As 994 máscaras preditas do teste não existiam em disco ao fim da Phase 3, e
não podiam existir: `treinamento/inferencia.py` resolve o split pela guarda da
D-22, que recusa o teste por construção. Esta CLI é o **único** caminho
autorizado para elas, e cada uma das três decisões abaixo é contrato, não
detalhe de implementação.

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/inferir_teste.py \\
        --checkpoint <raiz_saida>/<execucao>/melhor.pth \\
        --config 04-experimentos/configuracoes/unet-base.yaml

O `--config` é OBRIGATÓRIO e não tem padrão (D-92): o YAML decide qual split é
lido, e um padrão silencioso em `unet-base.yaml` (v1) lia o teste v1 sempre que
o argumento era esquecido.

POR QUE ESTA CLI MORA EM `avaliacao/`, E NÃO EM `treinamento/` (D-22)
--------------------------------------------------------------------
O teste congelado só é legível por `avaliacao.dados_avaliacao`, e a direção de
import é fixa: `avaliacao` importa `treinamento`, nunca o contrário (teste AST
em `test_dados.py`). Um `--split teste` em `treinamento/inferencia.py` exigiria
abrir a guarda do carregador de treino, e a guarda deixaria de existir. Aqui
nada é reimplementado: carregamento do checkpoint, comparação de configuração,
determinismo, binarização e escrita vêm todos de `treinamento.inferencia`. A
única coisa nova é a ORIGEM dos registros.

POR QUE NÃO EXISTE OPÇÃO DE FORÇAR
----------------------------------
O teste é lido uma vez por modelo. `treinamento/inferencia.py` oferece uma
opção que apaga as predições existentes e regera; aqui ela não existe, de
propósito. A segunda execução no mesmo destino é barrada por
`exigir_predicoes_ausentes`, e reinferir exige apagar o diretório à mão — um
ato deliberado, visível no histórico do shell, e que cabe à pesquisadora, não
à execução. Uma flag tornaria a segunda leitura uma digitação.

POR QUE A PROBABILIDADE DO TESTE NÃO É GRAVADA (D-42, checkpoint do 03-06)
--------------------------------------------------------------------------
O mapa `float32` do teste é exatamente o artefato que tornaria fácil, meses
depois, "experimentar outro limiar no teste" — o garimpo que o congelamento
existe para impedir. O que protege o teste é o arquivo **não existir**, não a
disciplina de quem o leria. A decisão continua na função única
`inferencia.deve_gravar_probabilidade`, e esta CLI só aceita o split que ela
recusa.

O LIMIAR VEM DO CHECKPOINT (D-44)
---------------------------------
Sem opção de limiar na linha de comando, e `limiar is None` é erro — nunca um
0,5 implícito. Ver `inferencia.carregar_checkpoint`.

ÁRVORE LIMPA ANTES DA LEITURA (D-13, acrescentado em 2026-11-30)
---------------------------------------------------------------
Antes de qualquer registro do teste ser lido, `estado_da_arvore` tem de
devolver árvore limpa. Uma leitura com a árvore suja deixaria os números do
artigo sem rastreio até um commit, e a leitura única não tem conserto. Não há
opção que contorne. Origem: a rodada de treino da Trilha A de 18-19/11 rodou
com a árvore suja (só o `.docx` do artigo) e o aviso ficou nos artefatos.

REGISTRO GLOBAL E GUARDA DE SPLIT (Phase 06.1: D-80, D-91, D-92)
----------------------------------------------------------------
A trava por diretório acima só vale para o MESMO `--destino`: quem relia o teste
com outro destino passava (WR-01 do 05-REVIEW). Por isso, depois das validações
baratas e ANTES de `carregar_split_de_avaliacao`, esta CLI (1) recusa checkpoint
treinado noutro split que o do `--config` (`exigir_checkpoint_treinado_neste_split`:
as checagens de compatibilidade ignoram o caminho do split de propósito) e
(2) reserva a leitura no registro global (`reservar_leitura`, etapa
`inferencia`). A recusa de (1) não consome a reserva; uma falha DEPOIS de (2)
mantém a reserva, porque o teste pode ter sido tocado. Não existe opção que
reabra a leitura.

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import os

# Antes de QUALQUER import que traga o torch, pela mesma razão documentada em
# `treinamento/inferencia.py`: o cuBLAS lê a variável na inicialização. Se o
# valor divergir do de `inferencia.VALOR_CUBLAS`, `fixar_determinismo` recusa
# a execução em vez de declarar um determinismo que o processo não tem.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote; rodado
# como script, o diretório pai precisa entrar no sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao.dados_avaliacao import carregar_split_de_avaliacao  # noqa: E402
from avaliacao.registro_leituras import (  # noqa: E402
    caminho_split_do_checkpoint,
    exigir_checkpoint_treinado_neste_split,
    raiz_do_registro,
    reservar_leitura,
    sha256_de_arquivo,
)
from preprocessamento.materializar import escrever_csv, raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoExperimento,
    carregar_configuracao,
    resolver_raiz_saida,
)
from treinamento.inferencia import (  # noqa: E402
    ARQUIVO_INDICE_PREDICOES,
    ARQUIVO_METADADOS_PREDICOES,
    CHAVES_PREDICOES_JSON,
    COLUNAS_PREDICOES,
    SUBPASTA_PREDICOES,
    VAR_CUBLAS,
    carregar_checkpoint,
    deve_gravar_probabilidade,
    exigir_configuracao_compativel,
    exigir_predicoes_ausentes,
    fixar_determinismo,
    inferir,
)
from treinamento.proveniencia import commit_git, estado_da_arvore  # noqa: E402
from treinamento.sementes import fixar_sementes  # noqa: E402

# Derivada da localização deste módulo, nunca do cwd.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

# O único split desta CLI. A validação já tem porta própria em
# `treinamento/inferencia.py`; duas portas para o mesmo split seriam duas contas.
SPLIT_DESTA_CLI: str = "teste"


def _exigir_split_desta_cli(split: str) -> None:
    """Falha fechada (D-18): qualquer outro split é recusado, sem normalizar."""
    if split != SPLIT_DESTA_CLI:
        raise ValueError(
            f"esta CLI só infere o split {SPLIT_DESTA_CLI!r}; recebido {split!r}. "
            "Treino e validação são inferidos por treinamento/inferencia.py."
        )


def exigir_arvore_limpa(repositorio: Path) -> None:
    """D-13: a leitura única do teste só acontece com a árvore git limpa.

    Pública porque o caminho do nnU-Net (`converter_teste_nnunet.py`) lê o
    mesmo teste e tem de recusar pela mesma regra, com a mesma mensagem.
    """
    estado = estado_da_arvore(repositorio)
    if estado["arvore_suja"]:
        sujos = "\n  ".join(estado["arquivos_sujos"])
        raise RuntimeError(
            f"a árvore git em {repositorio} está suja; o teste congelado só é "
            "lido com a árvore limpa, para que as máscaras sejam rastreáveis até "
            "um commit (D-13). Commite ou remova as pendências e rode de novo. "
            f"Pendências (git status --porcelain):\n  {sujos}"
        )


def _resolver_caminho(valor: str) -> Path:
    """Relativo resolvido contra o REPOSITÓRIO, nunca contra o cwd."""
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho


def inferir_teste(
    caminho_checkpoint: Path,
    config: ConfiguracaoExperimento,
    *,
    destino: Path | None = None,
    device: str | None = None,
    split: str = SPLIT_DESTA_CLI,
    repositorio: Path = RAIZ_REPOSITORIO,
    raiz_registro: Path,
) -> Path:
    """Infere o teste congelado uma única vez e devolve `<destino>/predicoes/teste`.

    A ordem é parte do contrato: split, árvore limpa, checkpoint, trava de
    execução única por diretório, guarda de split do checkpoint (D-92) e reserva
    no registro global (D-80) são conferidos ANTES de
    `carregar_split_de_avaliacao` — um erro em qualquer um deles não pode custar
    a leitura. A reserva é a última: as recusas de pré-condição não a consomem.

    `repositorio` é parâmetro para que os testes apontem para um repositório
    git temporário (mesma razão de `treinamento.proveniencia`). `raiz_registro`
    é obrigatório e sem padrão: quem chama diz onde mora o registro global, e
    esquecê-lo é erro de chamada, e não um registro criado em lugar nenhum.
    """
    _exigir_split_desta_cli(split)
    exigir_arvore_limpa(Path(repositorio))

    # Ordem obrigatória (D-42): sementes, depois determinismo estrito.
    fixar_sementes(config.semente)
    fixar_determinismo()

    caminho_checkpoint = Path(caminho_checkpoint).resolve()
    modelo, ckpt = carregar_checkpoint(caminho_checkpoint)
    exigir_configuracao_compativel(config, ckpt["configuracao"])

    destino = Path(destino).resolve() if destino else caminho_checkpoint.parent
    raiz_split = destino / SUBPASTA_PREDICOES / split
    try:
        exigir_predicoes_ausentes(raiz_split, False)
    except ValueError as erro:
        # A mensagem original manda usar uma opção que esta CLI não tem.
        raise ValueError(
            f"o teste congelado já foi inferido neste destino ({erro}). Esta CLI "
            "não oferece opção de forçar: reinferir o teste é uma segunda "
            "leitura, e apagar o diretório à mão é decisão da pesquisadora."
        ) from erro

    commit_inferencia = commit_git(Path(repositorio))["commit"]

    caminho_split = _resolver_caminho(config.preprocessamento.caminho_split_interno)
    # D-92, ANTES da reserva: o checkpoint foi treinado neste mesmo split? As
    # checagens de `exigir_configuracao_compativel` ignoram o caminho do split.
    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=caminho_split,
        caminho_split_checkpoint=caminho_split_do_checkpoint(ckpt),
        repositorio=Path(repositorio),
    )
    # D-80: a trava é do split lido e do modelo que o lê, não do `--destino`.
    reservar_leitura(
        raiz_registro,
        caminho_split=caminho_split,
        split=split,
        sha256_checkpoint=sha256_de_arquivo(caminho_checkpoint),
        etapa="inferencia",
        contexto={"destino": str(destino), "commit_git": commit_inferencia},
    )

    # A ÚNICA leitura do split congelado neste módulo.
    registros = carregar_split_de_avaliacao(caminho_split, split)

    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    device = device or config.treino.device
    limiar = float(ckpt["limiar"])

    linhas = inferir(
        modelo,
        registros,
        config=config,
        raiz_cache=raiz_cache,
        destino=destino,
        split=split,
        limiar=limiar,
        device=device,
    )

    raiz_split.mkdir(parents=True, exist_ok=True)
    escrever_csv(raiz_split / ARQUIVO_INDICE_PREDICOES, COLUNAS_PREDICOES, linhas)

    contrato = {
        "limiar": limiar,
        "checkpoint": str(caminho_checkpoint),
        "epoca_do_checkpoint": int(ckpt["epoca"]),
        # Mesma semântica da U-Net de validação: o commit do TREINO, gravado
        # no checkpoint. O do código que leu o teste vem por cima, abaixo.
        "commit_git": str(ckpt["commit_git"]),
        "versao_torch": str(torch.__version__),
        "split": split,
        "n_imagens": len(linhas),
        "device": device,
        # Estado OBSERVADO, nunca a intenção (ver `inferencia.principal`).
        "determinismo": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get(VAR_CUBLAS),
        "caminho_split_interno": str(caminho_split),
        "probabilidade_gravada": deve_gravar_probabilidade(split),
    }
    # As 14 chaves na ordem do contrato, reordenadas pela constante: um literal
    # que coincidisse com ela só por escrita envelheceria em silêncio.
    metadados = {chave: contrato[chave] for chave in CHAVES_PREDICOES_JSON}
    metadados.update(
        {
            "commit_git_inferencia": commit_inferencia,
            "arvore_suja_inferencia": False,
        }
    )
    with (raiz_split / ARQUIVO_METADADOS_PREDICOES).open(
        "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n")

    return raiz_split


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso.

    Sem opção de limiar (D-44) e sem opção de forçar: ver a docstring do módulo.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Infere o teste congelado UMA vez a partir de um checkpoint calibrado "
            "da U-Net (SEG-04b, D-22, D-42, D-44)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="caminho do melhor.pth CALIBRADO; um limiar ausente é erro",
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "YAML do experimento (obrigatório, sem padrão: D-92); o split que ele "
            "declara tem de ser o mesmo em que o checkpoint foi treinado. Janela "
            "e pré-processamento são comparados com o checkpoint"
        ),
    )
    parser.add_argument(
        "--split",
        default=SPLIT_DESTA_CLI,
        help=f"existe só para ser recusado: o único valor aceito é {SPLIT_DESTA_CLI!r}",
    )
    parser.add_argument(
        "--destino",
        default=None,
        help="raiz das predições; por padrão, o diretório do próprio checkpoint",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="dispositivo do torch; por padrão, o declarado em treino.device",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="CHAVE=VALOR",
        help="override de configuração, repetível. Chave inexistente é erro.",
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)
    _exigir_split_desta_cli(opcoes.split)

    config = carregar_configuracao(
        str(_resolver_caminho(opcoes.config)), opcoes.overrides
    )
    raiz_split = inferir_teste(
        Path(opcoes.checkpoint),
        config,
        destino=Path(opcoes.destino) if opcoes.destino else None,
        device=opcoes.device,
        split=opcoes.split,
        raiz_registro=raiz_do_registro(resolver_raiz_saida(config.saida.raiz)),
    )
    print(f"inferir_teste: máscaras do teste congelado em {raiz_split} (sem probabilidade)")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
