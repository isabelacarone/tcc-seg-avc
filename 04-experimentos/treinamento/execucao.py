"""Ponto de entrada de uma execução de experimento (D-11, D-13; REPRO-03).

Monta a configuração efetiva a partir do YAML e dos overrides de `--set`, fixa
as sementes do protocolo e prepara o diretório da execução com os quatro
artefatos da D-13. **O laço de treino não pertence a esta fase** — a Phase 3 o
preenche; aqui o ponto de entrada apenas prepara e registra.

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/treinamento/execucao.py \\
        --config 04-experimentos/configuracoes/unet-base.yaml \\
        --set treino.batch_size=2 \\
        --exigir-arvore-limpa

`--exigir-arvore-limpa` é opt-in e desligada por padrão: na exploração diária
uma árvore suja só gera aviso, mas nas rodadas de resultados da Phase 5 ela
deve ser ligada para garantir que nenhum número do artigo venha de código não
commitado.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Rodado como script, o Python coloca `04-experimentos/treinamento/` em
# sys.path[0], e `from treinamento...` não resolve. Inserir o diretório pai
# (`04-experimentos/`) corrige isso. É a mesma consequência da D-16 já tratada
# em 04-experimentos/integridade/gerar_manifesto.py: `04-experimentos` começa
# com dígito e nunca pode ser um pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treinamento.configuracao import carregar_configuracao  # noqa: E402
from treinamento.registro import criar_execucao  # noqa: E402
from treinamento.sementes import fixar_sementes  # noqa: E402

CONFIGURACAO_PADRAO = "04-experimentos/configuracoes/unet-base.yaml"

# Raiz do repositório derivada da localização DESTE módulo, nunca do diretório
# corrente: o script é invocável por caminho absoluto de qualquer pasta, e com
# `cwd` o git coletado seria o de outro repositório — um commit plausível e
# errado no artefato (b), com `--exigir-arvore-limpa` validando a árvore errada.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepara e registra uma execução de experimento: configuração "
            "efetiva, sementes, proveniência e arquivo de métricas (D-13)."
        )
    )
    parser.add_argument(
        "--config",
        default=CONFIGURACAO_PADRAO,
        help="caminho do YAML de configuração do experimento (D-11)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="CHAVE=VALOR",
        help=(
            "override de configuração, repetível (ex.: treino.batch_size=2). "
            "Chave inexistente é erro, nunca parâmetro novo."
        ),
    )
    parser.add_argument(
        "--exigir-arvore-limpa",
        dest="exigir_arvore_limpa",
        action="store_true",
        default=False,
        help=(
            "falha se a árvore de trabalho git estiver suja; ligar nas rodadas "
            "de resultados da Phase 5 (D-13)"
        ),
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    parser = construir_parser()
    opcoes = parser.parse_args(argumentos)

    config = carregar_configuracao(opcoes.config, opcoes.overrides)
    fixar_sementes(config.semente)
    execucao = criar_execucao(
        config,
        exigir_arvore_limpa=opcoes.exigir_arvore_limpa,
        repositorio=RAIZ_REPOSITORIO,
    )

    print(f"execucao: semente {execucao.semente}, diretório {execucao.diretorio}")
    print("execucao: laço de treino não implementado nesta fase (Phase 3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
