"""Ponto de entrada do treino da Trilha A (D-60; molde de `execucao.py`).

Uso:
    uv run python 04-experimentos/treinamento/execucao_classificacao.py \\
        --config 04-experimentos/configuracoes/resnet50-binaria.yaml \\
        [--set chave=valor ...] [--prazo 2026-11-19T08:10]

`--config` não tem default: cada experimento cita o seu YAML versionado.
Não existe opção de split: o treino só fala com `dados.carregar_split`, que
recusa o teste congelado (D-22).

`--prazo` (ISO, hora local) é a janela de GPU: o laço para entre épocas se a
próxima e a calibração não couberem até lá (ver `laco_classificacao`).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento.configuracao import carregar_configuracao, resolver_raiz_saida  # noqa: E402
from treinamento.dados import carregar_split  # noqa: E402
from treinamento.execucao import RAIZ_REPOSITORIO, resolver_caminho_split  # noqa: E402
from treinamento.laco_classificacao import (  # noqa: E402
    COLUNAS_METRICAS_CLASSIFICACAO,
    treinar,
)
from treinamento.registro import criar_execucao  # noqa: E402
from treinamento.sementes import fixar_sementes  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treina uma tarefa da Trilha A (ResNet-50) e registra a execução (D-13)."
    )
    parser.add_argument("--config", required=True, help="YAML do experimento (D-11)")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="CHAVE=VALOR",
        help="override de configuração, repetível; chave inexistente é erro",
    )
    parser.add_argument(
        "--device", default=None,
        help="atalho para treino.device (ex.: cpu); sem ele vale o YAML",
    )
    parser.add_argument(
        "--prazo", default=None, type=datetime.fromisoformat,
        help="instante-limite (ISO, hora local) para encerrar o treino entre épocas",
    )
    parser.add_argument(
        "--exigir-arvore-limpa", dest="exigir_arvore_limpa", action="store_true",
        default=False, help="falha se a árvore git estiver suja (D-13)",
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)
    overrides = list(opcoes.overrides)
    if opcoes.device is not None:
        overrides.append(f"treino.device={opcoes.device}")
    config = carregar_configuracao(opcoes.config, overrides)
    if config.classificacao is None:
        raise ValueError(
            f"{opcoes.config} não declara o bloco `classificacao`; recebido None"
        )
    gerador = fixar_sementes(config.semente)
    execucao = criar_execucao(
        config,
        exigir_arvore_limpa=opcoes.exigir_arvore_limpa,
        repositorio=RAIZ_REPOSITORIO,
        colunas_metricas=COLUNAS_METRICAS_CLASSIFICACAO,
    )
    print(f"execucao: semente {execucao.semente}, diretório {execucao.diretorio}", flush=True)
    caminho_split = resolver_caminho_split(config)
    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    resultado = treinar(
        config,
        execucao,
        registros_treino=carregar_split(caminho_split, "treino"),
        registros_validacao=carregar_split(caminho_split, "validacao"),
        raiz_cache=raiz_cache,
        gerador=gerador,
        device=config.treino.device,
        prazo=opcoes.prazo,
    )
    print(
        f"execucao: melhor AUC de validação {resultado.melhor_auc:.4f} na época "
        f"{resultado.melhor_epoca} de {resultado.epocas_executadas} "
        f"({resultado.motivo_parada}); limiar {resultado.limiar}; "
        f"checkpoint em {resultado.caminho_melhor}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
