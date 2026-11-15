"""Ponto de entrada de uma execução de experimento (D-11, D-13; REPRO-03).

Monta a configuração efetiva a partir do YAML e dos overrides de `--set`, fixa
as sementes do protocolo, prepara o diretório da execução com os quatro
artefatos da D-13 e chama o laço de treino (`treinamento.laco`).

A ordem `carregar_configuracao → fixar_sementes → criar_execucao → treinar` é
obrigatória e verificada por construção: `criar_execucao` levanta
`RuntimeError` se as sementes não tiverem sido aplicadas (D-15), de modo que
inverter os dois primeiros passos não produz um artefato de proveniência que
afirma uma semente nunca aplicada.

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

from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoExperimento,
    carregar_configuracao,
    resolver_raiz_saida,
)
from treinamento.dados import carregar_split  # noqa: E402
from treinamento.laco import treinar  # noqa: E402
from treinamento.registro import criar_execucao  # noqa: E402
from treinamento.sementes import fixar_sementes  # noqa: E402

CONFIGURACAO_PADRAO = "04-experimentos/configuracoes/unet-base.yaml"

# Raiz do repositório derivada da localização DESTE módulo, nunca do diretório
# corrente: o script é invocável por caminho absoluto de qualquer pasta, e com
# `cwd` o git coletado seria o de outro repositório — um commit plausível e
# errado no artefato (b), com `--exigir-arvore-limpa` validando a árvore errada.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]


def resolver_caminho_split(config: ConfiguracaoExperimento) -> Path:
    """Caminho do `split_interno.csv` (D-47), absoluto ou relativo ao repositório.

    Um caminho relativo é resolvido contra `RAIZ_REPOSITORIO`, nunca contra o
    `cwd`, pela mesma razão já escrita no topo deste módulo. O ramo absoluto
    não é teórico: é como o smoke test aponta para um CSV sintético em
    `tmp_path`.

    Toda a resolução de caminho e a leitura do split moram AQUI; `laco.treinar`
    é puro quanto a isso e recebe os registros já carregados — é o que permite
    ao smoke test montar o cenário sem reimplementar a CLI.
    """
    caminho = Path(config.preprocessamento.caminho_split_interno)
    if caminho.is_absolute():
        return caminho
    return RAIZ_REPOSITORIO / caminho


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
    # O gerador devolvido por `fixar_sementes` NÃO pode ser descartado: é ele
    # que o DataLoader exige em par com `worker_init_fn=semear_worker`, e sem
    # esse par a augmentação deixa de ser reprodutível com `n_workers > 0`.
    gerador = fixar_sementes(config.semente)
    execucao = criar_execucao(
        config,
        exigir_arvore_limpa=opcoes.exigir_arvore_limpa,
        repositorio=RAIZ_REPOSITORIO,
    )

    print(f"execucao: semente {execucao.semente}, diretório {execucao.diretorio}")

    caminho_split = resolver_caminho_split(config)
    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    resultado = treinar(
        config,
        execucao,
        # `carregar_split`, nunca `ler_registros`: a guarda da D-22 mora na
        # primeira, e é ela que torna o teste congelado inalcançável daqui.
        registros_treino=carregar_split(caminho_split, "treino"),
        registros_validacao=carregar_split(caminho_split, "validacao"),
        raiz_cache=raiz_cache,
        gerador=gerador,
        device=config.treino.device,
    )

    print(
        f"execucao: melhor Dice de validação {resultado.melhor_dice:.4f} na época "
        f"{resultado.melhor_epoca} de {resultado.epocas_executadas} executadas; "
        f"checkpoint em {resultado.caminho_melhor}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
