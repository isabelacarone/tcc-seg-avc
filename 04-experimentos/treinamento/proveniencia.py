"""Coleta de proveniência de cada execução (D-13; REPRO-03).

Captura, no instante da execução: commit git e estado da árvore de trabalho,
versões dos pacotes relevantes e do ambiente completo, e identificação de
Python/CUDA/GPU. Sem isso, um número do artigo não é rastreável até o código
que o produziu.

Correspondência com o checklist CLAIM 2024
------------------------------------------
- **Item 23** (software libraries, frameworks and packages): `versoes_pacotes`
  para a tabela legível do artigo e `distribuicoes_instaladas` para o dump
  completo, inclusive transitivas, que é o que o item realmente pede;
  `ambiente_execucao` acrescenta a descrição de hardware.
- **Item 25** (details of training approach): atendido em conjunto com a cópia
  da configuração efetiva gravada por `registro.py`.
- **Item 42** (reference to the full study protocol): o commit registrado aqui
  é o que liga o número do artigo ao repositório e aos YAMLs versionados.

Por que `git status --porcelain` e não `git describe --dirty`
------------------------------------------------------------
`--dirty` **ignora arquivos não rastreados**. Um módulo novo, ainda não
adicionado ao índice, deixaria a árvore marcada como "limpa" — e é exatamente
esse o cenário que invalida a rastreabilidade de um resultado, porque o código
que rodou não existe em nenhum commit. `git status --porcelain` enxerga o
arquivo não rastreado e é por isso a única forma usada aqui.

Por que todas as funções aceitam `repositorio`
----------------------------------------------
O diretório do repositório é parâmetro (`None` = diretório corrente) para que
os testes apontem para um repositório git temporário. Sem isso, um teste de
"árvore suja" leria o estado do repositório REAL no meio da execução e
passaria ou falharia conforme trabalho em andamento sem relação com o teste.

A interface é sempre `dict` — nunca `print`. A serialização usa
`ensure_ascii=False` para que texto em português não vire escape `\\uXXXX` num
artefato que é lido por pessoas.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Sequence

# Pacotes que entram na tabela de ambiente do artigo (CLAIM 2024, item 23).
PACOTES_RELEVANTES = (
    "torch",
    "torchvision",
    "pydicom",
    "numpy",
    "scipy",
    "scikit-image",
    "pandas",
    "pillow",
    "simpleitk",
    "matplotlib",
    "pyyaml",
    "pytest",
)

# Tempo limite dos comandos git: um repositório muito grande ou um git travado
# não devem pendurar o início de um treino.
TIMEOUT_GIT_SEGUNDOS = 20


def _git(*argumentos: str, repositorio: Path | None = None) -> str:
    """Executa um comando git e devolve a saída, com erro explicativo."""
    # `git` ausente do PATH e timeout sao reerguidos com contexto: sem isso o
    # treino aborta com um traceback que nao diz que o problema esta na coleta
    # de proveniencia, e nao no modelo.
    try:
        resultado = subprocess.run(
            ("git", *argumentos),
            cwd=str(repositorio) if repositorio is not None else None,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_GIT_SEGUNDOS,
        )
    except FileNotFoundError as erro:
        raise RuntimeError(
            "git não encontrado no PATH; a proveniência da D-13 não pode ser "
            f"coletada (comando: git {' '.join(argumentos)})"
        ) from erro
    except subprocess.TimeoutExpired as erro:
        raise RuntimeError(
            f"git {' '.join(argumentos)} excedeu {TIMEOUT_GIT_SEGUNDOS}s em "
            f"{repositorio or 'diretório corrente'}"
        ) from erro
    if resultado.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(argumentos)} falhou (código {resultado.returncode}); "
            f"stderr: {resultado.stderr.strip()!r}"
        )
    return resultado.stdout.strip()


def commit_git(repositorio: Path | None = None) -> dict[str, Any]:
    """Commit, forma curta, branch e raiz da árvore em `repositorio`.

    `raiz_arvore` (`git rev-parse --show-toplevel`) é gravada junto do commit
    porque o commit sozinho não prova DE QUAL árvore ele veio: um commit
    plausível coletado no repositório errado é indistinguível do correto no
    artefato (b) da D-13.
    """
    return {
        "commit": _git("rev-parse", "HEAD", repositorio=repositorio),
        "commit_curto": _git("rev-parse", "--short", "HEAD", repositorio=repositorio),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", repositorio=repositorio),
        "raiz_arvore": _git("rev-parse", "--show-toplevel", repositorio=repositorio),
    }


def estado_da_arvore(repositorio: Path | None = None) -> dict[str, Any]:
    """Estado da árvore de trabalho por `git status --porcelain`.

    `--untracked-files=normal` é explícito justamente porque o arquivo não
    rastreado é o caso que importa (ver a docstring do módulo).
    """
    pendencias = _git(
        "status",
        "--porcelain",
        "--untracked-files=normal",
        repositorio=repositorio,
    )
    arquivos_sujos = pendencias.splitlines()
    return {
        "arvore_suja": bool(arquivos_sujos),
        "arquivos_sujos": arquivos_sujos,
    }


def proveniencia_git(repositorio: Path | None = None) -> dict[str, Any]:
    """Commit + estado da árvore num só dicionário (artefato (b) da D-13)."""
    return {**commit_git(repositorio), **estado_da_arvore(repositorio)}


def versoes_pacotes(
    pacotes: Sequence[str] = PACOTES_RELEVANTES,
) -> dict[str, str | None]:
    """Versões instaladas pelos metadados de distribuição do ambiente ativo.

    `importlib.metadata` lê o ambiente realmente ativo, sem subprocesso e sem
    depender de `pip` estar instalado na venv do uv. Pacote ausente resulta em
    `None` **registrado explicitamente** em vez de omitido: a ausência também é
    informação de proveniência, e um teste que a interprete como falha de
    coleta estaria lendo errado.
    """
    versoes: dict[str, str | None] = {}
    for pacote in pacotes:
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = None
    return versoes


def distribuicoes_instaladas() -> dict[str, str | None]:
    """Todas as distribuições do ambiente, inclusive transitivas (item 23).

    Dois casos-limite que o código trata de propósito: um `.dist-info`
    truncado deixa `distribuicao.metadata` inutilizável, e abortar a coleta
    inteira por causa de um pacote irrelevante seria perder a proveniência
    toda; e o mesmo nome visível em dois caminhos do `sys.path` era
    sobrescrito em silêncio, escondendo justamente o conflito de versões que
    mais interessa registrar.
    """
    completo: dict[str, str | None] = {}
    for distribuicao in metadata.distributions():
        try:
            metadados = distribuicao.metadata
            nome = metadados["Name"] if metadados is not None else None
        except Exception:
            continue
        if not nome:
            continue
        anterior = completo.get(nome)
        if anterior is not None and anterior != distribuicao.version:
            completo[nome] = f"{anterior} / {distribuicao.version} (DUPLICADO)"
        else:
            completo[nome] = distribuicao.version
    return dict(sorted(completo.items(), key=lambda par: par[0].lower()))


def ambiente_execucao() -> dict[str, Any]:
    """Python, sistema, torch, CUDA e GPUs detectadas.

    Reporta ausência de GPU sem levantar, para que a coleta funcione em
    máquina sem CUDA (os testes desta fase rodam em CPU).
    """
    # Import local: a coleta de proveniência de integridade não precisa de
    # torch, e importá-lo no topo custaria segundos a quem só quer o commit.
    import torch

    informacoes: dict[str, Any] = {
        "python": platform.python_version(),
        "sistema": f"{platform.system()} {platform.release()}",
        "maquina": platform.machine(),
        "processador": platform.processor(),
        "torch": torch.__version__,
        "cuda_compilada": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_disponivel": bool(torch.cuda.is_available()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "determinismo_estrito": bool(torch.are_deterministic_algorithms_enabled()),
        "arquiteturas_suportadas": [],
        "gpus": [],
    }
    if torch.cuda.is_available():
        informacoes["arquiteturas_suportadas"] = list(torch.cuda.get_arch_list())
        for indice in range(torch.cuda.device_count()):
            propriedades = torch.cuda.get_device_properties(indice)
            informacoes["gpus"].append(
                {
                    "nome": propriedades.name,
                    "capacidade": f"{propriedades.major}.{propriedades.minor}",
                    "memoria_total_gb": round(propriedades.total_memory / 1024**3, 2),
                }
            )
    return informacoes


def coletar_proveniencia(repositorio: Path | None = None) -> dict[str, Any]:
    """Dicionário completo de proveniência de uma execução (D-13)."""
    return {
        "git": proveniencia_git(repositorio),
        "pacotes_relevantes": versoes_pacotes(),
        "ambiente": ambiente_execucao(),
        "distribuicoes_instaladas": distribuicoes_instaladas(),
    }


def serializar(dados: dict[str, Any]) -> str:
    """JSON legível em português: `ensure_ascii=False` e indentação de 2."""
    return json.dumps(dados, ensure_ascii=False, indent=2, sort_keys=False)
