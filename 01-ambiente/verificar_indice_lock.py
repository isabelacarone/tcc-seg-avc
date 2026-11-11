"""Asserção executável de que o índice do PyTorch não contaminou o lock (D-03).

O `pyproject.toml` declara o índice `download.pytorch.org/whl/cu130` com
`explicit = true`, justamente para que ele sirva apenas os pacotes mapeados em
`[tool.uv.sources]`. Sem essa restrição, o `uv` procuraria TODOS os pacotes
nesse mirror e poderia resolver versões antigas de numpy ou pillow a partir
dele — mudando silenciosamente o ambiente que gerou os resultados do artigo.

Este script substitui a instrução em prosa "inspecionar o lock" por uma
verificação que falha com código ≠ 0 e nomeia os infratores. Pacotes
`nvidia-*` são legítimos: são as dependências de runtime CUDA que o próprio
torch arrasta do mesmo índice.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

# Host do índice oficial do PyTorch, o único mirror de terceiros no lock.
HOST_INDICE_PYTORCH = "pytorch.org"

# Pacotes que PODEM vir do índice do PyTorch: os dois mapeados em
# [tool.uv.sources] mais as bibliotecas de runtime CUDA que o torch arrasta.
PACOTES_PERMITIDOS = frozenset({"torch", "torchvision"})
PREFIXO_PERMITIDO = "nvidia-"


def pacote_e_permitido(nome: str) -> bool:
    """Decide se um pacote servido pelo índice do PyTorch é legítimo."""
    return nome in PACOTES_PERMITIDOS or nome.startswith(PREFIXO_PERMITIDO)


def urls_do_pacote(pacote: dict) -> list[str]:
    """Todas as URLs de origem declaradas para um pacote do lock.

    O `uv.lock` registra a procedência em dois lugares: `source.registry`
    (o índice que resolveu o pacote) e a URL de cada wheel/sdist. Ambos são
    inspecionados porque um índice pode aparecer só num deles.
    """
    urls: list[str] = []

    origem = pacote.get("source", {})
    if isinstance(origem, dict):
        for valor in origem.values():
            if isinstance(valor, str):
                urls.append(valor)

    for chave in ("wheels", "sdist"):
        artefatos = pacote.get(chave)
        if isinstance(artefatos, dict):
            artefatos = [artefatos]
        if isinstance(artefatos, list):
            for artefato in artefatos:
                url = artefato.get("url") if isinstance(artefato, dict) else None
                if isinstance(url, str):
                    urls.append(url)

    return urls


def encontrar_infratores(caminho_lock: Path) -> list[str]:
    """Pacotes não-torch servidos pelo índice do PyTorch, em ordem alfabética."""
    if not caminho_lock.is_file():
        raise ValueError(f"lock não é um arquivo: {caminho_lock}")

    with caminho_lock.open("rb") as fh:
        lock = tomllib.load(fh)

    infratores: set[str] = set()
    for pacote in lock.get("package", []):
        nome = pacote.get("name", "")
        if pacote_e_permitido(nome):
            continue
        if any(HOST_INDICE_PYTORCH in url for url in urls_do_pacote(pacote)):
            infratores.add(nome)

    return sorted(infratores)


def main() -> int:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument(
        "lock",
        nargs="?",
        default="uv.lock",
        type=Path,
        help="caminho do uv.lock a inspecionar (padrão: uv.lock)",
    )
    argumentos = analisador.parse_args()

    infratores = encontrar_infratores(argumentos.lock)
    if infratores:
        print(
            f"CONTAMINACAO: {len(infratores)} pacote(s) nao-torch servidos pelo "
            f"indice do PyTorch em {argumentos.lock}:"
        )
        for nome in infratores:
            print(f"  - {nome}")
        print("Verifique `explicit = true` em [[tool.uv.index]] do pyproject.toml.")
        return 1

    print(f"OK: nenhum pacote nao-torch servido por {HOST_INDICE_PYTORCH}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
