"""Verificação sob demanda da integridade da base contra o manifesto (D-10).

Compara o disco com `02-dados/manifesto_integridade.csv` e reporta três
categorias **separadas**, porque elas exigem reações diferentes:

1. `faltando`   — está no manifesto, ausente no disco (base incompleta).
2. `sobrando`   — está no disco, ausente do manifesto (arquivo novo ou lixo).
3. `divergente` — está nos dois, com tamanho ou hash diferente. O caso grave:
   significa que o conteúdo mudou sob o mesmo nome.

Rodar sob demanda (não a cada treino): depois de mover a base, ao trocar de
máquina e antes de qualquer rodada de resultados finais. Custo medido na base
real: ~5,5 s com cache quente, ~50 s a frio.

Sai com código ≠ 0 se qualquer categoria for não-vazia — o script existe para
ser usado em cadeia de verificação, não só para ser lido.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# `04-experimentos` não é um nome de pacote Python válido (começa com dígito),
# então o diretório entra no sys.path para que `integridade` seja importável.
# O pytest faz o equivalente via [tool.pytest.ini_options] pythonpath.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integridade.gerar_manifesto import (  # noqa: E402
    COLUNAS_MANIFESTO,
    listar_arquivos,
    sha256_do_arquivo,
)


def ler_manifesto(caminho_manifesto: Path) -> dict[str, tuple[int, str]]:
    """Mapeia caminho POSIX relativo -> (tamanho em bytes, sha256) do manifesto."""
    if not caminho_manifesto.is_file():
        raise ValueError(f"manifesto não é um arquivo: {caminho_manifesto}")

    registros: dict[str, tuple[int, str]] = {}
    with caminho_manifesto.open("r", encoding="utf-8", newline="") as fh:
        leitor = csv.reader(fh)
        cabecalho = next(leitor, None)
        if cabecalho is None or tuple(cabecalho) != COLUNAS_MANIFESTO:
            raise ValueError(
                f"cabeçalho do manifesto deve ser {COLUNAS_MANIFESTO}; "
                f"recebido {cabecalho}"
            )
        for linha in leitor:
            if len(linha) != len(COLUNAS_MANIFESTO):
                raise ValueError(
                    f"linha do manifesto deve ter {len(COLUNAS_MANIFESTO)} "
                    f"colunas; recebido {linha}"
                )
            caminho, tamanho, sha256 = linha
            registros[caminho] = (int(tamanho), sha256)
    return registros


def comparar_com_disco(
    raiz: Path, caminho_manifesto: Path
) -> tuple[list[str], list[str], list[str]]:
    """Devolve (faltando, sobrando, divergente) em ordem determinística."""
    registros = ler_manifesto(caminho_manifesto)
    no_disco = {
        arquivo.relative_to(raiz).as_posix(): arquivo for arquivo in listar_arquivos(raiz)
    }

    faltando = sorted(set(registros) - set(no_disco))
    sobrando = sorted(set(no_disco) - set(registros))

    divergente: list[str] = []
    for caminho in sorted(set(registros) & set(no_disco)):
        tamanho_esperado, sha256_esperado = registros[caminho]
        arquivo = no_disco[caminho]

        # Tamanho antes do hash: tamanho diferente já é divergência e dispensa
        # ler o arquivo inteiro. Em corrupção em massa a verificação termina
        # quase instantaneamente.
        tamanho_real = arquivo.stat().st_size
        if tamanho_real != tamanho_esperado:
            divergente.append(
                f"{caminho}: tamanho esperado {tamanho_esperado}; "
                f"recebido {tamanho_real}"
            )
            continue

        sha256_real = sha256_do_arquivo(arquivo)
        if sha256_real != sha256_esperado:
            divergente.append(
                f"{caminho}: sha256 esperado {sha256_esperado}; "
                f"recebido {sha256_real}"
            )

    return faltando, sobrando, divergente


def main() -> int:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("raiz", type=Path, help="raiz da base a verificar")
    analisador.add_argument(
        "manifesto", type=Path, help="CSV de manifesto usado como referência"
    )
    analisador.add_argument(
        "--limite-exemplos",
        type=int,
        default=10,
        help="quantos itens de cada categoria listar (padrão: 10)",
    )
    argumentos = analisador.parse_args()

    faltando, sobrando, divergente = comparar_com_disco(
        argumentos.raiz, argumentos.manifesto
    )

    categorias = (
        ("faltando (no manifesto, ausente no disco)", faltando),
        ("sobrando (no disco, ausente do manifesto)", sobrando),
        ("divergente (tamanho ou hash diferente)", divergente),
    )
    for rotulo, itens in categorias:
        print(f"{rotulo}: {len(itens)}")
        for item in itens[: argumentos.limite_exemplos]:
            print(f"  - {item}")
        if len(itens) > argumentos.limite_exemplos:
            print(f"  ... e {len(itens) - argumentos.limite_exemplos} outros")

    if faltando or sobrando or divergente:
        print("INTEGRIDADE COMPROMETIDA: a base divergiu do manifesto.")
        return 1

    print("OK: a base corresponde exatamente ao manifesto.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
