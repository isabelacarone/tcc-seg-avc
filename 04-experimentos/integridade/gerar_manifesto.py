"""Geração do manifesto de integridade da base (REPRO-02).

Registra, por arquivo de `02-dados/dataset/`, o caminho relativo em forma
POSIX, o tamanho em bytes e o SHA-256 do arquivo completo (D-06). Hash do
arquivo inteiro, e não só do `PixelData`, para detectar também alteração de
metadados DICOM e cobrir PNG/OVERLAY/MASKS.

O CSV resultante é commitado e passa a ser a fonte de verdade da integridade
da base, que em si fica fora do versionamento (D-08). Não é extensão de
`auditoria-base/auditar_base.py`, que hasheia MD5 do `PixelData`: é outra
garantia, com outro alvo.

Decisões de implementação que o código não revela
-------------------------------------------------
- A travessia é cega à taxonomia de pastas: não há lista fixa de grupos nem
  subpasta `DICOM` embutida, para que o manifesto continue correto se a base
  mudar de organização. Ela é, porém, explícita quanto ao ambiente — exclui
  lixo de sistema e não segue junction/symlink (ver `listar_arquivos`).
- Sem paralelismo. Economizaria ~40 s no pior caso e custaria a ordenação
  determinística, da qual depende o diff do git e o teste de determinismo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

COLUNAS_MANIFESTO = ("caminho", "bytes", "sha256")

# Lixo de sistema do Windows/macOS, excluido do manifesto: muda por conta do
# sistema e do sync, nao da base. O proprio .gitignore do projeto o reconhece.
ARQUIVOS_DE_SISTEMA = frozenset({"desktop.ini", "thumbs.db", ".ds_store"})


def sha256_do_arquivo(caminho: Path) -> str:
    """SHA-256 hexadecimal do arquivo completo.

    Usa `hashlib.file_digest` (Python 3.11+), que lê em blocos liberando a GIL
    e mede ~277 MB/s nesta base, contra ~117 MB/s de um laço manual de 1 MiB —
    2,4× mais rápido, medido sobre os 1,53 GB da base real.
    """
    with caminho.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def listar_arquivos(raiz: Path) -> list[Path]:
    """Arquivos da base em ordem determinística de caminho POSIX relativo.

    Travessia própria em vez de `rglob("*")` por duas restrições do ambiente
    que o padrão não cobre:

    - **Lixo de sistema** (`desktop.ini`, `Thumbs.db`) muda por conta do
      Windows e do sync, não da base, e entraria no manifesto produzindo
      divergências `sobrando`/`divergente` espúrias — ruído que treina o
      operador a ignorar o verificador antes de uma rodada de resultados.
    - **Junction e symlink de diretório** são seguidos por `rglob`, o que
      duplicaria arquivos no manifesto ou recursaria sem fim.
    """
    if not raiz.is_dir():
        raise ValueError(f"raiz da base não é um diretório: {raiz}")

    arquivos: list[Path] = []
    pendentes = [raiz]
    while pendentes:
        atual = pendentes.pop()
        with os.scandir(atual) as entradas:
            for entrada in entradas:
                if entrada.is_symlink() or os.path.isjunction(entrada.path):
                    continue
                if entrada.is_dir():
                    pendentes.append(Path(entrada.path))
                elif entrada.is_file():
                    if entrada.name.lower() in ARQUIVOS_DE_SISTEMA:
                        continue
                    arquivos.append(Path(entrada.path))
    arquivos.sort(key=lambda caminho: caminho.relative_to(raiz).as_posix())
    return arquivos


def gerar_manifesto(raiz: Path, destino: Path) -> int:
    """Grava o manifesto de `raiz` em `destino` e devolve o número de arquivos."""
    arquivos = listar_arquivos(raiz)
    # newline="" é obrigatório no Windows: sem isso o módulo csv grava
    # "\r\r\n" e o diff do git fica poluído.
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.writer(fh, lineterminator="\n")
        escritor.writerow(COLUNAS_MANIFESTO)
        for arquivo in arquivos:
            escritor.writerow(
                (
                    arquivo.relative_to(raiz).as_posix(),
                    arquivo.stat().st_size,
                    sha256_do_arquivo(arquivo),
                )
            )
    return len(arquivos)


def main() -> int:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("raiz", type=Path, help="raiz da base a percorrer")
    analisador.add_argument("destino", type=Path, help="CSV de manifesto a gravar")
    argumentos = analisador.parse_args()

    total = gerar_manifesto(argumentos.raiz, argumentos.destino)
    print(f"{total} arquivos registrados em {argumentos.destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
