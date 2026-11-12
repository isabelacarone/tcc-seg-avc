"""Validação dos CSVs de split REAIS (PREP-05, critério 4 do ROADMAP).

Este é o "script que valida estratificação e ausência de duplicatas entre
splits". Ele roda sobre os CSVs efetivamente gerados, não sobre fixture: a
lógica já é coberta por `test_splits.py`, e o que falta — e é o que congela —
é a conferência do artefato real, antes do commit que torna a partição um fato.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: a verificação de duplicata entre splits usa
`sha256_pixeldata`, e não a coluna `chave` de `exclusoes.csv` nem
`sha256_origem` do índice.

- `chave` só existe nas 20 cópias **já excluídas**, então cruzar por ela
  passaria por construção, sempre, mesmo com uma duplicata solta. Uma
  verificação tautológica é pior que nenhuma: dá garantia falsa.
- `sha256_origem` é hash do arquivo inteiro, e cópias com o mesmo PixelData
  têm cabeçalho DICOM diferente — logo hashes diferentes, e a duplicata
  passaria despercebida.

Foi exatamente uma duplicata por conteúdo que contaminou a `External_Test`
(D-23), e a disjunção por `id` não a teria pego.

Sai com código ≠ 0 se qualquer verificação falhar.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

ID_CONTAMINADO = "12002"
TOTAL_EXTERNO_ESPERADO = 200
PROPORCOES = (("treino", 0.70), ("validacao", 0.15), ("teste", 0.15))
TOLERANCIA_POR_ESTRATO = 1


def _ler(caminho: Path) -> list[dict[str, str]]:
    with Path(caminho).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def validar(interno: Path, externo: Path, exclusoes: Path) -> tuple[bool, list[str]]:
    """Devolve (passou, linhas do relatório). Nenhuma verificação é pulada em silêncio."""
    internos = _ler(interno)
    externos = _ler(externo)
    excluidos = _ler(exclusoes)
    relatorio: list[str] = []
    falhas: list[str] = []

    def registrar(ok: bool, titulo: str, detalhe: str) -> None:
        relatorio.append(f"[{'OK  ' if ok else 'FALHA'}] {titulo}: {detalhe}")
        if not ok:
            falhas.append(titulo)

    relatorio.append(f"split_interno.csv: {len(internos)} linhas")
    relatorio.append(f"split_externo.csv: {len(externos)} linhas")

    # 1 — teste disjunto de treino e validação, por id.
    teste = {r["id"] for r in internos if r["split"] == "teste"}
    ajuste = {r["id"] for r in internos if r["split"] in ("treino", "validacao")}
    intersecao = teste & ajuste
    registrar(
        not intersecao,
        "1. teste disjunto de treino/validacao",
        f"{len(teste)} em teste, {len(ajuste)} em treino+validacao, "
        f"{len(intersecao)} em comum{'' if not intersecao else f' -> {sorted(intersecao)[:10]}'}",
    )

    # 2 — ausência de duplicata entre splits POR CONTEÚDO.
    hashes = Counter(r["sha256_pixeldata"] for r in internos + externos)
    repetidos = {chave: n for chave, n in hashes.items() if n > 1}
    ids_repetidos = sorted(
        r["id"] for r in internos + externos if r["sha256_pixeldata"] in repetidos
    )
    registrar(
        not repetidos,
        "2. sha256_pixeldata unico na uniao dos dois CSVs",
        f"{len(hashes)} hashes distintos em {len(internos) + len(externos)} imagens; "
        f"{len(repetidos)} repetidos{'' if not repetidos else f' -> ids {ids_repetidos[:10]}'}",
    )

    # 3 — proporções 70/15/15 por estrato, com o maior desvio reportado.
    maior_desvio = 0.0
    pior = ""
    for estrato in sorted({r["estrato"] for r in internos}):
        do_estrato = [r for r in internos if r["estrato"] == estrato]
        for nome, proporcao in PROPORCOES:
            quantidade = sum(1 for r in do_estrato if r["split"] == nome)
            desvio = abs(quantidade - proporcao * len(do_estrato))
            if desvio > maior_desvio:
                maior_desvio, pior = desvio, f"{estrato}/{nome} ({quantidade} de {len(do_estrato)})"
    registrar(
        maior_desvio <= TOLERANCIA_POR_ESTRATO,
        "3. proporcoes 70/15/15 por estrato",
        f"maior desvio {maior_desvio:.2f} imagem em {pior} (tolerancia {TOLERANCIA_POR_ESTRATO})",
    )

    # 4 — nenhum id do externo aparece no interno.
    ids_internos = {r["id"] for r in internos}
    vazados = sorted({r["id"] for r in externos} & ids_internos)
    registrar(
        not vazados,
        "4. External_Test fora do pool interno",
        f"{len(vazados)} ids em comum{'' if not vazados else f' -> {vazados[:10]}'}",
    )
    grupos_internos = sorted({r["grupo"] for r in internos})
    registrar(
        "External_Test" not in grupos_internos,
        "4b. grupo External_Test ausente do interno",
        f"grupos no interno: {grupos_internos}",
    )

    # 5 — a cópia contaminada de D-23 não está no pool interno.
    registrar(
        ID_CONTAMINADO not in ids_internos,
        "5. Bleeding/12002 ausente do pool interno (D-23)",
        f"id {ID_CONTAMINADO} {'ausente' if ID_CONTAMINADO not in ids_internos else 'PRESENTE'}",
    )

    # 6 — tamanho da validação externa. Menos de 200 não falha, mas precisa ter
    # razão registrada em exclusoes.csv: exclusão sem motivo versionado é
    # exatamente o que PREP-03 proíbe.
    motivos_externos = Counter(
        r["motivo"] for r in excluidos if r["grupo"] == "External_Test" and r["escopo"] == "total"
    )
    if len(externos) == TOTAL_EXTERNO_ESPERADO:
        registrar(True, "6. tamanho da validacao externa", f"{TOTAL_EXTERNO_ESPERADO} linhas (D-19)")
    else:
        faltantes = TOTAL_EXTERNO_ESPERADO - len(externos)
        registrar(
            faltantes == sum(motivos_externos.values()),
            "6. tamanho da validacao externa",
            f"{len(externos)} linhas ({faltantes} a menos); "
            f"exclusoes com escopo=total na External_Test: {dict(motivos_externos)}",
        )

    # 7 — toda exclusão de escopo total está ausente dos dois CSVs.
    ids_todos = ids_internos | {r["id"] for r in externos}
    totais = {r["id"] for r in excluidos if r["escopo"] == "total"}
    sobreviventes = sorted(totais & ids_todos)
    registrar(
        not sobreviventes,
        "7. exclusoes com escopo=total ausentes dos dois CSVs",
        f"{len(totais)} exclusoes totais; "
        f"{len(sobreviventes)} ainda presentes{'' if not sobreviventes else f' -> {sobreviventes[:10]}'}",
    )

    relatorio.append("")
    relatorio.append(
        "RESULTADO: todas as 7 verificacoes passaram"
        if not falhas
        else f"RESULTADO: {len(falhas)} verificacao(oes) falharam -> {falhas}"
    )
    return (not falhas), relatorio


def main(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("split_interno", type=Path)
    analisador.add_argument("split_externo", type=Path)
    analisador.add_argument("exclusoes", type=Path)
    opcoes = analisador.parse_args(argumentos)
    passou, relatorio = validar(opcoes.split_interno, opcoes.split_externo, opcoes.exclusoes)
    print("\n".join(relatorio))
    return 0 if passou else 1


if __name__ == "__main__":
    raise SystemExit(main())
