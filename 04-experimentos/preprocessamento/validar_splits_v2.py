"""Validação de aceite do split v2 (PREP-05; D-75, D-76), antes de qualquer retreino.

Roda sobre os CSVs v2 efetivamente gerados e confere o que o gerador promete:
nenhum pseudo-paciente dividido entre lados e **zero** gêmeo (r >= τ) entre o treino
e a validação/teste, e entre o interno e a External_Test. Sai com código != 0 se
qualquer verificação falhar.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: o recálculo dos gêmeos vem do **cache HU**, por
um caminho de código separado do gerador, e não do `arestas.csv`. Reaproveitar o
grafo do gerador seria verificação tautológica: o gerador agrupa por aquelas
mesmas arestas, então "nenhuma aresta cruza os lados" passaria por construção,
inclusive com uma aresta faltando no CSV. É o mesmo defeito que `validar_splits.py`
documenta para a coluna `chave`. Por isso este módulo **não importa** o módulo do
grafo nem o gerador: tem a própria representação da D-84 (janela WL 40/WW 80 em
[0, 1], médias em blocos 8x8, centrar e normalizar, float64) e o próprio Pearson
por balde de assinatura (o produto de dois vetores centrados e de norma 1 é o r).
O r é comparado a τ depois de arredondado a 6 casas, a mesma definição de aresta
do grafo; como o arredondamento é monótono, isso nunca deixa passar um par que o
grafo ligaria.

A checagem usa só pixels e metadados: sem modelo, não escolhe nada (D-75), e por
isso pode rodar sobre o teste v2 sem gastar a leitura única dele.

Verificações (reprovam): 1 teste disjunto de treino/validação; 2 `sha256_pixeldata`
único; 3 cada pseudo-paciente com um único split (3b: `pseudo_pacientes.csv`
consistente); 4 External_Test fora do interno e completa; 5 exclusões totais
ausentes; 6 zero gêmeo r >= τ entre treino e validação/teste; 7 zero gêmeo r >= τ
entre interno e externo, que só vira LIMITAÇÃO relatada se a pesquisadora recusou
a D-85 na escalada (`decisao_escalada = "nao-aplicar"`); 8 os cinco arquivos do v1
com o sha256 de 2026-12-02. Só relatos: a fração com r >= 0,90 (vazamento residual
abaixo de τ, limitação da D-75), os desvios por classe e por estrato do grupo
(D-73) e o perfil de tamanho de grupo por lado (ALERTA se passar de 3 pp).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.auditoria_cega import exigir_gate_aprovado  # noqa: E402
from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento.configuracao import resolver_contido, resolver_raiz_saida  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
SUBPASTA_V2 = RAIZ_REPOSITORIO / "02-dados" / "splits" / "v2"
SPLITS_V1 = RAIZ_REPOSITORIO / "02-dados" / "splits"

# sha256 completos do v1, conferidos em 2026-12-02 (D-76): o v1 fica citável.
SHA256_V1 = {
    "split_interno.csv": "e6f1ce79e7b339c2d1f1d5435665977094cb87992d73699fbd274ce56db53051",
    "split_externo.csv": "999fc3535c72520b376019f95d4c2b8d76eb6ee4964e06562292c2ee6818a770",
    "exclusoes.csv": "dc7986945998109485e330d77063f1da0c0a81253054bf958e5b5692457598ff",
    "estratos.json": "fc654d1f742027dca0d215f1b14093e28e4a64ec99828888d5e90b3345fa8788",
    "nnunet/splits_final.json": "6f1a79d4c9ba8f6972f64eb1ec08f800a79e56bd2197c3208ead0f020c811205",
}

DECISOES_ESCALADA = ("nao-aplicavel", "aplicar", "nao-aplicar")
TOTAL_EXTERNO_ESPERADO = 200
PROPORCOES = (("treino", 0.70), ("validacao", 0.15), ("teste", 0.15))
LADOS_DE_AVALIACAO = ("validacao", "teste")
PISO_RESIDUAL = 0.90
TOLERANCIA_PERFIL = 0.03
VERSAO_CACHE_PADRAO = "v1"

# Representação da D-84, reimplementada aqui de propósito (ver o cabeçalho).
HU_JANELA_LARGURA = 80.0
LADO_BLOCO = 8
CASAS_R = 6
NORMA_MINIMA = 1e-8
LINHAS_POR_BLOCO_DO_PRODUTO = 1024
MAX_PARES_LISTADOS = 10


def _ler(caminho: Path) -> list[dict[str, str]]:
    with Path(caminho).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _sha256(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def _vetor_normalizado(hu: np.ndarray) -> np.ndarray:
    """HU -> vetor float64 centrado e de norma 1 (janela WL 40/WW 80, blocos 8x8)."""
    hu = np.asarray(hu)
    if hu.ndim != 2 or hu.shape[0] % LADO_BLOCO or hu.shape[1] % LADO_BLOCO:
        raise ValueError(f"imagem 2-D com lados múltiplos de {LADO_BLOCO} esperada; forma {hu.shape}")
    janela = np.clip(hu.astype(np.float64) / HU_JANELA_LARGURA, 0.0, 1.0)
    linhas, colunas = hu.shape
    soma = janela.reshape(linhas // LADO_BLOCO, LADO_BLOCO, colunas // LADO_BLOCO, LADO_BLOCO)
    medias = soma.sum(axis=(1, 3)).ravel() / (LADO_BLOCO * LADO_BLOCO)
    centrado = medias - medias.mean()
    norma = float(np.sqrt(np.dot(centrado, centrado)))
    if norma < NORMA_MINIMA:
        raise ValueError("imagem de variância zero: Pearson indefinido")
    return centrado / norma


def _pares_a_partir_do_cache(
    imagens: Sequence[Mapping[str, str]],
    assinatura_de: Mapping[str, str],
    raiz_cache: Path,
    *,
    piso: float,
) -> list[tuple[str, str, float]]:
    """Pares `(id_a, id_b, r)` de mesma assinatura com r >= piso, recalculados dos pixels.

    Só imagens num balde de assinatura com 2 ou mais membros são lidas do cache.
    """
    baldes: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for imagem in imagens:
        identificador = imagem["id"]
        if identificador not in assinatura_de:
            raise ValueError(f"imagem {identificador} sem assinatura em assinaturas.csv")
        baldes[assinatura_de[identificador]].append(imagem)

    pares: list[tuple[str, str, float]] = []
    for assinatura in sorted(baldes):
        membros = sorted(baldes[assinatura], key=lambda m: m["id"])
        if len(membros) < 2:
            continue
        lidos = []
        for membro in membros:
            caminho = resolver_contido(
                raiz_cache, membro["caminho_hu"], descricao="caminho_hu do split v2"
            )
            try:
                lidos.append(_vetor_normalizado(np.load(caminho)))
            except ValueError as erro:
                raise ValueError(f"imagem {membro['id']}: {erro}") from erro
        if len({vetor.size for vetor in lidos}) != 1:
            raise ValueError(f"assinatura {assinatura}: imagens com tamanhos diferentes no cache")
        vetores = np.vstack(lidos)
        indices = np.arange(len(membros))
        for inicio in range(0, len(membros), LINHAS_POR_BLOCO_DO_PRODUTO):
            fim = min(inicio + LINHAS_POR_BLOCO_DO_PRODUTO, len(membros))
            r = np.round(np.dot(vetores[inicio:fim], vetores.T), CASAS_R)
            candidatos = (r >= piso) & (indices[inicio:fim, None] < indices[None, :])
            for i, j in zip(*np.nonzero(candidatos)):
                pares.append((membros[inicio + i]["id"], membros[j]["id"], float(r[i, j])))
    return sorted(pares)


def _listar(pares: Sequence[tuple[str, str, float]]) -> str:
    texto = "; ".join(f"{a}-{b} r={r:.4f}" for a, b, r in pares[:MAX_PARES_LISTADOS])
    resto = len(pares) - MAX_PARES_LISTADOS
    return texto + (f"; (+{resto})" if resto > 0 else "")


def _desvios(
    chaves: Sequence[str], contagem: Mapping[tuple[str, str], int]
) -> tuple[list[str], float, str]:
    """Texto por chave, maior desvio absoluto e onde ele ocorre, contra 70/15/15."""
    partes: list[str] = []
    maior, onde = 0.0, ""
    for chave in chaves:
        total = sum(contagem.get((chave, lado), 0) for lado, _ in PROPORCOES)
        itens = []
        for lado, proporcao in PROPORCOES:
            desvio = contagem.get((chave, lado), 0) - proporcao * total
            itens.append(f"{lado} {desvio:+.2f}")
            if abs(desvio) > maior:
                maior, onde = abs(desvio), f"{chave}/{lado}"
        partes.append(f"{chave} ({total}): " + ", ".join(itens))
    return partes, maior, onde


def validar_v2(
    *,
    destino_v2: Path,
    raiz_cache: Path,
    assinaturas: Path,
    tau: float,
    decisao_escalada: str,
    splits_v1: Path = SPLITS_V1,
    hashes_v1: Mapping[str, str] = SHA256_V1,
    total_externo_esperado: int = TOTAL_EXTERNO_ESPERADO,
) -> tuple[bool, list[str]]:
    """Devolve (passou, linhas do relatório). Nenhuma verificação é pulada em silêncio."""
    destino_v2 = Path(destino_v2)
    internos = _ler(destino_v2 / "split_interno.csv")
    externos = _ler(destino_v2 / "split_externo.csv")
    grupos = _ler(destino_v2 / "pseudo_pacientes.csv")
    excluidos = _ler(destino_v2 / "exclusoes.csv")
    assinatura_de = {l["id"]: l["assinatura"] for l in _ler(Path(assinaturas))}

    relatorio: list[str] = []
    falhas: list[str] = []

    def registrar(ok: bool, titulo: str, detalhe: str) -> None:
        relatorio.append(f"[{'OK  ' if ok else 'FALHA'}] {titulo}: {detalhe}")
        if not ok:
            falhas.append(titulo)

    relatorio.append(f"split_interno.csv: {len(internos)} linhas; tau = {tau}")
    relatorio.append(f"split_externo.csv: {len(externos)} linhas")

    # 1 — teste disjunto de treino e validação, por id.
    teste = {r["id"] for r in internos if r["split"] == "teste"}
    ajuste = {r["id"] for r in internos if r["split"] in ("treino", "validacao")}
    comum = sorted(teste & ajuste)
    registrar(
        not comum,
        "1. teste disjunto de treino/validacao",
        f"{len(teste)} em teste, {len(ajuste)} em treino+validacao, {len(comum)} em comum"
        + (f" -> {comum[:10]}" if comum else ""),
    )

    # 2 — ausência de duplicata entre splits POR CONTEÚDO (não por id, nem por `chave`).
    hashes = Counter(r["sha256_pixeldata"] for r in internos + externos)
    repetidos = {chave for chave, n in hashes.items() if n > 1}
    ids_repetidos = sorted(r["id"] for r in internos + externos if r["sha256_pixeldata"] in repetidos)
    registrar(
        not repetidos,
        "2. sha256_pixeldata unico na uniao dos dois CSVs",
        f"{len(hashes)} hashes distintos em {len(internos) + len(externos)} imagens; "
        f"{len(repetidos)} repetidos" + (f" -> ids {ids_repetidos[:10]}" if repetidos else ""),
    )

    # 3 — cada pseudo-paciente com um único split.
    lados_do_grupo: dict[str, set[str]] = defaultdict(set)
    membros_do_grupo: dict[str, list[str]] = defaultdict(list)
    for r in internos:
        lados_do_grupo[r["pseudo_paciente"]].add(r["split"])
        membros_do_grupo[r["pseudo_paciente"]].append(r["id"])
    divididos = sorted(g for g, lados in lados_do_grupo.items() if len(lados) > 1)
    registrar(
        not divididos,
        "3. cada pseudo-paciente com um unico split",
        f"{len(lados_do_grupo)} grupos internos; {len(divididos)} divididos entre lados"
        + (
            " -> "
            + "; ".join(f"{g}: {sorted(lados_do_grupo[g])} ids {sorted(membros_do_grupo[g])[:6]}" for g in divididos[:5])
            if divididos
            else ""
        ),
    )
    rotulos_externos = {r["pseudo_paciente"] for r in externos}
    rotulos_em_comum = sorted(rotulos_externos & set(lados_do_grupo))
    esperado = {r["id"]: (r["pseudo_paciente"], r["split"]) for r in internos + externos}
    gravado = {g["id"]: (g["pseudo_paciente"], g["split"]) for g in grupos}
    tamanho_gravado = {g["id"]: g["tamanho_do_grupo"] for g in grupos}
    contagem_rotulo = Counter(r["pseudo_paciente"] for r in internos + externos)
    divergentes = sorted(
        i
        for i in set(esperado) | set(gravado)
        if esperado.get(i) != gravado.get(i)
        or tamanho_gravado.get(i) != str(contagem_rotulo[esperado[i][0]] if i in esperado else "")
    )
    registrar(
        not divergentes and not rotulos_em_comum,
        "3b. pseudo_pacientes.csv consistente com os splits",
        f"{len(grupos)} linhas; {len(divergentes)} ids divergentes"
        + (f" -> {divergentes[:10]}" if divergentes else "")
        + (f"; rotulos em comum entre interno e externo: {rotulos_em_comum[:5]}" if rotulos_em_comum else ""),
    )

    # 4 — a External_Test fica fora do interno e está completa.
    ids_internos = {r["id"] for r in internos}
    vazados = sorted({r["id"] for r in externos} & ids_internos)
    registrar(
        not vazados,
        "4. External_Test fora do pool interno",
        f"{len(vazados)} ids em comum" + (f" -> {vazados[:10]}" if vazados else ""),
    )
    grupos_internos = sorted({r["grupo"] for r in internos})
    registrar(
        "External_Test" not in grupos_internos,
        "4b. grupo External_Test ausente do interno",
        f"grupos no interno: {grupos_internos}",
    )
    motivos_externos = Counter(
        r["motivo"] for r in excluidos if r["grupo"] == "External_Test" and r["escopo"] == "total"
    )
    faltantes = total_externo_esperado - len(externos)
    todos_externo = {r["split"] for r in externos} <= {"externo"}
    registrar(
        todos_externo and faltantes == sum(motivos_externos.values()),
        "4c. validacao externa completa, com split=externo",
        f"{len(externos)} linhas de {total_externo_esperado} ({faltantes} a menos); "
        f"exclusoes totais na External_Test: {dict(motivos_externos)}",
    )

    # 5 — toda exclusão de escopo total está ausente dos dois CSVs.
    ids_todos = ids_internos | {r["id"] for r in externos}
    totais = {r["id"] for r in excluidos if r["escopo"] == "total"}
    sobreviventes = sorted(totais & ids_todos)
    registrar(
        not sobreviventes,
        "5. exclusoes com escopo=total ausentes dos dois CSVs",
        f"{len(totais)} exclusoes totais; {len(sobreviventes)} ainda presentes"
        + (f" -> {sobreviventes[:10]}" if sobreviventes else ""),
    )

    # 6 e 7 — gêmeos recalculados dos pixels, por caminho independente do gerador.
    lado_de = {r["id"]: r["split"] for r in internos}
    lado_de.update({r["id"]: "externo" for r in externos})
    pares = _pares_a_partir_do_cache(
        internos + externos, assinatura_de, Path(raiz_cache), piso=PISO_RESIDUAL
    )
    entre_lados = [
        p
        for p in pares
        if p[2] >= tau
        and "treino" in (lado_de[p[0]], lado_de[p[1]])
        and ({lado_de[p[0]], lado_de[p[1]]} & set(LADOS_DE_AVALIACAO))
    ]
    registrar(
        not entre_lados,
        "6. zero gemeo r >= tau entre treino e validacao/teste",
        f"{len(pares)} pares com r >= 0,90 no pool; {len(entre_lados)} cruzam treino e "
        f"validacao/teste com r >= tau" + (f" -> {_listar(entre_lados)}" if entre_lados else ""),
    )

    interno_externo = [
        p for p in pares if p[2] >= tau and ("externo" in (lado_de[p[0]], lado_de[p[1]])) and (
            lado_de[p[0]] != lado_de[p[1]]
        )
    ]
    n = len(interno_externo)
    if decisao_escalada not in DECISOES_ESCALADA:
        registrar(
            False,
            "7. zero gemeo r >= tau entre interno e externo",
            f"decisao_escalada {decisao_escalada!r} invalida (esperado {DECISOES_ESCALADA}); "
            f"{n} pares" + (f" -> {_listar(interno_externo)}" if n else ""),
        )
    elif n and decisao_escalada == "nao-aplicar":
        registrar(
            True,
            "7. zero gemeo r >= tau entre interno e externo",
            f"LIMITAÇÃO (a pesquisadora recusou a D-85 na escalada): {n} par(es) interno-externo "
            f"com r >= tau permanecem -> {_listar(interno_externo)}",
        )
    else:
        registrar(
            not n,
            "7. zero gemeo r >= tau entre interno e externo",
            f"{n} par(es) interno-externo com r >= tau (decisao_escalada = {decisao_escalada})"
            + (f" -> {_listar(interno_externo)}" if n else ""),
        )

    # 8 — o v1 segue intocado (D-76).
    divergentes_v1: list[str] = []
    for nome, esperado_sha in sorted(hashes_v1.items()):
        caminho = Path(splits_v1) / nome
        if not caminho.is_file():
            divergentes_v1.append(f"{nome} (ausente)")
        elif _sha256(caminho) != esperado_sha:
            divergentes_v1.append(f"{nome} (sha256 difere)")
    registrar(
        not divergentes_v1,
        "8. arquivos do v1 intocados (sha256)",
        f"{len(hashes_v1) - len(divergentes_v1)} de {len(hashes_v1)} conferem"
        + (f"; divergem: {divergentes_v1}" if divergentes_v1 else ""),
    )

    # Relatos que não reprovam.
    relatorio.append("")
    por_lado: dict[str, list[str]] = {lado: [] for lado in LADOS_DE_AVALIACAO}
    for r in internos:
        if r["split"] in por_lado:
            por_lado[r["split"]].append(r["id"])
    com_par_no_treino = set()
    for a, b, _ in pares:
        if lado_de[a] == "treino" and lado_de[b] in LADOS_DE_AVALIACAO:
            com_par_no_treino.add(b)
        elif lado_de[b] == "treino" and lado_de[a] in LADOS_DE_AVALIACAO:
            com_par_no_treino.add(a)
    partes = []
    soma_com = soma_total = 0
    for lado in LADOS_DE_AVALIACAO:
        com = sum(1 for i in por_lado[lado] if i in com_par_no_treino)
        partes.append(f"{lado} {com}/{len(por_lado[lado])}")
        soma_com += com
        soma_total += len(por_lado[lado])
    percentual = f" ({100 * soma_com / soma_total:.1f}%)" if soma_total else ""
    relatorio.append(
        "[RELATO] vazamento residual r >= 0,90 com o treino (limitacao, D-75; so relatado): "
        + ", ".join(partes)
        + f", total {soma_com}/{soma_total}{percentual}"
    )

    classes = sorted({r["classe"] for r in internos})
    contagem_classe = Counter((r["classe"], r["split"]) for r in internos)
    texto, maior, onde = _desvios(classes, contagem_classe)
    relatorio.append(
        "[RELATO] desvios por classe da imagem contra 70/15/15 (D-73; nao reprova): "
        + " | ".join(texto)
        + (f" | maior desvio {maior:.2f} imagem em {onde}" if onde else "")
    )
    estrato_do_grupo = {g["id"]: g["estrato_do_grupo"] for g in grupos}
    contagem_estrato = Counter(
        (estrato_do_grupo[r["id"]], r["split"]) for r in internos if r["id"] in estrato_do_grupo
    )
    texto, maior, onde = _desvios(sorted({e for e, _ in contagem_estrato}), contagem_estrato)
    relatorio.append(
        "[RELATO] desvios por estrato do grupo, em imagens (D-73; nao reprova): "
        + " | ".join(texto)
        + (f" | maior desvio {maior:.2f} imagem em {onde}" if onde else "")
    )

    tamanho_grupo = Counter(r["pseudo_paciente"] for r in internos)
    fracao: dict[str, float] = {}
    for lado, _ in PROPORCOES:
        do_lado = [r for r in internos if r["split"] == lado]
        if do_lado:
            fracao[lado] = sum(1 for r in do_lado if tamanho_grupo[r["pseudo_paciente"]] > 1) / len(do_lado)
    texto_perfil = ", ".join(f"{lado} {100 * valor:.1f}%" for lado, valor in fracao.items())
    desiguais = [
        lado
        for lado in LADOS_DE_AVALIACAO
        if lado in fracao and "treino" in fracao and abs(fracao[lado] - fracao["treino"]) > TOLERANCIA_PERFIL
    ]
    if desiguais:
        relatorio.append(
            f"[ALERTA] perfil de tamanho de grupo desigual (> {100 * TOLERANCIA_PERFIL:.0f} pp contra o "
            f"treino em {desiguais}): imagens em grupos com mais de 1 imagem: {texto_perfil}"
        )
    else:
        relatorio.append(
            f"[RELATO] perfil de tamanho de grupo (imagens em grupos com mais de 1 imagem): {texto_perfil}"
        )

    relatorio.append("")
    relatorio.append(
        "RESULTADO: todas as verificacoes de aceite passaram"
        if not falhas
        else f"RESULTADO: {len(falhas)} verificacao(oes) falharam -> {falhas}"
    )
    return (not falhas), relatorio


def _ler_decisao_escalada(caminho: Path) -> str:
    conteudo = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if "decisao_escalada" not in conteudo:
        raise ValueError(f"{caminho}: campo decisao_escalada ausente")
    return str(conteudo["decisao_escalada"])


def main(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("--destino-v2", type=Path, default=SUBPASTA_V2)
    analisador.add_argument(
        "--raiz-saida", default=None, help="raiz de saída do cache; na ausência usa TCC_RAIZ_SAIDA (D-12)"
    )
    analisador.add_argument("--versao-cache", default=VERSAO_CACHE_PADRAO)
    analisador.add_argument("--assinaturas", type=Path, default=SUBPASTA_V2 / "assinaturas.csv")
    analisador.add_argument("--calibracao", type=Path, default=SUBPASTA_V2 / "calibracao_tau.json")
    analisador.add_argument(
        "--contaminacao", type=Path, default=SUBPASTA_V2 / "contaminacao_externa.json"
    )
    analisador.add_argument("--splits-v1", type=Path, default=SPLITS_V1)
    opcoes = analisador.parse_args(argumentos)

    tau = exigir_gate_aprovado(opcoes.calibracao)
    decisao = _ler_decisao_escalada(opcoes.contaminacao)
    raiz = raiz_do_cache(resolver_raiz_saida(opcoes.raiz_saida), opcoes.versao_cache)
    passou, relatorio = validar_v2(
        destino_v2=opcoes.destino_v2,
        raiz_cache=raiz,
        assinaturas=opcoes.assinaturas,
        tau=tau,
        decisao_escalada=decisao,
        splits_v1=opcoes.splits_v1,
    )
    print("\n".join(relatorio))
    return 0 if passou else 1


if __name__ == "__main__":
    raise SystemExit(main())
