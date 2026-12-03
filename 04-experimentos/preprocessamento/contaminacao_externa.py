"""Audita as 200 imagens externas contra o pool interno e aplica a D-85 (D-23 generalizado).

A External_Test só vale como evidência de generalização se nenhum paciente dela
estiver no treino. Este módulo cruza as arestas do grafo de pixels
(`arestas.csv`, mesma assinatura de aquisição, correlação r) entre imagens
internas e externas:

- **D-23** (precedente): a duplicata exata de uma externa sai do pool interno e a
  externa fica. A D-85 generaliza de "mesmos pixels" para "mesmo pseudo-paciente".
- **D-85** (caminho B, gate D-71 aprovado): todo pseudo-paciente interno, isto é,
  todo componente do subgrafo interno com `r >= τ`, que tenha alguma imagem ligada
  (`r >= τ`) a uma externa sai inteiro do pool, com motivo `paciente_externo` e
  escopo `total` no `exclusoes.csv` v2. A External_Test continua com as 200
  imagens. O custo (imagens e lesões perdidas por classe) é medido; acima de 10%
  das imagens com lesão do pool, a decisão volta para a pesquisadora antes do
  split (`decisao_escalada`: `pendente`, depois `aplicar` ou `nao-aplicar`).
- **D-90** (caminho A, gate reprovado): nenhuma exclusão e nenhum `exclusoes.csv`;
  só o relatório da contaminação externa a `r` fixo de 0,95 e 0,98.
- **D-76**: o `exclusoes.csv` v1 fica intocado; o v2 é o v1 copiado byte a byte
  mais as linhas novas, e só é escrito em `02-dados/splits/v2`.

Só lê pixels já resumidos em arestas e metadados do índice: nenhum modelo, máscara,
resultado ou registro de leitura do teste é aberto.

Linha de comando:

    python preprocessamento/contaminacao_externa.py \\
        --calibracao 02-dados/splits/v2/calibracao_tau.json \\
        --arestas 02-dados/splits/v2/arestas.csv \\
        --indice "$TCC_RAIZ_SAIDA/preproc/v1/indice_cache.csv" \\
        --split-v1 02-dados/splits/split_interno.csv \\
        --exclusoes-v1 02-dados/splits/exclusoes.csv \\
        --destino 02-dados/splits/v2

Código de saída: 0 (feito), 1 (calibração não registrada ou aprovada), 3 (custo da
D-85 acima do limite: a proposta fica fora do git e a decisão é da pesquisadora).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.auditoria_cega import (  # noqa: E402
    GateNaoAprovado,
    RegrasAlteradas,
    exigir_calibracao_registrada,
)
from preprocessamento.gerar_splits import GRUPO_EXTERNO, _ler_exclusoes  # noqa: E402
from preprocessamento.pseudo_pacientes import (  # noqa: E402
    _ler_indice,
    componentes,
    ler_arestas,
)
from treinamento.configuracao import resolver_raiz_saida  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
DESTINO_V1 = RAIZ_REPOSITORIO / "02-dados" / "splits"
SUBPASTA_PROPOSTA = "contaminacao-externa"
NOME_PROPOSTA = "exclusoes_proposta.csv"

MOTIVO_PACIENTE_EXTERNO = "paciente_externo"
ESCOPO_TOTAL = "total"
LIMITE_ESCALADA_D85 = 0.10
LIMIARES_RELATORIO = (0.95, 0.98)
PREFIXO_PSEUDO_PACIENTE = "pp"
CASAS_R = 6
CASAS_FRACAO = 6
CODIGO_ESCALADA = 3

CABECALHO_EXCLUSOES = (
    "id", "grupo", "caminho", "motivo", "escopo", "chave", "sobrevivente",
    "dice_entre_anotacoes", "detalhe",
)
CLASSES = ("Normal", "Ischemia", "Bleeding")
LADOS_RELATORIO = ("treino", "validacao", "teste", "fora_do_split_v1")
SEM_ARESTA = "sem aresta"
DECISAO_NAO_APLICAVEL = "nao-aplicavel"
DECISAO_PENDENTE = "pendente"

# Pares externo x interno confirmados à mão no 06-04 (mesmo paciente).
PARES_CONFIRMADOS_06_04 = (
    ("14343", "Bleeding", "14340"),
    ("12639", "Bleeding", "16769"),
    ("14438", "Ischemia", "16981"),
)


def _chave_numerica(identificador: str) -> int:
    try:
        return int(identificador)
    except ValueError as erro:
        raise ValueError(f"id não numérico: {identificador!r}") from erro


def _ponta_externa(aresta: Mapping) -> tuple[str, str, str] | None:
    """`(id externo, grupo interno, id interno)` de uma aresta interna-externa, ou None.

    Aresta externa-externa e aresta interna-interna não são contaminação do pool.
    """
    externa_a = aresta["grupo_a"] == GRUPO_EXTERNO
    externa_b = aresta["grupo_b"] == GRUPO_EXTERNO
    if externa_a == externa_b:
        return None
    if externa_a:
        return aresta["id_a"], aresta["grupo_b"], aresta["id_b"]
    return aresta["id_b"], aresta["grupo_a"], aresta["id_a"]


def vizinhos_externos(
    arestas: Iterable[Mapping], *, r_minimo: float
) -> dict[str, list[tuple[str, str, float]]]:
    """`id externo -> [(grupo, id interno, r)]` das arestas com `r >= r_minimo` (inclusivo)."""
    vizinhos: dict[str, list[tuple[str, str, float]]] = {}
    for aresta in arestas:
        ponta = _ponta_externa(aresta)
        if ponta is None or float(aresta["r"]) < r_minimo:
            continue
        externa, grupo, interna = ponta
        vizinhos.setdefault(externa, []).append((grupo, interna, float(aresta["r"])))
    return vizinhos


def _grupos_contaminados(
    arestas: Sequence[Mapping],
    indice_interno: Sequence[Mapping[str, str]],
    *,
    tau: float,
) -> list[dict]:
    """Pseudo-pacientes internos (componentes `r >= tau`) ligados a alguma externa.

    Cada item: `rotulo`, `membros` (linhas do índice), `externa` e `r` da aresta
    mais forte do grupo com uma externa (empate: menor id externo). O rótulo
    numera todos os componentes do pool antes da D-85, pela ordem do menor
    membro em `(grupo, int(id))`.
    """
    nos = sorted(indice_interno, key=lambda l: (l["grupo"], _chave_numerica(l["id"])))
    posicao = {linha["id"]: k for k, linha in enumerate(nos)}
    if len(posicao) != len(nos):
        raise ValueError("id repetido no índice interno: os ids são únicos na base")

    internas = []
    externas: dict[int, tuple[float, str]] = {}  # posição interna -> (r, id externo) mais forte
    for aresta in arestas:
        ponta = _ponta_externa(aresta)
        r = float(aresta["r"])
        if ponta is None:
            a, b = aresta["id_a"], aresta["id_b"]
            if a in posicao and b in posicao and aresta["grupo_a"] != GRUPO_EXTERNO:
                internas.append((posicao[a], posicao[b], r))
            continue
        externa, _, interna = ponta
        if interna not in posicao or r < tau:
            continue
        atual = externas.get(posicao[interna])
        if atual is None or (-r, _chave_numerica(externa)) < (-atual[0], _chave_numerica(atual[1])):
            externas[posicao[interna]] = (r, externa)

    componente_de = componentes(len(nos), internas, tau=tau)
    numero_de: dict[int, int] = {}
    membros_de: dict[int, list[int]] = {}
    for k in range(len(nos)):
        componente = int(componente_de[k])
        numero_de.setdefault(componente, len(numero_de) + 1)
        membros_de.setdefault(componente, []).append(k)

    contaminados = []
    for componente, membros in membros_de.items():
        ligacoes = [externas[k] for k in membros if k in externas]
        if not ligacoes:
            continue
        r, externa = min(ligacoes, key=lambda x: (-x[0], _chave_numerica(x[1])))
        contaminados.append(
            {
                "rotulo": f"{PREFIXO_PSEUDO_PACIENTE}{numero_de[componente]:05d}",
                "membros": [nos[k] for k in membros],
                "externa": externa,
                "r": r,
            }
        )
    return sorted(contaminados, key=lambda g: g["rotulo"])


def exclusoes_paciente_externo(
    arestas: Sequence[Mapping],
    indice_interno: Sequence[Mapping[str, str]],
    *,
    tau: float,
) -> list[dict[str, str]]:
    """Linhas de `exclusoes.csv` (cabeçalho do v1) dos pacientes internos ligados a externas.

    `indice_interno` é o pool interno depois das exclusões totais do v1. Todo
    componente com algum membro ligado (`r >= tau`) a uma externa sai inteiro; a
    externa nunca sai (D-85). `chave`, `sobrevivente` e `dice_entre_anotacoes`
    ficam vazios (não é duplicata). Ordem de saída: `(grupo, int(id))`.
    """
    linhas = []
    for grupo in _grupos_contaminados(arestas, indice_interno, tau=tau):
        detalhe = (
            f"pseudo_paciente={grupo['rotulo']}; externa={GRUPO_EXTERNO}/{grupo['externa']}; "
            f"r={grupo['r']:.{CASAS_R}f}; D-85"
        )
        for membro in grupo["membros"]:
            linhas.append(
                {
                    "id": membro["id"],
                    "grupo": membro["grupo"],
                    "caminho": membro["caminho_origem"],
                    "motivo": MOTIVO_PACIENTE_EXTERNO,
                    "escopo": ESCOPO_TOTAL,
                    "chave": "",
                    "sobrevivente": "",
                    "dice_entre_anotacoes": "",
                    "detalhe": detalhe,
                }
            )
    return sorted(linhas, key=lambda l: (l["grupo"], _chave_numerica(l["id"])))


def _tem_lesao(linha: Mapping[str, str]) -> bool:
    return float(linha["area_mm2"]) > 0.0


def custo_por_classe(
    excluidas: Sequence[Mapping[str, str]],
    indice_interno: Sequence[Mapping[str, str]],
) -> dict:
    """Imagens e lesões perdidas por classe, e a fração das lesões do pool (D-85).

    Lesão = `area_mm2 > 0` no índice. `escalada` é verdadeira só quando a fração
    de lesões perdidas passa de `LIMITE_ESCALADA_D85` (10% exato não escala).
    """
    por_id = {l["id"]: l for l in indice_interno}
    ausentes = [e["id"] for e in excluidas if e["id"] not in por_id]
    if ausentes:
        raise ValueError(f"excluída(s) fora do pool interno: {ausentes[:10]}")

    por_classe: dict[str, dict] = {
        c: {"imagens": 0, "lesoes": 0, "imagens_pool": 0, "lesoes_pool": 0} for c in CLASSES
    }
    for linha in indice_interno:
        classe = por_classe[linha["grupo"]]
        classe["imagens_pool"] += 1
        classe["lesoes_pool"] += int(_tem_lesao(linha))
    for exclusao in excluidas:
        linha = por_id[exclusao["id"]]
        classe = por_classe[linha["grupo"]]
        classe["imagens"] += 1
        classe["lesoes"] += int(_tem_lesao(linha))

    for classe in por_classe.values():
        classe["fracao_imagens"] = _fracao(classe["imagens"], classe["imagens_pool"])
        classe["fracao_lesoes"] = _fracao(classe["lesoes"], classe["lesoes_pool"])

    imagens = sum(c["imagens"] for c in por_classe.values())
    lesoes = sum(c["lesoes"] for c in por_classe.values())
    imagens_pool = sum(c["imagens_pool"] for c in por_classe.values())
    lesoes_pool = sum(c["lesoes_pool"] for c in por_classe.values())
    fracao = _fracao(lesoes, lesoes_pool)
    return {
        "por_classe": por_classe,
        "imagens": imagens,
        "lesoes": lesoes,
        "imagens_pool": imagens_pool,
        "lesoes_pool": lesoes_pool,
        "fracao_imagens": _fracao(imagens, imagens_pool),
        "fracao_lesoes": fracao,
        "limite_escalada": LIMITE_ESCALADA_D85,
        "escalada": fracao > LIMITE_ESCALADA_D85,
    }


def _fracao(parte: int, total: int) -> float:
    return round(parte / total, CASAS_FRACAO) if total else 0.0


def _ids_ordenados(ids: Iterable[str]) -> list[str]:
    return sorted(set(ids), key=_chave_numerica)


def relatorio_r_fixo(
    arestas: Sequence[Mapping],
    split_por_id: Mapping[str, str],
) -> dict:
    """Contaminação externa a `r` fixo (0,95 e 0,98), por lado do split v1 (D-90).

    Por limiar: externas com algum vizinho interno, separadas pelo lado em que o
    vizinho está (treino, validação, teste; `fora_do_split_v1` para quem já saiu
    do pool, como as duplicatas exatas). Uma externa com vizinhos em dois lados
    aparece nos dois. Inclui os 3 pares confirmados no 06-04 com o seu `r` ou
    "sem aresta" (a assinatura difere ou r < 0,90).
    """
    relatorio: dict = {}
    for limiar in LIMIARES_RELATORIO:
        vizinhos = vizinhos_externos(arestas, r_minimo=limiar)
        por_lado = {lado: {"externas": set(), "internos": set(), "arestas": 0} for lado in LADOS_RELATORIO}
        for externa, lista in vizinhos.items():
            for _, interna, _ in lista:
                lado = split_por_id.get(interna, "fora_do_split_v1")
                if lado not in por_lado:
                    raise ValueError(f"lado desconhecido no split v1 para o id {interna}: {lado!r}")
                por_lado[lado]["externas"].add(externa)
                por_lado[lado]["internos"].add(interna)
                por_lado[lado]["arestas"] += 1
        relatorio[f"{limiar:.2f}"] = {
            "n_externas_com_vizinho": len(vizinhos),
            "por_lado": {
                lado: {
                    "externas": _ids_ordenados(dados["externas"]),
                    "n_externas": len(dados["externas"]),
                    "n_vizinhos_internos": len(dados["internos"]),
                    "n_arestas": dados["arestas"],
                }
                for lado, dados in por_lado.items()
            },
        }

    r_do_par: dict[tuple[str, str], float] = {}
    for aresta in arestas:
        ponta = _ponta_externa(aresta)
        if ponta is not None:
            r_do_par[(ponta[0], ponta[2])] = float(aresta["r"])
    relatorio["pares_confirmados_06_04"] = [
        {
            "externa": f"{GRUPO_EXTERNO}/{externa}",
            "interna": f"{grupo}/{interna}",
            "r": r_do_par.get((externa, interna), SEM_ARESTA),
        }
        for externa, grupo, interna in PARES_CONFIRMADOS_06_04
    ]
    return relatorio


# --------------------------------------------------------------------------- #
# Arquivos
# --------------------------------------------------------------------------- #
def _sha256(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def _mapa_id_split(caminho: Path) -> dict[str, str]:
    """`id -> split` do split v1 (só as colunas `id` e `split`)."""
    mapa: dict[str, str] = {}
    with Path(caminho).open("r", encoding="utf-8", newline="") as fh:
        for linha in csv.DictReader(fh):
            if linha["id"] in mapa:
                raise ValueError(f"id {linha['id']} repetido em {caminho}")
            mapa[linha["id"]] = linha["split"]
    return mapa


def _texto_exclusoes_v2(caminho_v1: Path, novas: Sequence[Mapping[str, str]]) -> bytes:
    """Bytes do v1 intactos, seguidos das linhas novas (fim de linha LF)."""
    conteudo = Path(caminho_v1).read_bytes()
    primeira = conteudo.split(b"\n", 1)[0].decode("utf-8").rstrip("\r")
    if tuple(primeira.split(",")) != CABECALHO_EXCLUSOES:
        raise ValueError(f"{caminho_v1}: cabeçalho inesperado: {primeira!r}")
    if b"\r\n" in conteudo:
        raise ValueError(f"{caminho_v1}: fim de linha CRLF; o v2 copia o v1 byte a byte e usa LF")
    if conteudo and not conteudo.endswith(b"\n"):
        conteudo += b"\n"
    saida = io.StringIO(newline="")
    escritor = csv.DictWriter(saida, fieldnames=list(CABECALHO_EXCLUSOES), lineterminator="\n")
    escritor.writerows(novas)
    return conteudo + saida.getvalue().encode("utf-8")


def _gravar_bytes(caminho: Path, conteudo: bytes) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_bytes(conteudo)


def _gravar_json(caminho: Path, conteudo: Mapping) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(conteudo, indent=2, ensure_ascii=False) + "\n")


def principal(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("--calibracao", type=Path, required=True, help="02-dados/splits/v2/calibracao_tau.json")
    analisador.add_argument("--arestas", type=Path, required=True, help="02-dados/splits/v2/arestas.csv")
    analisador.add_argument("--indice", type=Path, required=True, help="$TCC_RAIZ_SAIDA/preproc/v1/indice_cache.csv")
    analisador.add_argument("--split-v1", type=Path, required=True, help="02-dados/splits/split_interno.csv")
    analisador.add_argument("--exclusoes-v1", type=Path, required=True, help="02-dados/splits/exclusoes.csv")
    analisador.add_argument("--destino", type=Path, required=True, help="02-dados/splits/v2")
    analisador.add_argument("--raiz-saida", default=None, help="raiz de saída; na ausência usa TCC_RAIZ_SAIDA (D-12)")
    parsed = analisador.parse_args(argumentos)

    # Primeira ação: nenhum arquivo é lido nem escrito sem calibração aprovada.
    try:
        calibracao = exigir_calibracao_registrada(parsed.calibracao)
    except (GateNaoAprovado, RegrasAlteradas) as erro:
        print(erro, file=sys.stderr)
        return 1
    destino = Path(parsed.destino)
    if destino.resolve() == DESTINO_V1.resolve():
        print(f"destino {destino} é o split v1: o v1 fica intocado (D-76)", file=sys.stderr)
        return 1

    gate = calibracao.get("gate")
    caminho_b = gate == "passou"
    tau = float(calibracao["tau"]) if caminho_b else None

    linhas_indice = _ler_indice(parsed.indice)
    arestas = ler_arestas(parsed.arestas)
    split_por_id = _mapa_id_split(parsed.split_v1)
    totais, _ = _ler_exclusoes(parsed.exclusoes_v1)

    pool = [l for l in linhas_indice if l["id"] not in totais]
    internas = [l for l in pool if l["grupo"] != GRUPO_EXTERNO]
    externas = [l for l in pool if l["grupo"] == GRUPO_EXTERNO]
    ids_internos = {l["id"] for l in internas}
    fora_do_split = sorted(ids_internos - set(split_por_id), key=_chave_numerica)
    if fora_do_split:
        raise ValueError(f"pool interno com id ausente do split v1: {fora_do_split[:10]}")

    resultado: dict = {
        "ramo": "B" if caminho_b else "A",
        "gate": gate,
        "tau": tau,
        "decisao_escalada": DECISAO_NAO_APLICAVEL,
        "n_internas_no_pool": len(internas),
        "n_externas_no_pool": len(externas),
        "r_fixo": relatorio_r_fixo(arestas, split_por_id),
    }
    novas: list[dict[str, str]] = []
    escalada = False
    if caminho_b:
        arestas_do_pool = [
            a for a in arestas
            if (p := _ponta_externa(a)) is not None and p[2] in ids_internos
        ]
        contaminados = _grupos_contaminados(arestas, internas, tau=tau)
        novas = exclusoes_paciente_externo(arestas, internas, tau=tau)
        custo = custo_por_classe(novas, internas)
        escalada = custo["escalada"]
        resultado["decisao_escalada"] = DECISAO_PENDENTE if escalada else DECISAO_NAO_APLICAVEL
        resultado["externas_motivadoras"] = _ids_ordenados(
            vizinhos_externos(arestas_do_pool, r_minimo=tau)
        )
        resultado["n_externas_motivadoras"] = len(resultado["externas_motivadoras"])
        resultado["n_pseudo_pacientes_excluidos"] = len(contaminados)
        resultado["maior_grupo_excluido"] = max((len(g["membros"]) for g in contaminados), default=0)
        resultado["custo"] = custo
    resultado["entradas_sha256"] = {
        "arestas": _sha256(parsed.arestas),
        "calibracao": _sha256(parsed.calibracao),
        "exclusoes_v1": _sha256(parsed.exclusoes_v1),
        "indice": _sha256(parsed.indice),
        "split_v1": _sha256(parsed.split_v1),
    }

    if caminho_b:
        texto = _texto_exclusoes_v2(parsed.exclusoes_v1, novas)
        if escalada:
            raiz = resolver_raiz_saida(parsed.raiz_saida)
            _gravar_bytes(raiz / SUBPASTA_PROPOSTA / NOME_PROPOSTA, texto)
        else:
            _gravar_bytes(destino / "exclusoes.csv", texto)
    _gravar_json(destino / "contaminacao_externa.json", resultado)

    _resumo(resultado)
    return CODIGO_ESCALADA if escalada else 0


def _resumo(resultado: Mapping) -> None:
    print(f"ramo {resultado['ramo']}, gate {resultado['gate']}")
    for limiar in LIMIARES_RELATORIO:
        dados = resultado["r_fixo"][f"{limiar:.2f}"]
        print(f"  r >= {limiar:.2f}: {dados['n_externas_com_vizinho']} externas com vizinho interno")
    custo = resultado.get("custo")
    if custo is None:
        print("  caminho A: nenhuma exclusao gravada (D-90)")
        return
    print(
        f"  D-85: {resultado['n_pseudo_pacientes_excluidos']} pseudo-pacientes, "
        f"{custo['imagens']} imagens, {custo['lesoes']} lesoes "
        f"({custo['fracao_lesoes']:.4f} das lesoes do pool); escalada={custo['escalada']}"
    )


if __name__ == "__main__":
    raise SystemExit(principal())
