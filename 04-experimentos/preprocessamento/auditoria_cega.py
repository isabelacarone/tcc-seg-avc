"""Auditoria visual às cegas e regras do gate de pseudo-paciente (PREP-05; D-82, D-71, D-83, D-89).

A base não tem PatientID, então "mesmo paciente" é inferido por pixels (D-84) e
precisa ser conferido por um humano antes de o split v2 se apoiar nele. Este
módulo entrega a ferramenta dessa conferência e as regras que a leem:

1. **Amostra (D-82).** 60 pares, 12 por faixa de r — [0,90; 0,93), [0,93; 0,95),
   [0,95; 0,97), [0,97; 0,98) e ≥ 0,98 —, **só de treino e validação v1** (nunca
   do teste v1 nem do externo), sorteados com semente 42, ordem embaralhada, r
   oculto. **Nenhuma imagem aparece em dois pares:** muitos pares vêm da mesma
   sequência de fatias, e sem esta regra uma faixa inteira poderia ser 12
   fatias do mesmo paciente, o que mede um paciente e não a faixa.
2. **Gate (D-71).** Confiável se (a) na faixa ≥ 0,98 pelo menos 90% dos pares
   julgados são "mesmo paciente"; (b) existe uma faixa abaixo de 0,95 com menos
   de 50%; (c) "não sei" fica em até 25% dos pares. Também falha se o maior
   pseudo-paciente do pool interno passar de 1% do pool (encadeamento).
3. **τ (D-83).** O limite inferior da faixa mais baixa com pelo menos 50% de
   "mesmo paciente", aplicado literalmente (uma faixa intermediária abaixo de
   50% não o muda). Se o componente violar o limite da D-71, sobe-se uma faixa,
   uma única vez; se ainda violar, o gate falha.
4. **Denominador (D-89).** Nas condições (a) e (b) e no τ, a fração é
   sim / (sim + não). "Não sei" fica fora do denominador e tem limite próprio na
   condição (c), sobre o total de pares.

Tudo isto é **pré-registrado**: as constantes abaixo, a amostra e o sha256 da
chave entram num commit antes de a pesquisadora ver qualquer par (commit-reveal).
`sha256_das_regras()` resume todas as constantes da regra; a calibração e a
exigência do gate recusam um hash diferente do pré-registrado, então ajustar uma
regra depois de ver as respostas deixa de ser possível em silêncio (T-06.1-17).

A ferramenta nunca carrega pixels do teste v1 nem do externo: só as imagens dos
60 pares, todas de treino/validação, são lidas. A regra do maior componente usa o
teste v1 apenas como nós do grafo de pixels já gravado em `arestas.csv` — sem
rótulo, sem modelo; nenhum parâmetro é escolhido a partir delas.

As respostas vêm de uma planilha CSV (`;`, UTF-8 com BOM, abre no Excel pt-BR): não
há dependência de `openpyxl`, que não está no `uv.lock`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import unicodedata
import warnings
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.gerar_splits import _chave_de_ordenacao  # noqa: E402
from preprocessamento.pseudo_pacientes import componentes  # noqa: E402

# --- Constantes do protocolo, fixadas ANTES do julgamento (D-71, D-82, D-83, D-89) ---
# Faixas de r da amostra; a última é aberta. A faixa ≥ 0,98 é a da condição (a).
FAIXAS_DE_R = ((0.90, 0.93), (0.93, 0.95), (0.95, 0.97), (0.97, 0.98), (0.98, None))
# D-82: pares por faixa (60 no total).
PARES_POR_FAIXA = 12
# D-71(a): na faixa ≥ 0,98, a fração sim/(sim+não) deve ser >= este limite.
LIMITE_SIM_FAIXA_ALTA = 0.90
# D-71(b): existe faixa com limite superior <= LIMITE_R_SEPARACAO em que a fração é < este limite.
LIMITE_SIM_SEPARACAO = 0.50
LIMITE_R_SEPARACAO = 0.95
# D-71(c): "não sei" sobre o TOTAL de pares deve ser <= este limite (D-89).
LIMITE_NAO_SEI = 0.25
# D-83: τ é o limite inferior da faixa mais baixa com fração >= este limite.
LIMITE_SIM_TAU = 0.50
# D-71: o maior componente do pool interno falha se tiver MAIS que esta fração do pool.
FRACAO_MAX_COMPONENTE = 0.01
# D-83: quantas vezes se pode subir de faixa quando o componente viola o limite.
SUBIDAS_MAXIMAS_DE_FAIXA = 1
# D-89: fração de "mesmo paciente" = sim / (sim + não); "não sei" fica fora.
CONVENCAO_DENOMINADOR = "sim+nao"
RESPOSTAS_VALIDAS = ("sim", "nao", "nao sei")
# T-06.1-20: a amostra nunca sai do teste v1 nem do externo.
SPLITS_AUDITAVEIS = frozenset({"treino", "validacao"})

COLUNAS_RESPOSTAS = ("ordem", "arquivo", "mesmo_paciente", "observacao")
MENSAGEM_CAMINHO_A = "caminho A (D-71): os planos de split v2, retreino e teste v2 não executam"


class RegrasAlteradas(RuntimeError):
    """As constantes da regra diferem das que foram pré-registradas."""


class GateNaoAprovado(RuntimeError):
    """O gate não passou, ou a calibração não tem a aprovação da pesquisadora."""


@dataclass(frozen=True)
class ParAuditoria:
    """Um par da amostra. `esquerda` diz qual ponta ("a" ou "b") fica à esquerda do PNG."""

    ordem: int
    arquivo: str
    grupo_a: str
    id_a: str
    grupo_b: str
    id_b: str
    r: float
    faixa: int
    esquerda: str


def faixa_de(r: float) -> int | None:
    """Índice da faixa de `r` ([inferior, superior), a última aberta), ou `None` abaixo do piso."""
    for indice, (inferior, superior) in enumerate(FAIXAS_DE_R):
        if r >= inferior and (superior is None or r < superior):
            return indice
    return None


def _chave_da_aresta(aresta: Mapping) -> tuple:
    return (
        aresta["grupo_a"],
        _chave_de_ordenacao(aresta["id_a"]),
        aresta["grupo_b"],
        _chave_de_ordenacao(aresta["id_b"]),
    )


def sortear_pares(
    arestas: Iterable[Mapping],
    split_por_id: Mapping[str, str],
    *,
    semente: int,
    pares_por_faixa: int = PARES_POR_FAIXA,
) -> list[ParAuditoria]:
    """Amostra de `pares_por_faixa` pares por faixa de r, sem imagem repetida (D-82).

    Só entram arestas com as DUAS pontas em `SPLITS_AUDITAVEIS` (uma imagem fora de
    `split_por_id` — externa ou excluída — não é auditável). Os candidatos de cada
    faixa são ordenados de forma total antes do sorteio, então a ordem das arestas
    na entrada não muda o resultado. Um único gerador atravessa o sorteio inteiro:
    permutação dos candidatos de cada faixa em ordem crescente (toma-se
    gulosamente quem ainda não usou nenhuma das duas imagens, e as imagens usadas
    valem para todas as faixas), depois a permutação global que vira a numeração
    `par_NNN` e, por fim, o lado esquerdo de cada par. Faixa que não completa
    `pares_por_faixa` pares disjuntos é erro: nunca uma amostra menor em silêncio.
    """
    candidatas: list[list[Mapping]] = [[] for _ in FAIXAS_DE_R]
    for aresta in arestas:
        if (
            split_por_id.get(aresta["id_a"]) not in SPLITS_AUDITAVEIS
            or split_por_id.get(aresta["id_b"]) not in SPLITS_AUDITAVEIS
        ):
            continue
        faixa = faixa_de(aresta["r"])
        if faixa is not None:
            candidatas[faixa].append(aresta)

    gerador = np.random.default_rng(semente)
    imagens_usadas: set[str] = set()
    escolhidas: list[tuple[Mapping, int]] = []
    for faixa, da_faixa in enumerate(candidatas):
        da_faixa = sorted(da_faixa, key=_chave_da_aresta)
        tomadas: list[Mapping] = []
        for posicao in gerador.permutation(len(da_faixa)):
            aresta = da_faixa[int(posicao)]
            if aresta["id_a"] in imagens_usadas or aresta["id_b"] in imagens_usadas:
                continue
            tomadas.append(aresta)
            imagens_usadas.update((aresta["id_a"], aresta["id_b"]))
            if len(tomadas) == pares_por_faixa:
                break
        if len(tomadas) < pares_por_faixa:
            inferior, superior = FAIXAS_DE_R[faixa]
            raise ValueError(
                f"faixa {faixa} [{inferior:.2f}; {superior if superior is not None else 'inf'}): "
                f"{len(tomadas)} pares disjuntos de {len(da_faixa)} candidatos em treino/validação, "
                f"mas a amostra pede {pares_por_faixa}"
            )
        escolhidas.extend((aresta, faixa) for aresta in tomadas)

    ordem_global = gerador.permutation(len(escolhidas))
    esquerdas = gerador.integers(0, 2, size=len(escolhidas))
    pares: list[ParAuditoria] = []
    for ordem, posicao in enumerate(ordem_global, start=1):
        aresta, faixa = escolhidas[int(posicao)]
        pares.append(
            ParAuditoria(
                ordem=ordem,
                arquivo=f"par_{ordem:03d}.png",
                grupo_a=aresta["grupo_a"],
                id_a=aresta["id_a"],
                grupo_b=aresta["grupo_b"],
                id_b=aresta["id_b"],
                r=float(aresta["r"]),
                faixa=faixa,
                esquerda="a" if int(esquerdas[ordem - 1]) == 0 else "b",
            )
        )
    return pares


def _normalizar(texto: str) -> str:
    """`strip`, `casefold`, sem acento e com espaços internos colapsados."""
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )
    return " ".join(sem_acento.casefold().split())


def ler_respostas(caminho: Path, ordens_esperadas: Collection[int]) -> dict[int, str]:
    """Lê a planilha de respostas (`;`, UTF-8 com ou sem BOM) com falha fechada.

    Cada ordem esperada tem de ter exatamente uma resposta em `RESPOSTAS_VALIDAS`
    (depois de `strip`, `casefold` e sem acento). Linha faltante, valor fora do
    conjunto, ordem repetida ou fora da chave levantam `ValueError`: nada é
    corrigido em silêncio, porque corrigir é decidir uma resposta que não é minha.
    Linha sem nenhuma célula preenchida (resíduo `;;;` do Excel) não carrega
    informação e é ignorada — a falta da resposta é pega pela checagem final.
    """
    caminho = Path(caminho)
    try:
        with caminho.open("r", encoding="utf-8-sig", newline="") as fh:
            linhas = list(csv.reader(fh, delimiter=";"))
    except UnicodeDecodeError as erro:
        raise ValueError(
            f"{caminho}: o arquivo não está em UTF-8; no Excel use "
            "'Salvar como > CSV UTF-8 (delimitado por vírgulas)' ou reabra a planilha original"
        ) from erro
    if not linhas:
        raise ValueError(f"{caminho}: arquivo vazio")
    cabecalho = [celula.strip() for celula in linhas[0]]
    while cabecalho and not cabecalho[-1]:  # colunas vazias que o Excel acrescenta ao fim
        cabecalho.pop()
    if tuple(cabecalho) != COLUNAS_RESPOSTAS:
        raise ValueError(
            f"{caminho}: cabeçalho deve ser {';'.join(COLUNAS_RESPOSTAS)}; recebido {linhas[0]}"
        )

    esperadas = set(ordens_esperadas)
    respostas: dict[int, str] = {}
    for numero, linha in enumerate(linhas[1:], start=2):
        if not any(celula.strip() for celula in linha):
            continue
        celulas = (list(linha) + [""] * len(COLUNAS_RESPOSTAS))[: len(COLUNAS_RESPOSTAS)]
        texto_ordem, _, bruto, _ = celulas
        try:
            ordem = int(texto_ordem.strip())
        except ValueError as erro:
            raise ValueError(
                f"{caminho}, linha {numero}: ordem não numérica: {texto_ordem!r}"
            ) from erro
        if ordem not in esperadas:
            raise ValueError(f"{caminho}, linha {numero}: ordem {ordem} fora da chave")
        if ordem in respostas:
            raise ValueError(f"{caminho}, linha {numero}: ordem {ordem} repetida")
        valor = _normalizar(bruto)
        if not valor:
            raise ValueError(f"{caminho}, linha {numero}: resposta vazia na ordem {ordem}")
        if valor not in RESPOSTAS_VALIDAS:
            raise ValueError(
                f"{caminho}, linha {numero}: resposta {bruto!r} inválida na ordem {ordem}; "
                f"use sim, não ou não sei"
            )
        respostas[ordem] = valor
    faltantes = sorted(esperadas - set(respostas))
    if faltantes:
        raise ValueError(
            f"{caminho}: faltam respostas para {len(faltantes)} ordem(ns), a primeira(s): "
            f"{faltantes[:10]}"
        )
    return respostas


def combinar_avaliadores(
    a: Mapping[int, str], b: Mapping[int, str]
) -> tuple[dict[int, str], float]:
    """Respostas combinadas de dois avaliadores e o kappa de Cohen entre eles (D-82).

    Divergência vira "nao sei". O kappa é calculado sobre as respostas ORIGINAIS dos
    dois, não sobre as combinadas. Se os dois só usaram um rótulo o kappa é 0/0 e
    sai `nan` (o `sklearn` avisa; o aviso é calado porque o `nan` já diz tudo).
    """
    if set(a) != set(b):
        raise ValueError(
            "os dois avaliadores devem ter respondido as mesmas ordens; "
            f"diferem em {sorted(set(a) ^ set(b))[:10]}"
        )
    ordens = sorted(a)
    combinadas = {ordem: a[ordem] if a[ordem] == b[ordem] else "nao sei" for ordem in ordens}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kappa = float(
            cohen_kappa_score(
                [a[ordem] for ordem in ordens],
                [b[ordem] for ordem in ordens],
                labels=list(RESPOSTAS_VALIDAS),
            )
        )
    return combinadas, kappa


def tabela_por_faixa(
    respostas: Mapping[int, str], pares: Sequence[ParAuditoria]
) -> list[dict]:
    """Contagem de sim / não / não sei por faixa e `fracao_sim` = sim/(sim+não) (D-89).

    `fracao_sim` é `None` quando a faixa não tem nenhum sim nem não (só "não sei"):
    uma fração sem denominador não separa nem une nada.
    """
    linhas: list[dict] = []
    for faixa, (inferior, superior) in enumerate(FAIXAS_DE_R):
        contagem: Counter[str] = Counter()
        da_faixa = [par for par in pares if par.faixa == faixa]
        for par in da_faixa:
            if par.ordem not in respostas:
                raise ValueError(f"sem resposta para o par de ordem {par.ordem}")
            valor = respostas[par.ordem]
            if valor not in RESPOSTAS_VALIDAS:
                raise ValueError(f"resposta {valor!r} inválida na ordem {par.ordem}")
            contagem[valor] += 1
        n_sim, n_nao, n_nao_sei = contagem["sim"], contagem["nao"], contagem["nao sei"]
        validas = n_sim + n_nao
        linhas.append(
            {
                "faixa": faixa,
                "limite_inferior": inferior,
                "limite_superior": superior,
                "n_pares": len(da_faixa),
                "n_sim": n_sim,
                "n_nao": n_nao,
                "n_nao_sei": n_nao_sei,
                "fracao_sim": n_sim / validas if validas else None,
            }
        )
    return linhas


def maior_componente(
    arestas: Iterable[Mapping], ids_pool_interno: Iterable[str], tau: float
) -> int:
    """Tamanho do maior pseudo-paciente do pool interno para o `tau` candidato (D-71, D-83).

    O subgrafo é o das arestas com as DUAS pontas em `ids_pool_interno` (tudo menos
    o External_Test; o teste v1 entra como nó). Aresta com ponta externa fica de
    fora: o limite de 1% é sobre o encadeamento dentro do pool que o split v2
    vai reparti-lo. Usa `pseudo_pacientes.componentes`, a mesma função que o split.
    """
    ids = sorted({str(identificador) for identificador in ids_pool_interno}, key=_chave_de_ordenacao)
    if not ids:
        return 0
    posicao_de = {identificador: posicao for posicao, identificador in enumerate(ids)}
    internas = [
        (posicao_de[a["id_a"]], posicao_de[a["id_b"]], a["r"])
        for a in arestas
        if a["id_a"] in posicao_de and a["id_b"] in posicao_de
    ]
    rotulos = componentes(len(ids), internas, tau=tau)
    return int(np.bincount(rotulos).max())


def avaliar_gate(
    tabela: Sequence[Mapping],
    *,
    n_pares_total: int,
    maior_componente_por_tau: Mapping[float, int],
    n_pool_interno: int,
) -> dict:
    """Aplica D-71, D-83 e D-89 à tabela por faixa e devolve a decisão com os valores.

    - (a): fração sim/(sim+não) da faixa ≥ 0,98 >= `LIMITE_SIM_FAIXA_ALTA`.
    - (b): alguma faixa com limite superior <= `LIMITE_R_SEPARACAO` com fração
      definida e < `LIMITE_SIM_SEPARACAO`.
    - (c): "não sei" / `n_pares_total` <= `LIMITE_NAO_SEI`.
    - τ (D-83): limite inferior da faixa mais baixa com fração >= `LIMITE_SIM_TAU`,
      literal. Se o maior componente nesse τ passar de `FRACAO_MAX_COMPONENTE` do
      pool, sobe-se ao próximo limite inferior (no máximo `SUBIDAS_MAXIMAS_DE_FAIXA`
      vezes); se ainda violar, ou se não houver faixa acima, o gate falha.

    `tau` só é preenchido quando o gate passa. `maior_componente_por_tau` precisa ter
    cada τ que a regra consulta; falta é `ValueError`, não "sem violação".
    """
    if n_pares_total <= 0 or n_pool_interno <= 0:
        raise ValueError(
            f"n_pares_total e n_pool_interno devem ser positivos; recebidos "
            f"{n_pares_total} e {n_pool_interno}"
        )
    motivos: list[str] = []

    fracao_alta = tabela[-1]["fracao_sim"]
    ok_a = fracao_alta is not None and fracao_alta >= LIMITE_SIM_FAIXA_ALTA
    if not ok_a:
        texto = "sem resposta sim/não" if fracao_alta is None else f"{fracao_alta:.1%} de sim"
        motivos.append(
            f"D-71(a): faixa >= {FAIXAS_DE_R[-1][0]:.2f} com {texto}; "
            f"exige >= {LIMITE_SIM_FAIXA_ALTA:.0%} sobre sim+não (D-89)"
        )

    separadoras = [
        linha
        for linha in tabela
        if linha["limite_superior"] is not None and linha["limite_superior"] <= LIMITE_R_SEPARACAO
    ]
    abaixo = [
        linha["faixa"]
        for linha in separadoras
        if linha["fracao_sim"] is not None and linha["fracao_sim"] < LIMITE_SIM_SEPARACAO
    ]
    ok_b = bool(abaixo)
    if not ok_b:
        motivos.append(
            f"D-71(b): nenhuma faixa abaixo de {LIMITE_R_SEPARACAO:.2f} fica com menos de "
            f"{LIMITE_SIM_SEPARACAO:.0%} de sim sobre sim+não (D-89); o julgamento não separa pelo r"
        )

    n_nao_sei = sum(linha["n_nao_sei"] for linha in tabela)
    fracao_nao_sei = n_nao_sei / n_pares_total
    ok_c = fracao_nao_sei <= LIMITE_NAO_SEI
    if not ok_c:
        motivos.append(
            f"D-71(c): 'nao sei' em {n_nao_sei} de {n_pares_total} pares ({fracao_nao_sei:.1%}); "
            f"limite {LIMITE_NAO_SEI:.0%}"
        )

    elegiveis = [
        linha["limite_inferior"]
        for linha in tabela
        if linha["fracao_sim"] is not None and linha["fracao_sim"] >= LIMITE_SIM_TAU
    ]
    tau_d83 = min(elegiveis) if elegiveis else None

    def violacao(tau: float) -> bool:
        if tau not in maior_componente_por_tau:
            raise ValueError(f"maior_componente_por_tau sem o tau {tau}: {sorted(maior_componente_por_tau)}")
        return maior_componente_por_tau[tau] / n_pool_interno > FRACAO_MAX_COMPONENTE

    tau = tau_d83
    subiu_faixa = False
    componente_ok: bool | None = None
    verificados: list[float] = []
    if tau_d83 is None:
        motivos.append(
            f"D-83 sem faixa com >= {LIMITE_SIM_TAU:.0%} de sim sobre sim+não: τ não existe"
        )
    else:
        limites_inferiores = sorted(linha["limite_inferior"] for linha in tabela)
        subidas = 0
        verificados.append(tau)
        componente_ok = not violacao(tau)
        while not componente_ok and subidas < SUBIDAS_MAXIMAS_DE_FAIXA:
            acima = [limite for limite in limites_inferiores if limite > tau]
            if not acima:
                break
            tau = acima[0]
            subidas += 1
            subiu_faixa = True
            verificados.append(tau)
            componente_ok = not violacao(tau)
        if not componente_ok:
            motivos.append(
                f"D-83/D-71 componente: o maior pseudo-paciente passa de "
                f"{FRACAO_MAX_COMPONENTE:.0%} do pool interno "
                f"({FRACAO_MAX_COMPONENTE * n_pool_interno:.1f} de {n_pool_interno}) em "
                f"τ = {', '.join(f'{v:.2f}' for v in verificados)}; nenhum τ da faixa auditada resolve"
            )

    passou = ok_a and ok_b and ok_c and tau_d83 is not None and bool(componente_ok)
    return {
        "condicao_a": {
            "passou": ok_a,
            "fracao_sim": fracao_alta,
            "limite": LIMITE_SIM_FAIXA_ALTA,
        },
        "condicao_b": {
            "passou": ok_b,
            "faixas_abaixo_do_limite": abaixo,
            "limite": LIMITE_SIM_SEPARACAO,
        },
        "condicao_c": {
            "passou": ok_c,
            "n_nao_sei": n_nao_sei,
            "n_pares_total": n_pares_total,
            "fracao_nao_sei": fracao_nao_sei,
            "limite": LIMITE_NAO_SEI,
        },
        "condicao_componente": {
            "passou": componente_ok,
            "limite_imagens": FRACAO_MAX_COMPONENTE * n_pool_interno,
            "taus_verificados": verificados,
        },
        "tau_d83": tau_d83,
        "subiu_faixa": subiu_faixa,
        "tau": tau if passou else None,
        "gate": "passou" if passou else "falhou",
        "motivos": motivos,
    }


def regras_canonicas() -> dict:
    """Todas as constantes da regra, em forma serializável (o que o pré-registro congela)."""
    return {
        "faixas_de_r": [list(faixa) for faixa in FAIXAS_DE_R],
        "pares_por_faixa": PARES_POR_FAIXA,
        "limite_sim_faixa_alta": LIMITE_SIM_FAIXA_ALTA,
        "limite_sim_separacao": LIMITE_SIM_SEPARACAO,
        "limite_r_separacao": LIMITE_R_SEPARACAO,
        "limite_nao_sei": LIMITE_NAO_SEI,
        "limite_sim_tau": LIMITE_SIM_TAU,
        "fracao_max_componente": FRACAO_MAX_COMPONENTE,
        "subidas_maximas_de_faixa": SUBIDAS_MAXIMAS_DE_FAIXA,
        "respostas_validas": list(RESPOSTAS_VALIDAS),
        "splits_auditaveis": sorted(SPLITS_AUDITAVEIS),
        "denominador": CONVENCAO_DENOMINADOR,
    }


def sha256_das_regras() -> str:
    """sha256 do JSON canônico (`sort_keys`, sem espaços) de `regras_canonicas()`.

    Corrigir um defeito de leitura não muda o hash; mudar qualquer limite, faixa,
    conjunto de respostas, split auditável ou a convenção de denominador muda.
    """
    texto = json.dumps(regras_canonicas(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _regras_divergentes(gravadas: Mapping | None) -> list[str]:
    """Nomes das regras que diferem das atuais, quando a calibração guarda `regras`."""
    if not isinstance(gravadas, Mapping):
        return []
    atuais = regras_canonicas()
    return [
        f"{nome} (gravado {gravadas.get(nome)!r}, atual {atuais.get(nome)!r})"
        for nome in sorted(set(atuais) | set(gravadas))
        if gravadas.get(nome) != atuais.get(nome)
    ]


def _ler_calibracao(caminho: Path, prefixo: str) -> dict:
    """Lê o JSON da calibração e confere o sha256 das regras (T-06.1-17)."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise GateNaoAprovado(f"{prefixo}: calibração ausente em {caminho}")
    calibracao = json.loads(caminho.read_text(encoding="utf-8"))
    gravado = calibracao.get("sha256_regras")
    atual = sha256_das_regras()
    if gravado != atual:
        divergentes = _regras_divergentes(calibracao.get("regras"))
        detalhe = f"; regra(s) alterada(s): {'; '.join(divergentes)}" if divergentes else ""
        raise RegrasAlteradas(
            f"as regras do gate mudaram desde o pré-registro (sha256 gravado {gravado}, atual "
            f"{atual}) em {caminho}{detalhe}"
        )
    return calibracao


def _exigir_aprovacao(calibracao: Mapping, caminho: Path, prefixo: str) -> None:
    aprovacao = calibracao.get("aprovacao")
    if not isinstance(aprovacao, Mapping) or aprovacao.get("decisao") != "aprovado":
        raise GateNaoAprovado(f"{prefixo}: calibração sem aprovação registrada em {caminho}")


def exigir_gate_aprovado(caminho_calibracao: Path) -> float:
    """τ aprovado, ou `GateNaoAprovado`/`RegrasAlteradas` (a checagem do ramo B, D-71).

    Os planos de split v2, retreino e teste v2 rodam isto primeiro: gate diferente
    de "passou", calibração sem a aprovação da pesquisadora ou arquivo ausente é o
    caminho A, e nada do ramo B executa. Recalcula `sha256_das_regras()` e exige
    igualdade com o gravado na calibração.
    """
    caminho = Path(caminho_calibracao)
    calibracao = _ler_calibracao(caminho, MENSAGEM_CAMINHO_A)
    if calibracao.get("gate") != "passou":
        raise GateNaoAprovado(f"{MENSAGEM_CAMINHO_A}: gate {calibracao.get('gate')!r} em {caminho}")
    _exigir_aprovacao(calibracao, caminho, MENSAGEM_CAMINHO_A)
    tau = calibracao.get("tau")
    if not isinstance(tau, (int, float)) or isinstance(tau, bool):
        raise GateNaoAprovado(f"{MENSAGEM_CAMINHO_A}: gate passou sem tau numérico em {caminho}")
    return float(tau)


def exigir_calibracao_registrada(caminho_calibracao: Path) -> dict:
    """Calibração aprovada, com o gate que for ("passou" ou "falhou").

    Para quem precisa do resultado nos dois caminhos (por exemplo o relatório de
    sensibilidade do caminho A): exige o campo `aprovacao` e o hash das regras,
    mas não exige que o gate tenha passado.
    """
    caminho = Path(caminho_calibracao)
    prefixo = "calibração não registrada"
    calibracao = _ler_calibracao(caminho, prefixo)
    _exigir_aprovacao(calibracao, caminho, prefixo)
    return calibracao
