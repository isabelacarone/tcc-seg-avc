"""Geração do split v2 agrupado por pseudo-paciente (PREP-05; D-72 a D-76).

A base não tem PatientID (D-82); o grafo de pseudo-pacientes (D-84) liga imagens
de mesma assinatura de aquisição e quase a mesma fatia. Este script sorteia
**grupos**, não imagens, e grava o split v2 em `02-dados/splits/v2/`. O v1 fica
como está (D-76). Gerar os arquivos reais é o plano 06.1-11; este módulo é só o
gerador, testado sobre fixtures sintéticas.

Propriedades que valem por construção, não por disciplina:

1. **O gate aprovado é pré-condição.** `exigir_gate_aprovado` é a primeira ação:
   sem a calibração aprovada pela pesquisadora (caminho A, D-71) o gerador falha
   fechado antes de ler qualquer dado ou gravar qualquer arquivo. O τ vem dela,
   nunca de argumento.
2. **Ordem: exclusões → fronteiras de tercil → grupos → sorteio**, numa única
   execução. As exclusões do v2 (as do v1 mais `paciente_externo`, D-85) saem do
   pool antes de qualquer fronteira, como na `gerar_splits.py`: calculá-las antes
   moveria as fronteiras do split sem que ninguém percebesse.
3. **O grupo vai inteiro para um lado** (D-72), mesmo misturando classes. É a
   única regra que fecha o vazamento; a estratificação fica aproximada e o desvio
   é relatado no `estratos.json`.
4. **Guloso qui-quadrado por tamanho decrescente** (D-73, D-74). Cada grupo vai
   para o lado que menos aumenta Σ (n + g − T)² / T sobre as suas chaves: a classe
   de cada imagem do grupo (3 chaves) e o estrato do grupo. A pesquisa mostrou
   que a ordem aleatória enviesa o perfil de paciente (singletons para validação
   e teste) e que o guloso relativo faz o inverso (grupos grandes para eles); a
   ordem por tamanho decrescente dá o mesmo perfil nos três lados. **A semente só
   desempata grupos de mesmo tamanho**, então o "sorteio" é quase determinístico
   e isso é declarado, não escondido.
5. **Regeneração byte a byte.** Gerador isolado (`default_rng(semente)`, nunca o
   estado global), `lineterminator="\\n"`, UTF-8, float em formato fixo e JSON sem
   carimbo de tempo.
6. **O v1 fica intocado.** A geração recusa `--destino` igual a `02-dados/splits`
   e este módulo não importa nada que escreva lá.

A `External_Test` não é sorteada: sai com `split=externo` e grupos próprios
(prefixo `pe`), separados dos internos (prefixo `pp`). Se ainda houver aresta
r >= τ entre uma interna e uma externa (a D-85 recusada na escalada), isso é
limitação relatada pelo validador, não problema do gerador.

Os CSVs mantêm as colunas do v1 com `pseudo_paciente` no fim. `classe`, `tercil` e
`estrato` continuam **por imagem**; a classe, o tercil e o estrato **do grupo**
ficam em `pseudo_pacientes.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.auditoria_cega import exigir_gate_aprovado  # noqa: E402
from preprocessamento.gerar_splits import (  # noqa: E402
    CLASSE_SEM_LESAO,
    CLASSES_COM_LESAO,
    COLUNAS_SPLIT,
    GRUPO_EXTERNO,
    PROPORCOES,
    TERCIL_NAO_APLICAVEL,
    TERCIL_SEM_LESAO,
    _chave_de_ordenacao,
    _ler_csv,
    _ler_exclusoes,
    _registro,
    _validar_afericao,
    atribuir_tercil,
    calcular_fronteiras,
    repartir_maior_resto,
)
from preprocessamento.pseudo_pacientes import (  # noqa: E402
    _ler_assinaturas,
    componentes,
    ler_arestas,
)
from treinamento.sementes import SEMENTE_PROTOCOLO  # noqa: E402

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
SUBPASTA_V2 = RAIZ_REPOSITORIO / "02-dados" / "splits" / "v2"
DESTINO_V1 = RAIZ_REPOSITORIO / "02-dados" / "splits"

# Da mais grave para a menos grave: o grupo recebe a primeira que contém (D-74).
ORDEM_DE_GRAVIDADE = ("Bleeding", "Ischemia", "Normal")
ORDEM_DE_GRAVIDADE_EXTERNO = ("externo_positivo", "externo_negativo")
CLASSES_SEM_LESAO = (CLASSE_SEM_LESAO, "externo_negativo")
PREFIXO_INTERNO = "pp"
PREFIXO_EXTERNO = "pe"
MOTIVO_PACIENTE_EXTERNO = "paciente_externo"

COLUNAS_SPLIT_V2 = COLUNAS_SPLIT + ("pseudo_paciente",)
COLUNAS_PSEUDO_PACIENTES = (
    "id",
    "grupo",
    "pseudo_paciente",
    "classe_do_grupo",
    "tercil_do_grupo",
    "estrato_do_grupo",
    "tamanho_do_grupo",
    "assinatura",
    "split",
)

LADOS = tuple(nome for nome, _ in PROPORCOES)
CASAS_RELATO = 4
# O custo do guloso é comparado depois deste arredondamento: dois lados com custos
# iguais a menos de ruído de ponto flutuante têm de empatar de verdade, para a
# ordem treino -> validação -> teste decidir igual em qualquer máquina.
CASAS_CUSTO = 9
CASAS_FRACAO = 6


@dataclass(frozen=True)
class GrupoV2:
    """Um pseudo-paciente a ser sorteado: quantas imagens de cada classe e o estrato."""

    rotulo: str
    contagem_classes: Mapping[str, int]
    estrato: str

    @property
    def tamanho(self) -> int:
        return sum(self.contagem_classes.values())

    def chaves(self) -> dict[str, int]:
        """Imagens do grupo por chave de equilíbrio: classe da imagem e estrato do grupo."""
        chaves = {f"classe:{classe}": n for classe, n in self.contagem_classes.items() if n}
        chaves[f"estrato:{self.estrato}"] = self.tamanho
        return chaves


def atribuir_grupos(
    ids_pool: Mapping[str, str],
    arestas: Sequence[Mapping],
    *,
    tau: float,
    prefixo: str,
) -> dict[str, str]:
    """`id -> rótulo` do pseudo-paciente, pelos componentes das arestas r >= tau.

    `ids_pool` é `id -> grupo do dataset` dos nós do pool; arestas com ponta fora
    dele (excluídas, ou do outro lado interno/externo) são ignoradas. O rótulo é
    `f"{prefixo}{k:05d}"`, numerado pela ordem do menor membro em
    `(grupo, int(id))`, para que regerar dê os mesmos rótulos.
    """
    ordenados = sorted(ids_pool, key=lambda i: (ids_pool[i], _chave_de_ordenacao(i)))
    posicao = {identificador: k for k, identificador in enumerate(ordenados)}
    ligacoes = [
        (posicao[a["id_a"]], posicao[a["id_b"]], float(a["r"]))
        for a in arestas
        if a["id_a"] in posicao and a["id_b"] in posicao
    ]
    componente_de = componentes(len(ordenados), ligacoes, tau=tau)
    numero_de: dict[int, int] = {}
    rotulos: dict[str, str] = {}
    for identificador in ordenados:
        componente = int(componente_de[posicao[identificador]])
        if componente not in numero_de:
            numero_de[componente] = len(numero_de) + 1
        rotulos[identificador] = f"{prefixo}{numero_de[componente]:05d}"
    return rotulos


def classe_do_grupo(classes: Sequence[str], ordem: Sequence[str] = ORDEM_DE_GRAVIDADE) -> str:
    """A classe mais grave presente no grupo (D-74); classe fora da ordem é erro."""
    presentes = set(classes)
    desconhecidas = presentes - set(ordem)
    if desconhecidas:
        raise ValueError(
            f"classe(s) {sorted(desconhecidas)} fora da ordem de gravidade {tuple(ordem)}"
        )
    for classe in ordem:
        if classe in presentes:
            return classe
    raise ValueError("grupo sem nenhuma imagem: classe indefinida")


def tercil_do_grupo(
    membros: Sequence[Mapping],
    classe: str,
    fronteiras: Mapping[str, tuple[float, float]],
    *,
    chave_fronteira: str | None = None,
) -> int:
    """Tercil da mediana de `area_mm2 > 0` dos membros da classe do grupo (D-74).

    Só contam os membros da **classe do grupo** com área positiva e máscara
    (`tem_mascara`, padrão verdadeiro): a lesão de outra classe do mesmo grupo não
    entra. Grupo sem lesão (Normal) recebe `TERCIL_SEM_LESAO`; grupo da classe com
    lesão, mas sem área utilizável, recebe `TERCIL_NAO_APLICAVEL` (área zero não é
    lesão pequena). As fronteiras são as **por imagem** do v1, calculadas depois
    das exclusões.
    """
    if classe in CLASSES_SEM_LESAO:
        return TERCIL_SEM_LESAO
    areas = [
        float(m["area_mm2"])
        for m in membros
        if m["classe"] == classe and float(m["area_mm2"]) > 0.0 and m.get("tem_mascara", True)
    ]
    chave = chave_fronteira or classe
    if not areas or chave not in fronteiras:
        return TERCIL_NAO_APLICAVEL
    return atribuir_tercil(float(np.median(areas)), fronteiras[chave])


def alvos_por_lado(contagens: Mapping[str, int]) -> dict[str, dict[str, int]]:
    """`lado -> chave -> alvo inteiro` (70/15/15 pelo método do maior resto)."""
    proporcoes = tuple(p for _, p in PROPORCOES)
    quotas = {chave: repartir_maior_resto(int(total), proporcoes) for chave, total in contagens.items()}
    return {
        lado: {chave: int(quotas[chave][k]) for chave in contagens}
        for k, lado in enumerate(LADOS)
    }


def ordem_de_atribuicao(grupos: Sequence[GrupoV2], *, semente: int) -> list[GrupoV2]:
    """Grupos por tamanho decrescente; empate de tamanho segue a permutação da semente.

    A entrada é primeiro ordenada pelo rótulo, para que a ordem de quem chama não
    influencie o resultado. `sorted` é estável, então só a permutação desempata.
    """
    canonicos = sorted(grupos, key=lambda g: g.rotulo)
    gerador = np.random.default_rng(semente)
    permutacao = gerador.permutation(len(canonicos))
    embaralhados = [canonicos[i] for i in permutacao]
    return sorted(embaralhados, key=lambda g: -g.tamanho)


def distribuir_grupos(grupos: Sequence[GrupoV2], *, semente: int) -> dict[str, str]:
    """`rótulo -> lado`: guloso qui-quadrado em ordem de tamanho decrescente (D-73, D-74).

    O alvo `T[lado, chave]` é a proporção do lado vezes o total da chave, em
    imagens e sem arredondar (o inteiro por maior resto vai só para o relato; um
    alvo inteiro zero dividiria por zero nos grupos pequenos). O grupo vai para o
    lado que menos aumenta `Σ (n + g − T)² / T` sobre as chaves em que tem
    imagens; empate vai para o primeiro lado (treino, validação, teste).
    """
    totais: Counter[str] = Counter()
    for grupo in grupos:
        totais.update(grupo.chaves())
    alvo = {
        lado: {chave: proporcao * total for chave, total in totais.items()}
        for lado, proporcao in PROPORCOES
    }
    acumulado = {lado: Counter() for lado in LADOS}
    lado_de: dict[str, str] = {}
    for grupo in ordem_de_atribuicao(grupos, semente=semente):
        chaves = grupo.chaves()
        melhor_lado, melhor_custo = LADOS[0], None
        for lado in LADOS:
            custo = 0.0
            for chave, g in chaves.items():
                n, t = acumulado[lado][chave], alvo[lado][chave]
                custo += ((n + g - t) ** 2 - (n - t) ** 2) / t
            custo = round(custo, CASAS_CUSTO)
            if melhor_custo is None or custo < melhor_custo:
                melhor_lado, melhor_custo = lado, custo
        lado_de[grupo.rotulo] = melhor_lado
        acumulado[melhor_lado].update(chaves)
    return lado_de


def _escrever_csv(destino: Path, colunas: Sequence[str], registros: Sequence[Mapping]) -> None:
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(colunas), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(registros)


def _fronteiras_do_pool(internas: Sequence[Mapping[str, str]]) -> dict[str, tuple[float, float]]:
    """Fronteiras de tercil por classe (só `area_mm2 > 0`) e a descritiva do externo, como no v1."""
    fronteiras: dict[str, tuple[float, float]] = {}
    for classe in CLASSES_COM_LESAO:
        areas = [
            float(l["area_mm2"])
            for l in internas
            if l["grupo"] == classe and float(l["area_mm2"]) > 0.0
        ]
        if areas:
            fronteiras[classe] = calcular_fronteiras(areas)
    areas_com_lesao = [
        float(l["area_mm2"])
        for l in internas
        if l["grupo"] in CLASSES_COM_LESAO and float(l["area_mm2"]) > 0.0
    ]
    if areas_com_lesao:
        fronteiras["externo_descritivo"] = calcular_fronteiras(areas_com_lesao)
    return fronteiras


def _membro(linha: Mapping[str, str], classe: str, apenas_trilha_b: set[str]) -> dict:
    return {
        "classe": classe,
        "area_mm2": float(linha["area_mm2"]),
        "tem_mascara": int(linha["area_px"]) > 0 and linha["id"] not in apenas_trilha_b,
    }


def _relato_por_chave(
    total: int, observado: Mapping[str, int]
) -> dict[str, object]:
    alvo = alvos_por_lado({"x": total})
    return {
        "total": total,
        "alvo": {lado: alvo[lado]["x"] for lado in LADOS},
        "observado": {lado: int(observado.get(lado, 0)) for lado in LADOS},
        "desvio": {
            lado: round(observado.get(lado, 0) - proporcao * total, CASAS_RELATO)
            for lado, proporcao in PROPORCOES
        },
    }


def gerar_splits_v2(
    *,
    indice: Path,
    exclusoes_v2: Path,
    arestas: Path,
    assinaturas: Path,
    calibracao: Path,
    afericao: Path,
    destino: Path,
    semente: int = SEMENTE_PROTOCOLO,
) -> dict:
    """Grava o split v2 em `destino` e devolve o conteúdo do `estratos.json`.

    Arquivos: `split_interno.csv`, `split_externo.csv`, `pseudo_pacientes.csv` e
    `estratos.json`. Toda a informação vem dos CSVs de entrada (índice do cache,
    exclusões v2, arestas, assinaturas): nenhum DICOM, máscara ou pixel é relido,
    e o teste v1 nunca é lido.
    """
    tau = exigir_gate_aprovado(calibracao)  # falha fechada, antes de qualquer outra coisa
    destino = Path(destino)
    if destino.resolve() == DESTINO_V1.resolve():
        raise ValueError(
            f"destino {destino} é o diretório do split v1 ({DESTINO_V1}): o v1 fica intocado "
            "(D-76); o v2 vai para 02-dados/splits/v2"
        )

    linhas_indice = _ler_csv(Path(indice))
    if not linhas_indice:
        raise ValueError(f"índice do cache vazio em {indice}")
    _validar_afericao(linhas_indice, Path(afericao))
    totais, apenas_trilha_b = _ler_exclusoes(Path(exclusoes_v2))
    n_paciente_externo = sum(
        1 for l in _ler_csv(Path(exclusoes_v2)) if l["motivo"] == MOTIVO_PACIENTE_EXTERNO
    )
    todas_arestas = ler_arestas(Path(arestas))
    assinatura_de = _ler_assinaturas(Path(assinaturas))

    # ETAPA 1 — exclusões (v1 + paciente_externo), antes de tudo.
    pool = [l for l in linhas_indice if l["id"] not in totais]
    internas = [l for l in pool if l["grupo"] != GRUPO_EXTERNO]
    externas = [l for l in pool if l["grupo"] == GRUPO_EXTERNO]
    desconhecidas = {l["grupo"] for l in internas} - set(ORDEM_DE_GRAVIDADE)
    if desconhecidas:
        raise ValueError(f"grupo(s) do índice fora de {ORDEM_DE_GRAVIDADE}: {sorted(desconhecidas)}")

    # ETAPA 2 — fronteiras de tercil por imagem, só com o pool.
    fronteiras = _fronteiras_do_pool(internas)

    # ETAPA 3 — grupos internos, classe/tercil/estrato do grupo.
    rotulo_de = atribuir_grupos(
        {l["id"]: l["grupo"] for l in internas}, todas_arestas, tau=tau, prefixo=PREFIXO_INTERNO
    )
    por_grupo: dict[str, list[dict[str, str]]] = {}
    for linha in internas:
        por_grupo.setdefault(rotulo_de[linha["id"]], []).append(linha)

    info_grupo: dict[str, dict[str, object]] = {}
    grupos_a_sortear: list[GrupoV2] = []
    for rotulo in sorted(por_grupo):
        membros = por_grupo[rotulo]
        classe = classe_do_grupo([l["grupo"] for l in membros])
        tercil = tercil_do_grupo(
            [_membro(l, l["grupo"], apenas_trilha_b) for l in membros], classe, fronteiras
        )
        if classe == CLASSE_SEM_LESAO:
            estrato = f"{classe}_t0"
        elif tercil != TERCIL_NAO_APLICAVEL:
            estrato = f"{classe}_t{tercil}"
        else:
            estrato = f"{classe}_sem_mascara"
        info_grupo[rotulo] = {"classe": classe, "tercil": tercil, "estrato": estrato}
        grupos_a_sortear.append(
            GrupoV2(rotulo, dict(Counter(l["grupo"] for l in membros)), estrato)
        )

    # ETAPA 4 — sorteio dos grupos, com gerador isolado (semente própria).
    lado_do_grupo = distribuir_grupos(grupos_a_sortear, semente=semente)

    # Atributos por imagem, com o significado do v1.
    registros_internos = []
    for linha in sorted(internas, key=lambda l: (l["grupo"], _chave_de_ordenacao(l["id"]))):
        classe = linha["grupo"]
        area = float(linha["area_mm2"])
        tem_mascara = int(linha["area_px"]) > 0 and linha["id"] not in apenas_trilha_b
        if classe == CLASSE_SEM_LESAO:
            tercil, estrato = TERCIL_SEM_LESAO, f"{classe}_t0"
        elif area > 0.0 and tem_mascara:
            tercil = atribuir_tercil(area, fronteiras[classe])
            estrato = f"{classe}_t{tercil}"
        else:
            tercil, estrato = TERCIL_NAO_APLICAVEL, f"{classe}_sem_mascara"
        alvo = tem_mascara and area > 0.0
        avaliacao = alvo or int(linha["rotulo"]) == 0
        rotulo = rotulo_de[linha["id"]]
        registro = _registro(
            linha,
            classe=classe,
            split=lado_do_grupo[rotulo],
            tercil=tercil,
            estrato=estrato,
            alvo=alvo,
            avaliacao=avaliacao,
        )
        registro["pseudo_paciente"] = rotulo
        registros_internos.append(registro)

    # Externo: grupos próprios, sem sorteio.
    rotulo_externo = atribuir_grupos(
        {l["id"]: l["grupo"] for l in externas}, todas_arestas, tau=tau, prefixo=PREFIXO_EXTERNO
    )
    classe_externa = {
        l["id"]: ("externo_positivo" if int(l["rotulo"]) == 1 else "externo_negativo")
        for l in externas
    }
    registros_externos = []
    for linha in sorted(externas, key=lambda l: _chave_de_ordenacao(l["id"])):
        classe = classe_externa[linha["id"]]
        positiva = classe == "externo_positivo"
        area = float(linha["area_mm2"])
        tem_mascara = int(linha["area_px"]) > 0 and linha["id"] not in apenas_trilha_b
        if area > 0.0 and tem_mascara and "externo_descritivo" in fronteiras:
            tercil = atribuir_tercil(area, fronteiras["externo_descritivo"])
        elif positiva:
            tercil = TERCIL_NAO_APLICAVEL
        else:
            tercil = TERCIL_SEM_LESAO
        alvo = tem_mascara and area > 0.0
        registro = _registro(
            linha,
            classe=classe,
            split="externo",
            tercil=tercil,
            estrato=f"{classe}_t{tercil}",
            alvo=alvo,
            avaliacao=alvo or not positiva,
        )
        registro["pseudo_paciente"] = rotulo_externo[linha["id"]]
        registros_externos.append(registro)

    por_grupo_externo: dict[str, list[dict[str, str]]] = {}
    for linha in externas:
        por_grupo_externo.setdefault(rotulo_externo[linha["id"]], []).append(linha)
    for rotulo, membros in por_grupo_externo.items():
        classe = classe_do_grupo([classe_externa[l["id"]] for l in membros], ORDEM_DE_GRAVIDADE_EXTERNO)
        tercil = tercil_do_grupo(
            [_membro(l, classe_externa[l["id"]], apenas_trilha_b) for l in membros],
            classe,
            fronteiras,
            chave_fronteira="externo_descritivo",
        )
        info_grupo[rotulo] = {"classe": classe, "tercil": tercil, "estrato": f"{classe}_t{tercil}"}

    registros_grupos = []
    for registro in registros_internos + registros_externos:
        rotulo = registro["pseudo_paciente"]
        info = info_grupo[rotulo]
        chave = (registro["grupo"], registro["id"])
        if chave not in assinatura_de:
            raise ValueError(f"imagem (grupo, id) = {chave} sem linha em {Path(assinaturas).name}")
        tamanho = len(por_grupo[rotulo]) if rotulo in por_grupo else len(por_grupo_externo[rotulo])
        registros_grupos.append(
            {
                "id": registro["id"],
                "grupo": registro["grupo"],
                "pseudo_paciente": rotulo,
                "classe_do_grupo": info["classe"],
                "tercil_do_grupo": info["tercil"],
                "estrato_do_grupo": info["estrato"],
                "tamanho_do_grupo": tamanho,
                "assinatura": assinatura_de[chave],
                "split": registro["split"],
            }
        )

    # Relato (D-73): alvo, observado e desvio por classe da imagem e por estrato do grupo.
    por_classe: dict[str, dict[str, object]] = {}
    for classe in ORDEM_DE_GRAVIDADE:
        do_classe = [r for r in registros_internos if r["classe"] == classe]
        por_classe[classe] = _relato_por_chave(
            len(do_classe), Counter(r["split"] for r in do_classe)
        )
    por_estrato: dict[str, dict[str, object]] = {}
    for estrato in sorted({str(i["estrato"]) for r, i in info_grupo.items() if r in por_grupo}):
        rotulos = [r for r in por_grupo if info_grupo[r]["estrato"] == estrato]
        observado: Counter[str] = Counter()
        for rotulo in rotulos:
            observado[lado_do_grupo[rotulo]] += len(por_grupo[rotulo])
        por_estrato[estrato] = {
            "n_grupos": len(rotulos),
            **_relato_por_chave(sum(observado.values()), observado),
        }

    tamanho_do_grupo = {rotulo: len(membros) for rotulo, membros in por_grupo.items()}
    perfil: dict[str, dict[str, object]] = {}
    tamanho_dos_lados = {lado: 0 for lado in LADOS}
    for lado in LADOS:
        rotulos = [r for r in por_grupo if lado_do_grupo[r] == lado]
        imagens = sum(tamanho_do_grupo[r] for r in rotulos)
        em_grupos = sum(tamanho_do_grupo[r] for r in rotulos if tamanho_do_grupo[r] > 1)
        tamanho_dos_lados[lado] = imagens
        perfil[lado] = {
            "n_grupos": len(rotulos),
            "n_imagens": imagens,
            "imagens_em_grupos_maiores_que_1": em_grupos,
            "fracao_em_grupos_maiores_que_1": round(em_grupos / imagens, CASAS_FRACAO) if imagens else 0.0,
        }
    maior = max(tamanho_do_grupo, key=lambda r: (tamanho_do_grupo[r], r)) if tamanho_do_grupo else None

    estratos = {
        "semente": int(semente),
        "tau": float(tau),
        "metodo_do_sorteio": (
            "guloso qui-quadrado sobre grupos, em ordem de tamanho decrescente; a semente só "
            "desempata grupos de mesmo tamanho (D-73, D-74)"
        ),
        "proporcoes": {nome: proporcao for nome, proporcao in PROPORCOES},
        "fronteiras_tercil_mm2": {
            classe: {"primeira": valores[0], "segunda": valores[1]}
            for classe, valores in sorted(fronteiras.items())
        },
        "por_classe_da_imagem": por_classe,
        "por_estrato_do_grupo": por_estrato,
        "tamanho_dos_lados": tamanho_dos_lados,
        "perfil_de_tamanho_de_grupo": perfil,
        "maior_grupo": (
            {"pseudo_paciente": maior, "tamanho": tamanho_do_grupo[maior]} if maior else None
        ),
        "n_grupos_internos": len(por_grupo),
        "n_grupos_externos": len(por_grupo_externo),
        "n_exclusoes_paciente_externo": n_paciente_externo,
        "total_interno": len(registros_internos),
        "total_externo": len(registros_externos),
    }

    destino.mkdir(parents=True, exist_ok=True)
    _escrever_csv(destino / "split_interno.csv", COLUNAS_SPLIT_V2, registros_internos)
    _escrever_csv(destino / "split_externo.csv", COLUNAS_SPLIT_V2, registros_externos)
    _escrever_csv(destino / "pseudo_pacientes.csv", COLUNAS_PSEUDO_PACIENTES, registros_grupos)
    # Sem carimbo de tempo, de propósito: campo que muda a cada execução impediria
    # a verificação da regeneração byte a byte.
    (destino / "estratos.json").write_text(
        json.dumps(estratos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return estratos


def main(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("--indice", type=Path, required=True, help="indice_cache.csv do cache v1")
    analisador.add_argument("--afericao", type=Path, required=True, help="afericao_hu.csv")
    analisador.add_argument("--exclusoes", type=Path, default=SUBPASTA_V2 / "exclusoes.csv")
    analisador.add_argument("--arestas", type=Path, default=SUBPASTA_V2 / "arestas.csv")
    analisador.add_argument("--assinaturas", type=Path, default=SUBPASTA_V2 / "assinaturas.csv")
    analisador.add_argument("--calibracao", type=Path, default=SUBPASTA_V2 / "calibracao_tau.json")
    analisador.add_argument("--destino", type=Path, default=SUBPASTA_V2)
    analisador.add_argument("--semente", type=int, default=SEMENTE_PROTOCOLO)
    opcoes = analisador.parse_args(argumentos)
    gerar_splits_v2(
        indice=opcoes.indice,
        exclusoes_v2=opcoes.exclusoes,
        arestas=opcoes.arestas,
        assinaturas=opcoes.assinaturas,
        calibracao=opcoes.calibracao,
        afericao=opcoes.afericao,
        destino=opcoes.destino,
        semente=opcoes.semente,
    )
    print(f"split v2 gravado em {opcoes.destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
