"""Diagnóstico do vazamento na Trilha B do protocolo v1 (Phase 06.1; D-86).

Mede quanto o vazamento entre treino e teste do v1 pode ter inflado o Dice: o Dice
por imagem das positivas (`Bleeding`) do teste v1, separado em "com gêmeo no treino
v1" e "sem gêmeo", para a U-Net e para o nnU-Net, nos limiares de r de 0,95 e 0,98.
Recalcula tudo das máscaras de teste já gravadas no 05-01, SEM rodar modelo.

Enquadramento (D-78, D-86): é análise **secundária** do protocolo v1, feita **depois
de ver o teste**. Não seleciona nada do v2 e não vira número principal; entra na seção
secundária do v1, ao lado da sensibilidade da Trilha A do 06-04. Para que isso valha,
só roda com `calibracao_tau.json` aprovado (`exigir_calibracao_registrada` é a primeira
ação da CLI): o τ não pode ter sido escolhido olhando o teste v1.

Definição de gêmeo: imagem do teste v1 com aresta (mesma assinatura de aquisição e
correlação r >= limiar) para alguma imagem do TREINO v1, lida de `arestas.csv`. Isto
difere da sensibilidade do 06-04, que não exigia a assinatura; os dois números não são
intercambiáveis. Vizinho em validação ou em outra imagem de teste não conta: o
vazamento que importa é o do teste com o treino.

Não passa pelo registro global de leituras (D-80): o registro existe para impedir que
um modelo volte a ser rodado sobre o teste, e aqui nenhum modelo roda. Este módulo
importa só leitores de arquivo (`avaliacao.dados_avaliacao`, `treinamento.metricas`);
nunca `avaliacao.avaliar`, `avaliacao.inferir_teste` ou `torch` diretamente — a
varredura AST de `test_diagnostico_v1.py` vigia isso. (Os módulos de
`preprocessamento` e `treinamento.configuracao` puxam `torch` ao serem importados; a
carga do pacote não roda modelo nem toca GPU.)

O IC é por imagem (`avaliacao.bootstrap.ic_percentil`, D-67): o mesmo limite de
interpretação do relatório principal — fatias vizinhas são tratadas como independentes
e o IC é, portanto, otimista.

Uso:
    python 04-experimentos/avaliacao/diagnostico_vazamento_v1.py \\
        --calibracao 02-dados/splits/v2/calibracao_tau.json \\
        --arestas 02-dados/splits/v2/arestas.csv \\
        --split-v1 02-dados/splits/split_interno.csv \\
        --split-externo 02-dados/splits/split_externo.csv \\
        --predicoes-unet $TCC_RAIZ_SAIDA/unet-base-20261115-202130/predicoes/teste \\
        --predicoes-nnunet $TCC_RAIZ_SAIDA/nnunet/execucao-referencia/predicoes/teste \\
        --destino 04-experimentos/avaliacao/resultados/diagnostico-vazamento-v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote; rodado
# como script, o diretório pai precisa entrar no sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao import bootstrap  # noqa: E402
from avaliacao.dados_avaliacao import carregar_split_de_avaliacao  # noqa: E402
from preprocessamento.auditoria_cega import (  # noqa: E402
    GateNaoAprovado,
    RegrasAlteradas,
    exigir_calibracao_registrada,
)
from preprocessamento.pseudo_pacientes import ler_arestas  # noqa: E402
from treinamento import metricas  # noqa: E402
from treinamento.configuracao import resolver_contido, resolver_raiz_saida  # noqa: E402
from treinamento.proveniencia import commit_git  # noqa: E402

LIMIARES_GEMEO: tuple[float, ...] = (0.95, 0.98)
CLASSE_POSITIVA: str = "Bleeding"
SPLIT_TREINO: str = "treino"
SPLIT_TESTE: str = "teste"
VERSAO_ESQUEMA: int = 1
VERSAO_CACHE_PADRAO: str = "v1"
# Layout do cache (D-12): `<raiz_saida>/preproc/<versao>/`. Repetido aqui em vez de
# importar `preprocessamento.materializar` (pydicom, redimensionamento) só por esta soma.
SUBPASTA_CACHE: str = "preproc"
ARQUIVO_PREDICOES_CSV: str = "predicoes.csv"
ARQUIVO_PREDICOES_JSON: str = "predicoes.json"
ARQUIVO_DIAGNOSTICO: str = "diagnostico.json"
ROTULO_UNET: str = "U-Net"
ROTULO_NNUNET: str = "nnU-Net"
ENQUADRAMENTO: str = (
    "Análise secundária do protocolo v1, feita depois de ver o teste; não seleciona "
    "nada do v2 (D-78, D-86)."
)
DEFINICAO_GEMEO: str = (
    "Gêmeo no treino v1: imagem do teste v1 com aresta de arestas.csv (mesma assinatura "
    "de aquisição, r >= limiar) para alguma imagem do treino v1. Vizinho em validação ou "
    "em outra imagem de teste não conta."
)
COLUNAS_PREDICOES_USADAS: tuple[str, ...] = ("id", "grupo", "classe", "caminho_predicao", "area_predita_px")


def gemeos_no_treino(
    arestas: Sequence[Mapping[str, Any]],
    split_por_id: Mapping[str, str],
    *,
    limiar: float,
    ids_externos: Collection[str] = (),
) -> set[str]:
    """Ids do teste com ao menos uma aresta (r >= `limiar`) para uma imagem do treino.

    `split_por_id` mapeia id -> split do v1; os ids são únicos na base (as exclusões do
    v1 são chaveadas só por id). A aresta vale nos dois sentidos, e o limiar é inclusivo.
    O `arestas.csv` cobre todo o cache, inclusive a `External_Test` (`ids_externos`):
    aresta para uma imagem externa não é vazamento do treino e é ignorada. Id que não
    está nem no split interno nem em `ids_externos` é arestas e split de gerações
    diferentes: falha fechada.
    """
    externos = set(ids_externos)
    gemeos: set[str] = set()
    for aresta in arestas:
        if float(aresta["r"]) < limiar:
            continue
        a, b = str(aresta["id_a"]), str(aresta["id_b"])
        if a in externos or b in externos:
            continue
        for identificador in (a, b):
            if identificador not in split_por_id:
                raise ValueError(
                    f"id {identificador} das arestas ausente do split v1: arestas e split "
                    "não descrevem a mesma base"
                )
        for teste, outro in ((a, b), (b, a)):
            if split_por_id[teste] == SPLIT_TESTE and split_por_id[outro] == SPLIT_TREINO:
                gemeos.add(teste)
    return gemeos


def dice_por_imagem(predita: np.ndarray, referencia: np.ndarray) -> float:
    """Dice de uma imagem, pela mesma definição das tabelas do 05-03."""
    return metricas.dice_binario(predita, referencia)


def _chave_numerica(identificador: str) -> tuple[int, str]:
    return (int(identificador), identificador)


def _resumo_do_lado(
    identificadores: Sequence[str],
    dices: Mapping[str, float],
    componentes: Mapping[str, tuple[int, int]] | None,
    *,
    semente: int,
    n_reamostragens: int,
) -> dict[str, Any]:
    if not identificadores:
        return {"n": 0, "media": None, "ic": None}
    valores = [dices[i] for i in identificadores]
    ic = bootstrap.ic_percentil(valores, semente=semente, n_reamostragens=n_reamostragens)
    resumo: dict[str, Any] = {"n": len(valores), "media": float(np.mean(valores)), "ic": ic.como_dicionario()}
    if componentes is not None:
        numeradores = [componentes[i][0] for i in identificadores]
        denominadores = [componentes[i][1] for i in identificadores]
        soma = sum(denominadores)
        resumo["dice_agregado"] = float(sum(numeradores) / soma) if soma else None
    return resumo


def comparar_com_e_sem_gemeo(
    dices: Mapping[str, float],
    gemeos: set[str],
    *,
    semente: int,
    n_reamostragens: int,
    componentes: Mapping[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Dice médio por imagem das positivas com e sem gêmeo, com IC percentil por imagem.

    `dices` é só das positivas (id -> Dice); `gemeos` pode ter ids de outras classes
    do teste, que são ignorados, mas nunca um id fora do teste inteiro — por isso
    quem chama passa o conjunto já restrito às positivas. Com `componentes`
    (id -> (2|P∩R|, |P|+|R|)) sai também o Dice agregado de cada lado. Lado vazio não
    inventa número: `n = 0`, média e IC `None`.
    """
    fora = sorted(gemeos - set(dices), key=_chave_numerica)
    if fora:
        raise ValueError(f"gêmeos que não são positivas avaliadas: {fora[:10]}")
    ordenados = sorted(dices, key=_chave_numerica)
    com = [i for i in ordenados if i in gemeos]
    sem = [i for i in ordenados if i not in gemeos]
    lado_com = _resumo_do_lado(com, dices, componentes, semente=semente, n_reamostragens=n_reamostragens)
    lado_sem = _resumo_do_lado(sem, dices, componentes, semente=semente, n_reamostragens=n_reamostragens)
    diferenca = None
    if lado_com["media"] is not None and lado_sem["media"] is not None:
        diferenca = float(lado_com["media"] - lado_sem["media"])
    return {"com_gemeo": lado_com, "sem_gemeo": lado_sem, "diferenca_media": diferenca}


# --------------------------------------------------------------------------
# Leitura das máscaras gravadas
# --------------------------------------------------------------------------


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def _carregar_mascara(caminho: Path) -> np.ndarray:
    if not caminho.is_file():
        raise FileNotFoundError(f"máscara ausente: {caminho}")
    mascara = np.load(caminho)
    if mascara.ndim != 2:
        raise ValueError(f"{caminho}: máscara deve ser 2D; recebido shape {mascara.shape}")
    return mascara


def _ler_indice_predicoes(raiz_predicoes: Path) -> dict[tuple[str, str], dict[str, str]]:
    caminho = Path(raiz_predicoes) / ARQUIVO_PREDICOES_CSV
    if not caminho.is_file():
        raise FileNotFoundError(f"índice de predições ausente em {caminho}")
    with caminho.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        ausentes = [c for c in COLUNAS_PREDICOES_USADAS if c not in (leitor.fieldnames or ())]
        if ausentes:
            raise ValueError(f"{caminho}: colunas ausentes {ausentes}")
        linhas = list(leitor)
    fora = sorted({linha.get("split", SPLIT_TESTE) for linha in linhas} - {SPLIT_TESTE})
    if fora:
        raise ValueError(f"{caminho}: linhas de split {fora}; só {SPLIT_TESTE!r} é diagnosticado aqui")
    indice: dict[tuple[str, str], dict[str, str]] = {}
    for linha in linhas:
        chave = (linha["grupo"], linha["id"])
        if chave in indice:
            raise ValueError(f"{caminho}: chave (grupo, id) duplicada {chave}")
        indice[chave] = linha
    return indice


def _dices_das_positivas(
    positivas: Sequence[Any],
    indice: Mapping[tuple[str, str], Mapping[str, str]],
    raiz_predicoes: Path,
    raiz_cache: Path,
) -> tuple[dict[str, float], dict[str, tuple[int, int]]]:
    """Dice e componentes por imagem das positivas, das máscaras já gravadas."""
    raiz_execucao = Path(raiz_predicoes).parent.parent
    dices: dict[str, float] = {}
    componentes: dict[str, tuple[int, int]] = {}
    for registro in positivas:
        linha = indice.get((registro.grupo, registro.id))
        if linha is None:
            raise ValueError(f"({registro.grupo}, {registro.id}) ausente de {raiz_predicoes}/{ARQUIVO_PREDICOES_CSV}")
        if linha["classe"] != registro.classe:
            raise ValueError(
                f"classe divergente em ({registro.grupo}, {registro.id}): predições dizem "
                f"{linha['classe']!r}, o split diz {registro.classe!r}"
            )
        caminho_predicao = resolver_contido(raiz_execucao, linha["caminho_predicao"], descricao="caminho_predicao")
        caminho_referencia = resolver_contido(raiz_cache, registro.caminho_mascara, descricao="caminho_mascara")
        predita = _carregar_mascara(caminho_predicao)
        referencia = _carregar_mascara(caminho_referencia)
        area = metricas.area_predita_px(predita)
        if area != int(linha["area_predita_px"]):
            raise ValueError(
                f"{linha['caminho_predicao']}: area_predita_px do índice ({linha['area_predita_px']}) "
                f"difere da máscara ({area})"
            )
        dices[registro.id] = dice_por_imagem(predita, referencia)
        componentes[registro.id] = metricas.componentes_do_dice(predita, referencia)
    return dices, componentes


def _mapa_id_split(caminho_split: Path) -> dict[str, str]:
    """id -> split lido do CSV do split v1, só das colunas `id` e `split`.

    Lê as linhas de treino e validação junto com as de teste: o diagnóstico precisa
    saber onde cada vizinho está. Nenhuma máscara nem imagem sai desta leitura.
    """
    mapa: dict[str, str] = {}
    with Path(caminho_split).open(encoding="utf-8", newline="") as fh:
        for linha in csv.DictReader(fh):
            identificador = linha["id"]
            if identificador in mapa:
                raise ValueError(f"id {identificador} repetido em {caminho_split}")
            mapa[identificador] = linha["split"]
    return mapa


def diagnosticar(
    *,
    arestas: Sequence[Mapping[str, Any]],
    split_por_id: Mapping[str, str],
    ids_externos: Collection[str],
    positivas: Sequence[Any],
    modelos: Mapping[str, tuple[Path, Path]],
    raiz_cache: Path,
    semente: int,
    n_reamostragens: int,
) -> dict[str, Any]:
    """Resultado por modelo e por limiar. `modelos`: rótulo -> (raiz de predições, raiz de execução)."""
    ids_positivas = {registro.id for registro in positivas}
    gemeos_por_limiar = {
        limiar: gemeos_no_treino(arestas, split_por_id, limiar=limiar, ids_externos=ids_externos) for limiar in LIMIARES_GEMEO
    }
    saida: dict[str, Any] = {}
    for rotulo, (raiz_predicoes, _) in modelos.items():
        indice = _ler_indice_predicoes(raiz_predicoes)
        dices, componentes = _dices_das_positivas(positivas, indice, raiz_predicoes, raiz_cache)
        numeradores = sum(c[0] for c in componentes.values())
        denominadores = sum(c[1] for c in componentes.values())
        por_limiar = {
            f"{limiar:.2f}": {
                "n_gemeos_no_teste_inteiro": len(gemeos),
                **comparar_com_e_sem_gemeo(
                    dices, gemeos & ids_positivas, semente=semente,
                    n_reamostragens=n_reamostragens, componentes=componentes,
                ),
            }
            for limiar, gemeos in gemeos_por_limiar.items()
        }
        saida[rotulo] = {
            "n_positivas": len(dices),
            "dice_medio_todas_positivas": float(np.mean(list(dices.values()))),
            "dice_agregado_todas_positivas": float(numeradores / denominadores),
            "por_limiar": por_limiar,
        }
    return saida


def principal(argumentos: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("--calibracao", type=Path, required=True, help="02-dados/splits/v2/calibracao_tau.json")
    analisador.add_argument("--arestas", type=Path, required=True, help="02-dados/splits/v2/arestas.csv")
    analisador.add_argument("--split-v1", type=Path, required=True, help="02-dados/splits/split_interno.csv")
    analisador.add_argument(
        "--split-externo", type=Path, required=True,
        help="02-dados/splits/split_externo.csv; só os ids, para ignorar arestas para a External_Test",
    )
    analisador.add_argument("--predicoes-unet", type=Path, required=True, help="<execução>/predicoes/teste da U-Net")
    analisador.add_argument("--predicoes-nnunet", type=Path, required=True, help="<execução>/predicoes/teste do nnU-Net")
    analisador.add_argument("--raiz-saida", default=None, help="raiz de saída do cache; na ausência usa TCC_RAIZ_SAIDA (D-12)")
    analisador.add_argument("--versao-cache", default=VERSAO_CACHE_PADRAO)
    analisador.add_argument("--destino", type=Path, required=True, help="pasta de saída do diagnóstico")
    analisador.add_argument("--semente", type=int, default=bootstrap.SEMENTE_PADRAO)
    analisador.add_argument("--n-reamostragens", type=int, default=bootstrap.N_REAMOSTRAGENS)
    parsed = analisador.parse_args(argumentos)

    # Primeira ação, antes de qualquer leitura do teste v1 (T-06.1-25): o τ já foi
    # escolhido e aprovado sem olhar o resultado do v1.
    try:
        calibracao = exigir_calibracao_registrada(parsed.calibracao)
    except (GateNaoAprovado, RegrasAlteradas) as erro:
        print(erro, file=sys.stderr)
        return 1

    raiz_cache = resolver_raiz_saida(parsed.raiz_saida) / SUBPASTA_CACHE / parsed.versao_cache
    registros_teste = carregar_split_de_avaliacao(parsed.split_v1, SPLIT_TESTE)
    positivas = sorted((r for r in registros_teste if r.classe == CLASSE_POSITIVA), key=lambda r: int(r.id))
    if not positivas:
        raise ValueError(f"nenhuma positiva ({CLASSE_POSITIVA}) no teste de {parsed.split_v1}")
    sem_lesao = [r.id for r in positivas if r.area_px == 0]
    if sem_lesao:
        raise ValueError(f"positivas sem lesão anotada (area_px == 0): {sem_lesao[:10]}")

    split_por_id = _mapa_id_split(parsed.split_v1)
    arestas = ler_arestas(parsed.arestas)
    ids_externos = set(_mapa_id_split(parsed.split_externo))
    repetidos = ids_externos & set(split_por_id)
    if repetidos:
        raise ValueError(f"ids em split interno e externo ao mesmo tempo: {sorted(repetidos)[:10]}")
    modelos = {
        ROTULO_UNET: (parsed.predicoes_unet, parsed.predicoes_unet.parent.parent),
        ROTULO_NNUNET: (parsed.predicoes_nnunet, parsed.predicoes_nnunet.parent.parent),
    }
    resultado = diagnosticar(
        arestas=arestas, split_por_id=split_por_id, ids_externos=ids_externos, positivas=positivas, modelos=modelos,
        raiz_cache=raiz_cache, semente=parsed.semente, n_reamostragens=parsed.n_reamostragens,
    )

    git = commit_git(Path(__file__).resolve().parents[2])
    documento = {
        "versao_esquema": VERSAO_ESQUEMA,
        "enquadramento": ENQUADRAMENTO,
        "definicao_gemeo": DEFINICAO_GEMEO,
        "limiares_r": list(LIMIARES_GEMEO),
        "classe_positiva": CLASSE_POSITIVA,
        "unidade_ic": bootstrap.UNIDADE_DE_REAMOSTRAGEM,
        "semente": parsed.semente,
        "n_reamostragens": parsed.n_reamostragens,
        "n_positivas_teste": len(positivas),
        "n_ids_externos_ignorados_nas_arestas": len(
            {i for a in arestas for i in (a["id_a"], a["id_b"]) if i in ids_externos}
        ),
        "n_imagens_treino_v1": sum(1 for s in split_por_id.values() if s == SPLIT_TREINO),
        "modelos": resultado,
        "proveniencia": {
            "sha256_split_v1": _sha256(parsed.split_v1),
            "sha256_arestas": _sha256(parsed.arestas),
            "sha256_split_externo": _sha256(parsed.split_externo),
            "sha256_calibracao": _sha256(parsed.calibracao),
            "tau_calibrado": calibracao.get("tau"),
            "sha256_predicoes_csv": {
                rotulo: _sha256(raiz / ARQUIVO_PREDICOES_CSV) for rotulo, (raiz, _) in modelos.items()
            },
            "commit": git["commit"],
        },
    }
    parsed.destino.mkdir(parents=True, exist_ok=True)
    caminho = parsed.destino / ARQUIVO_DIAGNOSTICO
    # newline="\n": o hash do arquivo versionado não pode mudar entre Windows e Linux.
    with caminho.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(documento, indent=2, ensure_ascii=False) + "\n")
    print(f"diagnóstico gravado em {caminho}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
