"""Materialização do cache de pré-processamento: HU `int16` + máscara `uint8`.

Percorre a base inteira, converte cada DICOM para unidades Hounsfield, deriva a
máscara de lesão, reamostra **o par** pela mesma transformação (D-27) e grava
dois arrays por imagem, mais um índice com toda a contabilidade física que as
fases seguintes consomem.

Por que existe um cache
-----------------------
Decodificar JPEG 2000 custa ~27,5 ms por imagem contra ~0,29 ms de `np.load` —
95×, pago a cada época, em Windows onde cada worker de `DataLoader` é processo
novo e refaz o trabalho. Em 6.850 imagens isso é a diferença entre segundos e
minutos por época, todas as épocas.

O que é materializado, e o que NÃO é
-------------------------------------
Materializa-se **HU**, não os canais já janelados. As janelas são parâmetro do
YAML versionado (D-28, `montar_canais`); congelá-las em disco amarraria o cache
a uma escolha que o protocolo quer citável e reversível, e trocar de janela
passaria a exigir regerar vários GiB.

A **máscara é materializada junto**, pela mesma chamada de `redimensionar_par`.
Não é conveniência: o critério 3 do ROADMAP ("resize consistente imagem+máscara
quando ≠ 512×512") só está provado quando imagem e máscara **reais** passam
juntas pela mesma transformação. As 256 imagens não-quadradas da base só
percorrem esse caminho aqui; em fixture sintética prova-se a aritmética, não a
base.

Duas garantias de hash, com dois alvos
---------------------------------------
- `sha256_origem` — hash do **arquivo** inteiro, que detecta alteração da base
  (é o mesmo que `integridade/gerar_manifesto.py` calcula).
- `sha256_pixeldata` — hash do **`PixelData`**, gravado em TODAS as linhas, não
  só nas duplicadas. É o que permite ao plano 02-06 detectar duplicata entre
  splits **por conteúdo**. Usar `sha256_origem` para isso daria uma verificação
  que passa sempre por construção: cópias com pixels idênticos têm cabeçalho
  DICOM diferente (UID de instância, data de geração), logo o hash do arquivo
  difere mesmo quando a imagem é a mesma — exatamente o modo de falha de D-23.

Área na resolução nativa
------------------------
`medir_area` é chamada na máscara **antes** do resize: depois dele o pixel já
não vale o `PixelSpacing` do DICOM, e a área em mm² — que o plano 02-06 usa
para os tercis de estratificação — dependeria de uma conta a mais.

Falha fechada (D-18)
--------------------
Nenhum `try/except` largo. DICOM que não decodifica, `PixelSpacing` ausente,
OVERLAY faltando ou rótulo externo ausente **param o script**, com o caminho na
mensagem. Contabilizar em silêncio é o modo de falha que D-29 expôs. O índice é
gravado **só ao final**: uma interrupção no meio não deixa `indice_cache.csv`
parcial que uma execução seguinte leria como completo.

Uso
---
    uv run python 04-experimentos/preprocessamento/materializar.py \\
        02-dados/dataset/Brain_Stroke_CT_Dataset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.deduplicar import (  # noqa: E402
    ESCOPO_TOTAL,
    GRUPO_EXTERNO,
    caminho_relativo,
    grupo_do_caminho,
    identificador,
    listar_dicoms,
    ler_rotulos_externos,
    mascara_da_imagem,
    sha256_do_pixel_data,
)
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoPreprocessamento,
    resolver_raiz_saida,
)
from treinamento.geometria import redimensionar_par  # noqa: E402
from treinamento.imagem import (  # noqa: E402
    HU_MINIMO,
    amostrar_ar,
    converter_para_hu,
    ler_bruto,
    moda_do_parenquima,
)
from treinamento.mascaras import mascara_vazia, medir_area  # noqa: E402

COLUNAS_INDICE = (
    "id",
    "grupo",
    "caminho_origem",
    "caminho_hu",
    "caminho_mascara",
    "linhas_originais",
    "colunas_originais",
    "linhas_validas",
    "colunas_validas",
    "spacing_linha_nativo",
    "spacing_coluna_nativo",
    "spacing_efetivo_linha",
    "spacing_efetivo_coluna",
    "area_px",
    "area_mm2",
    "fracao_area",
    "rotulo",
    "sha256_origem",
    "sha256_pixeldata",
)

NOME_INDICE = "indice_cache.csv"
SUBPASTA_CACHE = "preproc"
SUBPASTA_HU = "hu"
SUBPASTA_MASCARA = "mascara"

# O grupo sem pasta OVERLAY. A ausência de hemorragia é a verdade do grupo, não
# um arquivo faltando: a máscara zero é construída, nunca deduzida de um
# `try/except` em torno da abertura de um arquivo inexistente — que engoliria
# também um OVERLAY genuinamente perdido nos grupos que o têm.
GRUPO_SEM_OVERLAY = "Normal"

# Rótulo da Trilha A por grupo. `External_Test` é mista e vem do `labels.csv`.
ROTULO_POR_GRUPO = {"Normal": 0, "Ischemia": 1, "Bleeding": 1}

# Bloco de leitura do hash do arquivo inteiro.
BLOCO_HASH = 1 << 20

# ---------------------------------------------------------------------------
# Aferição da conversão HU (PREP-01)
# ---------------------------------------------------------------------------
#
# Por que aferir TODA imagem materializada, e não uma amostra
# ------------------------------------------------------------
# O artigo afirma que a conversão está correta na base inteira. A única forma
# honesta de sustentar isso é medir a base inteira: as 319 imagens da pesquisa
# estabeleceram as TOLERÂNCIAS, não a conformidade. `afericao_hu.csv` é a
# evidência citável dessa afirmação.

COLUNAS_AFERICAO = (
    "id",
    "grupo",
    "rescale_intercept",
    "rescale_type",
    "bits_stored",
    "pixel_representation",
    "n_amostras_ar",
    "ar_mediana_hu",
    "n_px_parenquima",
    "parenquima_moda_hu",
    "fracao_pixels_sentinela",
    "veredito",
)

COLUNAS_CANDIDATAS = (
    "id",
    "grupo",
    "caminho_origem",
    "rescale_intercept",
    "bits_stored",
    "pixel_representation",
    "ar_mediana_hu",
    "parenquima_moda_hu",
    "motivo",
    "aprovada",
)

VEREDITO_OK = "ok"
VEREDITO_AR_FORA = "ar_fora_da_tolerancia"
VEREDITO_PARENQUIMA_FORA = "parenquima_fora_da_tolerancia"
# O quarto veredito, e o que impede este script de mudar um split irreversível.
# As tolerâncias foram medidas em 319 imagens; em 6.850 há fatias de vértice e
# de base de crânio sem parênquima suficiente para a medida significar algo.
# **Ausência de medida não é evidência de defeito.** Sem este veredito o script
# pararia na primeira fatia de vértice (falha fechada) ou marcaria imagens
# válidas como implausíveis — e isso mudaria o pool do split (T-02-10).
VEREDITO_INDETERMINADO = "indeterminado"

VEREDITOS_CANDIDATOS = frozenset({VEREDITO_AR_FORA, VEREDITO_PARENQUIMA_FORA})

# Tolerâncias dos âncoras físicos, medidas em 319 imagens desta base (ar
# -1025..-957; parênquima 15..61), com ~25 HU de folga em cada ponta. São as
# mesmas de `test_base_real.py` — repetidas aqui porque o script não importa
# dos testes, e o teste de aferição exige igualdade entre os dois lados.
AR_HU_MINIMO = -1050.0
AR_HU_MAXIMO = -930.0
PARENQUIMA_HU_MINIMO = 10.0
PARENQUIMA_HU_MAXIMO = 70.0

# Abaixo disto o campo de visão é justo demais para a estatística do ar valer.
AMOSTRAS_AR_MINIMO = 500

# Fração MÍNIMA da imagem na faixa de parênquima para que a moda seja um âncora
# APLICÁVEL — critério de aplicabilidade, não tolerância estatística. Derivado
# de medição: `Normal/14113` tem 3,8% (fatia dominada por osso), ar em -969 HU,
# isto é, conversão correta; o que não se aplica é a medida.
FRACAO_MINIMA_PARENQUIMA = 0.05


@dataclass(frozen=True)
class MetadadosDicom:
    """Metadados que a materialização exige — todos obrigatórios, sem default."""

    linhas: int
    colunas: int
    spacing_linha: float
    spacing_coluna: float
    intercepto: float
    tipo_rescale: str
    bits_armazenados: int
    representacao_pixel: int


def sha256_do_arquivo(caminho: Path) -> str:
    """SHA-256 do arquivo inteiro — a garantia de integridade da base."""
    digestor = hashlib.sha256()
    with caminho.open("rb") as fh:
        for bloco in iter(lambda: fh.read(BLOCO_HASH), b""):
            digestor.update(bloco)
    return digestor.hexdigest()


def ler_metadados(caminho: Path) -> MetadadosDicom:
    """Metadados sem decodificar o pixel (`stop_before_pixels`), falha fechada.

    `PixelSpacing` ausente é erro e não default de 1,0 mm: com um default a
    área em mm² e o espaçamento efetivo sairiam errados **em silêncio**, e
    HD95/ASSD da Phase 5 herdariam o erro sem nenhum sinal. É o mesmo motivo
    pelo qual `redimensionar_par` perdeu o default de spacing.
    """
    conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
    for atributo in ("Rows", "Columns", "PixelSpacing", "RescaleIntercept"):
        if atributo not in conjunto:
            raise ValueError(f"{caminho}: atributo DICOM obrigatório ausente: {atributo}")
    spacing = conjunto.PixelSpacing
    if len(spacing) != 2:
        raise ValueError(
            f"{caminho}: PixelSpacing deve ter 2 valores; recebido {list(spacing)}"
        )
    return MetadadosDicom(
        linhas=int(conjunto.Rows),
        colunas=int(conjunto.Columns),
        # DICOM PS3.3 C.7.6.3.1.4: PixelSpacing é [linha, coluna].
        spacing_linha=float(spacing[0]),
        spacing_coluna=float(spacing[1]),
        intercepto=float(conjunto.RescaleIntercept),
        tipo_rescale=str(conjunto.get("RescaleType", "")),
        bits_armazenados=int(conjunto.get("BitsStored", 0)),
        representacao_pixel=int(conjunto.get("PixelRepresentation", 0)),
    )


def rotulo_da_imagem(grupo: str, id_imagem: int, rotulos_externos: dict[int, int]) -> int:
    """Rótulo binário da Trilha A (0 = sem AVC, 1 = com AVC).

    `External_Test` vem do `labels.csv`. Um `id` ausente dele **para o script**:
    rótulo faltando não pode virar 0 por omissão, porque 0 é uma afirmação
    ("esta imagem é normal") e transformaria um defeito de dado numa classe
    errada no treino e na métrica.

    A `External_Test` traz rótulo **binário**, sem subtipo: não há como saber
    se uma positiva é isquêmica ou hemorrágica. É propriedade da base e limita
    o que a validação externa pode afirmar.
    """
    if grupo in ROTULO_POR_GRUPO:
        return ROTULO_POR_GRUPO[grupo]
    if grupo != GRUPO_EXTERNO:
        raise ValueError(f"grupo sem regra de rótulo definida: {grupo!r} (id {id_imagem})")
    if id_imagem not in rotulos_externos:
        raise ValueError(
            f"id {id_imagem} da {GRUPO_EXTERNO} não está em labels.csv; rótulo "
            "ausente não pode ser assumido como 0"
        )
    return int(rotulos_externos[id_imagem])


def mascara_nativa(raiz: Path, grupo: str, id_imagem: int, metadados: MetadadosDicom):
    """Máscara na resolução nativa: zero para `Normal`, OVERLAY−PNG nos demais.

    Nas 130 negativas da `External_Test` o OVERLAY existe e a diferença é
    simplesmente vazia — a máscara zero sai naturalmente, sem regra especial.
    """
    if grupo == GRUPO_SEM_OVERLAY:
        return mascara_vazia(metadados.linhas, metadados.colunas)
    return mascara_da_imagem(raiz, grupo, id_imagem)


def aferir_conversao(
    hu: np.ndarray, grupo: str, id_imagem: int, metadados: MetadadosDicom
) -> dict[str, str]:
    """Mede os âncoras físicos de uma imagem e emite o veredito (PREP-01).

    Ordem das verificações, e por quê
    ---------------------------------
    A aplicabilidade é decidida **antes** da conformidade. Uma imagem sem ar
    suficiente, ou sem parênquima suficiente, sai como `indeterminado` e nunca
    chega a ser julgada — julgá-la produziria candidata a exclusão a partir de
    uma medida que não significa nada.

    Entre os dois âncoras, o AR tem precedência no veredito: ele é o âncora
    direto da conversão (um intercepto perdido desloca ≥ 1024 HU e aparece
    nele primeiro), enquanto a moda do parênquima depende do conteúdo da fatia.

    **Mediana do ar, nunca média**: a mesa do tomógrafo e o suporte de cabeça
    caem na região extracraniana e aparecem com HU até +350.

    O único `except` do módulo está aqui, e é estreito de propósito:
    `moda_do_parenquima` sinaliza "não há parênquima suficiente" por
    `ValueError`, e esse é o caso `indeterminado` — não um erro a engolir. Um
    `except Exception` no lugar transformaria qualquer defeito real em
    "indeterminado" e a aferição viraria decoração.
    """
    ar = amostrar_ar(hu)
    fracao_parenquima = float(
        np.mean((hu >= PARENQUIMA_HU_MINIMO) & (hu <= PARENQUIMA_HU_MAXIMO))
    )
    n_px_parenquima = int(
        np.count_nonzero((hu >= PARENQUIMA_HU_MINIMO) & (hu <= PARENQUIMA_HU_MAXIMO))
    )
    fracao_sentinela = float(np.mean(hu <= HU_MINIMO))

    mediana_ar: float | None = None
    moda: float | None = None
    if ar.size >= AMOSTRAS_AR_MINIMO:
        mediana_ar = float(np.median(ar))
    if fracao_parenquima >= FRACAO_MINIMA_PARENQUIMA:
        try:
            moda = moda_do_parenquima(hu)
        except ValueError:
            moda = None

    if mediana_ar is None or moda is None:
        veredito = VEREDITO_INDETERMINADO
    elif not AR_HU_MINIMO <= mediana_ar <= AR_HU_MAXIMO:
        veredito = VEREDITO_AR_FORA
    elif not PARENQUIMA_HU_MINIMO <= moda <= PARENQUIMA_HU_MAXIMO:
        veredito = VEREDITO_PARENQUIMA_FORA
    else:
        veredito = VEREDITO_OK

    return {
        "id": str(id_imagem),
        "grupo": grupo,
        "rescale_intercept": f"{metadados.intercepto:g}",
        "rescale_type": metadados.tipo_rescale,
        "bits_stored": str(metadados.bits_armazenados),
        "pixel_representation": str(metadados.representacao_pixel),
        "n_amostras_ar": str(int(ar.size)),
        "ar_mediana_hu": "" if mediana_ar is None else f"{mediana_ar:.1f}",
        "n_px_parenquima": str(n_px_parenquima),
        "parenquima_moda_hu": "" if moda is None else f"{moda:.1f}",
        "fracao_pixels_sentinela": f"{fracao_sentinela:.6f}",
        "veredito": veredito,
    }


def candidata_de(afericao: dict[str, str], caminho_origem: str) -> dict[str, str]:
    """Linha de `candidatas_hu_implausivel.csv` — candidata, NÃO exclusão.

    A coluna `aprovada` nasce **vazia**: ela é preenchida com `sim`/`nao` pela
    usuária no checkpoint do plano 02-05, e é ela que torna auditável quais
    exclusões foram decididas por quem responde pelo artigo. Este script não
    escreve em `exclusoes.csv` — escrever mudaria o pool de um split
    irreversível (D-19) sem ninguém decidir.
    """
    return {
        "id": afericao["id"],
        "grupo": afericao["grupo"],
        "caminho_origem": caminho_origem,
        "rescale_intercept": afericao["rescale_intercept"],
        "bits_stored": afericao["bits_stored"],
        "pixel_representation": afericao["pixel_representation"],
        "ar_mediana_hu": afericao["ar_mediana_hu"],
        "parenquima_moda_hu": afericao["parenquima_moda_hu"],
        "motivo": afericao["veredito"],
        "aprovada": "",
    }


def escrever_csv(destino: Path, colunas, linhas: list[dict[str, str]]) -> int:
    """Grava um CSV ordenado por `(grupo, id)`, para diff legível."""
    ordenadas = sorted(linhas, key=lambda linha: (linha["grupo"], int(linha["id"])))
    destino.parent.mkdir(parents=True, exist_ok=True)
    # newline="" é obrigatório no Windows: sem isso o csv grava "\r\r\n".
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(ordenadas)
    return len(ordenadas)


def ler_exclusoes_totais(caminho: Path) -> set[tuple[str, int]]:
    """Pares `(grupo, id)` com `escopo = total`, que saem do pool inteiro.

    Só `total` é filtrado aqui: `trilha_b` (rótulo positivo sem anotação, D-26)
    continua na Trilha A e portanto continua precisando de cache. Filtrar por
    motivo seria errado — o que define a remoção é o escopo.
    """
    if not caminho.is_file():
        raise ValueError(
            f"lista de exclusões ausente: {caminho}. Rode deduplicar.py antes "
            "de materializar — deduplicar depois do split descongela o split."
        )
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return {
            (linha["grupo"], int(linha["id"]))
            for linha in csv.DictReader(fh)
            if linha["escopo"] == ESCOPO_TOTAL
        }


def raiz_do_cache(raiz_saida: Path, versao: str) -> Path:
    """`<raiz_saida>/preproc/<versao>/`. Nunca relativo ao repositório (D-12)."""
    return raiz_saida / SUBPASTA_CACHE / versao


def exigir_cache_ausente(destino_indice: Path, forcar: bool) -> None:
    """Idempotência por versão: recusar sobrescrever sem `--forcar`.

    Regerar o cache por cima, em silêncio, é como um resultado passa a vir de
    uma mistura de duas versões do código — metade dos arrays de uma, metade de
    outra, com o índice descrevendo apenas a última.
    """
    if destino_indice.is_file() and not forcar:
        raise ValueError(
            f"já existe cache materializado para esta versão: {destino_indice}. "
            "Use --forcar para regerar, ou mude preprocessamento.versao_cache "
            "no YAML se o código mudou."
        )


def materializar_imagem(
    raiz: Path,
    caminho: Path,
    destino: Path,
    rotulos_externos: dict[int, int],
) -> tuple[dict[str, str], dict[str, str]]:
    """Pipeline de uma imagem: HU → aferição → máscara → área nativa → resize.

    Devolve `(linha do índice, linha da aferição)`. A aferição acontece na
    **mesma travessia** e sobre o mesmo array de HU que vai para o disco: medir
    numa segunda passada custaria outra decodificação da base inteira e, pior,
    permitiria que a imagem aferida e a imagem materializada divergissem.

    Qualquer erro propaga: ver "Falha fechada".
    """
    grupo = grupo_do_caminho(raiz, caminho)
    id_imagem = identificador(caminho)
    metadados = ler_metadados(caminho)

    bruto, inclinacao, intercepto = ler_bruto(caminho)
    hu = converter_para_hu(bruto, inclinacao, intercepto)
    afericao = aferir_conversao(hu, grupo, id_imagem, metadados)

    mascara = mascara_nativa(raiz, grupo, id_imagem, metadados)
    # Área ANTES do resize: é a área física real (ver docstring do módulo).
    area_px, area_mm2, fracao_area = medir_area(
        mascara, metadados.spacing_linha, metadados.spacing_coluna
    )

    resultado = redimensionar_par(
        hu,
        mascara,
        metadados.linhas,
        metadados.colunas,
        spacing_linha=metadados.spacing_linha,
        spacing_coluna=metadados.spacing_coluna,
    )

    relativo_hu = f"{SUBPASTA_HU}/{grupo}/{id_imagem}.npy"
    relativo_mascara = f"{SUBPASTA_MASCARA}/{grupo}/{id_imagem}.npy"
    for relativo, vetor in (
        # `int16` cobre [-32768, 32767] e a HU clampada vive em [-1024, 3071]:
        # não há perda, e o arquivo é metade de um `float32`.
        (relativo_hu, resultado.hu.astype(np.int16)),
        (relativo_mascara, resultado.mascara.astype(np.uint8)),
    ):
        arquivo = destino / relativo
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        np.save(arquivo, vetor)

    linha_indice = {
        "id": str(id_imagem),
        "grupo": grupo,
        "caminho_origem": caminho_relativo(raiz, caminho),
        "caminho_hu": relativo_hu,
        "caminho_mascara": relativo_mascara,
        "linhas_originais": str(metadados.linhas),
        "colunas_originais": str(metadados.colunas),
        "linhas_validas": str(resultado.linhas_validas),
        "colunas_validas": str(resultado.colunas_validas),
        "spacing_linha_nativo": f"{metadados.spacing_linha:.6f}",
        "spacing_coluna_nativo": f"{metadados.spacing_coluna:.6f}",
        "spacing_efetivo_linha": f"{resultado.spacing_efetivo_linha:.6f}",
        "spacing_efetivo_coluna": f"{resultado.spacing_efetivo_coluna:.6f}",
        "area_px": str(area_px),
        "area_mm2": f"{area_mm2:.4f}",
        "fracao_area": f"{fracao_area:.8f}",
        "rotulo": str(rotulo_da_imagem(grupo, id_imagem, rotulos_externos)),
        "sha256_origem": sha256_do_arquivo(caminho),
        "sha256_pixeldata": sha256_do_pixel_data(caminho),
    }
    return linha_indice, afericao


def escrever_indice(destino_indice: Path, linhas: list[dict[str, str]]) -> int:
    """Grava o índice do cache."""
    return escrever_csv(destino_indice, COLUNAS_INDICE, linhas)


def imagens_a_materializar(raiz: Path, caminho_exclusoes: Path) -> list[Path]:
    """DICOMs da base menos os excluídos com `escopo = total`."""
    if not raiz.is_dir():
        raise ValueError(f"raiz da base não é um diretório: {raiz}")
    dicoms = listar_dicoms(raiz)
    if not dicoms:
        raise ValueError(f"nenhum DICOM encontrado sob {raiz}")
    excluidos = ler_exclusoes_totais(caminho_exclusoes)
    return [
        caminho
        for caminho in dicoms
        if (grupo_do_caminho(raiz, caminho), identificador(caminho)) not in excluidos
    ]


def materializar(
    raiz: Path,
    destino: Path,
    caminho_exclusoes: Path,
    *,
    forcar: bool = False,
    progresso: bool = False,
    destino_afericao: Path | None = None,
    destino_candidatas: Path | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Travessia → materialização e aferição por imagem → índice e CSVs.

    Devolve `(linhas do índice, linhas da aferição)`.

    **Conjunto aferido, declarado:** todas as imagens materializadas, isto é, a
    base menos as exclusões de `escopo = total`. Aferição e índice saem da mesma
    lista, então a igualdade dos dois conjuntos é estrutural, não uma promessa.

    Os três CSVs são escritos **uma única vez, ao final**, de propósito (ver
    "Falha fechada" na docstring do módulo).
    """
    destino_indice = destino / NOME_INDICE
    exigir_cache_ausente(destino_indice, forcar)

    alvos = imagens_a_materializar(raiz, caminho_exclusoes)
    rotulos_externos = ler_rotulos_externos(raiz)

    linhas: list[dict[str, str]] = []
    afericoes: list[dict[str, str]] = []
    for posicao, caminho in enumerate(alvos, start=1):
        linha, afericao = materializar_imagem(raiz, caminho, destino, rotulos_externos)
        linhas.append(linha)
        afericoes.append(afericao)
        if progresso and posicao % 250 == 0:
            print(f"  {posicao}/{len(alvos)} imagens materializadas", flush=True)

    escrever_indice(destino_indice, linhas)
    if destino_afericao is not None:
        escrever_csv(destino_afericao, COLUNAS_AFERICAO, afericoes)
    if destino_candidatas is not None:
        origem_por_id = {(l["grupo"], l["id"]): l["caminho_origem"] for l in linhas}
        escrever_csv(
            destino_candidatas,
            COLUNAS_CANDIDATAS,
            [
                candidata_de(afericao, origem_por_id[(afericao["grupo"], afericao["id"])])
                for afericao in afericoes
                if afericao["veredito"] in VEREDITOS_CANDIDATOS
            ],
        )
    return linhas, afericoes


def construir_analisador() -> argparse.ArgumentParser:
    padrao = ConfiguracaoPreprocessamento()
    analisador = argparse.ArgumentParser(
        description="Materializa o cache de pré-processamento (PREP-01, PREP-02, PREP-04)."
    )
    analisador.add_argument("raiz", type=Path, help="raiz da base a percorrer")
    analisador.add_argument(
        "--versao", default=padrao.versao_cache, help="versão do cache (subpasta de preproc/)"
    )
    analisador.add_argument(
        "--raiz-saida",
        default=None,
        help="raiz de saída do cache; na ausência usa TCC_RAIZ_SAIDA (D-12, sem default)",
    )
    analisador.add_argument(
        "--exclusoes", type=Path, default=Path(padrao.caminho_exclusoes), help="CSV de exclusões"
    )
    analisador.add_argument(
        "--forcar", action="store_true", help="regerar por cima de um cache existente"
    )
    aqui = Path(__file__).resolve().parent
    analisador.add_argument(
        "--afericao",
        type=Path,
        default=aqui / "afericao_hu.csv",
        help="CSV de aferição de HU (commitado, evidência de PREP-01)",
    )
    analisador.add_argument(
        "--candidatas",
        type=Path,
        default=aqui / "candidatas_hu_implausivel.csv",
        help="CSV de candidatas a exclusão por HU (NÃO é exclusoes.csv)",
    )
    return analisador


def main() -> int:
    argumentos = construir_analisador().parse_args()
    destino = raiz_do_cache(resolver_raiz_saida(argumentos.raiz_saida), argumentos.versao)
    linhas, afericoes = materializar(
        argumentos.raiz,
        destino,
        argumentos.exclusoes,
        forcar=argumentos.forcar,
        progresso=True,
        destino_afericao=argumentos.afericao,
        destino_candidatas=argumentos.candidatas,
    )
    print(f"{len(linhas)} imagens materializadas em {destino}")
    por_veredito: dict[str, int] = {}
    for afericao in afericoes:
        por_veredito[afericao["veredito"]] = por_veredito.get(afericao["veredito"], 0) + 1
    print(f"aferição gravada em {argumentos.afericao}")
    for veredito in sorted(por_veredito):
        print(f"  {veredito}: {por_veredito[veredito]}")
    candidatas = sum(por_veredito.get(v, 0) for v in sorted(VEREDITOS_CANDIDATOS))
    print(
        f"{candidatas} candidata(s) em {argumentos.candidatas} — nenhuma exclusão "
        "foi escrita: a decisão é da usuária (checkpoint do plano 02-05)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
