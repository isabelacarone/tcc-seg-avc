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
from treinamento.imagem import converter_para_hu, ler_bruto  # noqa: E402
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
) -> dict[str, str]:
    """Pipeline de uma imagem: HU → máscara → área nativa → resize → arrays.

    Devolve a linha do índice. Qualquer erro propaga: ver "Falha fechada".
    """
    grupo = grupo_do_caminho(raiz, caminho)
    id_imagem = identificador(caminho)
    metadados = ler_metadados(caminho)

    bruto, inclinacao, intercepto = ler_bruto(caminho)
    hu = converter_para_hu(bruto, inclinacao, intercepto)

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

    return {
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


def escrever_indice(destino_indice: Path, linhas: list[dict[str, str]]) -> int:
    """Grava o índice ordenado por `(grupo, id)`, para diff legível."""
    ordenadas = sorted(linhas, key=lambda linha: (linha["grupo"], int(linha["id"])))
    destino_indice.parent.mkdir(parents=True, exist_ok=True)
    # newline="" é obrigatório no Windows: sem isso o csv grava "\r\r\n".
    with destino_indice.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_INDICE, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(ordenadas)
    return len(ordenadas)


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
) -> list[dict[str, str]]:
    """Caminho completo: travessia → materialização por imagem → índice.

    O índice é escrito **uma única vez, ao final**, de propósito (ver "Falha
    fechada" na docstring do módulo).
    """
    destino_indice = destino / NOME_INDICE
    exigir_cache_ausente(destino_indice, forcar)

    alvos = imagens_a_materializar(raiz, caminho_exclusoes)
    rotulos_externos = ler_rotulos_externos(raiz)

    linhas: list[dict[str, str]] = []
    for posicao, caminho in enumerate(alvos, start=1):
        linhas.append(materializar_imagem(raiz, caminho, destino, rotulos_externos))
        if progresso and posicao % 250 == 0:
            print(f"  {posicao}/{len(alvos)} imagens materializadas", flush=True)

    escrever_indice(destino_indice, linhas)
    return linhas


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
    return analisador


def main() -> int:
    argumentos = construir_analisador().parse_args()
    destino = raiz_do_cache(resolver_raiz_saida(argumentos.raiz_saida), argumentos.versao)
    linhas = materializar(
        argumentos.raiz,
        destino,
        argumentos.exclusoes,
        forcar=argumentos.forcar,
        progresso=True,
    )
    print(f"{len(linhas)} imagens materializadas em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
