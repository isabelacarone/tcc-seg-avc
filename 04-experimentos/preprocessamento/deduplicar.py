"""Deduplicação da base por hash de `PixelData` e geração de `exclusoes.csv`.

Implementa PREP-03 e a parte de D-26 que produz artefato: a lista de exclusão
**versionada, com o motivo de cada exclusão**, gerada ANTES de qualquer split
(Pitfall 7 da pesquisa: deduplicar depois de calcular os tercis move as
fronteiras e descongela um split que é irreversível por D-19).

Por que o hash é do `PixelData`, e não do arquivo
--------------------------------------------------
Cópias idênticas no pixel têm cabeçalho DICOM diferente (UID de instância,
data de geração). O hash do arquivo completo, que `integridade/gerar_manifesto.py`
calcula, serve a outro propósito — detectar alteração da base — e não
encontraria estas duplicatas. São duas garantias diferentes, com dois alvos.

Decisões do protocolo refletidas aqui (não são escolhas de implementação)
------------------------------------------------------------------------
- **D-23:** no par que atravessa pastas (`Bleeding/12002` ≡
  `External_Test/15325`), sai a cópia de `Bleeding`. A `External_Test`
  permanece com 200 imagens, 100% não vistas: a independência da validação
  externa é o único motivo de ela existir.
- **D-24:** nos pares internos sobrevive a cópia de **menor ID**. Critério
  arbitrário, mas reproduzível — qualquer pessoa que rode este script chega à
  mesma lista.
- **D-30:** para cada par com OVERLAY nos dois lados, as duas máscaras são
  derivadas e o Dice entre elas é gravado. É uma estimativa de variabilidade
  inter-anotação medida na própria base, e portanto um **teto empírico do Dice
  alcançável** — material da discussão do artigo.
- **D-26:** rótulo positivo com máscara vazia sai da Trilha B (`escopo =
  trilha_b`) e permanece na Trilha A, onde o rótulo é a verdade.

  **Critério único, estrito: máscara vazia é `area_px == 0`.** Nada de "≈ 0".
  O plano 02-06 define a população dos tercis por `area_mm2 > 0`; com este
  critério as duas regras concordam por construção. Uma imagem com área
  minúscula mas não nula **permanece** na Trilha B, porque tem alvo — ela é
  registrada no `detalhe` como caso-limite observado para que o número não
  vire ambiguidade na Phase 5 nem no artigo.

Falha fechada
-------------
Nenhum `try/except` largo. Um DICOM que não decodifica, um OVERLAY ausente ou
um PNG corrompido **param o script**. Contabilizar em silêncio é exatamente o
modo de falha que D-29 expôs (15 arquivos que levantavam `RuntimeError`).

Uso
---
    uv run python 04-experimentos/preprocessamento/deduplicar.py \\
        02-dados/dataset/Brain_Stroke_CT_Dataset 02-dados/splits/exclusoes.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integridade.gerar_manifesto import listar_arquivos  # noqa: E402
from treinamento.mascaras import derivar_mascara, medir_area  # noqa: E402

COLUNAS_EXCLUSOES = (
    "id",
    "grupo",
    "caminho",
    "motivo",
    "escopo",
    "chave",
    "sobrevivente",
    "dice_entre_anotacoes",
    "detalhe",
)

MOTIVO_DUPLICATA = "duplicata_exata"
MOTIVO_MASCARA_VAZIA = "mascara_vazia"
# Preenchido apenas pelo plano 02-05, e só após aprovação explícita da usuária
# (checkpoint): `materializar.py` NÃO escreve neste arquivo. O vocabulário
# nasce aqui para que o schema do CSV não mude depois de citado.
MOTIVO_HU_IMPLAUSIVEL = "hu_implausivel"

MOTIVOS_GERADOS = frozenset({MOTIVO_DUPLICATA, MOTIVO_MASCARA_VAZIA})
MOTIVOS_PRESERVADOS = frozenset({MOTIVO_HU_IMPLAUSIVEL})

ESCOPO_TOTAL = "total"
ESCOPO_TRILHA_B = "trilha_b"

# A pasta cuja independência é o motivo de ela existir (D-23): no par que
# atravessa pastas, é a cópia de FORA dela que sai.
GRUPO_EXTERNO = "External_Test"

# Grupos cujo rótulo é positivo por construção. `External_Test` é mista e tem
# o rótulo em `labels.csv`; `Normal` é negativa e não tem pasta OVERLAY.
GRUPOS_POSITIVOS = ("Bleeding", "Ischemia")

ARQUIVO_ROTULOS_EXTERNOS = "labels.csv"

SUBPASTA_DICOM = "DICOM"
SUBPASTA_PNG = "PNG"
SUBPASTA_OVERLAY = "OVERLAY"

# A menor lesão anotada da base é registrada no `detalhe` das linhas de
# `mascara_vazia` como caso-limite observado. Ela NÃO é excluída: o critério é
# `area_px == 0`, estrito, e uma lesão minúscula ainda é alvo. Registrá-la é o
# que impede que "quantas imagens ficaram sem alvo" vire ambiguidade na
# Phase 5 ou no artigo — a fronteira do critério fica visível no artefato.
MODELO_CASO_LIMITE = (
    "caso-limite observado, NAO excluido: menor lesao anotada da base e "
    "{grupo}/{id} com {px} px (area_px > 0 permanece na Trilha B)"
)


def sha256_do_pixel_data(caminho: Path) -> str:
    """SHA-256 dos bytes crus de `PixelData` (sem decodificar o pixel).

    `stop_before_pixels` fica desligado de propósito — é justamente o
    `PixelData` que interessa —, mas o pixel **não** é decodificado: comparar
    os bytes armazenados basta para duplicata exata e evita depender do codec.
    """
    conjunto = pydicom.dcmread(caminho)
    if "PixelData" not in conjunto:
        raise ValueError(f"DICOM sem PixelData, não é imagem: {caminho}")
    return hashlib.sha256(conjunto.PixelData).hexdigest()


def listar_dicoms(raiz: Path) -> list[Path]:
    """DICOMs da base, em ordem determinística, reusando a travessia do manifesto.

    `listar_arquivos` já recusa symlink/junction e pula lixo de sistema (V12);
    reimplementar a travessia aqui criaria duas definições de "o que é a base".
    """
    return [
        caminho
        for caminho in listar_arquivos(raiz)
        if caminho.parent.name == SUBPASTA_DICOM
    ]


def identificador(caminho: Path) -> int:
    """ID numérico da imagem — o nome do arquivo sem extensão."""
    if not caminho.stem.isdigit():
        raise ValueError(
            f"nome de arquivo não é um ID numérico; recebido {caminho.name} em {caminho}"
        )
    return int(caminho.stem)


def grupo_do_caminho(raiz: Path, caminho: Path) -> str:
    """Nome do grupo (primeira pasta sob a raiz da base)."""
    return caminho.relative_to(raiz).parts[0]


def agrupar_por_pixel_data(raiz: Path, dicoms: list[Path]) -> dict[str, list[Path]]:
    """Grupos de duplicatas exatas: chave SHA-256 → cópias, ordenadas por ID."""
    por_chave: dict[str, list[Path]] = {}
    for caminho in dicoms:
        por_chave.setdefault(sha256_do_pixel_data(caminho), []).append(caminho)
    duplicatas = {
        chave: sorted(caminhos, key=identificador)
        for chave, caminhos in por_chave.items()
        if len(caminhos) > 1
    }
    return dict(sorted(duplicatas.items()))


def escolher_sobrevivente(raiz: Path, copias: list[Path]) -> Path:
    """Cópia que permanece no pool, por D-23 e D-24.

    D-23 tem precedência: se o grupo de duplicatas toca a `External_Test`, é a
    cópia externa que fica, independentemente do ID. Caso contrário vale D-24,
    o menor ID — arbitrário, mas determinístico.
    """
    externas = [c for c in copias if grupo_do_caminho(raiz, c) == GRUPO_EXTERNO]
    if len(externas) > 1:
        raise ValueError(
            "duplicata interna à External_Test não tem regra de sobrevivência "
            f"definida; recebido {[c.name for c in externas]}"
        )
    if externas:
        return externas[0]
    return min(copias, key=identificador)


def caminho_relativo(raiz: Path, caminho: Path) -> str:
    return caminho.relative_to(raiz).as_posix()


def ler_rgba(caminho: Path) -> np.ndarray:
    """PNG como array RGBA. Arquivo ausente é erro, nunca "sem lesão"."""
    if not caminho.is_file():
        raise ValueError(f"imagem esperada e ausente: {caminho}")
    with Image.open(caminho) as imagem:
        return np.array(imagem.convert("RGBA"))


def mascara_da_imagem(raiz: Path, grupo: str, id_imagem: int) -> np.ndarray:
    """Máscara derivada de OVERLAY−PNG (D-25) para uma imagem anotada."""
    nome = f"{id_imagem}.png"
    png = raiz / grupo / SUBPASTA_PNG / nome
    overlay = raiz / grupo / SUBPASTA_OVERLAY / nome
    return derivar_mascara(ler_rgba(overlay), ler_rgba(png))


def tem_overlay(raiz: Path, grupo: str, id_imagem: int) -> bool:
    return (raiz / grupo / SUBPASTA_OVERLAY / f"{id_imagem}.png").is_file()


def dice_entre_mascaras(primeira: np.ndarray, segunda: np.ndarray) -> float:
    """Dice entre duas anotações da mesma imagem (D-30).

    Duas máscaras vazias dão 1,0: as anotações concordam — ambas dizem "não há
    lesão aqui". Tratar isso como 0,0 inventaria discordância onde não há.
    """
    if primeira.shape != segunda.shape:
        raise ValueError(
            "máscaras de cópias duplicadas têm shapes diferentes; recebido "
            f"{primeira.shape} e {segunda.shape}"
        )
    soma = int(np.count_nonzero(primeira)) + int(np.count_nonzero(segunda))
    if soma == 0:
        return 1.0
    return 2.0 * int(np.count_nonzero(primeira & segunda)) / soma


def ler_rotulos_externos(raiz: Path) -> dict[int, int]:
    """Rótulo binário de cada imagem da `External_Test`, lido de `labels.csv`."""
    caminho = raiz / GRUPO_EXTERNO / ARQUIVO_ROTULOS_EXTERNOS
    if not caminho.is_file():
        raise ValueError(f"rótulos da External_Test ausentes: {caminho}")
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return {int(linha["image_id"]): int(linha["Stroke"]) for linha in csv.DictReader(fh)}


def levantar_duplicatas(raiz: Path, dicoms: list[Path]) -> list[dict[str, str]]:
    """Linhas de `motivo = duplicata_exata`, com sobrevivente e Dice (D-23/24/30)."""
    registros: list[dict[str, str]] = []
    for chave, copias in agrupar_por_pixel_data(raiz, dicoms).items():
        sobrevivente = escolher_sobrevivente(raiz, copias)
        grupos = {grupo_do_caminho(raiz, c) for c in copias}
        atravessa_pastas = len(grupos) > 1

        mascaras: dict[Path, np.ndarray] = {}
        for copia in copias:
            grupo = grupo_do_caminho(raiz, copia)
            if tem_overlay(raiz, grupo, identificador(copia)):
                mascaras[copia] = mascara_da_imagem(raiz, grupo, identificador(copia))

        for copia in copias:
            if copia == sobrevivente:
                continue
            dice = ""
            if copia in mascaras and sobrevivente in mascaras:
                dice = f"{dice_entre_mascaras(mascaras[copia], mascaras[sobrevivente]):.4f}"
            if atravessa_pastas:
                detalhe = (
                    "contaminacao External_Test: a copia de Bleeding sai, a externa "
                    "fica (D-23)"
                )
            else:
                detalhe = "duplicata exata de PixelData; sobrevive o menor ID (D-24)"
            registros.append(
                {
                    "id": str(identificador(copia)),
                    "grupo": grupo_do_caminho(raiz, copia),
                    "caminho": caminho_relativo(raiz, copia),
                    "motivo": MOTIVO_DUPLICATA,
                    "escopo": ESCOPO_TOTAL,
                    "chave": chave,
                    "sobrevivente": str(identificador(sobrevivente)),
                    "dice_entre_anotacoes": dice,
                    "detalhe": detalhe,
                }
            )
    return registros


def levantar_mascaras_vazias(raiz: Path, dicoms: list[Path]) -> list[dict[str, str]]:
    """Linhas de `motivo = mascara_vazia`, por `area_px == 0` estrito (D-26).

    Percorre os rótulos positivos: `Bleeding` e `Ischemia` inteiros, e as
    imagens de `External_Test` com `Stroke = 1`. `Normal` não entra — ausência
    de lesão é a verdade do grupo, não anotação faltando.
    """
    rotulos_externos = ler_rotulos_externos(raiz)
    registros: list[dict[str, str]] = []
    menor_lesao: tuple[int, str, int] | None = None

    for caminho in dicoms:
        grupo = grupo_do_caminho(raiz, caminho)
        id_imagem = identificador(caminho)
        if grupo in GRUPOS_POSITIVOS:
            pass
        elif grupo == GRUPO_EXTERNO and rotulos_externos.get(id_imagem) == 1:
            pass
        else:
            continue

        area_px, _, _ = medir_area(mascara_da_imagem(raiz, grupo, id_imagem), 1.0, 1.0)
        if area_px > 0 and (menor_lesao is None or area_px < menor_lesao[0]):
            menor_lesao = (area_px, grupo, id_imagem)
        if area_px == 0:
            registros.append(
                {
                    "id": str(id_imagem),
                    "grupo": grupo,
                    "caminho": caminho_relativo(raiz, caminho),
                    "motivo": MOTIVO_MASCARA_VAZIA,
                    "escopo": ESCOPO_TRILHA_B,
                    "chave": "",
                    "sobrevivente": "",
                    "dice_entre_anotacoes": "",
                    "detalhe": (
                        "rotulo positivo sem anotacao: fora da Trilha B, dentro da "
                        "Trilha A (D-26); criterio area_px == 0 estrito"
                    ),
                }
            )

    # O caso-limite PERMANECE na Trilha B e por isso não tem linha própria;
    # ele é anotado nas linhas de máscara vazia, que são o lugar onde um
    # revisor vai procurar pela fronteira do critério.
    if menor_lesao is not None:
        nota = MODELO_CASO_LIMITE.format(
            grupo=menor_lesao[1], id=menor_lesao[2], px=menor_lesao[0]
        )
        for registro in registros:
            registro["detalhe"] += f"; {nota}"
    return registros


def ler_preservados(destino: Path) -> list[dict[str, str]]:
    """Linhas do CSV existente que este script não gera e não pode apagar.

    `hu_implausivel` nasce das candidatas do plano 02-05 e só entra no arquivo
    **após aprovação explícita da usuária**. Uma reexecução inocente de
    `deduplicar.py` que sobrescrevesse o arquivo desfaria essa decisão em
    silêncio e mudaria o pool de um split irreversível. Motivo desconhecido é
    erro: preservar às cegas esconderia um schema divergente.
    """
    if not destino.is_file():
        return []
    with destino.open("r", encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    preservados: list[dict[str, str]] = []
    for linha in linhas:
        motivo = linha.get("motivo", "")
        if motivo in MOTIVOS_GERADOS:
            continue
        if motivo not in MOTIVOS_PRESERVADOS:
            raise ValueError(
                f"{destino} tem linha com motivo desconhecido {motivo!r} "
                f"(id {linha.get('id')!r}); motivos válidos: "
                f"{sorted(MOTIVOS_GERADOS | MOTIVOS_PRESERVADOS)}"
            )
        preservados.append({coluna: linha.get(coluna, "") for coluna in COLUNAS_EXCLUSOES})
    return preservados


def escrever_exclusoes(destino: Path, registros: list[dict[str, str]]) -> int:
    """Grava o CSV ordenado por `(grupo, id, motivo)`, para diff legível."""
    ordenados = sorted(
        registros, key=lambda r: (r["grupo"], int(r["id"]), r["motivo"])
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    # newline="" é obrigatório no Windows: sem isso o csv grava "\r\r\n".
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_EXCLUSOES, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(ordenados)
    return len(ordenados)


def gerar_exclusoes(raiz: Path, destino: Path) -> list[dict[str, str]]:
    """Caminho completo: travessia → duplicatas → máscaras vazias → CSV."""
    if not raiz.is_dir():
        raise ValueError(f"raiz da base não é um diretório: {raiz}")
    dicoms = listar_dicoms(raiz)
    if not dicoms:
        raise ValueError(f"nenhum DICOM encontrado sob {raiz}")

    registros = levantar_duplicatas(raiz, dicoms)
    registros += levantar_mascaras_vazias(raiz, dicoms)
    registros += ler_preservados(destino)
    escrever_exclusoes(destino, registros)
    return registros


def main() -> int:
    analisador = argparse.ArgumentParser(description="Deduplicação da base (PREP-03).")
    analisador.add_argument("raiz", type=Path, help="raiz da base a percorrer")
    analisador.add_argument("destino", type=Path, help="CSV de exclusões a gravar")
    argumentos = analisador.parse_args()

    registros = gerar_exclusoes(argumentos.raiz, argumentos.destino)
    por_motivo: dict[str, int] = {}
    for registro in registros:
        por_motivo[registro["motivo"]] = por_motivo.get(registro["motivo"], 0) + 1
    print(f"{len(registros)} exclusões gravadas em {argumentos.destino}")
    for motivo in sorted(por_motivo):
        print(f"  {motivo}: {por_motivo[motivo]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
