"""Afere a conversão HU dos DICOM em JPEG Lossless P14 SV1 (PREP-01, D-29).

Estes são os únicos arquivos da base que a pesquisa da fase não pôde medir:
levantavam `RuntimeError` em `pixel_array` até `pylibjpeg-libjpeg` ser instalado
no plano 02-01. Eles coincidem exatamente com a combinação
`(RescaleIntercept 0, BitsStored 12, PixelRepresentation 1)`, a sétima e última
linha da tabela de combinações da base — a única sem medição de âncoras.

Uso:
    python aferir_jpegls_p14.py <raiz-da-base> <saida.txt>

O script é executado uma vez; o artefato citável é o relatório que ele grava,
não ele próprio. Falha fechada: nenhum `try/except` largo, porque engolir erro
de decodificação é o modo de falha que este relatório existe para descartar.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[0].parent))

from treinamento.imagem import (  # noqa: E402
    amostrar_ar,
    converter_para_hu,
    ler_bruto,
    moda_do_parenquima,
)

JPEG_LOSSLESS_P14_SV1 = "1.2.840.10008.1.2.4.70"

# Tolerâncias medidas em 319 imagens da base (ar -1025..-957; parênquima
# 15..61), as mesmas do teste de âncoras. Não são ajustáveis aqui.
AR_HU_MINIMO, AR_HU_MAXIMO = -1050.0, -930.0
PARENQUIMA_HU_MINIMO, PARENQUIMA_HU_MAXIMO = 10.0, 70.0
PIXELS_DE_AR_MINIMO = 500


def localizar(raiz: Path) -> list[Path]:
    """Todos os DICOM da base nesta sintaxe, em ordem de caminho relativo."""
    encontrados = [
        caminho
        for caminho in sorted(raiz.rglob("*.dcm"))
        if str(
            pydicom.dcmread(caminho, stop_before_pixels=True).file_meta.TransferSyntaxUID
        )
        == JPEG_LOSSLESS_P14_SV1
    ]
    if not encontrados:
        raise ValueError(f"nenhum arquivo em {JPEG_LOSSLESS_P14_SV1} sob {raiz}")
    return encontrados


def aferir(raiz: Path, caminho: Path) -> dict:
    conjunto = pydicom.dcmread(caminho, stop_before_pixels=True)
    bruto, inclinacao, intercepto = ler_bruto(caminho)
    hu = converter_para_hu(bruto, inclinacao, intercepto)

    ar = amostrar_ar(hu)
    mediana_ar = float(np.median(ar)) if ar.size >= PIXELS_DE_AR_MINIMO else float("nan")
    try:
        parenquima = moda_do_parenquima(hu)
    except ValueError:
        parenquima = float("nan")

    dentro_ar = AR_HU_MINIMO <= mediana_ar <= AR_HU_MAXIMO
    dentro_par = PARENQUIMA_HU_MINIMO <= parenquima <= PARENQUIMA_HU_MAXIMO
    return {
        "relativo": caminho.relative_to(raiz).as_posix(),
        "grupo": caminho.relative_to(raiz).parts[0],
        "intercepto": intercepto,
        "inclinacao": inclinacao,
        "bits_armazenados": int(conjunto.BitsStored),
        "representacao": int(conjunto.PixelRepresentation),
        "dtype": str(bruto.dtype),
        "px_ar": int(ar.size),
        "mediana_ar": mediana_ar,
        "moda_parenquima": parenquima,
        "veredito": "dentro" if (dentro_ar and dentro_par) else "FORA",
    }


def escrever(saida: Path, raiz: Path, linhas: list[dict]) -> None:
    por_grupo: dict[str, int] = {}
    for linha in linhas:
        por_grupo[linha["grupo"]] = por_grupo.get(linha["grupo"], 0) + 1
    fora = [linha for linha in linhas if linha["veredito"] == "FORA"]

    texto = [
        "Afericao HU dos DICOM em JPEG Lossless P14 SV1 (1.2.840.10008.1.2.4.70)",
        "=" * 78,
        f"Gerado em: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Base: {raiz}",
        f"Script: 04-experimentos/preprocessamento/aferir_jpegls_p14.py",
        "",
        "Por que este relatorio existe",
        "-" * 78,
        "Estes arquivos sao a combinacao (RescaleIntercept 0, BitsStored 12,",
        "PixelRepresentation 1), a unica das 7 combinacoes da base sem medicao de",
        "ancoras fisicos na pesquisa da fase: ate a instalacao de pylibjpeg-libjpeg",
        "(plano 02-01, D-29) eles levantavam RuntimeError em pixel_array.",
        "",
        "Expectativa previa registrada pela pesquisa: que esta familia se comporte",
        "como as 1.666 imagens de (0, 16, 1), isto e, ar ~ -996 HU e parenquima ~ 33 HU.",
        "",
        f"Tolerancias (medidas em 319 imagens da base, nao de literatura):",
        f"  mediana do ar       em [{AR_HU_MINIMO:.0f}, {AR_HU_MAXIMO:.0f}] HU",
        f"  moda do parenquima  em [{PARENQUIMA_HU_MINIMO:.0f}, {PARENQUIMA_HU_MAXIMO:.0f}] HU",
        "",
        "Contagem por grupo",
        "-" * 78,
        *[f"  {grupo}: {n}" for grupo, n in sorted(por_grupo.items())],
        f"  total: {len(linhas)}",
        "",
        "Afericao por arquivo",
        "-" * 78,
        f"{'arquivo':<34}{'interc':>8}{'bits':>6}{'repr':>6}{'dtype':>9}"
        f"{'px_ar':>9}{'ar_HU':>9}{'paren_HU':>10}  veredito",
    ]
    for linha in linhas:
        texto.append(
            f"{linha['relativo']:<34}{linha['intercepto']:>8.0f}"
            f"{linha['bits_armazenados']:>6}{linha['representacao']:>6}"
            f"{linha['dtype']:>9}{linha['px_ar']:>9}"
            f"{linha['mediana_ar']:>9.1f}{linha['moda_parenquima']:>10.1f}"
            f"  {linha['veredito']}"
        )

    medianas = np.array([linha["mediana_ar"] for linha in linhas])
    modas = np.array([linha["moda_parenquima"] for linha in linhas])
    texto += [
        "",
        "Resumo",
        "-" * 78,
        f"  mediana do ar:      min {np.nanmin(medianas):.1f} / "
        f"mediana {np.nanmedian(medianas):.1f} / max {np.nanmax(medianas):.1f} HU",
        f"  moda do parenquima: min {np.nanmin(modas):.1f} / "
        f"mediana {np.nanmedian(modas):.1f} / max {np.nanmax(modas):.1f} HU",
        f"  fora da tolerancia: {len(fora)} de {len(linhas)}",
        "",
    ]
    if fora:
        texto += [
            "ACHADO: ha arquivo(s) fora da tolerancia. Nenhuma exclusao foi aplicada",
            "aqui: exclusao por motivo de dado entra em exclusoes.csv com motivo",
            "hu_implausivel no plano 02-04 (D-26), e e decisao da usuaria.",
            *[f"  {linha['relativo']}" for linha in fora],
            "",
        ]
    else:
        texto += [
            "VEREDITO: os 15 arquivos convertem para HU dentro da tolerancia pela",
            "formula simples. A Open Question 4 da pesquisa fecha sem excecao: nenhuma",
            "das 7 combinacoes da base exige tratamento especial.",
            "",
        ]
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text("\n".join(texto), encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"uso: {Path(sys.argv[0]).name} <raiz-da-base> <saida.txt>")
    raiz = Path(sys.argv[1]).resolve()
    if not raiz.is_dir():
        raise ValueError(f"raiz da base inexistente: {raiz}")
    caminhos = localizar(raiz)
    linhas = [aferir(raiz, caminho) for caminho in caminhos]
    escrever(Path(sys.argv[2]), raiz, linhas)
    print(f"{len(linhas)} arquivos aferidos; relatorio em {sys.argv[2]}")


if __name__ == "__main__":
    main()
