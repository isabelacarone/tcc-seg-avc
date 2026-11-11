"""Testes do manifesto de integridade e do verificador (REPRO-02).

Cobrem exatamente o que um erro silencioso corromperia sem aviso: o hash de
referência, o separador de caminho gravado no CSV, o determinismo da geração e
a distinção entre as três categorias de divergência.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from integridade.gerar_manifesto import (
    COLUNAS_MANIFESTO,
    gerar_manifesto,
    sha256_do_arquivo,
)
from integridade.verificar_integridade import comparar_com_disco, ler_manifesto

CAMINHO_ANINHADO = "Bleeding/OVERLAY/0003.png"
SCRIPT_VERIFICADOR = (
    Path(__file__).resolve().parents[1] / "integridade" / "verificar_integridade.py"
)


def test_sha256_de_conteudo_conhecido(base_minima):
    raiz, esperado = base_minima
    for relativo, digest in esperado.items():
        assert sha256_do_arquivo(raiz / relativo) == digest


def test_manifesto_usa_separador_posix(base_minima, tmp_path_factory):
    """O CSV é commitado: um `\\` do Windows o tornaria ilegível em POSIX."""
    raiz, _ = base_minima
    destino = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    gerar_manifesto(raiz, destino)

    conteudo = destino.read_text(encoding="utf-8")
    assert "\\" not in conteudo

    registros = ler_manifesto(destino)
    # O caminho aninhado é o que pega bug de separador: duas barras.
    assert CAMINHO_ANINHADO in registros


def test_manifesto_e_deterministico(base_minima, tmp_path_factory):
    raiz, _ = base_minima
    saida = tmp_path_factory.mktemp("saida")
    primeiro = saida / "primeiro.csv"
    segundo = saida / "segundo.csv"

    assert gerar_manifesto(raiz, primeiro) == 3
    assert gerar_manifesto(raiz, segundo) == 3

    assert primeiro.read_bytes() == segundo.read_bytes()
    assert primeiro.read_text(encoding="utf-8").splitlines()[0] == ",".join(
        COLUNAS_MANIFESTO
    )
    # Determinismo depende da ordenação por caminho POSIX, não da ordem do
    # sistema de arquivos.
    caminhos = list(ler_manifesto(primeiro))
    assert caminhos == sorted(caminhos)


def test_verificador_detecta_faltando(base_minima, tmp_path_factory):
    raiz, _ = base_minima
    manifesto = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    gerar_manifesto(raiz, manifesto)

    (raiz / CAMINHO_ANINHADO).unlink()
    faltando, sobrando, divergente = comparar_com_disco(raiz, manifesto)

    assert faltando == [CAMINHO_ANINHADO]
    assert sobrando == []
    assert divergente == []


def test_verificador_detecta_sobrando(base_minima, tmp_path_factory):
    raiz, _ = base_minima
    manifesto = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    gerar_manifesto(raiz, manifesto)

    (raiz / "Normal" / "0004.png").write_bytes(b"intruso")
    faltando, sobrando, divergente = comparar_com_disco(raiz, manifesto)

    assert faltando == []
    assert sobrando == ["Normal/0004.png"]
    assert divergente == []


def test_verificador_detecta_divergente(base_minima, tmp_path_factory):
    raiz, _ = base_minima
    manifesto = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    gerar_manifesto(raiz, manifesto)

    # Mesmo tamanho, conteúdo diferente: força a comparação de hash, que é o
    # caso que a checagem de tamanho sozinha não pegaria.
    alvo = raiz / "Normal" / "0001.dcm"
    alvo.write_bytes(b"dicom-falso-9999")

    faltando, sobrando, divergente = comparar_com_disco(raiz, manifesto)

    assert faltando == []
    assert sobrando == []
    assert len(divergente) == 1
    assert "Normal/0001.dcm" in divergente[0]
    assert "sha256" in divergente[0]


def test_verificador_codigo_de_saida(base_minima, tmp_path_factory):
    """Divergência precisa virar código ≠ 0: o script é usado em cadeia."""
    raiz, _ = base_minima
    manifesto = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    gerar_manifesto(raiz, manifesto)

    intacto = subprocess.run(
        [sys.executable, str(SCRIPT_VERIFICADOR), str(raiz), str(manifesto)],
        capture_output=True,
        text=True,
    )
    assert intacto.returncode == 0, intacto.stdout + intacto.stderr

    (raiz / CAMINHO_ANINHADO).unlink()
    divergido = subprocess.run(
        [sys.executable, str(SCRIPT_VERIFICADOR), str(raiz), str(manifesto)],
        capture_output=True,
        text=True,
    )
    assert divergido.returncode != 0
    assert "faltando" in divergido.stdout


def test_raiz_inexistente_cita_valor(tmp_path):
    ausente = tmp_path / "nao-existe"
    with pytest.raises(ValueError, match=r"nao-existe"):
        gerar_manifesto(ausente, tmp_path / "manifesto.csv")


def test_manifesto_ignora_lixo_de_sistema(base_minima, tmp_path_factory):
    """WR-10: desktop.ini e Thumbs.db mudam pelo sistema, nao pela base."""
    raiz, esperado = base_minima
    (raiz / "desktop.ini").write_bytes(b"[.ShellClassInfo]\n")
    (raiz / "Normal" / "Thumbs.db").write_bytes(b"cache")

    destino = tmp_path_factory.mktemp("saida") / "manifesto.csv"
    assert gerar_manifesto(raiz, destino) == len(esperado)

    registros = ler_manifesto(destino)
    assert "desktop.ini" not in registros
    assert "Normal/Thumbs.db" not in registros
