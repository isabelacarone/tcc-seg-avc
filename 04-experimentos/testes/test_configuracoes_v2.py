"""Os quatro YAMLs v2 só diferem dos v1 no split, nas exclusões e no nome (D-77, D-87).

"Mesmos hiperparâmetros" (D-81) vira verificável aqui: o teste carrega os dois
lados, achata os dicionários e exige que o conjunto de chaves com valor
diferente seja exatamente o previsto. O nnU-Net não tem YAML próprio: usa o
`unet-base-v2.yaml` via `--config` (por isso quatro YAMLs para cinco modelos).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from treinamento.configuracao import carregar_configuracao, configuracao_como_dicionario

PASTA = Path(__file__).resolve().parents[1]
RAIZ_REPOSITORIO = PASTA.parent
CONFIGURACOES = PASTA / "configuracoes"

NOMES_V1 = ("unet-base", "resnet50-binaria", "resnet50-ternaria", "resnet50-subtipo")

CHAVES_QUE_DIFEREM = {
    "nome_experimento",
    "preprocessamento.caminho_split_interno",
    "preprocessamento.caminho_exclusoes",
}
CAMINHO_SPLIT_INTERNO_V2 = "02-dados/splits/v2/split_interno.csv"
CAMINHO_EXCLUSOES_V2 = "02-dados/splits/v2/exclusoes.csv"
CAMINHO_SPLIT_EXTERNO_V2 = "02-dados/splits/v2/split_externo.csv"

# sha256 do conteúdo com fim de linha LF (o que o git guarda): a cópia de trabalho
# no Windows tem CRLF em três dos quatro (core.autocrlf=true) e o hash cru variaria
# conforme a máquina. O de `unet-base.yaml` coincide com o hash cru de 2026-12-02.
SHA256_V1_LF = {
    "unet-base": "f0ed6dcaf82454929e0129f716993d651fe425efb6b81087c6fcf5584555f1b4",
    "resnet50-binaria": "bf6cba4be51d99c853b5e4aeb8aef402aa04a6f1a45d30d174ef5be699e31db8",
    "resnet50-ternaria": "d0a382b69eab9a9824cb652749a33d286f98ecee25380d1dbfa9ab6c08e7b33e",
    "resnet50-subtipo": "955d03800c10aa558a15b9c3c34bfd117eb3049c43a0e81674c833b0d736ac52",
}


def _achatar(dados: Any, prefixo: str = "") -> dict[str, Any]:
    """Dicionário aninhado para `chave.subchave -> valor` (listas ficam como valor)."""
    if not isinstance(dados, dict):
        return {prefixo: dados}
    achatado: dict[str, Any] = {}
    for chave, valor in dados.items():
        caminho = f"{prefixo}.{chave}" if prefixo else str(chave)
        achatado.update(_achatar(valor, caminho))
    return achatado


def _carregar_achatado(nome: str) -> dict[str, Any]:
    config = carregar_configuracao(CONFIGURACOES / f"{nome}.yaml")
    return _achatar(configuracao_como_dicionario(config))


@pytest.mark.parametrize("nome", NOMES_V1)
def test_exatamente_tres_chaves_diferem(nome):
    v1 = _carregar_achatado(nome)
    v2 = _carregar_achatado(f"{nome}-v2")
    assert v1.keys() == v2.keys(), "o v2 não pode acrescentar nem remover chaves"
    diferentes = {chave for chave in v1 if v1[chave] != v2[chave]}
    assert diferentes == CHAVES_QUE_DIFEREM, (
        f"{nome}: chaves diferentes {sorted(diferentes)}, esperado {sorted(CHAVES_QUE_DIFEREM)}"
    )


@pytest.mark.parametrize("nome", NOMES_V1)
def test_valores_v2(nome):
    v1 = _carregar_achatado(nome)
    v2 = _carregar_achatado(f"{nome}-v2")
    assert v2["preprocessamento.caminho_split_interno"] == CAMINHO_SPLIT_INTERNO_V2
    assert v2["preprocessamento.caminho_exclusoes"] == CAMINHO_EXCLUSOES_V2
    assert v2["nome_experimento"] == v1["nome_experimento"] + "-v2"
    assert v2["nome_experimento"] == f"{nome}-v2"


@pytest.mark.parametrize("nome", NOMES_V1)
def test_arquivos_apontados_existem(nome):
    v2 = _carregar_achatado(f"{nome}-v2")
    for chave in ("preprocessamento.caminho_split_interno", "preprocessamento.caminho_exclusoes"):
        assert (RAIZ_REPOSITORIO / v2[chave]).is_file(), f"{nome}-v2: {chave} não existe"


@pytest.mark.parametrize("nome", NOMES_V1)
def test_irmao_externo_v2_existe(nome):
    # avaliar_classificacao.caminho_do_split procura `split_externo.csv` ao lado do interno.
    v2 = _carregar_achatado(f"{nome}-v2")
    interno = RAIZ_REPOSITORIO / v2["preprocessamento.caminho_split_interno"]
    assert interno.with_name("split_externo.csv").is_file()
    assert (RAIZ_REPOSITORIO / CAMINHO_SPLIT_EXTERNO_V2) == interno.with_name("split_externo.csv")


@pytest.mark.parametrize("nome", NOMES_V1)
def test_yamls_v1_intocados(nome):
    conteudo = (CONFIGURACOES / f"{nome}.yaml").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(conteudo).hexdigest() == SHA256_V1_LF[nome]
