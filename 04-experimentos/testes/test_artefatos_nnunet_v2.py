"""Artefatos versionados do Dataset502 do nnU-Net (Phase 06.1, plano 14, D-81).

O retreino do nnU-Net no protocolo v2 reconverte o dataset (Dataset502) a partir
do split v2 e REPLANEJA com `nnUNetPlans_6GB`. O plano é recalculado porque o
`dataset_fingerprint.json` depende das hemorragias de treino+validação, mas a
D-81 manda manter o plano: só a janela de intensidade
(`foreground_intensity_properties_per_channel`) e o nome do dataset podem mudar.
Se qualquer outra chave mudar, a medição de VRAM do `04-MEDICAO.md` (pico de
treino 4.587 MiB contra teto de 5.632 MiB) deixa de valer e a decisão é humana
(T-06.1-50).

Estes testes leem só arquivos versionados: nada aqui depende de `tcc-runs` ou da
base, por isso não levam o marcador `base`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nnunet_trilha_b.conversao import case_id_de, selecionar_casos  # noqa: E402
from treinamento.configuracao import carregar_configuracao  # noqa: E402
from treinamento.dados import carregar_split  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
CONFIGURACOES = RAIZ / "04-experimentos" / "configuracoes"
PLANO_V1 = CONFIGURACOES / "nnunet" / "plans.json"
PLANO_V2 = CONFIGURACOES / "nnunet-v2" / "plans.json"
SPLITS_FINAL_V1 = RAIZ / "02-dados" / "splits" / "nnunet" / "splits_final.json"
SPLITS_FINAL_V2 = RAIZ / "02-dados" / "splits" / "v2" / "nnunet" / "splits_final.json"
SPLIT_INTERNO_V2 = RAIZ / "02-dados" / "splits" / "v2" / "split_interno.csv"
YAML_V2 = CONFIGURACOES / "unet-base-v2.yaml"

CHAVES_PERMITIDAS = {
    "dataset_name",
    "foreground_intensity_properties_per_channel",
}
SHA256_SPLITS_FINAL_V1_PREFIXO = "6f1a79d4c9ba"


def _carregar(caminho: Path) -> dict:
    assert caminho.is_file(), f"artefato versionado ausente: {caminho}"
    return json.loads(caminho.read_text(encoding="utf-8"))


def _diferencas(a, b, chave_pai: str = "<raiz>") -> set[str]:
    """Nomes das chaves cujo valor difere, em qualquer profundidade.

    Para um dicionário que difere, desce; a diferença é atribuída à chave mais
    profunda que de fato mudou, com uma exceção: o bloco das propriedades de
    intensidade é contado como UMA diferença (é inteiro dele que se permite
    mudar), e não pelas dezenas de estatísticas lá dentro.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        achado: set[str] = set()
        for chave in set(a) | set(b):
            if chave not in a or chave not in b:
                achado.add(chave)
            elif a[chave] != b[chave]:
                if chave in CHAVES_PERMITIDAS:
                    achado.add(chave)
                else:
                    achado |= _diferencas(a[chave], b[chave], chave)
        return achado
    return {chave_pai} if a != b else set()


def test_plano_v2_igual_ao_v1_salvo_a_janela() -> None:
    v1 = _carregar(PLANO_V1)
    v2 = _carregar(PLANO_V2)
    diferentes = _diferencas(v1, v2)
    assert diferentes <= CHAVES_PERMITIDAS, (
        "o plano do Dataset502 difere do 501 além do permitido pela D-81: "
        f"{sorted(diferentes - CHAVES_PERMITIDAS)}. A medição de VRAM do "
        "04-MEDICAO não vale mais; levar à pesquisadora."
    )
    # O plano é recalculado: a janela muda de fato, e o nome do dataset também.
    assert v2["dataset_name"] == "Dataset502_AVCTC2D"
    assert v1["dataset_name"] == "Dataset501_AVCTC2D"
    assert (
        v2["foreground_intensity_properties_per_channel"]
        != v1["foreground_intensity_properties_per_channel"]
    ), "fingerprint idêntico ao do v1: o plano não foi recalculado no 502"


def test_plano_v2_contrato() -> None:
    plano = _carregar(PLANO_V2)
    assert plano["plans_name"] == "nnUNetPlans_6GB"
    assert set(plano["configurations"]) == {"2d"}, "nenhuma configuração 3d_*"
    config = plano["configurations"]["2d"]
    assert config["patch_size"] == [512, 512]
    assert config["batch_size"] == 8
    assert config["normalization_schemes"] == ["CTNormalization"]
    assert not any(nome.startswith("3d") for nome in plano["configurations"])


def test_dataset_json_v2_e_fingerprint_versionados() -> None:
    pasta = CONFIGURACOES / "nnunet-v2"
    dataset = _carregar(pasta / "dataset.json")
    assert dataset["channel_names"] == {"0": "CT"}
    assert dataset["labels"] == {"background": 0, "hemorragia": 1}
    assert dataset["file_ending"] == ".nii.gz"
    assert (pasta / "dataset_fingerprint.json").is_file()


def _splits_final_v2() -> list[dict[str, list[str]]]:
    return _carregar(SPLITS_FINAL_V2)


def test_splits_final_v2_bate_com_o_split() -> None:
    splits = _splits_final_v2()
    assert len(splits) == 1, "fold 0 é o único fold (D-52)"
    esperado_validacao = sorted(
        case_id_de(r.grupo, r.id) for r in carregar_split(SPLIT_INTERNO_V2, "validacao")
    )
    assert splits[0]["val"] == esperado_validacao

    config = carregar_configuracao(str(YAML_V2), [])
    selecionados = selecionar_casos(
        carregar_split(SPLIT_INTERNO_V2, "treino"),
        carregar_split(SPLIT_INTERNO_V2, "validacao"),
        semente=config.semente,
    )
    esperado_treino = sorted(
        case_id_de(r.grupo, r.id) for r in selecionados if r.split == "treino"
    )
    assert splits[0]["train"] == esperado_treino

    positivas = [
        r for r in carregar_split(SPLIT_INTERNO_V2, "treino") if r.classe == "Bleeding"
    ]
    assert len(splits[0]["train"]) == 2 * len(positivas), "balanceamento 1:1 (D-51)"
    assert not set(splits[0]["train"]) & set(splits[0]["val"])


def test_splits_final_v2_nao_contem_o_teste_v2() -> None:
    """T-06.1-51: nenhum case_id do teste v2 em train/val."""
    import csv

    with SPLIT_INTERNO_V2.open(encoding="utf-8", newline="") as fh:
        do_teste = {
            case_id_de(linha["grupo"], linha["id"])
            for linha in csv.DictReader(fh)
            if linha["split"] == "teste"
        }
    assert do_teste, "o split v2 deveria ter casos de teste"
    splits = _splits_final_v2()
    em_uso = set(splits[0]["train"]) | set(splits[0]["val"])
    assert not (do_teste & em_uso), (
        f"{len(do_teste & em_uso)} case_id do teste v2 em train/val do Dataset502"
    )


def test_splits_final_v1_intocado() -> None:
    sha = hashlib.sha256(SPLITS_FINAL_V1.read_bytes()).hexdigest()
    assert sha.startswith(SHA256_SPLITS_FINAL_V1_PREFIXO), (
        f"splits_final.json do v1 mudou: sha256 {sha}"
    )


def test_artefatos_v1_do_nnunet_intocados_no_git() -> None:
    """T-06.1-53: nenhum artefato versionado do v1 ficou diferente do `HEAD`."""
    import subprocess

    saida = subprocess.run(
        [
            "git",
            "diff",
            "--stat",
            "HEAD",
            "--",
            "04-experimentos/configuracoes/nnunet",
            "02-dados/splits/nnunet",
        ],
        cwd=RAIZ,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert saida.strip() == "", f"artefatos v1 do nnU-Net modificados:\n{saida}"


@pytest.mark.parametrize("nome", ["plans.json", "dataset.json", "dataset_fingerprint.json"])
def test_cada_artefato_v2_existe(nome: str) -> None:
    assert (CONFIGURACOES / "nnunet-v2" / nome).is_file()
