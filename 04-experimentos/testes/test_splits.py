"""Testes da geração dos splits congelados (PREP-05, D-19 a D-22).

Estes testes existem porque o artefato que `gerar_splits.py` produz é
irreversível na prática: um erro de ordem, de semente ou de terminador de
linha só apareceria quando alguém tentasse reproduzir o split — depois de
treinar, quando regerar já invalidaria qualquer comparação (D-17).

Tudo aqui roda sobre fixture sintética: a área, as exclusões e os tamanhos de
estrato são conhecidos por construção, então qualquer divergência é defeito do
código, não do dado.
"""

from __future__ import annotations

import csv
import json

import pytest

from preprocessamento.gerar_splits import (
    calcular_fronteiras,
    gerar_splits,
    repartir_maior_resto,
)
from treinamento.sementes import fixar_sementes

COLUNAS_INDICE = (
    "id",
    "grupo",
    "caminho_hu",
    "caminho_mascara",
    "linhas_validas",
    "colunas_validas",
    "spacing_efetivo_linha",
    "spacing_efetivo_coluna",
    "area_px",
    "area_mm2",
    "fracao_area",
    "rotulo",
    "sha256_origem",
    "sha256_pixeldata",
)


def _linha_indice(identificador: int, grupo: str, area_mm2: float, rotulo: int) -> dict:
    area_px = int(round(area_mm2 / 0.25))
    return {
        "id": str(identificador),
        "grupo": grupo,
        "caminho_hu": f"hu/{grupo}/{identificador}.npy",
        "caminho_mascara": f"mascara/{grupo}/{identificador}.npy",
        "linhas_validas": 512,
        "colunas_validas": 512,
        "spacing_efetivo_linha": "0.500000",
        "spacing_efetivo_coluna": "0.500000",
        "area_px": area_px,
        "area_mm2": f"{area_mm2:.6f}",
        "fracao_area": f"{area_px / (512 * 512):.8f}",
        "rotulo": rotulo,
        "sha256_origem": f"origem{identificador:060d}",
        "sha256_pixeldata": f"pixel{identificador:059d}",
    }


def _escrever(caminho, colunas, linhas):
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(colunas), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)


def montar_entradas(
    tmp_path,
    *,
    excluir_totais: tuple[int, ...] = (),
    excluir_trilha_b: tuple[int, ...] = (),
    ids_sem_afericao: tuple[int, ...] = (),
    areas_extra_bleeding: tuple[float, ...] = (),
    ids_bleeding_sem_mascara: tuple[int, ...] = (),
):
    """Índice sintético com estratos de contagem deliberadamente "feia".

    As contagens (41 Normal, 23 Ischemia, 19 Bleeding) foram escolhidas para
    que 70/15/15 caia em fração não trivial em mais de um estrato — múltiplos
    de 20 passariam mesmo com arredondamento errado, e o teste não valeria nada.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    linhas = []
    for i in range(1, 42):
        linhas.append(_linha_indice(1000 + i, "Normal", 0.0, 0))
    for i in range(1, 24):
        linhas.append(_linha_indice(2000 + i, "Ischemia", 10.0 * i, 1))
    for i in range(1, 20):
        linhas.append(_linha_indice(3000 + i, "Bleeding", 5.0 * i, 1))
    for posicao, area in enumerate(areas_extra_bleeding, start=100):
        linhas.append(_linha_indice(3000 + posicao, "Bleeding", area, 1))
    for identificador in ids_bleeding_sem_mascara:
        linhas.append(_linha_indice(identificador, "Bleeding", 0.0, 1))
    for i in range(1, 13):
        linhas.append(_linha_indice(4000 + i, "External_Test", 8.0 * (i % 4), int(i % 2 == 1)))

    indice = tmp_path / "indice_cache.csv"
    _escrever(indice, COLUNAS_INDICE, linhas)

    exclusoes = tmp_path / "exclusoes.csv"
    linhas_exclusao = [
        {"id": str(i), "grupo": "Bleeding", "motivo": "duplicata_exata", "escopo": "total"}
        for i in excluir_totais
    ] + [
        {"id": str(i), "grupo": "Bleeding", "motivo": "mascara_vazia", "escopo": "trilha_b"}
        for i in excluir_trilha_b
    ]
    _escrever(exclusoes, ("id", "grupo", "motivo", "escopo"), linhas_exclusao)

    afericao = tmp_path / "afericao_hu.csv"
    _escrever(
        afericao,
        ("id", "veredito"),
        [
            {"id": linha["id"], "veredito": "ok"}
            for linha in linhas
            if int(linha["id"]) not in ids_sem_afericao
        ],
    )
    return indice, exclusoes, afericao


def _ler(caminho):
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_regeneracao_e_byte_identica(tmp_path):
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    for nome in ("a", "b"):
        gerar_splits(indice, exclusoes, afericao, tmp_path / nome)
    for arquivo in ("split_interno.csv", "split_externo.csv", "estratos.json"):
        assert (tmp_path / "a" / arquivo).read_bytes() == (tmp_path / "b" / arquivo).read_bytes()


def test_teste_disjunto_de_treino_e_validacao(tmp_path):
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    registros = _ler(tmp_path / "saida" / "split_interno.csv")
    teste = {r["id"] for r in registros if r["split"] == "teste"}
    treino_validacao = {r["id"] for r in registros if r["split"] in ("treino", "validacao")}
    assert teste and treino_validacao
    assert not (teste & treino_validacao)


def test_proporcoes_por_estrato_com_erro_maximo_de_uma_imagem(tmp_path):
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    registros = _ler(tmp_path / "saida" / "split_interno.csv")
    estratos = {r["estrato"] for r in registros}
    assert len(estratos) >= 4
    for estrato in estratos:
        do_estrato = [r for r in registros if r["estrato"] == estrato]
        total = len(do_estrato)
        for nome, proporcao in (("treino", 0.70), ("validacao", 0.15), ("teste", 0.15)):
            quantidade = sum(1 for r in do_estrato if r["split"] == nome)
            assert abs(quantidade - proporcao * total) <= 1, (estrato, nome, quantidade, total)


def test_exclusoes_aplicadas_antes_dos_tercis(tmp_path):
    """Fixture em que a ordem muda a fronteira — é o ponto do teste.

    As quatro áreas extra são as maiores do `Bleeding` e estão excluídas com
    `escopo=total`. Se os tercis fossem calculados antes das exclusões, as
    fronteiras subiriam; o teste compara contra as fronteiras do conjunto já
    excluído e falharia na inversão.
    """
    extras = (900.0, 950.0, 1000.0, 1050.0)
    ids_extras = tuple(3100 + i for i in range(len(extras)))
    indice, exclusoes, afericao = montar_entradas(
        tmp_path, areas_extra_bleeding=extras, excluir_totais=ids_extras
    )
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    estratos = json.loads((tmp_path / "saida" / "estratos.json").read_text(encoding="utf-8"))
    fronteiras = estratos["fronteiras_tercil_mm2"]["Bleeding"]

    areas_pos_exclusao = [5.0 * i for i in range(1, 20)]
    esperadas = calcular_fronteiras(areas_pos_exclusao)
    assert (fronteiras["primeira"], fronteiras["segunda"]) == esperadas
    assert esperadas != calcular_fronteiras(areas_pos_exclusao + list(extras))

    ids_no_split = {r["id"] for r in _ler(tmp_path / "saida" / "split_interno.csv")}
    assert not (ids_no_split & {str(i) for i in ids_extras})


def test_mascara_vazia_fora_da_populacao_do_tercil(tmp_path):
    """Área zero não é lesão pequena: entrar na população puxaria a fronteira."""
    vazias = (3200, 3201, 3202)
    indice, exclusoes, afericao = montar_entradas(
        tmp_path, ids_bleeding_sem_mascara=vazias, excluir_trilha_b=vazias
    )
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    estratos = json.loads((tmp_path / "saida" / "estratos.json").read_text(encoding="utf-8"))
    fronteiras = estratos["fronteiras_tercil_mm2"]["Bleeding"]
    esperadas = calcular_fronteiras([5.0 * i for i in range(1, 20)])
    assert (fronteiras["primeira"], fronteiras["segunda"]) == esperadas

    registros = {r["id"]: r for r in _ler(tmp_path / "saida" / "split_interno.csv")}
    for identificador in vazias:
        registro = registros[str(identificador)]
        assert registro["tercil"] == "-1"
        assert registro["alvo_trilha_b"] == "false"
        # Rótulo positivo sem alvo: fora da avaliação da Trilha B também, porque
        # não há verdade de referência contra a qual medir (D-26).
        assert registro["avaliacao_trilha_b"] == "false"


def test_normal_entra_na_avaliacao_da_trilha_b_sem_ser_alvo(tmp_path):
    """Duas colunas distintas: o protocolo exige medir falso positivo nas negativas."""
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    normais = [r for r in _ler(tmp_path / "saida" / "split_interno.csv") if r["classe"] == "Normal"]
    assert normais
    assert all(r["alvo_trilha_b"] == "false" for r in normais)
    assert all(r["avaliacao_trilha_b"] == "true" for r in normais)


def test_external_test_nunca_recebe_split_interno(tmp_path):
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    internos = _ler(tmp_path / "saida" / "split_interno.csv")
    externos = _ler(tmp_path / "saida" / "split_externo.csv")
    assert all(r["grupo"] != "External_Test" for r in internos)
    assert externos
    assert {r["split"] for r in externos} == {"externo"}
    # Sem subtipo no labels.csv da External_Test: inventar Ischemia/Bleeding ali
    # faria o artigo afirmar o que o dado não sustenta.
    assert {r["classe"] for r in externos} <= {"externo_positivo", "externo_negativo"}
    assert not ({r["id"] for r in externos} & {r["id"] for r in internos})


def test_semente_isolada_do_estado_global(tmp_path):
    """`fixar_sementes(99)` antes não pode mudar o split — o gerador é próprio."""
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "limpo")
    fixar_sementes(99)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "sujo")
    assert (tmp_path / "limpo" / "split_interno.csv").read_bytes() == (
        tmp_path / "sujo" / "split_interno.csv"
    ).read_bytes()


def test_recusa_rodar_sem_afericao_completa(tmp_path):
    indice, exclusoes, afericao = montar_entradas(tmp_path, ids_sem_afericao=(2001, 2002))
    with pytest.raises(ValueError, match="aferição de HU incompleta"):
        gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    assert not (tmp_path / "saida").exists()

    indice, exclusoes, _ = montar_entradas(tmp_path / "outra")
    with pytest.raises(FileNotFoundError):
        gerar_splits(indice, exclusoes, tmp_path / "inexistente.csv", tmp_path / "saida2")


def test_terminador_de_linha_e_lf(tmp_path):
    """O padrão do módulo `csv` no Windows é `\\r\\n`: sem LF explícito, "byte a
    byte idêntico" valeria só nesta máquina."""
    indice, exclusoes, afericao = montar_entradas(tmp_path)
    gerar_splits(indice, exclusoes, afericao, tmp_path / "saida")
    for arquivo in ("split_interno.csv", "split_externo.csv", "estratos.json"):
        bytes_gravados = (tmp_path / "saida" / arquivo).read_bytes()
        assert b"\r\n" not in bytes_gravados
        assert bytes_gravados.endswith(b"\n")


def test_maior_resto_fecha_o_total_e_desempata_para_treino():
    assert repartir_maior_resto(17, (0.70, 0.15, 0.15)) == (12, 3, 2)
    for total in range(0, 120):
        quotas = repartir_maior_resto(total, (0.70, 0.15, 0.15))
        assert sum(quotas) == total
