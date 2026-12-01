"""Testes da avaliação do teste congelado (`avaliacao.avaliar`) — AVAL-01 a AVAL-04.

O que este módulo prova
-----------------------
A avaliação não toca pixel de imagem: lê as máscaras já congeladas pelo 05-01 e
as compara com a referência do cache. Os erros que ela pode cometer são todos
silenciosos — o número sai plausível e está errado —, e cada um tem teste aqui:

1. **pareamento por ordem** em vez de `(grupo, id)`: comparar a imagem *i* de um
   modelo com a *j* do outro alarga o IC pareado e vira "nenhuma diferença";
2. **positivas por `alvo_trilha_b`** (armadilha da D-35): essa coluna é `true`
   em toda `Ischemia` com lesão, e filtrar por ela mistura isquemia no Dice;
3. **distância sem N** (D-65): HD95/ASSD sem o N efetivo escondem o viés de um
   modelo que prediz vazio;
4. **IC pareado sobre o subconjunto errado** (D-69): o N pareado é a interseção
   dos avaliáveis dos dois modelos, e os três N são chaves distintas;
5. **segunda conta do Dice agregado**: o IC tem de cercar o mesmo número que
   `metricas.dice_agregado` devolve.

O cenário sintético é auto-contido: um CSV de split com linhas `teste`, um
cache com as referências e dois diretórios `predicoes/teste/` no layout do
05-01, em máscaras 32×32.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from avaliacao import avaliar as modulo
from avaliacao import bootstrap, distancias
from treinamento import metricas
from treinamento.dados import RegistroSplit, ler_registros
from treinamento.inferencia import COLUNAS_PREDICOES

LADO = 32
N_REAMOSTRAGENS_TESTE = 200
VERSAO_CACHE = "v1"
YAML_REFERENCIA = Path(modulo.__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"


def _quadrado(linha: int, coluna: int, lado: int) -> np.ndarray:
    mascara = np.zeros((LADO, LADO), dtype=np.uint8)
    mascara[linha : linha + lado, coluna : coluna + lado] = 1
    return mascara


def _vazia() -> np.ndarray:
    return np.zeros((LADO, LADO), dtype=np.uint8)


# Cada caso: (grupo, id, referência, predição A, predição B, alvo_trilha_b,
# linhas_validas). As predições foram escolhidas para que os conjuntos
# avaliáveis de HD95 difiram entre os modelos: A prediz vazio em 10003 e B em
# 10004, então a interseção (2) é menor que cada um (3).
def _casos() -> list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, bool, int]]:
    return [
        ("Bleeding", "10001", _quadrado(4, 4, 8), _quadrado(5, 5, 8), _quadrado(4, 4, 7), True, LADO),
        ("Bleeding", "10002", _quadrado(10, 10, 6), _quadrado(10, 10, 6), _quadrado(12, 12, 6), True, LADO),
        ("Bleeding", "10003", _quadrado(20, 20, 5), _vazia(), _quadrado(20, 21, 5), True, 28),
        ("Bleeding", "10004", _quadrado(2, 20, 9), _quadrado(3, 20, 9), _vazia(), True, LADO),
        # Isquemia com lesão anotada e alvo_trilha_b = true: a armadilha da D-35.
        ("Ischemia", "20001", _quadrado(6, 6, 10), _quadrado(6, 6, 2), _vazia(), True, LADO),
        ("Ischemia", "20002", _quadrado(15, 15, 8), _vazia(), _vazia(), True, LADO),
        ("Normal", "30001", _vazia(), _vazia(), _vazia(), False, LADO),
        ("Normal", "30002", _vazia(), _quadrado(1, 1, 2), _vazia(), False, 30),
        ("Normal", "30003", _vazia(), _vazia(), _quadrado(28, 28, 3), False, LADO),
    ]


def _linha_split(grupo: str, id_: str, referencia: np.ndarray, alvo: bool, linhas_validas: int) -> dict[str, str]:
    area = int(referencia.sum())
    return {
        "id": id_,
        "grupo": grupo,
        "classe": grupo,
        "rotulo": "0" if grupo == "Normal" else "1",
        "caminho_hu": f"hu/{grupo}/{id_}.npy",
        "caminho_mascara": f"mascara/{grupo}/{id_}.npy",
        "split": "teste",
        "tercil": "1",
        "estrato": f"{grupo}_t1",
        "area_px": str(area),
        "area_mm2": f"{area * 0.25:.6f}",
        "fracao_area": f"{area / LADO**2:.6f}",
        "linhas_validas": str(linhas_validas),
        "colunas_validas": str(LADO),
        "spacing_efetivo_linha": "0.500000",
        "spacing_efetivo_coluna": "0.500000",
        "alvo_trilha_b": "true" if alvo else "false",
        "avaliacao_trilha_b": "true" if alvo else "false",
        "sha256_pixeldata": f"{int(id_):064x}",
    }


def _escrever_predicoes(raiz_execucao: Path, linhas: list[dict[str, str]], metadados: dict, embaralhar: int | None) -> Path:
    raiz_split = raiz_execucao / "predicoes" / "teste"
    raiz_split.mkdir(parents=True, exist_ok=True)
    ordem = list(linhas)
    if embaralhar is not None:
        random.Random(embaralhar).shuffle(ordem)
    with (raiz_split / "predicoes.csv").open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_PREDICOES, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(ordem)
    (raiz_split / "predicoes.json").write_text(json.dumps(metadados, indent=2), encoding="utf-8")
    return raiz_split


METADADOS_UNET = {"limiar": 0.45, "epoca_do_checkpoint": 64, "split": "teste", "n_imagens": 9}
METADADOS_NNUNET = {
    "limiar": None,
    "epoca_do_checkpoint": 250,
    "split": "teste",
    "n_imagens": 9,
    "limiar_calibrado": False,
    "metodo_de_decisao": "argmax",
}


def _cenario(tmp_path: Path, *, embaralhar_a: int | None = None, embaralhar_b: int | None = None) -> dict[str, Path]:
    raiz_saida = tmp_path / "raiz_saida"
    raiz_cache = raiz_saida / "preproc" / VERSAO_CACHE
    linhas_split = []
    linhas_a = []
    linhas_b = []
    for grupo, id_, ref, pred_a, pred_b, alvo, linhas_validas in _casos():
        linhas_split.append(_linha_split(grupo, id_, ref, alvo, linhas_validas))
        destino_ref = raiz_cache / "mascara" / grupo / f"{id_}.npy"
        destino_ref.parent.mkdir(parents=True, exist_ok=True)
        np.save(destino_ref, ref)
        for raiz_exec, pred, linhas in (
            (tmp_path / "exec_a", pred_a, linhas_a),
            (tmp_path / "exec_b", pred_b, linhas_b),
        ):
            relativo = f"predicoes/teste/mascara/{grupo}/{id_}.npy"
            destino = raiz_exec / relativo
            destino.parent.mkdir(parents=True, exist_ok=True)
            np.save(destino, pred)
            linhas.append(
                {
                    "id": id_,
                    "grupo": grupo,
                    "classe": grupo,
                    "split": "teste",
                    "caminho_predicao": relativo,
                    "caminho_probabilidade": "",
                    "area_predita_px": str(int(pred.sum())),
                }
            )
    # Uma linha de treino, para provar que só o teste é lido.
    treino = _linha_split("Bleeding", "19999", _quadrado(1, 1, 3), True, LADO)
    treino["split"] = "treino"
    caminho_csv = tmp_path / "split_interno.csv"
    with caminho_csv.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=[f.name for f in fields(RegistroSplit)], lineterminator="\n")
        escritor.writeheader()
        escritor.writerows([*linhas_split, treino])
    return {
        "csv": caminho_csv,
        "raiz_saida": raiz_saida,
        "raiz_cache": raiz_cache,
        "a": _escrever_predicoes(tmp_path / "exec_a", linhas_a, METADADOS_UNET, embaralhar_a),
        "b": _escrever_predicoes(tmp_path / "exec_b", linhas_b, METADADOS_NNUNET, embaralhar_b),
    }


def _avaliar(cenario: dict[str, Path], destino: Path, repositorio: Path, **extras) -> dict:
    argumentos = {
        "rotulo_a": "U-Net",
        "rotulo_b": "nnU-Net",
        "caminho_split": cenario["csv"],
        "raiz_cache": cenario["raiz_cache"],
        "destino": destino,
        "semente": 42,
        "n_reamostragens": N_REAMOSTRAGENS_TESTE,
        "repositorio": repositorio,
    }
    argumentos.update(extras)
    modulo.avaliar(cenario["a"], cenario["b"], **argumentos)
    return json.loads((destino / modulo.ARQUIVO_RESULTADOS_JSON).read_text(encoding="utf-8"))


def _ler_csv(caminho: Path) -> list[dict[str, str]]:
    with caminho.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------
# Pareamento (T-05-08)
# --------------------------------------------------------------------------


def test_pareamento_por_grupo_id(tmp_path):
    ordenado = _cenario(tmp_path / "ordenado")
    embaralhado = _cenario(tmp_path / "embaralhado", embaralhar_a=1, embaralhar_b=7)
    registros = ler_registros(ordenado["csv"], "teste")

    def chaves(cenario):
        pares = modulo.parear_por_grupo_id(
            _ler_csv(cenario["a"] / "predicoes.csv"),
            _ler_csv(cenario["b"] / "predicoes.csv"),
            registros,
        )
        return [
            ((p.registro.grupo, p.registro.id), (p.linha_a["grupo"], p.linha_a["id"]), (p.linha_b["grupo"], p.linha_b["id"]))
            for p in pares
        ]

    # A ordem dos dois CSVs embaralhados difere entre si e da ordem do split.
    linhas_a = _ler_csv(embaralhado["a"] / "predicoes.csv")
    linhas_b = _ler_csv(embaralhado["b"] / "predicoes.csv")
    assert [l["id"] for l in linhas_a] != [l["id"] for l in linhas_b]

    resultado = chaves(embaralhado)
    assert resultado == chaves(ordenado)
    for chave_registro, chave_a, chave_b in resultado:
        assert chave_registro == chave_a == chave_b
    assert len(resultado) == 9


def test_conjuntos_divergentes_levantam(tmp_path):
    cenario = _cenario(tmp_path)
    registros = ler_registros(cenario["csv"], "teste")
    linhas_a = _ler_csv(cenario["a"] / "predicoes.csv")
    linhas_b = [l for l in _ler_csv(cenario["b"] / "predicoes.csv") if l["id"] != "10002"]
    with pytest.raises(ValueError, match="10002"):
        modulo.parear_por_grupo_id(linhas_a, linhas_b, registros)

    # Um par que nenhum registro do split tem também é recusado.
    extra = dict(linhas_a[0], id="55555")
    with pytest.raises(ValueError, match="55555"):
        modulo.parear_por_grupo_id([*linhas_a, extra], _ler_csv(cenario["b"] / "predicoes.csv"), registros)


def test_pareamento_recusa_chave_duplicada(tmp_path):
    cenario = _cenario(tmp_path)
    registros = ler_registros(cenario["csv"], "teste")
    linhas_a = _ler_csv(cenario["a"] / "predicoes.csv")
    with pytest.raises(ValueError, match="duplicad"):
        modulo.parear_por_grupo_id([*linhas_a, linhas_a[0]], _ler_csv(cenario["b"] / "predicoes.csv"), registros)


# --------------------------------------------------------------------------
# Populações (D-35, T-05-11)
# --------------------------------------------------------------------------


def test_positivas_sao_bleeding_e_nao_alvo_trilha_b(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    registros = ler_registros(cenario["csv"], "teste")
    # Pré-condição do cenário: a armadilha existe.
    assert any(r.classe == "Ischemia" and r.alvo_trilha_b for r in registros)

    populacoes = modulo.separar_populacoes(registros)
    positivas = {registros[i].id for i in populacoes["positivas"]}
    assert positivas == {"10001", "10002", "10003", "10004"}
    assert all(registros[i].classe == "Bleeding" for i in populacoes["positivas"])

    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    for rotulo in ("U-Net", "nnU-Net"):
        dice = resultados["modelos"][rotulo]["metricas"]["dice_medio_por_imagem"]
        assert dice["populacao"] == "Bleeding"
        assert dice["ic"]["n"] == 4


def test_negativas_sao_normal(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    registros = ler_registros(cenario["csv"], "teste")
    populacoes = modulo.separar_populacoes(registros)
    assert {registros[i].id for i in populacoes["negativas"]} == {"30001", "30002", "30003"}
    assert {registros[i].id for i in populacoes["descritiva_isquemia"]} == {"20001", "20002"}

    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    fp_a = resultados["modelos"]["U-Net"]["metricas"]["taxa_falso_positivo"]
    assert fp_a["populacao"] == "Normal"
    assert fp_a["ic"]["n"] == 3
    assert fp_a["ic"]["estimativa"] == pytest.approx(1 / 3)
    # D-68: a isquemia é linha descritiva separada, nunca o denominador da AVAL-02.
    isq_a = resultados["modelos"]["U-Net"]["descritivas_isquemia"]["taxa_falso_positivo"]
    assert isq_a["populacao"] == "Ischemia"
    assert isq_a["ic"]["n"] == 2
    assert isq_a["ic"]["estimativa"] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Distâncias com N (D-65, D-69; T-05-09)
# --------------------------------------------------------------------------


def _entradas_de_distancia(no):
    if isinstance(no, dict):
        for chave, valor in no.items():
            if chave.startswith(("hd95", "assd")) and isinstance(valor, dict):
                yield chave, valor
            yield from _entradas_de_distancia(valor)


def test_distancia_sempre_vem_com_n(tmp_path, repositorio_git):
    resultados = _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git)
    entradas = list(_entradas_de_distancia(resultados))
    # 2 métricas × (2 modelos + 1 comparação)
    assert len(entradas) == 6
    for chave, entrada in entradas:
        assert isinstance(entrada.get("n_avaliado"), int), chave
        assert isinstance(entrada.get("n_excluido"), int), chave
        assert entrada["n_avaliado"] + entrada["n_excluido"] == 4

    # A guarda de esquema recusa serializar uma distância sem N.
    quebrado = json.loads(json.dumps(resultados))
    del quebrado["modelos"]["U-Net"]["metricas"]["hd95_mm"]["n_excluido"]
    with pytest.raises(ValueError, match="n_excluido"):
        modulo.validar_esquema(quebrado)


def test_ic_pareado_usa_o_subconjunto_comum(tmp_path, repositorio_git):
    resultados = _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git)
    for metrica in ("hd95_mm", "assd_mm"):
        n_a = resultados["modelos"]["U-Net"]["metricas"][metrica]["n_avaliado"]
        n_b = resultados["modelos"]["nnU-Net"]["metricas"][metrica]["n_avaliado"]
        assert (n_a, n_b) == (3, 3)
        # D-69: o IC individual usa o subconjunto próprio de cada modelo.
        assert resultados["modelos"]["U-Net"]["metricas"][metrica]["ic"]["n"] == 3
        comparacao = resultados["comparacao"]["metricas"][metrica]
        assert comparacao["n_avaliado_a"] == 3
        assert comparacao["n_avaliado_b"] == 3
        assert comparacao["n_pareado"] == 2
        assert comparacao["ic"]["n"] == 2
        assert comparacao["n_avaliado"] == 2
        assert comparacao["n_excluido"] == 2


def test_hd95_pareado_alinha_por_imagem(tmp_path, repositorio_git):
    """O IC pareado compara a mesma imagem nos dois modelos, pelos índices avaliados."""
    cenario = _cenario(tmp_path)
    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    casos = [c for c in _casos() if c[0] == "Bleeding"]
    comuns = [c for c in casos if c[3].any() and c[4].any()]
    dif = [
        distancias.hd95(c[4], c[2], spacing_linha=0.5, spacing_coluna=0.5)
        - distancias.hd95(c[3], c[2], spacing_linha=0.5, spacing_coluna=0.5)
        for c in comuns
    ]
    estimativa = resultados["comparacao"]["metricas"]["hd95_mm"]["ic"]["estimativa"]
    assert estimativa == pytest.approx(float(np.mean(dif)))


# --------------------------------------------------------------------------
# Leitura do predicoes.json
# --------------------------------------------------------------------------


def test_limiar_nulo_do_nnunet_nao_quebra():
    decisao_nnunet = modulo.descrever_decisao(METADADOS_NNUNET)
    assert decisao_nnunet == {"metodo_de_decisao": "argmax", "limiar": None, "limiar_calibrado": False}

    # Legado (U-Net): a ausência das chaves significa limiar calibrado.
    decisao_unet = modulo.descrever_decisao(METADADOS_UNET)
    assert decisao_unet == {"metodo_de_decisao": "limiar", "limiar": 0.45, "limiar_calibrado": True}

    # Limiar declarado e nulo é estado de treino interrompido: falha fechada.
    with pytest.raises(ValueError, match="limiar"):
        modulo.descrever_decisao({"limiar": None, "split": "teste"})


def test_predicoes_de_outro_split_sao_recusadas(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    caminho_json = cenario["b"] / "predicoes.json"
    metadados = json.loads(caminho_json.read_text(encoding="utf-8"))
    metadados["split"] = "validacao"
    caminho_json.write_text(json.dumps(metadados), encoding="utf-8")
    with pytest.raises(ValueError, match="validacao"):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)


def test_area_do_indice_diverge_da_mascara_e_recusada(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    linhas = _ler_csv(cenario["a"] / "predicoes.csv")
    linhas[0]["area_predita_px"] = "9999"
    with (cenario["a"] / "predicoes.csv").open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_PREDICOES, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    with pytest.raises(ValueError, match="area_predita_px"):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)


# --------------------------------------------------------------------------
# Uma conta só (regra de metricas.py)
# --------------------------------------------------------------------------


def test_estimativa_agregada_bate_com_dice_agregado():
    casos = [c for c in _casos() if c[0] == "Bleeding"]
    referencias = [c[2] for c in casos]
    for indice_pred in (3, 4):
        preditas = [c[indice_pred] for c in casos]
        ic = modulo.ic_dice_agregado(preditas, referencias, semente=42, n_reamostragens=N_REAMOSTRAGENS_TESTE)
        assert isinstance(ic, bootstrap.ResultadoIC)
        assert ic.estimativa == pytest.approx(metricas.dice_agregado(preditas, referencias), abs=1e-15)


def test_dice_por_imagem_bate_com_dice_medio(tmp_path, repositorio_git):
    resultados = _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git)
    casos = [c for c in _casos() if c[0] == "Bleeding"]
    referencias = [c[2] for c in casos]
    esperado = metricas.dice_medio_por_imagem([c[3] for c in casos], referencias)
    obtido = resultados["modelos"]["U-Net"]["metricas"]["dice_medio_por_imagem"]["ic"]["estimativa"]
    assert obtido == pytest.approx(esperado, abs=1e-15)


# --------------------------------------------------------------------------
# Escrita: sobrescrita, determinismo, região válida (D-70)
# --------------------------------------------------------------------------


def test_resultados_json_sobrescreve_sem_mesclar(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    destino = tmp_path / "resultados"
    primeiro = _avaliar(cenario, destino, repositorio_git, rotulo_a="modelo-x", rotulo_b="modelo-y")
    segundo = _avaliar(cenario, destino, repositorio_git)
    assert set(primeiro["modelos"]) == {"modelo-x", "modelo-y"}
    assert set(segundo["modelos"]) == {"U-Net", "nnU-Net"}
    texto_csv = (destino / modulo.ARQUIVO_RESULTADOS_CSV).read_text(encoding="utf-8")
    assert "modelo-x" not in texto_csv
    assert "U-Net" in texto_csv


def test_resultados_json_e_deterministico(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    _avaliar(cenario, tmp_path / "r1", repositorio_git)
    _avaliar(cenario, tmp_path / "r2", repositorio_git)
    for nome in (modulo.ARQUIVO_RESULTADOS_JSON, modulo.ARQUIVO_RESULTADOS_CSV):
        assert (tmp_path / "r1" / nome).read_bytes() == (tmp_path / "r2" / nome).read_bytes()
    resultados = json.loads((tmp_path / "r1" / modulo.ARQUIVO_RESULTADOS_JSON).read_text(encoding="utf-8"))
    assert resultados["bootstrap"]["semente"] == 42
    assert resultados["bootstrap"]["n_reamostragens"] == N_REAMOSTRAGENS_TESTE


def test_regiao_valida_declarada_e_nao_mascarada(tmp_path, repositorio_git):
    resultados = _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git)
    regiao = resultados["regiao_valida"]
    assert regiao["mascara_aplicada"] is False
    assert regiao["n_menor_que_a_matriz"] == 2
    assert regiao["por_classe"] == {"Bleeding": 1, "Ischemia": 0, "Normal": 1}
    # D-70: o pixel predito em 30002 (região válida < matriz) conta como FP.
    assert resultados["modelos"]["U-Net"]["metricas"]["taxa_falso_positivo"]["ic"]["estimativa"] == pytest.approx(1 / 3)


def test_proveniencia_dos_dois_modelos(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    for rotulo, metodo in (("U-Net", "limiar"), ("nnU-Net", "argmax")):
        predicoes = resultados["modelos"][rotulo]["predicoes"]
        assert predicoes["decisao"]["metodo_de_decisao"] == metodo
        assert len(predicoes["sha256_predicoes_csv"]) == 64
        assert len(predicoes["sha256_predicoes_json"]) == 64
        assert predicoes["metadados"]["split"] == "teste"
    assert resultados["composicao"] == {"Bleeding": 4, "Ischemia": 2, "Normal": 3}
    assert resultados["n_imagens"] == 9
    assert resultados["comparacao"]["sentido"] == "nnU-Net − U-Net"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_parser_tem_defaults_do_protocolo():
    opcoes = modulo.construir_parser().parse_args(["--predicoes-a", "a", "--predicoes-b", "b"])
    assert opcoes.semente == 42
    assert opcoes.n_reamostragens == bootstrap.N_REAMOSTRAGENS


def test_principal_grava_os_dois_arquivos(tmp_path, monkeypatch, repositorio_git):
    cenario = _cenario(tmp_path)
    monkeypatch.setattr(modulo, "RAIZ_REPOSITORIO", repositorio_git)
    destino = tmp_path / "saida"
    codigo = modulo.principal(
        [
            "--predicoes-a", str(cenario["a"]),
            "--predicoes-b", str(cenario["b"]),
            "--rotulo-a", "U-Net",
            "--rotulo-b", "nnU-Net",
            "--config", str(YAML_REFERENCIA),
            "--destino", str(destino),
            "--n-reamostragens", str(N_REAMOSTRAGENS_TESTE),
            "--set", f"saida.raiz={cenario['raiz_saida']}",
            "--set", f"preprocessamento.caminho_split_interno={cenario['csv']}",
        ]
    )
    assert codigo == 0
    assert (destino / modulo.ARQUIVO_RESULTADOS_JSON).is_file()
    assert (destino / modulo.ARQUIVO_RESULTADOS_CSV).is_file()


def test_rotulos_iguais_sao_recusados(tmp_path, repositorio_git):
    with pytest.raises(ValueError, match="rótulo"):
        _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git, rotulo_b="U-Net")
