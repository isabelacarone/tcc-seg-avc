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
   `metricas.dice_agregado` devolve;
6. (Phase 06.1, D-80/D-91/D-92) a avaliação LÊ a referência do teste, então
   reserva a leitura dos DOIS checkpoints no registro global antes de
   `carregar_split_de_avaliacao`, recusa predições inferidas sobre outro split
   antes de reservar, e não sobrescreve `resultados.json`/`resultados.csv` de um
   destino que já os tem (o v1 em `avaliacao/resultados/` fica byte a byte).

O cenário sintético é auto-contido: um CSV de split com linhas `teste`, um
cache com as referências e dois diretórios `predicoes/teste/` no layout do
05-01, em máscaras 32×32. Os dois `predicoes.json` trazem `checkpoint` (um
arquivo de bytes quaisquer, que só é hasheado) e `caminho_split_interno`, os dois
campos que a guarda do split lê. O registro global é um diretório do `tmp_path`:
nunca o `tcc-runs` real.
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
from avaliacao import bootstrap, distancias, registro_leituras
from avaliacao.registro_leituras import CheckpointDeOutroSplit, LeituraJaRegistrada
from treinamento import metricas
from treinamento.dados import RegistroSplit, ler_registros
from treinamento.inferencia import COLUNAS_PREDICOES

LADO = 32
N_REAMOSTRAGENS_TESTE = 200
VERSAO_CACHE = "v1"
YAML_REFERENCIA = Path(modulo.__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
# Bytes quaisquer: a avaliação só hasheia o checkpoint, nunca o abre.
BYTES_CHECKPOINT_A = b"checkpoint-sintetico-da-unet"
BYTES_CHECKPOINT_B = b"checkpoint-sintetico-do-nnunet"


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
    ckpt_a = tmp_path / "exec_a" / "melhor.pth"
    ckpt_b = tmp_path / "exec_b" / "checkpoint_final.pth"
    ckpt_a.write_bytes(BYTES_CHECKPOINT_A)
    ckpt_b.write_bytes(BYTES_CHECKPOINT_B)
    # Os dois campos que a guarda do split (D-92) e o registro (D-80) leem.
    comum = {"caminho_split_interno": str(caminho_csv)}
    return {
        "csv": caminho_csv,
        "raiz_saida": raiz_saida,
        "raiz_cache": raiz_cache,
        "registro": tmp_path / "registro-leituras",
        "ckpt_a": ckpt_a,
        "ckpt_b": ckpt_b,
        "a": _escrever_predicoes(
            tmp_path / "exec_a", linhas_a, {**METADADOS_UNET, "checkpoint": str(ckpt_a), **comum}, embaralhar_a
        ),
        "b": _escrever_predicoes(
            tmp_path / "exec_b", linhas_b, {**METADADOS_NNUNET, "checkpoint": str(ckpt_b), **comum}, embaralhar_b
        ),
    }


def _avaliar(cenario: dict[str, Path], destino: Path, repositorio: Path, **extras) -> dict:
    argumentos = {
        "rotulo_a": "U-Net",
        "rotulo_b": "nnU-Net",
        "caminho_split": cenario["csv"],
        "raiz_cache": cenario["raiz_cache"],
        "destino": destino,
        "raiz_registro": cenario["registro"],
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


def _espiar_ordem(monkeypatch) -> list[str]:
    """Ordem real entre as reservas e a leitura do teste (espiões que CHAMAM o original)."""
    ordem: list[str] = []
    reservar_original = modulo.reservar_leitura
    carregar_original = modulo.carregar_split_de_avaliacao

    def reservar(*argumentos, **nomeados):
        ordem.append("reserva")
        return reservar_original(*argumentos, **nomeados)

    def carregar(*argumentos, **nomeados):
        ordem.append("leitura")
        return carregar_original(*argumentos, **nomeados)

    monkeypatch.setattr(modulo, "reservar_leitura", reservar)
    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", carregar)
    return ordem


def _alterar_metadados(raiz_predicoes: Path, **campos) -> None:
    caminho = raiz_predicoes / "predicoes.json"
    metadados = json.loads(caminho.read_text(encoding="utf-8"))
    metadados.update(campos)
    caminho.write_text(json.dumps(metadados, indent=2), encoding="utf-8")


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


@pytest.mark.parametrize("ocupado", [modulo.ARQUIVO_RESULTADOS_JSON, modulo.ARQUIVO_RESULTADOS_CSV])
def test_avaliar_nao_sobrescreve(tmp_path, repositorio_git, ocupado):
    """Um destino que já tem resultados é recusado ANTES de qualquer reserva.

    O v1 mora em `avaliacao/resultados/` e é citado no artigo: a CLI deixou de
    ser reexecutável sobre ele. A recusa vem antes do registro, então ela não
    consome a reserva de ninguém.
    """
    cenario = _cenario(tmp_path)
    destino = tmp_path / "resultados"
    destino.mkdir()
    (destino / ocupado).write_bytes(b"v1 citado no artigo\n")

    with pytest.raises(ValueError, match=ocupado) as erro:
        _avaliar(cenario, destino, repositorio_git)
    assert not isinstance(erro.value, LeituraJaRegistrada)
    assert (destino / ocupado).read_bytes() == b"v1 citado no artigo\n"
    assert sorted(p.name for p in destino.iterdir()) == [ocupado]
    assert registro_leituras.listar_reservas(cenario["registro"]) == []


def test_resultados_json_e_deterministico(tmp_path, repositorio_git):
    """Mesmos insumos, mesma semente: mesmos bytes.

    Cada execução usa o SEU registro, porque a segunda leitura do mesmo
    checkpoint no mesmo registro é justamente o que o registro recusa. A única
    diferença esperada entre os dois JSON é o caminho das reservas.
    """
    cenario = _cenario(tmp_path)
    _avaliar(cenario, tmp_path / "r1", repositorio_git, raiz_registro=tmp_path / "registro-1")
    _avaliar(cenario, tmp_path / "r2", repositorio_git, raiz_registro=tmp_path / "registro-2")
    assert (tmp_path / "r1" / modulo.ARQUIVO_RESULTADOS_CSV).read_bytes() == (
        tmp_path / "r2" / modulo.ARQUIVO_RESULTADOS_CSV
    ).read_bytes()

    lidos = []
    for nome in ("r1", "r2"):
        corpo = json.loads((tmp_path / nome / modulo.ARQUIVO_RESULTADOS_JSON).read_text(encoding="utf-8"))
        assert set(corpo["proveniencia"]["reservas_leitura"]) == {"U-Net", "nnU-Net"}
        del corpo["proveniencia"]["reservas_leitura"]
        lidos.append(corpo)
    assert lidos[0] == lidos[1]
    assert lidos[0]["bootstrap"]["semente"] == 42
    assert lidos[0]["bootstrap"]["n_reamostragens"] == N_REAMOSTRAGENS_TESTE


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
    opcoes = modulo.construir_parser().parse_args(
        ["--predicoes-a", "a", "--predicoes-b", "b", "--config", "c.yaml"]
    )
    assert opcoes.semente == 42
    assert opcoes.n_reamostragens == bootstrap.N_REAMOSTRAGENS


def test_avaliar_config_obrigatorio():
    """D-92: sem YAML v1 como padrão silencioso; esquecer o `--config` não lê o split v1."""
    with pytest.raises(SystemExit):
        modulo.construir_parser().parse_args(["--predicoes-a", "a", "--predicoes-b", "b"])
    assert not hasattr(modulo, "CONFIGURACAO_PADRAO")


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
    # O registro mora em `<raiz_saida>/registro-leituras`, a raiz do `--config`.
    registro = registro_leituras.raiz_do_registro(cenario["raiz_saida"].resolve())
    assert len(registro_leituras.listar_reservas(registro)) == 2


def test_rotulos_iguais_sao_recusados(tmp_path, repositorio_git):
    with pytest.raises(ValueError, match="rótulo"):
        _avaliar(_cenario(tmp_path), tmp_path / "resultados", repositorio_git, rotulo_b="U-Net")


# --------------------------------------------------------------------------
# Phase 06.1: registro global e guarda de split (D-80, D-91, D-92)
# --------------------------------------------------------------------------


def test_avaliar_reserva_os_dois_checkpoints(tmp_path, repositorio_git, monkeypatch):
    """Uma avaliação grava duas reservas (etapa `avaliacao`), uma por checkpoint,
    ANTES de `carregar_split_de_avaliacao`."""
    cenario = _cenario(tmp_path)
    ordem = _espiar_ordem(monkeypatch)
    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)

    assert ordem == ["reserva", "reserva", "leitura"]
    reservas = dict(registro_leituras.listar_reservas(cenario["registro"]))
    assert len(reservas) == 2
    por_hash = {corpo["sha256_checkpoint"]: corpo for corpo in reservas.values()}
    assert set(por_hash) == {
        registro_leituras.sha256_de_arquivo(cenario["ckpt_a"]),
        registro_leituras.sha256_de_arquivo(cenario["ckpt_b"]),
    }
    for corpo in por_hash.values():
        assert corpo["etapa"] == "avaliacao"
        assert corpo["split"] == "teste"
        assert corpo["sha256_split"] == registro_leituras.sha256_de_arquivo(cenario["csv"])
        assert corpo["destino"] == str(tmp_path / "resultados")
    assert {c["rotulo"] for c in por_hash.values()} == {"U-Net", "nnU-Net"}

    gravadas = resultados["proveniencia"]["reservas_leitura"]
    assert set(gravadas) == {"U-Net", "nnU-Net"}
    assert {Path(caminho).name for caminho in gravadas.values()} == set(reservas)
    assert all(Path(caminho).is_file() for caminho in gravadas.values())


def test_avaliar_segunda_vez_outro_destino_recusada(tmp_path, repositorio_git, monkeypatch):
    """O furo WR-01: avaliar de novo com outro `--destino` relê a referência do teste.
    O registro recusa antes de ler, e nenhuma reserva nova é criada."""
    cenario = _cenario(tmp_path)
    _avaliar(cenario, tmp_path / "resultados-um", repositorio_git)
    antes = registro_leituras.listar_reservas(cenario["registro"])
    assert len(antes) == 2

    ordem = _espiar_ordem(monkeypatch)
    segundo = tmp_path / "resultados-dois"
    with pytest.raises(LeituraJaRegistrada):
        _avaliar(cenario, segundo, repositorio_git)
    assert ordem == []
    assert not segundo.exists()
    assert registro_leituras.listar_reservas(cenario["registro"]) == antes


def test_avaliar_recusa_de_um_lado_nao_consome_o_outro(tmp_path, repositorio_git):
    """Consultar as duas chaves ANTES de reservar: se o nnU-Net já foi lido, a
    reserva da U-Net não pode ser criada e deixada órfã."""
    cenario = _cenario(tmp_path)
    previa = registro_leituras.reservar_leitura(
        cenario["registro"],
        caminho_split=cenario["csv"],
        split="teste",
        sha256_checkpoint=registro_leituras.sha256_de_arquivo(cenario["ckpt_b"]),
        etapa="avaliacao",
        contexto={"descricao": "leitura anterior do nnU-Net"},
    )
    with pytest.raises(LeituraJaRegistrada, match="nnU-Net"):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    assert [nome for nome, _ in registro_leituras.listar_reservas(cenario["registro"])] == [previa.name]
    assert not (tmp_path / "resultados").exists()


def test_avaliar_predicoes_de_outro_split_recusadas(tmp_path, repositorio_git, monkeypatch):
    """D-92: predições inferidas sobre o split A não são avaliadas contra o split B.
    A recusa vem ANTES de qualquer reserva, e nomeia de que lado são as predições."""
    cenario = _cenario(tmp_path)
    outro_csv = tmp_path / "outro_split.csv"
    outro_csv.write_bytes(cenario["csv"].read_bytes())
    _alterar_metadados(cenario["b"], caminho_split_interno=str(outro_csv))

    ordem = _espiar_ordem(monkeypatch)
    with pytest.raises(CheckpointDeOutroSplit, match="nnU-Net"):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    assert ordem == []
    assert registro_leituras.listar_reservas(cenario["registro"]) == []
    assert not (tmp_path / "resultados").exists()


@pytest.mark.parametrize("campo", ["checkpoint", "caminho_split_interno"])
def test_avaliar_predicoes_sem_campo_da_guarda_sao_recusadas(tmp_path, repositorio_git, campo):
    """Sem `checkpoint` (identidade do modelo) ou `caminho_split_interno` (D-92)
    não há como provar nada: falha fechada, e não "sem campo = aceito"."""
    cenario = _cenario(tmp_path)
    caminho = cenario["a"] / "predicoes.json"
    metadados = json.loads(caminho.read_text(encoding="utf-8"))
    del metadados[campo]
    caminho.write_text(json.dumps(metadados), encoding="utf-8")
    with pytest.raises(ValueError, match=campo):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    assert registro_leituras.listar_reservas(cenario["registro"]) == []


def test_avaliar_checkpoint_ausente_e_erro_antes_da_reserva(tmp_path, repositorio_git):
    """O registro identifica o modelo pelo sha256 do `.pth`: sem o arquivo, erro explicativo."""
    cenario = _cenario(tmp_path)
    cenario["ckpt_b"].unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint_final.pth"):
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    assert registro_leituras.listar_reservas(cenario["registro"]) == []


def test_avaliar_dois_lados_do_mesmo_checkpoint_e_recusado(tmp_path, repositorio_git):
    """As duas chaves seriam iguais, e a segunda reserva recusaria a primeira já criada."""
    cenario = _cenario(tmp_path)
    _alterar_metadados(cenario["b"], checkpoint=str(cenario["ckpt_a"]))
    with pytest.raises(ValueError, match="mesmo checkpoint") as erro:
        _avaliar(cenario, tmp_path / "resultados", repositorio_git)
    assert not isinstance(erro.value, LeituraJaRegistrada)
    assert registro_leituras.listar_reservas(cenario["registro"]) == []


# --------------------------------------------------------------------------
# Phase 06.1-13: IC por pseudo-paciente como sensibilidade (D-79) ao lado do IC por imagem (D-67)
# --------------------------------------------------------------------------

# (grupo, id) -> (pseudo_paciente, classe_do_grupo). Quatro positivas em três
# pseudo-pacientes, e o 10003 divide o pp2 com o 10002. O 10003 é justamente a
# imagem em que A prediz vazio e o 10004 aquela em que B prediz vazio: os
# conjuntos de HD95 de A e de B têm, então, 3 e 2 grupos, e a interseção, 2.
PSEUDOS_DO_CENARIO: dict[tuple[str, str], tuple[str, str]] = {
    ("Bleeding", "10001"): ("pp1", "Bleeding"),
    ("Bleeding", "10002"): ("pp2", "Bleeding"),
    ("Bleeding", "10003"): ("pp2", "Bleeding"),
    ("Bleeding", "10004"): ("pp3", "Bleeding"),
    ("Ischemia", "20001"): ("pp4", "Ischemia"),
    ("Ischemia", "20002"): ("pp5", "Ischemia"),
    ("Normal", "30001"): ("pp6", "Normal"),
    ("Normal", "30002"): ("pp6", "Normal"),
    ("Normal", "30003"): ("pp7", "Normal"),
}


def _escrever_pseudo_pacientes(caminho: Path, mapa: dict | None = None) -> Path:
    """`pseudo_pacientes.csv` sintético: linhas `teste` e uma de `treino` (que deve ser ignorada)."""
    mapa = PSEUDOS_DO_CENARIO if mapa is None else mapa
    colunas = (
        "id", "grupo", "pseudo_paciente", "classe_do_grupo", "tercil_do_grupo",
        "estrato_do_grupo", "tamanho_do_grupo", "assinatura", "split",
    )
    linhas = [
        {
            "id": id_, "grupo": grupo, "pseudo_paciente": pseudo, "classe_do_grupo": classe,
            "tercil_do_grupo": "1", "estrato_do_grupo": f"{classe}_t1", "tamanho_do_grupo": "1",
            "assinatura": "x", "split": "teste",
        }
        for (grupo, id_), (pseudo, classe) in mapa.items()
    ]
    linhas.append(
        {
            "id": "19999", "grupo": "Bleeding", "pseudo_paciente": "pp9", "classe_do_grupo": "Bleeding",
            "tercil_do_grupo": "1", "estrato_do_grupo": "Bleeding_t1", "tamanho_do_grupo": "1",
            "assinatura": "x", "split": "treino",
        }
    )
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return caminho


def _positivas_do_cenario(lado: int) -> tuple[list, list]:
    """Predições (A = 3, B = 4 em `_casos`) e referências das quatro positivas, em ordem de id."""
    casos = [c for c in _casos() if c[0] == "Bleeding"]
    return [c[lado] for c in casos], [c[2] for c in casos]


def _unidades(ids: list[tuple[str, str]], mapa: dict | None = None) -> tuple[list[str], list[str]]:
    mapa = PSEUDOS_DO_CENARIO if mapa is None else mapa
    return [mapa[i][0] for i in ids], [mapa[i][1] for i in ids]


def test_sem_pseudo_pacientes_saida_inalterada(tmp_path, repositorio_git):
    """Sem o argumento, nenhuma chave nova e nenhuma coluna nova: a saída é a de antes."""
    cenario = _cenario(tmp_path)
    resultados = _avaliar(cenario, tmp_path / "resultados", repositorio_git)

    assert "sensibilidade_por_pseudo_paciente" not in json.dumps(resultados)
    assert "pseudo_pacientes" not in resultados["proveniencia"]
    assert "n_grupos" not in json.dumps(resultados)
    linhas = _ler_csv(tmp_path / "resultados" / modulo.ARQUIVO_RESULTADOS_CSV)
    assert tuple(linhas[0]) == modulo.COLUNAS_RESULTADOS_CSV

    # O IC principal é o do bootstrap SEM grupos (D-67): igual à chamada direta.
    predicoes_a, referencias = _positivas_do_cenario(3)
    dices = [metricas.dice_binario(p, r, vazio_vazio=1.0) for p, r in zip(predicoes_a, referencias)]
    esperado = bootstrap.ic_percentil(dices, semente=42, n_reamostragens=N_REAMOSTRAGENS_TESTE)
    assert resultados["modelos"]["U-Net"]["metricas"]["dice_medio_por_imagem"]["ic"] == esperado.como_dicionario()
    assert resultados["bootstrap"]["unidade_de_reamostragem"] == "imagem"


def test_com_pseudo_pacientes_acrescenta_bloco(tmp_path, repositorio_git):
    cenario = _cenario(tmp_path)
    sem = _avaliar(cenario, tmp_path / "sem", repositorio_git, raiz_registro=tmp_path / "registro-sem")
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    com = _avaliar(
        cenario, tmp_path / "com", repositorio_git, raiz_registro=tmp_path / "registro-com",
        caminho_pseudo_pacientes=csv_pseudo,
    )

    # O bloco principal NÃO muda (T-06.1-47): mesmo número, mesmos limites, mesma unidade.
    for rotulo in ("U-Net", "nnU-Net"):
        assert com["modelos"][rotulo]["metricas"] == sem["modelos"][rotulo]["metricas"]
        assert com["modelos"][rotulo]["descritivas_isquemia"] == sem["modelos"][rotulo]["descritivas_isquemia"]
    assert com["comparacao"]["metricas"] == sem["comparacao"]["metricas"]
    assert com["bootstrap"] == sem["bootstrap"]

    chave = "sensibilidade_por_pseudo_paciente"
    for rotulo in ("U-Net", "nnU-Net"):
        bloco = com["modelos"][rotulo][chave]
        assert bloco["unidade_de_reamostragem"] == "pseudo_paciente"
        assert "D-79" in bloco["nota"] and "D-67" in bloco["nota"]
        assert set(bloco["metricas"]) == set(sem["modelos"][rotulo]["metricas"])
        assert set(bloco["descritivas_isquemia"]) == set(sem["modelos"][rotulo]["descritivas_isquemia"])
        for metrica, entrada in bloco["metricas"].items():
            assert isinstance(entrada["ic"]["n_grupos"], int), metrica
            # A estimativa pontual é a mesma; só o IC muda.
            assert entrada["ic"]["estimativa"] == sem["modelos"][rotulo]["metricas"][metrica]["ic"]["estimativa"]
            assert entrada["ic"]["n"] == sem["modelos"][rotulo]["metricas"][metrica]["ic"]["n"]
    comparacao = com["comparacao"][chave]
    assert comparacao["unidade_de_reamostragem"] == "pseudo_paciente"
    assert set(comparacao["metricas"]) == set(sem["comparacao"]["metricas"])
    assert all(isinstance(e["ic"]["n_grupos"], int) for e in comparacao["metricas"].values())

    # O CSV ganha as linhas da sensibilidade, com a coluna que distingue a unidade.
    linhas = _ler_csv(tmp_path / "com" / modulo.ARQUIVO_RESULTADOS_CSV)
    assert tuple(linhas[0]) == modulo.COLUNAS_RESULTADOS_CSV_COM_GRUPOS
    assert {l["unidade"] for l in linhas} == {"imagem", "pseudo_paciente"}
    por_imagem = [l for l in linhas if l["unidade"] == "imagem"]
    por_grupo = [l for l in linhas if l["unidade"] == "pseudo_paciente"]
    sem_linhas = _ler_csv(tmp_path / "sem" / modulo.ARQUIVO_RESULTADOS_CSV)
    assert len(por_imagem) == len(por_grupo) == len(sem_linhas)
    assert all(l["n_grupos"] == "" for l in por_imagem)
    assert all(l["n_grupos"].isdigit() for l in por_grupo)
    # As linhas por imagem são as linhas do CSV sem o argumento, valor a valor.
    assert [{k: l[k] for k in modulo.COLUNAS_RESULTADOS_CSV} for l in por_imagem] == sem_linhas


def test_grupos_da_propria_populacao(tmp_path, repositorio_git):
    """Dice usa os grupos das positivas; FP, os das negativas; HD95/ASSD, os das imagens com distância."""
    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    resultados = _avaliar(
        cenario, tmp_path / "com", repositorio_git, caminho_pseudo_pacientes=csv_pseudo
    )
    chave = "sensibilidade_por_pseudo_paciente"

    def grupos(rotulo: str, secao: str, metrica: str) -> int:
        return resultados["modelos"][rotulo][chave][secao][metrica]["ic"]["n_grupos"]

    for rotulo in ("U-Net", "nnU-Net"):
        for metrica in (
            "dice_medio_por_imagem", "dice_agregado", "erro_de_area_mm2_medio",
            "erro_absoluto_de_area_mm2_medio",
        ):
            assert grupos(rotulo, "metricas", metrica) == 3, (rotulo, metrica)
        assert grupos(rotulo, "metricas", "taxa_falso_positivo") == 2
        assert grupos(rotulo, "metricas", "area_media_predita_px") == 2
        assert grupos(rotulo, "descritivas_isquemia", "taxa_falso_positivo") == 2
    # A prediz vazio no 10003 (pp2 ainda tem o 10002): 3 grupos; B no 10004 (pp3 some): 2.
    for metrica in ("hd95_mm", "assd_mm"):
        assert grupos("U-Net", "metricas", metrica) == 3
        assert grupos("nnU-Net", "metricas", metrica) == 2
    pareada = resultados["comparacao"][chave]["metricas"]
    assert pareada["dice_medio_por_imagem"]["ic"]["n_grupos"] == 3
    assert pareada["dice_agregado"]["ic"]["n_grupos"] == 3
    assert pareada["taxa_falso_positivo"]["ic"]["n_grupos"] == 2
    # Interseção {10001, 10002}: pp1 e pp2.
    assert pareada["hd95_mm"]["ic"]["n_grupos"] == 2
    assert pareada["hd95_mm"]["n_pareado"] == 2


def test_ic_por_pseudo_paciente_bate_com_o_bootstrap_direto(tmp_path, repositorio_git):
    """Mesma função, mesmo sorteio: o bloco é `bootstrap.ic_*` com `grupos=` e a classe do grupo."""
    mapa = dict(PSEUDOS_DO_CENARIO)
    # A classe do GRUPO não é a da imagem: o estrato vem do CSV, não do `classe` do split.
    mapa[("Bleeding", "10004")] = ("pp3", "Ischemia")
    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv", mapa)
    resultados = _avaliar(
        cenario, tmp_path / "com", repositorio_git, caminho_pseudo_pacientes=csv_pseudo
    )

    ids_positivas = [("Bleeding", str(i)) for i in (10001, 10002, 10003, 10004)]
    grupos_pos, classes_pos = _unidades(ids_positivas, mapa)
    assert classes_pos == ["Bleeding", "Bleeding", "Bleeding", "Ischemia"]
    predicoes_a, referencias = _positivas_do_cenario(3)
    dices = [metricas.dice_binario(p, r, vazio_vazio=1.0) for p, r in zip(predicoes_a, referencias)]
    kw = {"semente": 42, "n_reamostragens": N_REAMOSTRAGENS_TESTE}
    bloco = resultados["modelos"]["U-Net"]["sensibilidade_por_pseudo_paciente"]["metricas"]

    esperado = bootstrap.ic_percentil(dices, grupos=grupos_pos, estratificar_por=classes_pos, **kw)
    assert bloco["dice_medio_por_imagem"]["ic"] == esperado.como_dicionario()
    componentes = [metricas.componentes_do_dice(p, r) for p, r in zip(predicoes_a, referencias)]
    esperado = bootstrap.ic_de_razao(
        [n for n, _ in componentes], [d for _, d in componentes],
        grupos=grupos_pos, estratificar_por=classes_pos, **kw,
    )
    assert bloco["dice_agregado"]["ic"] == esperado.como_dicionario()

    grupos_neg, classes_neg = _unidades([("Normal", i) for i in ("30001", "30002", "30003")], mapa)
    esperado = bootstrap.ic_percentil(
        [0.0, 1.0, 0.0], grupos=grupos_neg, estratificar_por=classes_neg, **kw
    )
    assert bloco["taxa_falso_positivo"]["ic"] == esperado.como_dicionario()

    # Pareado: o mesmo vetor de grupos aplicado aos dois modelos.
    predicoes_b, _ = _positivas_do_cenario(4)
    dices_b = [metricas.dice_binario(p, r, vazio_vazio=1.0) for p, r in zip(predicoes_b, referencias)]
    esperado = bootstrap.ic_percentil_pareado(
        dices, dices_b, grupos=grupos_pos, estratificar_por=classes_pos, **kw
    )
    pareada = resultados["comparacao"]["sensibilidade_por_pseudo_paciente"]["metricas"]
    assert pareada["dice_medio_por_imagem"]["ic"] == esperado.como_dicionario()


def test_imagem_sem_pseudo_paciente_e_erro(tmp_path, repositorio_git):
    """Falha fechada (T-06.1-48): sem grupo unitário implícito, e sem gastar a reserva."""
    mapa = dict(PSEUDOS_DO_CENARIO)
    del mapa[("Normal", "30003")]
    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv", mapa)
    with pytest.raises(ValueError, match=r"30003") as erro:
        _avaliar(cenario, tmp_path / "com", repositorio_git, caminho_pseudo_pacientes=csv_pseudo)
    assert "Normal" in str(erro.value) and "pseudo-paciente" in str(erro.value)
    # A cobertura é conferida contra o índice das predições, ANTES da reserva do registro.
    assert registro_leituras.listar_reservas(cenario["registro"]) == []
    assert not (tmp_path / "com").exists()


def test_pseudo_paciente_de_outro_split_nao_conta(tmp_path, repositorio_git):
    """O CSV cobre todos os splits; só as linhas `teste` valem para a imagem do teste."""
    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    texto = csv_pseudo.read_text(encoding="utf-8").replace(",teste\n", ",validacao\n", 1)
    csv_pseudo.write_text(texto, encoding="utf-8", newline="")
    with pytest.raises(ValueError, match="sem pseudo-paciente"):
        _avaliar(cenario, tmp_path / "com", repositorio_git, caminho_pseudo_pacientes=csv_pseudo)
    assert registro_leituras.listar_reservas(cenario["registro"]) == []


def test_proveniencia_registra_csv(tmp_path, repositorio_git):
    import hashlib

    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    resultados = _avaliar(
        cenario, tmp_path / "com", repositorio_git, caminho_pseudo_pacientes=csv_pseudo
    )
    registro = resultados["proveniencia"]["pseudo_pacientes"]
    assert Path(registro["caminho"]) == csv_pseudo.absolute()
    assert registro["sha256"] == hashlib.sha256(csv_pseudo.read_bytes()).hexdigest()


def test_validar_esquema_recusa_bloco_de_grupos_sem_n_grupos():
    entrada = {"populacao": "Bleeding", "ic": {"estimativa": 1.0, "n": 4}}
    bloco = {"unidade_de_reamostragem": "pseudo_paciente", "metricas": {"dice_agregado": entrada}}
    with pytest.raises(ValueError, match="n_grupos"):
        modulo.validar_esquema({"modelos": {"X": {"sensibilidade_por_pseudo_paciente": bloco}}})
    bloco["metricas"]["dice_agregado"] = {**entrada, "ic": {**entrada["ic"], "n_grupos": 3}}
    modulo.validar_esquema({"modelos": {"X": {"sensibilidade_por_pseudo_paciente": bloco}}})
    bloco["unidade_de_reamostragem"] = "imagem"
    with pytest.raises(ValueError, match="pseudo_paciente"):
        modulo.validar_esquema({"modelos": {"X": {"sensibilidade_por_pseudo_paciente": bloco}}})


def test_parser_e_principal_aceitam_pseudo_pacientes(tmp_path, monkeypatch, repositorio_git):
    opcoes = modulo.construir_parser().parse_args(
        ["--predicoes-a", "a", "--predicoes-b", "b", "--config", "c.yaml"]
    )
    assert opcoes.pseudo_pacientes is None

    cenario = _cenario(tmp_path)
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    monkeypatch.setattr(modulo, "RAIZ_REPOSITORIO", repositorio_git)
    destino = tmp_path / "saida"
    codigo = modulo.principal(
        [
            "--predicoes-a", str(cenario["a"]), "--predicoes-b", str(cenario["b"]),
            "--config", str(YAML_REFERENCIA), "--destino", str(destino),
            "--n-reamostragens", str(N_REAMOSTRAGENS_TESTE),
            "--pseudo-pacientes", str(csv_pseudo),
            "--set", f"saida.raiz={cenario['raiz_saida']}",
            "--set", f"preprocessamento.caminho_split_interno={cenario['csv']}",
        ]
    )
    assert codigo == 0
    corpo = json.loads((destino / modulo.ARQUIVO_RESULTADOS_JSON).read_text(encoding="utf-8"))
    assert "sensibilidade_por_pseudo_paciente" in corpo["modelos"]["U-Net"]
