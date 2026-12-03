"""Testes da contaminação externa e da D-85 (`preprocessamento.contaminacao_externa`).

A External_Test só vale como evidência de generalização se nenhum paciente
externo estiver no treino. O que o módulo pode errar em silêncio, e que tem teste
aqui:

1. **vizinho contado a r errado**: o limiar é inclusivo e aresta externa-externa
   não é contaminação do pool interno;
2. **exclusão parcial do paciente**: se uma imagem do pseudo-paciente liga a uma
   externa, o grupo inteiro sai (D-85), inclusive quem só liga à imagem do meio;
3. **custo escondido**: a perda por classe e a fração de lesões do pool são
   medidas, e acima de 10% a decisão volta para a pesquisadora (D-85);
4. **v1 alterado**: as 27 linhas do `exclusoes.csv` v1 saem idênticas no v2 e
   o arquivo v1 nunca é aberto para escrita (D-76);
5. **exclusão sem τ validado**: com o gate reprovado (caminho A, D-90) só o
   relatório a r fixo é gravado; sem calibração aprovada nada é gravado.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import pytest

from preprocessamento import contaminacao_externa as modulo
from preprocessamento.auditoria_cega import sha256_das_regras
from preprocessamento.gerar_splits import _ler_exclusoes

CAMINHO_MODULO = Path(modulo.__file__)

CABECALHO_EXCLUSOES = (
    "id,grupo,caminho,motivo,escopo,chave,sobrevivente,dice_entre_anotacoes,detalhe"
)
EXTERNO = "External_Test"


def _aresta(grupo_a: str, id_a: str, grupo_b: str, id_b: str, r: float) -> dict:
    return {"grupo_a": grupo_a, "id_a": id_a, "grupo_b": grupo_b, "id_b": id_b, "r": r}


def _linha_indice(identificador: str, grupo: str, area_mm2: float = 0.0) -> dict[str, str]:
    return {
        "id": identificador,
        "grupo": grupo,
        "caminho_origem": f"{grupo}/DICOM/{identificador}.dcm",
        "caminho_hu": f"hu/{grupo}/{identificador}.npy",
        "area_mm2": f"{area_mm2}",
        "rotulo": "1" if area_mm2 > 0 else "0",
    }


# --- vizinhos_externos ----------------------------------------------------------


def test_vizinhos_externos_respeita_o_limiar_e_ignora_externa_com_externa():
    arestas = [
        _aresta("Bleeding", "10", EXTERNO, "900", 0.96),
        _aresta(EXTERNO, "901", EXTERNO, "902", 0.99),  # externa-externa: não conta
        _aresta("Ischemia", "20", EXTERNO, "901", 0.9500),  # inclusivo
    ]
    a_095 = modulo.vizinhos_externos(arestas, r_minimo=0.95)
    assert a_095 == {"900": [("Bleeding", "10", 0.96)], "901": [("Ischemia", "20", 0.95)]}
    a_098 = modulo.vizinhos_externos(arestas, r_minimo=0.98)
    assert a_098 == {}


# --- exclusoes_paciente_externo ---------------------------------------------------


def _indice_interno() -> list[dict[str, str]]:
    return [
        _linha_indice("10", "Bleeding", 100.0),
        _linha_indice("11", "Bleeding", 50.0),
        _linha_indice("30", "Normal"),
        _linha_indice("40", "Ischemia", 70.0),
    ]


def test_exclui_o_grupo_inteiro():
    arestas = [
        _aresta("Bleeding", "10", "Bleeding", "11", 0.97),  # A-B
        _aresta("Bleeding", "11", EXTERNO, "900", 0.96),  # B-externa
    ]
    linhas = modulo.exclusoes_paciente_externo(arestas, _indice_interno(), tau=0.95)
    assert [l["id"] for l in linhas] == ["10", "11"]
    for linha in linhas:
        assert linha["motivo"] == "paciente_externo"
        assert linha["escopo"] == "total"
        assert linha["chave"] == "" and linha["sobrevivente"] == ""
        assert linha["dice_entre_anotacoes"] == ""
        assert linha["caminho"] == f"Bleeding/DICOM/{linha['id']}.dcm"
        assert "externa=External_Test/900" in linha["detalhe"]
        assert "r=0.960000" in linha["detalhe"]
        assert "pseudo_paciente=" in linha["detalhe"] and "D-85" in linha["detalhe"]
    # a externa nunca sai, e quem não está ligado fica
    assert all(l["grupo"] != EXTERNO for l in linhas)
    assert {l["id"] for l in linhas}.isdisjoint({"30", "40"})


def test_aresta_abaixo_de_tau_nao_exclui():
    arestas = [
        _aresta("Bleeding", "10", "Bleeding", "11", 0.97),
        _aresta("Bleeding", "11", EXTERNO, "900", 0.93),
    ]
    assert modulo.exclusoes_paciente_externo(arestas, _indice_interno(), tau=0.95) == []


def test_grupo_ligado_por_aresta_abaixo_de_tau_nao_se_funde():
    """Isca: 11 liga à externa a r >= τ, 11-10 só a 0,92 (< τ): 10 é outro paciente e fica."""
    arestas = [
        _aresta("Bleeding", "10", "Bleeding", "11", 0.92),
        _aresta("Bleeding", "11", EXTERNO, "900", 0.97),
    ]
    linhas = modulo.exclusoes_paciente_externo(arestas, _indice_interno(), tau=0.95)
    assert [l["id"] for l in linhas] == ["11"]


def test_aresta_com_imagem_fora_do_pool_e_ignorada():
    """Imagem já excluída (duplicata do v1) não está no pool: a aresta dela não exclui nada."""
    arestas = [_aresta("Bleeding", "999", EXTERNO, "900", 0.99)]
    assert modulo.exclusoes_paciente_externo(arestas, _indice_interno(), tau=0.90) == []


def test_o_r_do_detalhe_e_o_da_aresta_mais_forte_do_grupo():
    arestas = [
        _aresta("Bleeding", "10", "Bleeding", "11", 0.99),
        _aresta("Bleeding", "10", EXTERNO, "901", 0.92),
        _aresta("Bleeding", "11", EXTERNO, "900", 0.98),
    ]
    linhas = modulo.exclusoes_paciente_externo(arestas, _indice_interno(), tau=0.90)
    assert {l["detalhe"].split("; ")[1] for l in linhas} == {"externa=External_Test/900"}
    assert all("r=0.980000" in l["detalhe"] for l in linhas)


def test_saida_ordenada_por_grupo_e_id_numerico():
    indice = [
        _linha_indice("9", "Ischemia", 10.0),
        _linha_indice("100", "Bleeding", 10.0),
        _linha_indice("20", "Bleeding", 10.0),
    ]
    arestas = [
        _aresta("Ischemia", "9", EXTERNO, "900", 0.95),
        _aresta("Bleeding", "100", EXTERNO, "900", 0.95),
        _aresta("Bleeding", "20", EXTERNO, "901", 0.95),
    ]
    linhas = modulo.exclusoes_paciente_externo(arestas, indice, tau=0.90)
    assert [(l["grupo"], l["id"]) for l in linhas] == [
        ("Bleeding", "20"),
        ("Bleeding", "100"),
        ("Ischemia", "9"),
    ]


# --- custo_por_classe -------------------------------------------------------------


def _pool_do_custo() -> list[dict[str, str]]:
    # 10 imagens com lesão (4 Bleeding, 4 Ischemia... ver contagem abaixo), mais Normal
    pool = [_linha_indice(str(i), "Bleeding", 10.0) for i in range(1, 6)]  # 5 lesões
    pool += [_linha_indice(str(i), "Ischemia", 10.0) for i in range(11, 16)]  # 5 lesões
    pool += [_linha_indice(str(i), "Normal") for i in range(21, 31)]  # 10 sem lesão
    return pool


def _excluidas(ids: list[str], pool: list[dict[str, str]]) -> list[dict[str, str]]:
    por_id = {l["id"]: l for l in pool}
    return [{"id": i, "grupo": por_id[i]["grupo"]} for i in ids]


def test_custo_por_classe():
    pool = _pool_do_custo()
    custo = modulo.custo_por_classe(_excluidas(["1", "2", "21"], pool), pool)
    assert custo["imagens"] == 3 and custo["lesoes"] == 2
    assert custo["imagens_pool"] == 20 and custo["lesoes_pool"] == 10
    assert custo["fracao_lesoes"] == pytest.approx(0.2)
    assert custo["escalada"] is True
    assert custo["por_classe"]["Bleeding"]["imagens"] == 2
    assert custo["por_classe"]["Bleeding"]["lesoes"] == 2
    assert custo["por_classe"]["Bleeding"]["lesoes_pool"] == 5
    assert custo["por_classe"]["Bleeding"]["fracao_lesoes"] == pytest.approx(0.4)
    assert custo["por_classe"]["Normal"]["imagens"] == 1
    assert custo["por_classe"]["Normal"]["lesoes"] == 0
    assert custo["por_classe"]["Ischemia"]["imagens"] == 0


def test_escalada_so_acima_de_dez_por_cento():
    """10% exato não escala (a regra é "mais de 10%")."""
    pool = _pool_do_custo()  # 10 lesões no pool: uma lesão = 10%
    um_por_cento_dez = modulo.custo_por_classe(_excluidas(["1"], pool), pool)
    assert um_por_cento_dez["fracao_lesoes"] == pytest.approx(0.10)
    assert um_por_cento_dez["escalada"] is False
    acima = modulo.custo_por_classe(_excluidas(["1", "11"], pool), pool)
    assert acima["escalada"] is True
    assert modulo.LIMITE_ESCALADA_D85 == 0.10


def test_custo_sem_exclusao_e_zero():
    pool = _pool_do_custo()
    custo = modulo.custo_por_classe([], pool)
    assert custo["imagens"] == 0 and custo["fracao_lesoes"] == 0.0
    assert custo["escalada"] is False


# --- relatorio_r_fixo -------------------------------------------------------------


def test_relatorio_r_fixo_por_lado_do_v1_e_pares_confirmados():
    arestas = [
        _aresta("Bleeding", "14340", EXTERNO, "14343", 0.9611),
        _aresta("Bleeding", "50", EXTERNO, "700", 0.99),
        _aresta("Ischemia", "60", EXTERNO, "701", 0.9201),
        _aresta("Bleeding", "888", EXTERNO, "702", 0.97),  # duplicata excluída: sem lado
        _aresta("Bleeding", "50", "Bleeding", "51", 0.99),  # interna: não entra
    ]
    split = {"14340": "treino", "50": "teste", "60": "validacao", "51": "treino"}
    rel = modulo.relatorio_r_fixo(arestas, split)

    r95 = rel["0.95"]
    assert r95["n_externas_com_vizinho"] == 3
    assert r95["por_lado"]["treino"]["externas"] == ["14343"]
    assert r95["por_lado"]["teste"]["externas"] == ["700"]
    assert r95["por_lado"]["validacao"]["externas"] == []
    assert r95["por_lado"]["fora_do_split_v1"]["externas"] == ["702"]
    r98 = rel["0.98"]
    assert r98["n_externas_com_vizinho"] == 1
    assert r98["por_lado"]["teste"]["externas"] == ["700"]
    assert r98["por_lado"]["treino"]["externas"] == []

    pares = {p["externa"]: p for p in rel["pares_confirmados_06_04"]}
    assert set(pares) == {"External_Test/14343", "External_Test/12639", "External_Test/14438"}
    assert pares["External_Test/14343"]["interna"] == "Bleeding/14340"
    assert pares["External_Test/14343"]["r"] == pytest.approx(0.9611)
    assert pares["External_Test/12639"]["r"] == "sem aresta"
    assert pares["External_Test/14438"]["interna"] == "Ischemia/16981"


def test_externa_em_dois_lados_aparece_nos_dois():
    arestas = [
        _aresta("Bleeding", "50", EXTERNO, "700", 0.99),
        _aresta("Bleeding", "51", EXTERNO, "700", 0.99),
    ]
    rel = modulo.relatorio_r_fixo(arestas, {"50": "treino", "51": "teste"})
    assert rel["0.95"]["n_externas_com_vizinho"] == 1
    assert rel["0.95"]["por_lado"]["treino"]["externas"] == ["700"]
    assert rel["0.95"]["por_lado"]["teste"]["externas"] == ["700"]


# --- exclusões v2 e CLI -----------------------------------------------------------

LINHAS_V1 = [
    "11123,Bleeding,Bleeding/DICOM/11123.dcm,duplicata_exata,total,abc,10039,0.8365,"
    "duplicata exata de PixelData; sobrevive o menor ID (D-24)",
    "12002,Bleeding,Bleeding/DICOM/12002.dcm,duplicata_exata,total,def,15325,0.8692,"
    '"contaminacao External_Test: a copia de Bleeding sai, a externa fica (D-23)"',
    "15000,External_Test,External_Test/DICOM/15000.dcm,mascara_vazia,trilha_b,,,,mascara vazia",
]


def _escrever(caminho: Path, linhas: list[str]) -> Path:
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8", newline="")
    return caminho


def _cenario(tmp_path: Path, *, gate: str = "passou", tau: float | None = 0.90,
             aprovacao: bool = True, grandes_perdas: bool = False) -> dict[str, Path]:
    """Pool de 10 lesões (5 Bleeding, 5 Ischemia) + 10 Normal + 3 externas.

    Padrão: uma lesão ligada à externa (10% exato, sem escalada). Com
    `grandes_perdas`: duas lesões (20%, escalada).
    """
    pool = _pool_do_custo()
    externas = [_linha_indice(i, EXTERNO, 5.0) for i in ("900", "901", "15000")]
    indice = tmp_path / "indice_cache.csv"
    with indice.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(pool[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(pool + externas)

    ligacoes = [["Bleeding", "1", EXTERNO, "900", "0.96"]]
    if grandes_perdas:
        ligacoes.append(["Ischemia", "11", EXTERNO, "901", "0.93"])
    arestas = _escrever(
        tmp_path / "arestas.csv",
        ["grupo_a,id_a,grupo_b,id_b,r"] + [",".join(l) for l in ligacoes],
    )
    split_v1 = _escrever(
        tmp_path / "split_interno.csv",
        ["id,grupo,split"] + [f"{l['id']},{l['grupo']},treino" for l in pool],
    )
    exclusoes_v1 = _escrever(tmp_path / "exclusoes_v1.csv", [CABECALHO_EXCLUSOES, *LINHAS_V1])
    calibracao = tmp_path / "calibracao_tau.json"
    conteudo: dict = {"sha256_regras": sha256_das_regras(), "gate": gate, "tau": tau}
    if aprovacao:
        conteudo["aprovacao"] = {"decisao": "aprovado", "data": "2026-12-03", "nota": "ok"}
    calibracao.write_text(json.dumps(conteudo), encoding="utf-8")
    return {
        "calibracao": calibracao, "arestas": arestas, "indice": indice,
        "split_v1": split_v1, "exclusoes_v1": exclusoes_v1,
        "destino": tmp_path / "v2", "raiz": tmp_path / "saida",
    }


def _argumentos(c: dict[str, Path]) -> list[str]:
    return [
        "--calibracao", str(c["calibracao"]), "--arestas", str(c["arestas"]),
        "--indice", str(c["indice"]), "--split-v1", str(c["split_v1"]),
        "--exclusoes-v1", str(c["exclusoes_v1"]), "--destino", str(c["destino"]),
        "--raiz-saida", str(c["raiz"]),
    ]


def test_exclusoes_v2_preserva_v1(tmp_path):
    c = _cenario(tmp_path)
    bytes_v1 = c["exclusoes_v1"].read_bytes()
    assert modulo.principal(_argumentos(c)) == 0

    v2 = c["destino"] / "exclusoes.csv"
    bytes_v2 = v2.read_bytes()
    assert bytes_v2.startswith(bytes_v1), "as linhas v1 têm de sair byte a byte iguais"
    assert c["exclusoes_v1"].read_bytes() == bytes_v1, "o v1 não pode ser tocado"

    with v2.open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    assert len(linhas) == len(LINHAS_V1) + 1
    assert linhas[-1]["id"] == "1" and linhas[-1]["motivo"] == "paciente_externo"
    totais, _ = _ler_exclusoes(v2)  # o gerador do v2 lê o arquivo sem erro
    assert "1" in totais and "11123" in totais

    resultado = json.loads((c["destino"] / "contaminacao_externa.json").read_text(encoding="utf-8"))
    assert resultado["gate"] == "passou"
    assert resultado["decisao_escalada"] == "nao-aplicavel"
    assert resultado["custo"]["escalada"] is False
    assert resultado["custo"]["fracao_lesoes"] == pytest.approx(0.10)
    assert resultado["n_externas_no_pool"] == 3  # nenhuma externa sai (D-85)
    assert "0.95" in resultado["r_fixo"] and "0.98" in resultado["r_fixo"]


def test_escalada_nao_grava_exclusoes_no_repositorio(tmp_path):
    c = _cenario(tmp_path, grandes_perdas=True)
    assert modulo.principal(_argumentos(c)) == 3

    assert not (c["destino"] / "exclusoes.csv").exists()
    proposta = c["raiz"] / "contaminacao-externa" / "exclusoes_proposta.csv"
    assert proposta.is_file()
    assert proposta.read_bytes().startswith(c["exclusoes_v1"].read_bytes())
    resultado = json.loads((c["destino"] / "contaminacao_externa.json").read_text(encoding="utf-8"))
    assert resultado["decisao_escalada"] == "pendente"
    assert resultado["custo"]["escalada"] is True
    assert resultado["custo"]["fracao_lesoes"] == pytest.approx(0.20)


def test_caminho_a_sem_exclusao(tmp_path):
    c = _cenario(tmp_path, gate="falhou", tau=None)
    assert modulo.principal(_argumentos(c)) == 0

    assert not (c["destino"] / "exclusoes.csv").exists()
    assert not (c["raiz"] / "contaminacao-externa").exists()
    resultado = json.loads((c["destino"] / "contaminacao_externa.json").read_text(encoding="utf-8"))
    assert resultado["gate"] == "falhou"
    assert resultado["decisao_escalada"] == "nao-aplicavel"
    assert "custo" not in resultado
    assert resultado["r_fixo"]["0.95"]["n_externas_com_vizinho"] >= 1


def test_recusa_sem_calibracao_aprovada(tmp_path, capsys):
    c = _cenario(tmp_path, aprovacao=False)
    assert modulo.principal(_argumentos(c)) == 1
    assert "calibração" in capsys.readouterr().err
    assert not c["destino"].exists()
    assert not c["raiz"].exists()


def test_json_sem_carimbo_de_tempo_e_reproduzivel(tmp_path):
    c = _cenario(tmp_path)
    modulo.principal(_argumentos(c))
    primeiro = (c["destino"] / "contaminacao_externa.json").read_bytes()
    (c["destino"] / "contaminacao_externa.json").unlink()
    (c["destino"] / "exclusoes.csv").unlink()
    modulo.principal(_argumentos(c))
    assert (c["destino"] / "contaminacao_externa.json").read_bytes() == primeiro
    texto = primeiro.decode("utf-8")
    assert "datetime" not in texto and "timestamp" not in texto


def test_calibracao_e_a_primeira_acao_da_principal():
    """`exigir_calibracao_registrada` vem antes de qualquer leitura de arestas ou índice."""
    arvore = ast.parse(CAMINHO_MODULO.read_text(encoding="utf-8"))
    principal = next(
        n for n in ast.walk(arvore) if isinstance(n, ast.FunctionDef) and n.name == "principal"
    )
    chamadas = sorted(
        (n.lineno, n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", ""))
        for n in ast.walk(principal)
        if isinstance(n, ast.Call)
    )
    nomes = [nome for _, nome in chamadas]
    leituras = {"ler_arestas", "_ler_indice", "_ler_csv"}
    primeira_leitura = min(i for i, n in enumerate(nomes) if n in leituras)
    assert nomes.index("exigir_calibracao_registrada") < primeira_leitura


def test_modulo_nao_le_o_teste_v1_nem_o_registro():
    """Só pixels/assinaturas via arestas: sem modelo, máscara, predição ou registro D-80."""
    texto = CAMINHO_MODULO.read_text(encoding="utf-8")
    codigo = "\n".join(l for l in texto.splitlines() if not l.lstrip().startswith("#"))
    for proibido in ("import torch", "reservar_leitura", "avaliacao.avaliar", "predicoes"):
        assert proibido not in codigo.split('"""', 2)[-1], proibido
