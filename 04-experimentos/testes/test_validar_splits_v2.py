"""Testes do validador de aceite do split v2 (PREP-05; D-75, D-76).

O validador é o que separa "o gerador diz que não vaza" de "não vaza": ele
recalcula os gêmeos a partir dos pixels do cache, por caminho de código próprio,
e por isso não pode ser testado só contra o que o gerador produz. Os testes
partem da fixture com gêmeos (`cache_sintetico_com_gemeos`, r conhecido por
construção) e, quando precisam de um split que o gerador não produziria
(gêmeos em lados diferentes), reescrevem a coluna `split` à mão.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from preprocessamento import validar_splits_v2
from preprocessamento.auditoria_cega import sha256_das_regras
from preprocessamento.gerar_splits_v2 import (
    COLUNAS_PSEUDO_PACIENTES,
    COLUNAS_SPLIT_V2,
    DESTINO_V1,
    gerar_splits_v2,
)
from preprocessamento.materializar import raiz_do_cache
from preprocessamento.pseudo_pacientes import gerar_arestas
from preprocessamento.validar_splits_v2 import SHA256_V1, validar_v2

TAU = 0.95
ARQUIVOS_V1 = (
    "split_interno.csv",
    "split_externo.csv",
    "exclusoes.csv",
    "estratos.json",
    "nnunet/splits_final.json",
)
EXCLUSOES_PADRAO = (
    # a cópia de pixels idênticos tem o mesmo sha256_pixeldata: sai do pool como no v1 (D-23)
    ("90104", "Bleeding", "duplicata_exata", "total"),
    # a interna com gêmeo externo sai do pool (D-85)
    ("90105", "Ischemia", "paciente_externo", "total"),
)


def _escrever(caminho: Path, colunas, linhas) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(colunas), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)


def _ler(caminho: Path) -> list[dict[str, str]]:
    with caminho.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _sha(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def _v1_falso(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    raiz = tmp_path / "v1"
    hashes = {}
    for nome in ARQUIVOS_V1:
        caminho = raiz / nome
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(f"conteudo de {nome}\n", encoding="utf-8")
        hashes[nome] = _sha(caminho)
    return raiz, hashes


def montar_v2(tmp_path: Path, fx: dict, *, excluir=EXCLUSOES_PADRAO) -> dict:
    """Gera o split v2 sobre a fixture com gêmeos e devolve o necessário para validar."""
    raiz_cache = raiz_do_cache(fx["raiz_saida"], fx["versao"])
    arestas = tmp_path / "arestas.csv"
    gerar_arestas(fx["caminho_indice"], raiz_cache, fx["caminho_assinaturas"], arestas)
    afericao = tmp_path / "afericao_hu.csv"
    _escrever(afericao, ("id", "veredito"), [{"id": i, "veredito": "ok"} for i in fx["ids"].values()])
    exclusoes = tmp_path / "exclusoes_v2.csv"
    _escrever(
        exclusoes,
        ("id", "grupo", "motivo", "escopo"),
        [{"id": i, "grupo": g, "motivo": m, "escopo": e} for i, g, m, e in excluir],
    )
    calibracao = tmp_path / "calibracao_tau.json"
    calibracao.write_text(
        json.dumps(
            {
                "sha256_regras": sha256_das_regras(),
                "gate": "passou",
                "tau": TAU,
                "aprovacao": {"decisao": "aprovado", "data": "2026-12-03", "nota": "teste"},
            }
        ),
        encoding="utf-8",
    )
    destino = tmp_path / "v2"
    gerar_splits_v2(
        indice=fx["caminho_indice"],
        exclusoes_v2=exclusoes,
        arestas=arestas,
        assinaturas=fx["caminho_assinaturas"],
        calibracao=calibracao,
        afericao=afericao,
        destino=destino,
    )
    # o validador lê as exclusões v2 ao lado dos splits
    (destino / "exclusoes.csv").write_bytes(exclusoes.read_bytes())
    v1, hashes = _v1_falso(tmp_path)
    return {
        "destino_v2": destino,
        "raiz_cache": raiz_cache,
        "assinaturas": fx["caminho_assinaturas"],
        "tau": TAU,
        "decisao_escalada": "nao-aplicavel",
        "splits_v1": v1,
        "hashes_v1": hashes,
        "total_externo_esperado": 1,
        "arestas": arestas,
    }


def validar(m: dict, **sobrescrever):
    argumentos = {k: v for k, v in m.items() if k != "arestas"}
    argumentos.update(sobrescrever)
    return validar_v2(**argumentos)


def reatribuir(destino: Path, lados: dict[str, str]) -> None:
    """Reescreve `split` de ids do interno em `split_interno.csv` e `pseudo_pacientes.csv`."""
    for nome, colunas in (
        ("split_interno.csv", COLUNAS_SPLIT_V2),
        ("pseudo_pacientes.csv", COLUNAS_PSEUDO_PACIENTES),
    ):
        linhas = _ler(destino / nome)
        for linha in linhas:
            if linha["id"] in lados:
                linha["split"] = lados[linha["id"]]
        _escrever(destino / nome, colunas, linhas)


def _falhas(relatorio: list[str]) -> list[str]:
    return [linha for linha in relatorio if linha.startswith("[FALHA]")]


@pytest.fixture
def v2(tmp_path, cache_sintetico_com_gemeos):
    return montar_v2(tmp_path, cache_sintetico_com_gemeos)


# --------------------------------------------------------------------------- #
# Aceite: o que passa e o que reprova
# --------------------------------------------------------------------------- #
def test_split_gerado_passa(v2):
    passou, relatorio = validar(v2)
    assert passou, "\n".join(relatorio)
    assert not _falhas(relatorio)
    assert relatorio[-1].startswith("RESULTADO: todas as")


def test_split_valido_com_lados_distintos_passa(v2):
    """Base no treino, gêmeo fraco (r < tau) na validação, independente no teste: aceite."""
    reatribuir(
        v2["destino_v2"],
        {"90101": "treino", "90102": "treino", "90103": "validacao", "90107": "teste"},
    )
    passou, relatorio = validar(v2)
    assert passou, "\n".join(relatorio)


def test_gemeo_entre_treino_e_teste_falha(v2):
    reatribuir(v2["destino_v2"], {"90101": "treino", "90102": "teste"})
    passou, relatorio = validar(v2)
    assert not passou
    falhas = "\n".join(_falhas(relatorio))
    assert "3. " in falhas, "o grupo inteiro precisa reprovar quando um membro muda de lado"
    assert "6. " in falhas, "o par r >= tau entre treino e teste precisa reprovar"
    assert "90101" in falhas and "90102" in falhas


def test_assinatura_distinta_nao_vira_gemeo(tmp_path, cache_sintetico_com_gemeos):
    """90104 tem pixels idênticos aos de 90101, mas outra assinatura: não é gêmeo (D-84)."""
    m = montar_v2(tmp_path, cache_sintetico_com_gemeos, excluir=EXCLUSOES_PADRAO[1:])
    # a cópia tem o mesmo sha256_pixeldata; o check 2 reprovaria, então só aqui diferenciamos o hash
    for nome, colunas in (("split_interno.csv", COLUNAS_SPLIT_V2),):
        linhas = _ler(m["destino_v2"] / nome)
        for linha in linhas:
            if linha["id"] == "90104":
                linha["sha256_pixeldata"] = "f" * 64
        _escrever(m["destino_v2"] / nome, colunas, linhas)
    reatribuir(m["destino_v2"], {"90101": "treino", "90102": "treino", "90104": "teste"})
    passou, relatorio = validar(m)
    assert passou, "\n".join(relatorio)


def test_gemeo_interno_externo_falha(tmp_path, cache_sintetico_com_gemeos):
    m = montar_v2(tmp_path, cache_sintetico_com_gemeos, excluir=EXCLUSOES_PADRAO[:1])
    for decisao in ("nao-aplicavel", "aplicar", "pendente"):
        passou, relatorio = validar(m, decisao_escalada=decisao)
        assert not passou, decisao
        falhas = "\n".join(_falhas(relatorio))
        assert "7. " in falhas and "90105" in falhas and "90106" in falhas, decisao


def test_gemeo_interno_externo_com_d85_recusada_vira_limitacao(tmp_path, cache_sintetico_com_gemeos):
    m = montar_v2(tmp_path, cache_sintetico_com_gemeos, excluir=EXCLUSOES_PADRAO[:1])
    passou, relatorio = validar(m, decisao_escalada="nao-aplicar")
    assert passou, "\n".join(relatorio)
    limitacoes = [l for l in relatorio if "LIMITAÇÃO" in l]
    assert limitacoes and any("90105" in l and "90106" in l for l in relatorio)
    assert "1 par" in " ".join(limitacoes)
    assert not _falhas(relatorio)


def test_decisao_escalada_desconhecida_falha_fechado(v2):
    passou, relatorio = validar(v2, decisao_escalada="talvez")
    assert not passou
    assert any("decisao_escalada" in l for l in _falhas(relatorio))


def test_residual_090_so_relatado(v2):
    """O par 0,90 <= r < tau entre lados aparece no relatório e não reprova."""
    reatribuir(
        v2["destino_v2"],
        {"90101": "treino", "90102": "treino", "90103": "validacao", "90107": "teste"},
    )
    passou, relatorio = validar(v2)
    assert passou
    linha = next(l for l in relatorio if "r >= 0,90" in l and l.startswith("[RELATO]"))
    assert re.search(r"total 1/2\b", linha), linha
    assert "limitação" in linha.lower() or "limitacao" in linha.lower()


def test_tau_090_torna_o_par_fraco_gemeo(v2):
    """Com tau = 0,90 o mesmo par é gêmeo (r >= tau): o aceite reprova se estiverem em lados diferentes."""
    reatribuir(v2["destino_v2"], {"90101": "treino", "90102": "treino", "90103": "validacao"})
    passou, relatorio = validar(v2, tau=0.90)
    assert not passou
    assert "90103" in "\n".join(_falhas(relatorio))


# --------------------------------------------------------------------------- #
# Independência do recálculo (Pitfall 5) e proteção do v1 (D-76)
# --------------------------------------------------------------------------- #
def test_recalculo_nao_usa_arestas_csv():
    fonte = Path(validar_splits_v2.__file__).read_text(encoding="utf-8")
    arvore = ast.parse(fonte)
    nomes: set[str] = set()
    modulos: set[str] = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Name):
            nomes.add(no.id)
        elif isinstance(no, ast.Attribute):
            nomes.add(no.attr)
        elif isinstance(no, ast.ImportFrom):
            modulos.add(no.module or "")
            nomes.update(alias.name for alias in no.names)
        elif isinstance(no, ast.Import):
            modulos.update(alias.name for alias in no.names)
    assert not nomes & {"ler_arestas", "arestas_candidatas", "componentes", "representacao"}
    assert not any(
        m.endswith(("pseudo_pacientes", "gerar_splits_v2", "gerar_splits")) for m in modulos
    ), modulos
    docstring = arvore.body[0].value  # o cabeçalho explica a restrição e cita o arquivo
    for no in ast.walk(arvore):
        if isinstance(no, ast.Constant) and isinstance(no.value, str) and no is not docstring:
            assert "arestas.csv" not in no.value


def test_nao_le_arestas_csv_do_diretorio(v2):
    """Mesmo com um arestas.csv no diretório (vazio, que diria 'nenhum gêmeo'), o gêmeo é achado."""
    _escrever(v2["destino_v2"] / "arestas.csv", ("grupo_a", "id_a", "grupo_b", "id_b", "r"), [])
    reatribuir(v2["destino_v2"], {"90101": "treino", "90102": "teste"})
    passou, _ = validar(v2)
    assert not passou


def test_hash_v1_alterado_falha(v2):
    passou, relatorio = validar(v2)
    assert passou
    (v2["splits_v1"] / "exclusoes.csv").write_text("adulterado\n", encoding="utf-8")
    passou, relatorio = validar(v2)
    assert not passou
    falhas = "\n".join(_falhas(relatorio))
    assert "8. " in falhas and "exclusoes.csv" in falhas
    assert "split_interno.csv" not in falhas


def test_hash_v1_ausente_falha(v2):
    (v2["splits_v1"] / "estratos.json").unlink()
    passou, relatorio = validar(v2)
    assert not passou
    assert "estratos.json" in "\n".join(_falhas(relatorio))


def test_sha256_v1_confere_com_os_arquivos_versionados():
    assert set(SHA256_V1) == set(ARQUIVOS_V1)
    for nome, esperado in SHA256_V1.items():
        assert _sha(DESTINO_V1 / nome) == esperado, nome
    assert SHA256_V1["split_interno.csv"].startswith("e6f1ce79e7b339c2")


# --------------------------------------------------------------------------- #
# Outros checks e relatos
# --------------------------------------------------------------------------- #
def test_exclusao_total_presente_falha(v2):
    escrita = _ler(v2["destino_v2"] / "exclusoes.csv")
    escrita.append({"id": "90107", "grupo": "Normal", "motivo": "x", "escopo": "total"})
    _escrever(v2["destino_v2"] / "exclusoes.csv", ("id", "grupo", "motivo", "escopo"), escrita)
    passou, relatorio = validar(v2)
    assert not passou
    assert "5. " in "\n".join(_falhas(relatorio))


def test_teste_em_comum_com_treino_falha_por_id(v2):
    linhas = _ler(v2["destino_v2"] / "split_interno.csv")
    copia = dict(linhas[0], split="teste")
    _escrever(v2["destino_v2"] / "split_interno.csv", COLUNAS_SPLIT_V2, linhas + [copia])
    passou, relatorio = validar(v2)
    assert not passou
    assert "1. " in "\n".join(_falhas(relatorio))


def test_externo_dentro_do_interno_falha(v2):
    externas = _ler(v2["destino_v2"] / "split_externo.csv")
    internas = _ler(v2["destino_v2"] / "split_interno.csv")
    _escrever(v2["destino_v2"] / "split_interno.csv", COLUNAS_SPLIT_V2, internas + externas)
    passou, relatorio = validar(v2)
    assert not passou
    assert "4. " in "\n".join(_falhas(relatorio))


def test_pseudo_pacientes_inconsistente_falha(v2):
    linhas = _ler(v2["destino_v2"] / "pseudo_pacientes.csv")
    linhas[0]["pseudo_paciente"] = "pp99999"
    _escrever(v2["destino_v2"] / "pseudo_pacientes.csv", COLUNAS_PSEUDO_PACIENTES, linhas)
    passou, relatorio = validar(v2)
    assert not passou
    assert "3b" in "\n".join(_falhas(relatorio))


def _manual(tmp_path: Path) -> dict:
    """Split v2 escrito à mão, com um desvio de classe de 4 imagens e perfil de tamanho desigual.

    Toda imagem tem assinatura própria, então nenhum par é comparado e o cache não é lido.
    """
    destino = tmp_path / "manual" / "v2"
    destino.mkdir(parents=True)
    interno, grupos, assinaturas = [], [], []

    def adicionar(identificador, classe, lado, rotulo, tamanho_do_grupo):
        assinatura = f"512|512|0.{identificador}|0.5|5.0|0.0"
        linha = {coluna: "0" for coluna in COLUNAS_SPLIT_V2}
        linha.update(
            id=str(identificador),
            grupo=classe,
            classe=classe,
            split=lado,
            pseudo_paciente=rotulo,
            caminho_hu=f"hu/{classe}/{identificador}.npy",
            sha256_pixeldata=f"{identificador:064d}",
            estrato=f"{classe}_t1",
        )
        interno.append(linha)
        grupos.append(
            {
                "id": str(identificador),
                "grupo": classe,
                "pseudo_paciente": rotulo,
                "classe_do_grupo": classe,
                "tercil_do_grupo": "1",
                "estrato_do_grupo": f"{classe}_t1",
                "tamanho_do_grupo": str(tamanho_do_grupo),
                "assinatura": assinatura,
                "split": lado,
            }
        )
        assinaturas.append(
            {
                "id": str(identificador),
                "grupo": classe,
                "rows": "512",
                "columns": "512",
                "espacamento_linha": f"0.{identificador}",
                "espacamento_coluna": "0.5",
                "espessura": "5.0",
                "intercepto": "0.0",
                "assinatura": assinatura,
            }
        )

    proximo = 100
    # Bleeding: 30 imagens com 25/2/3 (alvo 21/4,5/4,5 -> desvio de 4 no treino)
    # Ischemia: 30 com 21/4/5. Normal: 40 com 28/6/6, os 6 do teste em pares.
    plano = {
        ("Bleeding", "treino"): 25,
        ("Bleeding", "validacao"): 2,
        ("Bleeding", "teste"): 3,
        ("Ischemia", "treino"): 21,
        ("Ischemia", "validacao"): 4,
        ("Ischemia", "teste"): 5,
        ("Normal", "treino"): 28,
        ("Normal", "validacao"): 6,
        ("Normal", "teste"): 6,
    }
    for (classe, lado), quantidade in plano.items():
        for k in range(quantidade):
            par = classe == "Normal" and lado == "teste"
            rotulo = f"pp{proximo // 2 if par else proximo:05d}"
            adicionar(proximo, classe, lado, rotulo, 2 if par else 1)
            proximo += 1
    externo = []
    for identificador, classe in ((9001, "externo_positivo"), (9002, "externo_negativo")):
        linha = {coluna: "0" for coluna in COLUNAS_SPLIT_V2}
        linha.update(
            id=str(identificador),
            grupo="External_Test",
            classe=classe,
            split="externo",
            pseudo_paciente=f"pe{identificador}",
            caminho_hu=f"hu/External_Test/{identificador}.npy",
            sha256_pixeldata=f"{identificador:064d}",
        )
        externo.append(linha)
        grupos.append(
            {
                "id": str(identificador),
                "grupo": "External_Test",
                "pseudo_paciente": f"pe{identificador}",
                "classe_do_grupo": classe,
                "tercil_do_grupo": "0",
                "estrato_do_grupo": f"{classe}_t0",
                "tamanho_do_grupo": "1",
                "assinatura": f"512|512|0.{identificador}|0.5|5.0|0.0",
                "split": "externo",
            }
        )
        assinaturas.append(
            {
                "id": str(identificador),
                "grupo": "External_Test",
                "rows": "512",
                "columns": "512",
                "espacamento_linha": f"0.{identificador}",
                "espacamento_coluna": "0.5",
                "espessura": "5.0",
                "intercepto": "0.0",
                "assinatura": f"512|512|0.{identificador}|0.5|5.0|0.0",
            }
        )
    _escrever(destino / "split_interno.csv", COLUNAS_SPLIT_V2, interno)
    _escrever(destino / "split_externo.csv", COLUNAS_SPLIT_V2, externo)
    _escrever(destino / "pseudo_pacientes.csv", COLUNAS_PSEUDO_PACIENTES, grupos)
    _escrever(destino / "exclusoes.csv", ("id", "grupo", "motivo", "escopo"), [])
    from preprocessamento.pseudo_pacientes import COLUNAS_ASSINATURAS

    _escrever(tmp_path / "manual" / "assinaturas.csv", COLUNAS_ASSINATURAS, assinaturas)
    v1, hashes = _v1_falso(tmp_path / "manual")
    return {
        "destino_v2": destino,
        "raiz_cache": tmp_path / "manual" / "cache_inexistente",
        "assinaturas": tmp_path / "manual" / "assinaturas.csv",
        "tau": TAU,
        "decisao_escalada": "nao-aplicavel",
        "splits_v1": v1,
        "hashes_v1": hashes,
        "total_externo_esperado": 2,
    }


def test_desvios_relatados_sem_reprovar(tmp_path):
    passou, relatorio = validar_v2(**_manual(tmp_path))
    assert passou, "\n".join(relatorio)
    assert not _falhas(relatorio)
    por_classe = next(l for l in relatorio if l.startswith("[RELATO]") and "por classe" in l)
    assert "Bleeding" in por_classe and "+4.00" in por_classe
    assert any(l.startswith("[RELATO]") and "estrato do grupo" in l for l in relatorio)
    alerta = [l for l in relatorio if l.startswith("[ALERTA]")]
    assert alerta and "perfil de tamanho" in alerta[0]


def test_perfil_de_tamanho_igual_nao_alerta(tmp_path, cache_sintetico_com_gemeos):
    m = montar_v2(tmp_path, cache_sintetico_com_gemeos)
    passou, relatorio = validar(m)
    assert passou
    assert not [l for l in relatorio if l.startswith("[ALERTA]")]


def test_main_devolve_codigo_de_saida(tmp_path, capsys, monkeypatch):
    chamado = {}

    def falso(**kwargs):
        chamado.update(kwargs)
        return False, ["[FALHA] 6. x: y", "RESULTADO: 1 verificacao(oes) falharam"]

    monkeypatch.setattr(validar_splits_v2, "validar_v2", falso)
    monkeypatch.setattr(validar_splits_v2, "exigir_gate_aprovado", lambda caminho: 0.9)
    contaminacao = tmp_path / "contaminacao_externa.json"
    contaminacao.write_text(json.dumps({"decisao_escalada": "nao-aplicar"}), encoding="utf-8")
    codigo = validar_splits_v2.main(
        [
            "--destino-v2", str(tmp_path / "v2"),
            "--raiz-saida", str(tmp_path / "saida"),
            "--assinaturas", str(tmp_path / "a.csv"),
            "--calibracao", str(tmp_path / "c.json"),
            "--contaminacao", str(contaminacao),
            "--splits-v1", str(tmp_path / "v1"),
        ]
    )
    assert codigo == 1
    assert chamado["tau"] == 0.9 and chamado["decisao_escalada"] == "nao-aplicar"
    assert "FALHA" in capsys.readouterr().out
