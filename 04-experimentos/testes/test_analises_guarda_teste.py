"""Guarda D-97: a análise descritiva da Fase 7 não consegue ler teste nem externo.

Dois ramos, como a guarda de D-22 em `test_dados.py`: (1) AST sobre `analises/*.py`,
que pega o import ou o literal que daria um caminho para o teste no diff, e (2)
comportamental, com um split sintético que contém linhas de teste e externo. Um
`ValueError` pode sumir num refactor sem que nada mais quebre, e o vazamento só
apareceria no número final do artigo (D-17).
"""

from __future__ import annotations

import ast
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from analises.leitura_treino_validacao import (
    SPLITS_DESCRITIVOS,
    ImagemDescritiva,
    carregar_treino_validacao,
)
from preprocessamento.gerar_splits import COLUNAS_SPLIT

PASTA_EXPERIMENTOS = Path(__file__).resolve().parents[1]
PASTA_ANALISES = PASTA_EXPERIMENTOS / "analises"

# Módulos que dariam à análise um caminho para o teste, para a GPU ou para o registro.
IMPORTS_PROIBIDOS: tuple[str, ...] = (
    "torch",
    "avaliacao.dados_avaliacao",
    "avaliacao.avaliar",
    "avaliacao.avaliar_classificacao",
    "avaliacao.inferir_teste",
    "avaliacao.converter_teste_nnunet",
    "avaliacao.registro_leituras",
    "avaliacao.desempenho_por_estrato",
    "treinamento.geometria",
    "treinamento.imagem",
    "treinamento.configuracao",
    "treinamento.sementes",
    "treinamento.dados.ler_registros",
)
LITERAIS_PROIBIDOS: frozenset[str] = frozenset({"teste", "externo"})


def _modulos_de_analises() -> list[Path]:
    modulos = sorted(PASTA_ANALISES.glob("*.py"))
    assert modulos, f"nenhum módulo em {PASTA_ANALISES}"
    return modulos


def _nomes_importados(no: ast.AST) -> list[str]:
    """Nomes qualificados que o nó importa, inclusive `from pacote import modulo`."""
    if isinstance(no, ast.Import):
        return [alias.name for alias in no.names]
    if isinstance(no, ast.ImportFrom):
        base = no.module or ""
        return [base] + [f"{base}.{alias.name}" for alias in no.names]
    return []


def _proibido(nome: str) -> str | None:
    for proibido in IMPORTS_PROIBIDOS:
        if nome == proibido or nome.startswith(proibido + "."):
            return proibido
    return None


def _constantes_fora_de_docstrings(arvore: ast.Module) -> list[str]:
    docstrings: set[int] = set()
    for no in ast.walk(arvore):
        if isinstance(no, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            corpo = no.body
            if (
                corpo
                and isinstance(corpo[0], ast.Expr)
                and isinstance(corpo[0].value, ast.Constant)
                and isinstance(corpo[0].value.value, str)
            ):
                docstrings.add(id(corpo[0].value))
    return [
        no.value
        for no in ast.walk(arvore)
        if isinstance(no, ast.Constant) and isinstance(no.value, str) and id(no) not in docstrings
    ]


def test_nenhum_modulo_de_analises_importa_teste_gpu_ou_registro():
    for modulo in _modulos_de_analises():
        arvore = ast.parse(modulo.read_text(encoding="utf-8"), filename=str(modulo))
        for no in ast.walk(arvore):
            for nome in _nomes_importados(no):
                achado = _proibido(nome)
                assert achado is None, (
                    f"{modulo.name} importa {nome!r} (proibido: {achado!r}): a análise descritiva "
                    "ficaria a uma linha do teste congelado ou da GPU (D-97)"
                )


def test_nenhum_modulo_de_analises_usa_ler_registros():
    for modulo in _modulos_de_analises():
        arvore = ast.parse(modulo.read_text(encoding="utf-8"), filename=str(modulo))
        for no in ast.walk(arvore):
            usado = (isinstance(no, ast.Name) and no.id == "ler_registros") or (
                isinstance(no, ast.Attribute) and no.attr == "ler_registros"
            )
            assert not usado, f"{modulo.name} usa ler_registros, que não julga qual split lê (D-97)"


def test_nenhum_modulo_de_analises_tem_literal_de_teste_ou_externo():
    for modulo in _modulos_de_analises():
        arvore = ast.parse(modulo.read_text(encoding="utf-8"), filename=str(modulo))
        achados = LITERAIS_PROIBIDOS.intersection(_constantes_fora_de_docstrings(arvore))
        assert not achados, f"{modulo.name} tem o literal {sorted(achados)} fora de docstring (D-97)"


def test_a_guarda_ast_enxerga_o_que_deveria_proibir(tmp_path):
    """A guarda não pode ser inofensiva: ela precisa pegar um módulo que viole a regra."""
    ruim = ast.parse(
        '"""doc com teste."""\n'
        "from avaliacao import registro_leituras\n"
        "import torch\n"
        "from treinamento.dados import ler_registros\n"
        'SPLIT = "teste"\n'
    )
    nomes = [n for no in ast.walk(ruim) for n in _nomes_importados(no)]
    assert {_proibido(n) for n in nomes} >= {"torch", "avaliacao.registro_leituras", "treinamento.dados.ler_registros"}
    assert "teste" in _constantes_fora_de_docstrings(ruim)
    assert "doc com teste." not in _constantes_fora_de_docstrings(ruim)


def test_importar_a_analise_nao_carrega_torch():
    codigo = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import analises.posicao_lesao, analises.leitura_treino_validacao;"
        "print('torch' in sys.modules)"
    )
    saida = subprocess.run(
        [sys.executable, "-c", codigo, str(PASTA_EXPERIMENTOS)],
        capture_output=True, text=True, check=True,
    )
    assert saida.stdout.strip() == "False"


def _linha_de_split(identificador: int, grupo: str, split: str) -> dict[str, object]:
    return {
        "id": str(identificador),
        "grupo": grupo,
        "classe": grupo,
        "rotulo": 1,
        "caminho_hu": f"hu/{grupo}/{identificador}.npy",
        "caminho_mascara": f"mascara/{grupo}/{identificador}.npy",
        "split": split,
        "tercil": 2,
        "estrato": f"{grupo}_t2",
        "area_px": 400,
        "area_mm2": "100.000000",
        "fracao_area": "0.001526",
        "linhas_validas": 512,
        "colunas_validas": 512,
        "spacing_efetivo_linha": "0.500000",
        "spacing_efetivo_coluna": "0.500000",
        "alvo_trilha_b": "true",
        "avaliacao_trilha_b": "true",
        "sha256_pixeldata": f"pixel{identificador:059d}",
    }


# (id, grupo, split): ids distintos por split para que um vazamento seja visível por id.
LINHAS = [
    (11, "Bleeding", "treino"),
    (12, "Ischemia", "treino"),
    (21, "Bleeding", "validacao"),
    (22, "Ischemia", "validacao"),
    (31, "Bleeding", "teste"),
    (32, "Ischemia", "teste"),
    (41, "Bleeding", "externo"),
]


def _escrever_csvs(tmp_path: Path, linhas=LINHAS, *, sem_pseudo: frozenset[int] = frozenset()):
    caminho_split = tmp_path / "split_interno.csv"
    colunas = list(COLUNAS_SPLIT)
    if "pseudo_paciente" not in colunas:
        colunas.append("pseudo_paciente")  # o CSV v2 tem 20 colunas
    with caminho_split.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        for identificador, grupo, split in linhas:
            escritor.writerow({**_linha_de_split(identificador, grupo, split),
                               "pseudo_paciente": f"pp{identificador}"})
    caminho_pp = tmp_path / "pseudo_pacientes.csv"
    with caminho_pp.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(
            fh,
            fieldnames=["id", "grupo", "pseudo_paciente", "classe_do_grupo", "tercil_do_grupo",
                        "estrato_do_grupo", "tamanho_do_grupo", "assinatura", "split"],
            lineterminator="\n",
        )
        escritor.writeheader()
        for identificador, grupo, split in linhas:
            if identificador in sem_pseudo:
                continue
            escritor.writerow({
                "id": str(identificador), "grupo": grupo, "pseudo_paciente": f"pp{identificador}",
                "classe_do_grupo": grupo, "tercil_do_grupo": "2", "estrato_do_grupo": f"{grupo}_t2",
                "tamanho_do_grupo": "1", "assinatura": "a", "split": split,
            })
    return caminho_split, caminho_pp


def test_carregar_devolve_so_treino_e_validacao(tmp_path):
    caminho_split, caminho_pp = _escrever_csvs(tmp_path)
    imagens = carregar_treino_validacao(caminho_split, caminho_pp)
    assert all(isinstance(im, ImagemDescritiva) for im in imagens)
    esperados = {str(i) for i, _, split in LINHAS if split in SPLITS_DESCRITIVOS}
    assert {im.registro.id for im in imagens} == esperados
    assert not {im.registro.id for im in imagens} & {"31", "32", "41"}
    assert {im.registro.split for im in imagens} == set(SPLITS_DESCRITIVOS)
    contagem = {}
    for im in imagens:
        contagem[im.registro.classe] = contagem.get(im.registro.classe, 0) + 1
    assert contagem == {"Bleeding": 2, "Ischemia": 2}


def test_carregar_traz_pseudo_paciente_e_classe_do_grupo_e_ordem_estavel(tmp_path):
    caminho_split, caminho_pp = _escrever_csvs(tmp_path)
    imagens = carregar_treino_validacao(caminho_split, caminho_pp)
    assert [(im.registro.split, im.registro.grupo, im.registro.id) for im in imagens] == sorted(
        (im.registro.split, im.registro.grupo, im.registro.id) for im in imagens
    )
    for im in imagens:
        assert im.pseudo_paciente == f"pp{im.registro.id}"
        assert im.classe_do_grupo == im.registro.grupo


def test_carregar_um_split_so(tmp_path):
    caminho_split, caminho_pp = _escrever_csvs(tmp_path)
    imagens = carregar_treino_validacao(caminho_split, caminho_pp, splits=("validacao",))
    assert {im.registro.id for im in imagens} == {"21", "22"}


@pytest.mark.parametrize("split", ["teste", "externo", "qualquer"])
def test_split_fora_do_permitido_e_recusado_sem_abrir_arquivo(tmp_path, split):
    inexistente = tmp_path / "nao_existe.csv"
    with pytest.raises(ValueError, match="apenas") as erro:
        carregar_treino_validacao(inexistente, inexistente, splits=(split,))
    assert repr(split) in str(erro.value)
    # A mistura também é recusada: um split permitido não libera o outro.
    with pytest.raises(ValueError, match="apenas"):
        carregar_treino_validacao(inexistente, inexistente, splits=("treino", split))


def test_lista_de_splits_vazia_e_recusada(tmp_path):
    inexistente = tmp_path / "nao_existe.csv"
    with pytest.raises(ValueError, match="nenhum split"):
        carregar_treino_validacao(inexistente, inexistente, splits=())


def test_imagem_sem_pseudo_paciente_falha_fechada(tmp_path):
    caminho_split, caminho_pp = _escrever_csvs(tmp_path, sem_pseudo=frozenset({12}))
    with pytest.raises(ValueError, match=r"\('Ischemia', '12'\)"):
        carregar_treino_validacao(caminho_split, caminho_pp)
