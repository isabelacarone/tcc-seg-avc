"""Testes do ponto de entrada de inferência (`treinamento.inferencia`) — SEG-04.

Prova o critério 3 do ROADMAP: mesma entrada, mesma saída, byte a byte.

Por que os testes de determinismo chamam um SUBPROCESSO
-------------------------------------------------------
`CUBLAS_WORKSPACE_CONFIG` precisa estar no ambiente **antes** do `import
torch`: o cuBLAS lê a variável na inicialização, e num teste de pytest o torch
já foi importado na coleta. Defini-la aqui dentro não teria efeito, e o teste
mediria um determinismo que a execução real não tem. O ganho adicional é que
invocar `sys.executable inferencia.py` prova o **ponto de entrada** que a
Phase 5 vai usar, não uma função interna que ninguém chama.

O que o teste de CPU prova, e o que NÃO prova
----------------------------------------------
A CPU é determinística por padrão: as duas execuções coincidiriam **mesmo sem**
`fixar_determinismo()`, então o teste de CPU, sozinho, é parcialmente
tautológico quanto ao determinismo. Ele continua valendo por dois motivos —
prova o ponto de entrada fim a fim (carregamento do checkpoint, ordem do
DataLoader, binarização, escrita dos `.npy` e dos dois índices) e roda em
qualquer máquina, sem GPU. A prova do determinismo **em si** são
`test_inferencia_identica_byte_a_byte_cuda` mais o controle negativo
`test_fixar_determinismo_liga_os_flags`.

Vazamento de estado global
--------------------------
`use_deterministic_algorithms(True)` e os flags de cuDNN são globais do
PROCESSO e sobrevivem ao teste que os liga. Ligá-los dentro do processo do
pytest contraria a D-15, que quer o treino **sem** determinismo estrito, e pode
quebrar — ou, pior, fazer passar — um teste `gpu` coletado depois. Duas regras,
seguidas aqui: os testes de determinismo rodam o script por subprocesso e por
isso não contaminam nada; o controle negativo, que precisa chamar
`fixar_determinismo()` in-process, é envolvido pela fixture
`flags_torch_restaurados` (conftest), que lê os três flags antes e os restaura
depois. Não chamar `inferencia.principal` in-process sem essa fixture.
"""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from treinamento import execucao as modulo_execucao
from treinamento import inferencia, laco
from treinamento.configuracao import carregar_yaml

YAML_REFERENCIA = (
    Path(__file__).resolve().parents[1] / "configuracoes" / "unet-base.yaml"
)
SCRIPT_INFERENCIA = (
    Path(__file__).resolve().parents[1] / "treinamento" / "inferencia.py"
)


def _escrever_yaml(destino: Path, cache_sintetico, **blocos) -> Path:
    """YAML de referência encolhido para o cache sintético (molde do 03-05)."""
    dados = carregar_yaml(YAML_REFERENCIA)
    dados["nome_experimento"] = "inferencia-teste"
    dados["saida"]["raiz"] = str(cache_sintetico.raiz_saida)
    dados["preprocessamento"]["versao_cache"] = cache_sintetico.versao
    dados["preprocessamento"]["caminho_split_interno"] = str(
        cache_sintetico.caminho_csv
    )
    dados["modelo"]["canais_por_nivel"] = [4, 8]
    dados["treino"].update(
        {
            "epocas": 1,
            "batch_size": 2,
            "n_workers": 0,
            "usar_amp": False,
            "device": "cpu",
        }
    )
    dados["treino"]["agendador"]["paciencia"] = 1
    for caminho, valor in blocos.items():
        alvo = dados
        partes = caminho.split(".")
        for parte in partes[:-1]:
            alvo = alvo[parte]
        alvo[partes[-1]] = valor
    destino.write_text(
        yaml.safe_dump(dados, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return destino


@pytest.fixture
def treino_minimo(cache_sintetico, tmp_path, flags_torch_restaurados):
    """Treina 1 época de verdade e devolve `(yaml, diretorio_da_execucao)`.

    O checkpoint NÃO é fabricado à mão de propósito: um `.pth` montado pelo
    teste provaria o formato que o teste inventou, não o contrato que o 03-05
    grava.

    `flags_torch_restaurados` NÃO é decoração: TODO teste que chama
    `inferencia.principal` in-process passa por esta fixture, e `principal`
    chama `fixar_determinismo()`, que liga `use_deterministic_algorithms(True)`
    para a sessão INTEIRA do pytest. Sem a restauração, os testes coletados
    depois medem um torch que não é o do treino — e dois deles de fato
    quebraram assim: `test_sementes.py::test_benchmark_ligado_e_determinismo_
    estrito_desligado` (que afirma a D-15) e
    `test_metricas.py::test_dice_amp_igual_a_fp32_para_lesao_minima`. Pendurar
    a proteção na fixture, e não em cada teste, é o que impede o próximo teste
    de reintroduzir o vazamento por esquecimento.
    """
    caminho_yaml = _escrever_yaml(tmp_path / "config.yaml", cache_sintetico)
    assert modulo_execucao.principal(["--config", str(caminho_yaml)]) == 0
    diretorios = sorted(cache_sintetico.raiz_saida.glob("inferencia-teste-*"))
    assert len(diretorios) == 1
    return caminho_yaml, diretorios[0]


# --- Determinismo: a função e a variável de ambiente -------------------------


def test_fixar_determinismo_liga_os_flags(flags_torch_restaurados):
    """Controle negativo: a função faz mesmo o que o nome diz.

    Sem este teste, `fixar_determinismo` poderia ser um corpo vazio e os testes
    de igualdade byte a byte continuariam verdes — em CPU, por tautologia.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    inferencia.fixar_determinismo()

    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def _e_docstring(no) -> bool:
    return isinstance(no, ast.Expr) and isinstance(no.value, ast.Constant)


def test_modulo_define_cublas_antes_de_importar_torch():
    """A variável tem de ser a PRIMEIRA linha executável, antes de `import torch`.

    Lido da fonte, não do ambiente: no processo do pytest o torch já foi
    importado na coleta, e um `os.environ` correto aqui não provaria a ordem.
    """
    arvore = ast.parse(SCRIPT_INFERENCIA.read_text(encoding="utf-8"))

    # Pela ARVORE, nao por busca de texto: a propria docstring fala de
    # `import torch`, e um teste textual acusaria a ordem errada.
    corpo = [no for no in arvore.body if not _e_docstring(no)]
    atribuicao = next(
        no
        for no in corpo
        if isinstance(no, ast.Expr)
        and isinstance(no.value, ast.Call)
        and ast.unparse(no.value.func).endswith("environ.setdefault")
    )
    assert ast.literal_eval(atribuicao.value.args[0]) == "CUBLAS_WORKSPACE_CONFIG"

    importes_de_torch = [
        no.lineno
        for no in ast.walk(arvore)
        if isinstance(no, (ast.Import, ast.ImportFrom))
        and "torch" in (ast.unparse(no))
    ]
    assert importes_de_torch
    assert atribuicao.lineno < min(importes_de_torch)

    # E a PRIMEIRA linha executavel: so o `__future__` e o `import os` podem
    # precede-la. Nenhum import de terceiros cabe antes.
    assert [ast.unparse(no) for no in corpo[:2]] == [
        "from __future__ import annotations",
        "import os",
    ]
    assert corpo.index(atribuicao) == 2


def test_fixar_determinismo_recusa_cublas_divergente(
    monkeypatch, flags_torch_restaurados
):
    """Um valor herdado do ambiente é erro ruidoso, não sobrescrita silenciosa."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match=":16:8"):
        inferencia.fixar_determinismo()


# --- Checkpoint: limiar, weights_only e configuração -------------------------


def test_checkpoint_sem_limiar_e_recusado(treino_minimo):
    """`ultimo.pth` grava `limiar=None` SEMPRE (03-05) — e é esse o estado de um
    treino interrompido antes da calibração. Inferir com um 0,5 implícito
    produziria máscaras indistinguíveis das calibradas."""
    _, diretorio = treino_minimo
    caminho = diretorio / laco.ARQUIVO_ULTIMO
    assert torch.load(caminho, weights_only=True, map_location="cpu")["limiar"] is None

    with pytest.raises(ValueError) as erro:
        inferencia.carregar_checkpoint(caminho)
    mensagem = str(erro.value)
    assert str(caminho) in mensagem
    assert "calibra" in mensagem.lower()


def test_carregar_checkpoint_reconstroi_do_dict_de_arquitetura(treino_minimo):
    _, diretorio = treino_minimo
    modelo, ckpt = inferencia.carregar_checkpoint(diretorio / laco.ARQUIVO_MELHOR)
    assert modelo.canais_por_nivel == (4, 8)
    assert ckpt["limiar"] is not None


def test_carregar_checkpoint_usa_weights_only(treino_minimo):
    """T-03-14: nunca existe flag para desligar `weights_only`."""
    fonte = SCRIPT_INFERENCIA.read_text(encoding="utf-8")
    assert "weights_only=True" in fonte
    assert "weights_only=False" not in fonte


def test_janelas_divergentes_falham(treino_minimo, cache_sintetico, tmp_path):
    """Um YAML com outra janela produziria máscaras com janelamento diferente do
    que o modelo viu, e o Dice da Phase 5 cairia sem nada apontar a causa."""
    caminho_yaml, diretorio = treino_minimo
    divergente = _escrever_yaml(
        tmp_path / "divergente.yaml", cache_sintetico, **{"janela.parenquima.centro": 55}
    )
    with pytest.raises(ValueError) as erro:
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(divergente),
                "--destino",
                str(tmp_path / "saida-1"),
            ]
        )
    mensagem = str(erro.value)
    assert "janela" in mensagem
    assert "55" in mensagem and "40" in mensagem


def test_versao_de_cache_divergente_falha(treino_minimo, cache_sintetico, tmp_path):
    caminho_yaml, diretorio = treino_minimo
    divergente = _escrever_yaml(
        tmp_path / "outra-versao.yaml",
        cache_sintetico,
        **{"preprocessamento.lado_alvo": 256},
    )
    with pytest.raises(ValueError, match="preprocessamento"):
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(divergente),
                "--destino",
                str(tmp_path / "saida-2"),
            ]
        )


@pytest.mark.parametrize(
    "escapatoria",
    # O caminho relativo precisa subir os QUATRO níveis de
    # `predicoes/<split>/mascara/<grupo>/` antes de escapar; `../..` sozinho
    # ainda cairia dentro do destino, e o teste passaria sem provar nada.
    [
        "../../../../../melhor",
        # Absoluto só em win32; no Linux é um nome relativo comum, dentro do destino.
        pytest.param(
            "C:/Windows/temp/intruso",
            marks=pytest.mark.skipif(
                sys.platform != "win32", reason="caminho absoluto de Windows"
            ),
        ),
    ],
)
def test_predicao_nao_escapa_do_destino(
    treino_minimo, cache_sintetico, tmp_path, escapatoria
):
    """WR-06: `destino / f"predicoes/{split}/mascara/{grupo}/{id}.npy"` confiava
    no conteúdo do CSV, e `_gravar_npy` cria os diretórios no caminho.

    O CSV real é versionado, mas o caminho dele é parâmetro de linha de comando
    e o smoke test já o usa assim.
    """
    import dataclasses

    from treinamento.dados import carregar_split

    caminho_yaml, diretorio = treino_minimo
    registros = carregar_split(cache_sintetico.caminho_csv, "validacao")
    adulterados = [dataclasses.replace(registros[0], id=escapatoria)]
    modelo, ckpt = inferencia.carregar_checkpoint(diretorio / laco.ARQUIVO_MELHOR)
    config = inferencia.carregar_configuracao(caminho_yaml)

    with pytest.raises(ValueError) as erro:
        inferencia.inferir(
            modelo,
            adulterados,
            config=config,
            raiz_cache=cache_sintetico.raiz_cache,
            destino=tmp_path / "saida-escape",
            split="validacao",
            limiar=float(ckpt["limiar"]),
            device="cpu",
        )
    assert "escaparia" in str(erro.value)


def test_checkpoint_sem_o_bloco_comparado_falha_citando_o_bloco(treino_minimo):
    """Um checkpoint de outra versão do laço não pode sair como `KeyError` nu.

    `_bloco_comparavel` acessava `configuracao[bloco]` direto: um checkpoint
    gravado antes de o bloco `preprocessamento` existir levantava
    `KeyError: 'preprocessamento'`, que diz o nome da chave e nada sobre a
    causa — justamente a mensagem obscura que `carregar_checkpoint` foi escrita
    para evitar.
    """
    caminho_yaml, _ = treino_minimo
    config = inferencia.carregar_configuracao(caminho_yaml)
    do_checkpoint = inferencia.configuracao_como_dicionario(config)
    for bloco in inferencia.BLOCOS_COMPARADOS:
        incompleta = {
            chave: valor
            for chave, valor in do_checkpoint.items()
            if chave != bloco
        }
        with pytest.raises(ValueError) as erro:
            inferencia.exigir_configuracao_compativel(config, incompleta)
        assert bloco in str(erro.value)
        assert "versão" in str(erro.value)


def test_caminho_do_split_nao_entra_na_comparacao(treino_minimo, tmp_path):
    """`caminho_split_interno` muda QUAIS imagens foram inferidas, não o
    pré-processamento — por isso vai para o `predicoes.json` em vez de barrar a
    execução. É o teste que impede a comparação de virar "bloco inteiro mesmo"."""
    caminho_yaml, diretorio = treino_minimo
    dados = carregar_yaml(caminho_yaml)
    copia = tmp_path / "copia-do-split.csv"
    copia.write_bytes(
        Path(dados["preprocessamento"]["caminho_split_interno"]).read_bytes()
    )
    dados["preprocessamento"]["caminho_split_interno"] = str(copia)
    outro = tmp_path / "outro-split.yaml"
    outro.write_text(
        yaml.safe_dump(dados, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert (
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(outro),
                "--destino",
                str(tmp_path / "saida-3"),
            ]
        )
        == 0
    )


# --- D-22: o teste congelado é inatingível daqui -----------------------------


def test_split_teste_e_inatingivel(treino_minimo, tmp_path):
    """T-03-16: `--split teste` passa por `carregar_split`, que o recusa (D-22)."""
    caminho_yaml, diretorio = treino_minimo
    with pytest.raises(ValueError, match="teste"):
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(caminho_yaml),
                "--split",
                "teste",
                "--destino",
                str(tmp_path / "saida-4"),
            ]
        )


# --- A assimetria da probabilidade (decisão do checkpoint, 2026-11-13) -------


@pytest.mark.parametrize("split", ["treino", "teste", "externo", "validacao "])
def test_probabilidade_so_e_permitida_na_validacao(split):
    """Garantia POR CONSTRUÇÃO: nenhum split além de `validacao` a autoriza.

    O que protege o teste congelado é o arquivo não existir, não a disciplina
    de quem o leria.
    """
    assert inferencia.deve_gravar_probabilidade(split) is False
    assert inferencia.deve_gravar_probabilidade("validacao") is True


def test_nenhum_float32_vai_ao_disco_fora_da_validacao(treino_minimo, tmp_path):
    """Prova no disco, não na função: rodar sobre `treino` não deixa um só
    `.npy` float32 em lugar nenhum do destino."""
    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-treino"
    assert (
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(caminho_yaml),
                "--split",
                "treino",
                "--destino",
                str(destino),
            ]
        )
        == 0
    )
    arquivos = sorted(destino.rglob("*.npy"))
    assert arquivos, "nenhuma predição gravada"
    assert all(np.load(caminho).dtype == np.uint8 for caminho in arquivos)
    assert not list(destino.rglob(f"{inferencia.SUBPASTA_PROBABILIDADE}/*"))

    metadados = json.loads(
        (destino / "predicoes" / "treino" / inferencia.ARQUIVO_METADADOS_PREDICOES)
        .read_text(encoding="utf-8")
    )
    assert metadados["probabilidade_gravada"] is False


def test_validacao_grava_probabilidade_float32(treino_minimo, tmp_path):
    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-val"
    assert (
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(caminho_yaml),
                "--destino",
                str(destino),
            ]
        )
        == 0
    )
    raiz = destino / "predicoes" / "validacao"
    probabilidades = sorted((raiz / inferencia.SUBPASTA_PROBABILIDADE).rglob("*.npy"))
    mascaras = sorted((raiz / inferencia.SUBPASTA_MASCARA).rglob("*.npy"))
    assert len(probabilidades) == len(mascaras) > 0
    for caminho in probabilidades:
        arranjo = np.load(caminho)
        assert arranjo.dtype == np.float32
        assert float(arranjo.min()) >= 0.0 and float(arranjo.max()) <= 1.0

    metadados = json.loads(
        (raiz / inferencia.ARQUIVO_METADADOS_PREDICOES).read_text(encoding="utf-8")
    )
    assert metadados["probabilidade_gravada"] is True


# --- Formato das máscaras e dos dois índices ---------------------------------


def test_mascaras_sao_uint8_binarias_e_o_indice_as_descreve(treino_minimo, tmp_path):
    import csv

    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-formato"
    assert (
        inferencia.principal(
            [
                "--checkpoint",
                str(diretorio / laco.ARQUIVO_MELHOR),
                "--config",
                str(caminho_yaml),
                "--destino",
                str(destino),
            ]
        )
        == 0
    )
    raiz = destino / "predicoes" / "validacao"
    with (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        linhas = list(csv.DictReader(fh))
    assert linhas
    assert tuple(linhas[0]) == inferencia.COLUNAS_PREDICOES
    for linha in linhas:
        mascara = np.load(destino / linha["caminho_predicao"])
        assert mascara.dtype == np.uint8
        assert set(np.unique(mascara)).issubset({0, 1})
        assert int(linha["area_predita_px"]) == int(mascara.sum())
        assert linha["caminho_probabilidade"], "coluna vazia na validação"

    bruto = (raiz / inferencia.ARQUIVO_INDICE_PREDICOES).read_bytes()
    assert b"\r\n" not in bruto


def test_predicoes_json_registra_a_proveniencia(treino_minimo, tmp_path):
    """T-03-17: uma máscara sem proveniência não é citável."""
    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-json"
    inferencia.principal(
        [
            "--checkpoint",
            str(diretorio / laco.ARQUIVO_MELHOR),
            "--config",
            str(caminho_yaml),
            "--destino",
            str(destino),
        ]
    )
    metadados = json.loads(
        (destino / "predicoes" / "validacao" / inferencia.ARQUIVO_METADADOS_PREDICOES)
        .read_text(encoding="utf-8")
    )
    for chave in (
        "limiar",
        "checkpoint",
        "epoca_do_checkpoint",
        "commit_git",
        "versao_torch",
        "split",
        "n_imagens",
        "device",
        "determinismo",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "cublas_workspace_config",
        "caminho_split_interno",
        "probabilidade_gravada",
    ):
        assert chave in metadados, chave
    # A invariante da constante, provada DE FORA: `CHAVES_PREDICOES_JSON` só
    # pode servir de contrato para o exportador do nnU-Net (04-03) se descrever
    # exatamente o que este caminho de escrita grava. Igualdade de LISTA, na
    # ordem — é a ordem que o diff do artefato preserva, e um `set` deixaria
    # passar uma reordenação que sujaria todo diff futuro.
    assert list(metadados) == list(inferencia.CHAVES_PREDICOES_JSON)
    # Estado MEDIDO, não literal: o valor tem de bater com o que o processo
    # realmente tem depois de `fixar_determinismo`. Um `True` constante no
    # artefato passaria mesmo num processo sem determinismo algum.
    assert metadados["determinismo"] is torch.are_deterministic_algorithms_enabled()
    assert metadados["determinismo"] is True
    assert metadados["cudnn_deterministic"] is True
    assert metadados["cudnn_benchmark"] is False
    assert metadados["cublas_workspace_config"] == inferencia.VALOR_CUBLAS
    assert metadados["split"] == "validacao"
    assert metadados["versao_torch"] == str(torch.__version__)


def test_cli_nao_aceita_limiar(treino_minimo):
    """D-44: o limiar é artefato da execução. Aceitá-lo na linha de comando
    permitiria garimpar um número melhor sem que nada registrasse a tentativa."""
    fonte = SCRIPT_INFERENCIA.read_text(encoding="utf-8")
    assert '"--limiar"' not in fonte


# --- Idempotência (T-03-15) --------------------------------------------------


def test_segunda_execucao_sem_forcar_falha(treino_minimo, tmp_path):
    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-idem"
    argumentos = [
        "--checkpoint",
        str(diretorio / laco.ARQUIVO_MELHOR),
        "--config",
        str(caminho_yaml),
        "--destino",
        str(destino),
    ]
    assert inferencia.principal(argumentos) == 0
    indice = destino / "predicoes" / "validacao" / inferencia.ARQUIVO_INDICE_PREDICOES
    with pytest.raises(ValueError, match=str(indice.name)):
        inferencia.principal(argumentos)
    assert inferencia.principal([*argumentos, "--forcar"]) == 0


def test_forcar_remove_as_predicoes_antigas(treino_minimo, tmp_path):
    """WR-07: `--forcar` regravava o índice e deixava os `.npy` da rodada
    anterior que não fossem reescritos.

    O cenário real é reinferir sobre um split menor (ou outro checkpoint): o
    diretório ficava com máscaras de duas rodadas misturadas, e só o CSV sabia
    quais eram da atual. Qualquer consumidor da Phase 5 que varra o diretório
    — como o `_exigir_identicos` deste módulo, com `rglob("*.npy")` — lia a
    mistura.
    """
    caminho_yaml, diretorio = treino_minimo
    destino = tmp_path / "saida-forcar"
    argumentos = [
        "--checkpoint",
        str(diretorio / laco.ARQUIVO_MELHOR),
        "--config",
        str(caminho_yaml),
        "--destino",
        str(destino),
    ]
    assert inferencia.principal(argumentos) == 0
    raiz_split = destino / "predicoes" / "validacao"

    # Uma máscara de uma "rodada anterior", num id que a atual não reescreve.
    intrusa = raiz_split / "mascara" / "Bleeding" / "99999.npy"
    intrusa.parent.mkdir(parents=True, exist_ok=True)
    np.save(intrusa, np.zeros((4, 4), dtype=np.uint8))
    assert intrusa.is_file()

    assert inferencia.principal([*argumentos, "--forcar"]) == 0
    assert not intrusa.exists()

    # E o que sobrou no disco é exatamente o que o índice descreve.
    indice = raiz_split / inferencia.ARQUIVO_INDICE_PREDICOES
    com_indice = {
        caminho
        for linha in csv.DictReader(indice.read_text(encoding="utf-8").splitlines())
        for caminho in (linha["caminho_predicao"], linha["caminho_probabilidade"])
        if caminho
    }
    no_disco = {
        caminho.relative_to(destino).as_posix()
        for caminho in raiz_split.rglob("*.npy")
    }
    assert no_disco == com_indice


# --- Determinismo byte a byte, pelo ponto de entrada real --------------------


def _rodar_script(caminho_yaml, caminho_checkpoint, destino, device) -> None:
    concluido = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_INFERENCIA),
            "--checkpoint",
            str(caminho_checkpoint),
            "--config",
            str(caminho_yaml),
            "--destino",
            str(destino),
            "--device",
            device,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert concluido.returncode == 0, concluido.stderr


def _exigir_identicos(primeiro: Path, segundo: Path) -> int:
    """Identidade BYTE A BYTE, como o nome dos testes e o critério 3 do ROADMAP
    afirmam.

    `np.array_equal` compara valores e ignora dtype e ordem de memória — duas
    coisas que vivem no cabeçalho do `.npy`. Para `uint8` e `float32` o
    resultado costuma ser o mesmo na prática, mas a asserção seria mais fraca
    do que a alegação, e é justamente a alegação que a Phase 5 herda.

    A comparação numérica fica como DIAGNÓSTICO: saber se os bytes diferem por
    valor ou só por cabeçalho é a primeira pergunta de quem for investigar.
    """
    a = sorted(primeiro.rglob("*.npy"))
    b = sorted(segundo.rglob("*.npy"))
    assert a and len(a) == len(b)
    for esquerda, direita in zip(a, b, strict=True):
        assert esquerda.relative_to(primeiro) == direita.relative_to(segundo)
        if esquerda.read_bytes() != direita.read_bytes():
            iguais_por_valor = np.array_equal(np.load(esquerda), np.load(direita))
            raise AssertionError(
                f"{esquerda.name} difere byte a byte entre as duas rodadas; "
                f"iguais por valor: {iguais_por_valor} (se True, a divergência "
                "está no cabeçalho do .npy — dtype ou ordem de memória)"
            )
    return len(a)


@pytest.mark.smoke
def test_inferencia_identica_byte_a_byte_cpu(treino_minimo, tmp_path):
    caminho_yaml, diretorio = treino_minimo
    checkpoint = diretorio / laco.ARQUIVO_MELHOR
    primeiro, segundo = tmp_path / "rodada-a", tmp_path / "rodada-b"
    _rodar_script(caminho_yaml, checkpoint, primeiro, "cpu")
    _rodar_script(caminho_yaml, checkpoint, segundo, "cpu")
    assert _exigir_identicos(primeiro, segundo) > 0


@pytest.mark.gpu
def test_inferencia_identica_byte_a_byte_cuda(treino_minimo, tmp_path):
    caminho_yaml, diretorio = treino_minimo
    checkpoint = diretorio / laco.ARQUIVO_MELHOR
    primeiro, segundo = tmp_path / "cuda-a", tmp_path / "cuda-b"
    _rodar_script(caminho_yaml, checkpoint, primeiro, "cuda")
    _rodar_script(caminho_yaml, checkpoint, segundo, "cuda")
    assert _exigir_identicos(primeiro, segundo) > 0
