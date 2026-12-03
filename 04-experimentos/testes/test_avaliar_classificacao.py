"""Testes da avaliação da Trilha A no teste congelado (`avaliacao.avaliar_classificacao`) — CLS-04.

O que este módulo prova, e por que cada prova é estrutural
-----------------------------------------------------------
O teste congelado é lido UMA vez por modelo, e esta leitura não tem conserto.
Seis propriedades sustentam a promessa, e cada uma tem teste aqui, porque
instrução em README não é guarda:

1. o split vem de `dados_avaliacao.carregar_split_de_avaliacao`, nunca de
   `treinamento.dados` (varredura AST, a recíproca da guarda da D-22);
2. a segunda execução no mesmo destino é barrada por erro, e não existe opção
   que a libere;
3. o limiar vem do checkpoint (D-44) — checkpoint sem limiar é erro;
4. árvore git suja é recusada ANTES de qualquer registro ser lido (D-13);
5. a inferência usa a precisão da calibração do limiar, e `--device`
   divergente é erro;
6. o externo só existe para a binária (D-61), e a tabela dele não é quebrada
   por classe;
7. (Phase 06.1, D-80/D-91/D-92) a leitura é reservada no registro global ANTES
   de `carregar_split_de_avaliacao` (com o CSV do split pedido: o interno para
   `teste`, o `split_externo.csv` para `externo`), e um checkpoint treinado
   noutro split é recusado ANTES da reserva. A trava por diretório só vale para
   o mesmo `--destino`; a do registro vale para o modelo.

Por que os checkpoints daqui não são treinados
----------------------------------------------
A avaliação consome o CONTRATO do checkpoint, não o laço que o produziu. Cada
checkpoint é gravado por `laco_classificacao.salvar_checkpoint`, o mesmo
escritor do treino, sobre uma ResNet-50 de pesos aleatórios: o formato é o
real, e a suíte não paga uma época de treino por teste. O cache é o sintético
da Trilha A; um CSV-cópia remarca as seis linhas de validação como `teste` e
outro, irmão, como `externo`.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from avaliacao import avaliar_classificacao as modulo
from avaliacao import registro_leituras
from avaliacao.bootstrap import N_REAMOSTRAGENS, NIVEL_CONFIANCA
from avaliacao.registro_leituras import CheckpointDeOutroSplit, LeituraJaRegistrada
from testes.test_modelo_classificacao import gravar_yaml_classificacao
from treinamento.configuracao import carregar_configuracao
from treinamento.conjunto_dados import rotulos_da_tarefa  # noqa: F401  (contrato documentado)
from treinamento.laco_classificacao import salvar_checkpoint
from treinamento.metricas_classificacao import auc_ovr_macro
from treinamento.modelo_classificacao import construir_resnet50

SCRIPT = Path(modulo.__file__).resolve()
REPAMOSTRAGENS_DE_TESTE = 30
IDS_DE_VALIDACAO = ("91007", "91008", "91009", "91010", "91011", "91012")
NOMES = {
    "binaria": ("Normal", "AVC"),
    "ternaria": ("Normal", "Ischemia", "Bleeding"),
    "subtipo": ("Ischemia", "Bleeding"),
}
N_CLASSES = {"binaria": 2, "ternaria": 3, "subtipo": 2}


def _csv_remarcado(origem: Path, destino: Path, novo_split: str) -> None:
    """Cópia do split com as linhas de validação do cache sintético remarcadas."""
    with origem.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        colunas = list(leitor.fieldnames or [])
        linhas = list(leitor)
    remarcadas = [l for l in linhas if l["id"] in IDS_DE_VALIDACAO]
    assert len(remarcadas) == len(IDS_DE_VALIDACAO)
    for linha in remarcadas:
        linha["split"] = novo_split
    with destino.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(remarcadas)


class Cenario:
    """Config, cache e repositório git prontos; checkpoints sob demanda."""

    def __init__(self, tmp_path, cache, repositorio):
        self.tmp_path = tmp_path
        self.cache = cache
        self.repositorio = repositorio
        pasta = tmp_path / "splits"
        pasta.mkdir()
        self.csv_interno = pasta / "split_interno.csv"
        self.csv_externo = pasta / "split_externo.csv"
        _csv_remarcado(cache.caminho_csv, self.csv_interno, "teste")
        _csv_remarcado(cache.caminho_csv, self.csv_externo, "externo")
        # Registro global só deste teste: nunca o `tcc-runs` real.
        self.raiz_registro = tmp_path / "registro-leituras"

    def config(self, tarefa: str, *, csv_interno: Path | None = None):
        yaml = gravar_yaml_classificacao(self.tmp_path, tarefa, N_CLASSES[tarefa])
        overrides = [
            f"saida.raiz={self.cache.raiz_saida}",
            f"preprocessamento.versao_cache={self.cache.versao}",
            f"preprocessamento.caminho_split_interno={csv_interno or self.csv_interno}",
            "treino.device=cpu",
            "treino.usar_amp=false",
            "treino.n_workers=0",
            "treino.batch_size=3",
        ]
        return carregar_configuracao(str(yaml), overrides)

    def checkpoint(self, tarefa: str, *, limiar="padrao", extras="cpu", config=None) -> Path:
        """Checkpoint no formato real do laço. `extras="cpu"` grava a precisão da calibração."""
        config = config or self.config(tarefa)
        torch.manual_seed(0)
        modelo = construir_resnet50(N_CLASSES[tarefa], None)
        if limiar == "padrao":
            limiar = None if N_CLASSES[tarefa] == 3 else 0.4
        destino = self.tmp_path / f"melhor-{tarefa}.pth"
        extras_gravados = (
            {"split_calibracao": "validacao", "amp_calibracao": False, "device_calibracao": "cpu"}
            if extras == "cpu"
            else None
        )
        salvar_checkpoint(
            destino, modelo=modelo, config=config, nomes_classes=NOMES[tarefa], epoca=3,
            melhor_auc=0.9, limiar=limiar, commit_git="abc1234",
            nome_execucao=f"resnet50-{tarefa}-x", extras=extras_gravados,
        )
        return destino

    def avaliar(self, tarefa: str, *, split="teste", destino=None, **kwargs):
        config = kwargs.pop("config", None) or self.config(tarefa)
        ckpt = kwargs.pop("ckpt", None) or self.checkpoint(tarefa, config=config)
        kwargs.setdefault("raiz_registro", self.raiz_registro)
        return modulo.avaliar(
            ckpt, config, split=split, destino=destino or self.tmp_path / "avaliado",
            repositorio=self.repositorio, n_reamostragens=REPAMOSTRAGENS_DE_TESTE, **kwargs,
        )

    def reservas(self) -> list[tuple[str, dict]]:
        return registro_leituras.listar_reservas(self.raiz_registro)


@pytest.fixture
def cenario(cache_sintetico_classificacao, repositorio_git, tmp_path):
    return Cenario(tmp_path, cache_sintetico_classificacao, repositorio_git)


def _resultados(raiz_predicoes: Path) -> dict:
    caminho = raiz_predicoes.parent.parent / "resultados" / raiz_predicoes.name / "resultados.json"
    return json.loads(caminho.read_text(encoding="utf-8"))


def _nomes_chamados(caminho: Path) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
        if isinstance(no, ast.Call):
            if isinstance(no.func, ast.Name):
                nomes.add(no.func.id)
            elif isinstance(no.func, ast.Attribute):
                nomes.add(no.func.attr)
    return nomes


def _espiar_ordem(monkeypatch) -> list[str]:
    """Ordem real entre a reserva e a leitura do teste (espiões que CHAMAM o original)."""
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


def _nomes_definidos(caminho: Path) -> set[str]:
    return {
        no.name
        for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8")))
        if isinstance(no, (ast.FunctionDef, ast.ClassDef))
    }


# --- D-22, no sentido avaliacao -> treinamento ---------------------------------


def test_split_vem_de_dados_avaliacao():
    """O único caminho ao teste é o de `avaliacao/`; nenhum outro é conhecido."""
    chamados = _nomes_chamados(SCRIPT)
    assert "carregar_split_de_avaliacao" in chamados
    assert "carregar_split" not in chamados
    assert "ler_registros" not in chamados
    importados = {
        alias.name
        for no in ast.walk(ast.parse(SCRIPT.read_text(encoding="utf-8")))
        if isinstance(no, ast.ImportFrom)
        for alias in no.names
    }
    assert "carregar_split" not in importados
    assert "ler_registros" not in importados


def test_metricas_e_bootstrap_sao_importados_nao_reimplementados():
    definidos = _nomes_definidos(SCRIPT)
    assert not {"sensibilidade", "especificidade", "auc_binaria", "auc_ovr_macro", "ic_de_metrica"} & definidos
    assert "ic_de_metrica" in _nomes_chamados(SCRIPT)
    # As constantes do bootstrap vêm importadas: a Trilha A não pode divergir da B.
    assert modulo.N_REAMOSTRAGENS == N_REAMOSTRAGENS
    atribuidos = {
        alvo.id
        for no in ast.walk(ast.parse(SCRIPT.read_text(encoding="utf-8")))
        if isinstance(no, ast.Assign)
        for alvo in no.targets
        if isinstance(alvo, ast.Name)
    }
    assert not {"N_REAMOSTRAGENS", "NIVEL_CONFIANCA", "METODO"} & atribuidos


def test_nao_existe_forcar_nem_limiar_nem_tarefa():
    parser = modulo.construir_parser()
    for flag in ("--forcar", "--limiar", "--tarefa"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--checkpoint", "x.pth", "--config", "x.yaml", flag, "1"])
    opcoes = parser.parse_args(["--checkpoint", "x.pth", "--config", "x.yaml"])
    assert opcoes.split == "teste"


def test_split_de_treino_ou_validacao_e_recusado():
    for split in ("treino", "validacao"):
        with pytest.raises(ValueError, match="teste"):
            modulo.exigir_split_da_cli(split)
    with pytest.raises(SystemExit):
        modulo.construir_parser().parse_args(
            ["--checkpoint", "x.pth", "--config", "x.yaml", "--split", "validacao"]
        )


# --- trava de segunda execução --------------------------------------------------


def test_segunda_execucao_e_barrada(cenario, monkeypatch):
    cenario.avaliar("binaria")
    leituras: list[str] = []
    original = modulo.carregar_split_de_avaliacao
    monkeypatch.setattr(
        modulo, "carregar_split_de_avaliacao",
        lambda *a, **k: leituras.append("lido") or original(*a, **k),
    )
    with pytest.raises(ValueError, match="já foi avaliado"):
        cenario.avaliar("binaria")
    assert leituras == [], "a segunda tentativa leu o teste antes de ser barrada"


def test_falha_apos_a_leitura_deixa_o_destino_e_barra_a_repeticao(cenario, monkeypatch):
    """O diretório nasce antes da leitura: uma falha no meio não vira segunda leitura."""
    def falha(*args, **kwargs):
        raise RuntimeError("falha simulada depois de iniciar a leitura")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", falha)
    with pytest.raises(RuntimeError, match="simulada"):
        cenario.avaliar("binaria")
    assert (cenario.tmp_path / "avaliado" / "predicoes" / "teste").is_dir()
    monkeypatch.undo()
    with pytest.raises(ValueError, match="já foi avaliado"):
        cenario.avaliar("binaria")


# --- limiar e coerência com o checkpoint ------------------------------------------


def test_limiar_vem_do_checkpoint(cenario):
    ckpt = cenario.checkpoint("binaria", limiar=None)
    with pytest.raises(ValueError, match="limiar"):
        cenario.avaliar("binaria", ckpt=ckpt)
    assert not (cenario.tmp_path / "avaliado").exists()


def test_limiar_do_checkpoint_chega_ao_artefato(cenario):
    raiz = cenario.avaliar("binaria")
    meta = json.loads((raiz / "predicoes.json").read_text(encoding="utf-8"))
    assert meta["limiar"] == pytest.approx(0.4)
    assert meta["regra_de_decisao"] == "limiar_na_positiva"
    assert _resultados(raiz)["limiar"] == pytest.approx(0.4)


def test_config_de_outra_tarefa_e_recusada(cenario):
    ckpt = cenario.checkpoint("binaria")
    with pytest.raises(ValueError, match="tarefa"):
        cenario.avaliar("subtipo", ckpt=ckpt)


def test_checkpoint_ausente_e_recusado(cenario):
    with pytest.raises(FileNotFoundError):
        cenario.avaliar("binaria", ckpt=cenario.tmp_path / "nao-existe.pth")


# --- logits ------------------------------------------------------------------------


def test_logits_sao_gravados(cenario):
    raiz = cenario.avaliar("ternaria")
    with (raiz / "predicoes.csv").open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    colunas = list(linhas[0])
    assert {"logit_0", "logit_1", "logit_2"} <= set(colunas)
    assert not {"predito", "classe_predita"} & set(colunas), "só a classe predita não basta"
    assert len(linhas) == len(IDS_DE_VALIDACAO)
    _l, rotulos, logits, meta = modulo.ler_predicoes(raiz)
    assert logits.shape == (len(IDS_DE_VALIDACAO), 3) and logits.dtype == np.float32
    assert meta["logits_gravados"] is True
    probabilidades = torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float64)
    assert np.allclose(probabilidades.sum(axis=1), 1.0, atol=1e-6)
    # A AUC one-vs-rest roda sobre o softmax dos logits gravados (não levanta).
    assert 0.0 <= auc_ovr_macro(rotulos, probabilidades) <= 1.0


def test_logit_volta_bit_a_bit_do_csv(cenario):
    """O CSV grava `repr` do float: o float32 volta exato, e o IC é refazível."""
    raiz = cenario.avaliar("binaria")
    _l, _r, logits, _m = modulo.ler_predicoes(raiz)
    texto = [repr(float(v)) for v in logits.ravel()]
    assert np.array([float(t) for t in texto], dtype=np.float32).tobytes() == logits.tobytes()


# --- tabelas -----------------------------------------------------------------------


def test_ternaria_reporta_tres_linhas_mais_macro(cenario):
    raiz = cenario.avaliar("ternaria")
    resultado = _resultados(raiz)
    nomes = [linha["nome"] for linha in resultado["linhas"]]
    assert nomes == ["Normal", "Ischemia", "Bleeding", modulo.NOME_DA_LINHA_MACRO]
    assert "OvR" in modulo.NOME_DA_LINHA_MACRO
    assert resultado["esquema_multiclasse"] == "OvR"
    assert resultado["limiar"] is None and resultado["regra_de_decisao"] == "argmax"
    for linha in resultado["linhas"]:
        assert set(linha["metricas"]) == {"sensibilidade", "especificidade", "auc"}
    tabela = (raiz.parent.parent / "resultados" / "teste" / "TABELA.md").read_text(encoding="utf-8")
    assert "Ischemia" in tabela and "OvR" in tabela and "weighted" in tabela
    # `weighted` só aparece para dizer que NÃO é reportado.
    assert "sem `weighted`" in tabela


def test_binaria_e_subtipo_reportam_uma_linha_global(cenario):
    for tarefa in ("binaria", "subtipo"):
        resultado = _resultados(cenario.avaliar(tarefa, destino=cenario.tmp_path / f"saida-{tarefa}"))
        assert [l["nome"] for l in resultado["linhas"]] == ["global"]
        assert set(resultado["linhas"][0]["metricas"]) == {"sensibilidade", "especificidade", "auc"}


def test_subtipo_declara_bleeding_como_positiva(cenario):
    raiz = cenario.avaliar("subtipo")
    tabela = (raiz.parent.parent / "resultados" / "teste" / "TABELA.md").read_text(encoding="utf-8")
    assert "Bleeding = 1" in tabela
    assert "isquemia vs. hemorragia" in tabela


def test_todas_as_metricas_tem_ic(cenario):
    for tarefa in ("binaria", "ternaria", "subtipo"):
        resultado = _resultados(cenario.avaliar(tarefa, destino=cenario.tmp_path / f"s-{tarefa}"))
        celulas = [m for l in resultado["linhas"] for m in l["metricas"].values()]
        celulas += list(resultado["acuracia"].values())
        assert celulas, tarefa
        for celula in celulas:
            assert {"valor", "inferior", "superior"} <= set(celula), (tarefa, celula)
            assert celula["inferior"] <= celula["superior"]
            assert celula["n_descartes"] == 0, "estratificação evita réplica sem classe"
        assert resultado["bootstrap"]["n_reamostragens"] == REPAMOSTRAGENS_DE_TESTE
        assert resultado["bootstrap"]["nivel_confianca"] == NIVEL_CONFIANCA
        assert resultado["bootstrap"]["unidade_de_reamostragem"] == "imagem"


def test_acuracia_nomeia_a_regra(cenario):
    binaria = _resultados(cenario.avaliar("binaria"))
    assert list(binaria["acuracia"]) == ["acuracia_no_limiar_0.40"]
    ternaria = _resultados(cenario.avaliar("ternaria", destino=cenario.tmp_path / "t"))
    assert list(ternaria["acuracia"]) == ["acuracia_argmax"]
    for resultado in (binaria, ternaria):
        assert "acuracia" not in {m for l in resultado["linhas"] for m in l["metricas"]}
        assert "acuracia" not in resultado["acuracia"]
    assert modulo.nome_da_acuracia(0.14) == "acuracia_no_limiar_0.14"
    assert modulo.nome_da_acuracia(None) == "acuracia_argmax"


def test_calculo_conhecido_de_sensibilidade_e_especificidade():
    """10 negativos (8 TN, 2 FP) e 10 positivos (7 TP, 3 FN) no limiar 0,5."""
    rotulos = np.array([0] * 10 + [1] * 10)
    logits = np.zeros((20, 2), dtype=np.float32)
    logits[:8, 0] = 2.0  # TN
    logits[8:10, 1] = 2.0  # FP
    logits[10:17, 1] = 2.0  # TP
    logits[17:, 0] = 2.0  # FN
    resultado = modulo.calcular_resultados(
        rotulos, logits, nomes_classes=("Normal", "AVC"), limiar=0.5, n_reamostragens=200
    )
    metricas = resultado["linhas"][0]["metricas"]
    assert metricas["sensibilidade"]["valor"] == pytest.approx(0.7)
    assert metricas["especificidade"]["valor"] == pytest.approx(0.8)
    assert metricas["sensibilidade"]["inferior"] <= 0.7 <= metricas["sensibilidade"]["superior"]
    assert resultado["acuracia"]["acuracia_no_limiar_0.50"]["valor"] == pytest.approx(0.75)
    assert resultado["matriz_de_confusao"] == [[8, 2], [3, 7]]


def test_logits_de_forma_errada_levantam():
    with pytest.raises(ValueError, match="forma"):
        modulo.calcular_resultados(
            [0, 1], np.zeros((2, 3)), nomes_classes=("a", "b"), limiar=0.5
        )


# --- externo (D-61) ---------------------------------------------------------------


def test_externo_so_na_binaria(cenario):
    for tarefa in ("ternaria", "subtipo"):
        with pytest.raises(ValueError, match="externo"):
            cenario.avaliar(tarefa, split="externo", destino=cenario.tmp_path / f"e-{tarefa}")
    assert not list(cenario.tmp_path.glob("e-*"))

    raiz = cenario.avaliar("binaria", split="externo", destino=cenario.tmp_path / "e-binaria")
    resultado = _resultados(raiz)
    assert resultado["identificacao"]["split"] == "externo"
    # Nunca quebrada por classe: uma única linha, sem coluna de classe no CSV.
    assert [l["nome"] for l in resultado["linhas"]] == ["global"]
    caminho_csv = raiz.parent.parent / "resultados" / "externo" / "resultados.csv"
    with caminho_csv.open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        assert "classe" not in leitor.fieldnames
        assert {linha["linha"] for linha in leitor} == {"global"}
    tabela = (raiz.parent.parent / "resultados" / "externo" / "TABELA.md").read_text(encoding="utf-8")
    assert "sem quebra por classe" in tabela and "D-61" in tabela


def test_externo_le_o_csv_irmao_do_interno(cenario):
    config = cenario.config("binaria")
    caminho = modulo.caminho_do_split(config, "externo", cenario.repositorio)
    assert caminho == cenario.csv_interno.with_name("split_externo.csv")
    assert modulo.caminho_do_split(config, "teste", cenario.repositorio) == cenario.csv_interno


# --- D-13: árvore limpa -----------------------------------------------------------


def test_arvore_suja_e_recusada(cenario, monkeypatch):
    """Árvore suja para a execução ANTES de qualquer registro do teste ser lido."""
    (cenario.repositorio / "nao_rastreado.py").write_text("x = 1\n", encoding="utf-8")
    ordem = _espiar_ordem(monkeypatch)
    config = cenario.config("binaria")
    with pytest.raises(RuntimeError) as erro:
        modulo.avaliar(
            cenario.tmp_path / "inexistente.pth", config,
            destino=cenario.tmp_path / "saida-suja", repositorio=cenario.repositorio,
            raiz_registro=cenario.raiz_registro,
        )
    assert "nao_rastreado.py" in str(erro.value)
    assert ordem == []
    assert not (cenario.tmp_path / "saida-suja").exists()
    assert cenario.reservas() == []


def test_proveniencia_registra_arvore_limpa_e_commit(cenario):
    raiz = cenario.avaliar("binaria")
    meta = json.loads((raiz / "predicoes.json").read_text(encoding="utf-8"))
    assert meta["arvore_suja_avaliacao"] is False
    assert len(meta["commit_git_avaliacao"]) >= 7
    assert meta["commit_git_treino"] == "abc1234"
    assert meta["checkpoint_sha256"] and meta["sha256_split"]
    assert _resultados(raiz)["proveniencia_das_metricas"]["arvore_suja"] is False


# --- precisão da calibração (T-06-16) ---------------------------------------------


def test_precisao_igual_a_da_calibracao(cenario):
    # Checkpoint novo: a precisão sai de `device_calibracao`/`amp_calibracao`.
    raiz = cenario.avaliar("binaria")
    meta = json.loads((raiz / "predicoes.json").read_text(encoding="utf-8"))
    assert (meta["device"], meta["amp"], meta["origem_da_precisao"]) == ("cpu", False, "checkpoint")
    assert (meta["device_calibracao"], meta["amp_calibracao"]) == ("cpu", False)
    assert "device `cpu`" in (
        raiz.parent.parent / "resultados" / "teste" / "TABELA.md"
    ).read_text(encoding="utf-8")


def test_checkpoint_anterior_usa_a_configuracao_gravada(cenario):
    # Execuções de 18-19/11: sem `amp_calibracao`; vale `treino.usar_amp`/`device`.
    ckpt = cenario.checkpoint("binaria", extras=None)
    raiz = cenario.avaliar("binaria", ckpt=ckpt)
    meta = json.loads((raiz / "predicoes.json").read_text(encoding="utf-8"))
    assert (meta["device"], meta["amp"]) == ("cpu", False)
    assert meta["origem_da_precisao"] == "configuracao_gravada"
    assert meta["device_calibracao"] is None


def test_precisao_da_configuracao_gravada_em_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ckpt = {"configuracao": {"treino": {"device": "cuda", "usar_amp": True}}}
    precisao = modulo.resolver_precisao(ckpt, None)
    assert (precisao.device, precisao.amp, precisao.origem) == ("cuda", True, "configuracao_gravada")
    # AMP só vale em cuda: `usar_amp` em cpu é efetivamente desligado.
    ckpt_cpu = {"configuracao": {"treino": {"device": "cpu", "usar_amp": True}}}
    assert modulo.resolver_precisao(ckpt_cpu, None).amp is False
    # O checkpoint novo manda sobre a configuração.
    ckpt_novo = {
        "device_calibracao": "cuda", "amp_calibracao": False,
        "configuracao": {"treino": {"device": "cpu", "usar_amp": True}},
    }
    precisao = modulo.resolver_precisao(ckpt_novo, "cuda:0")
    assert (precisao.device, precisao.amp, precisao.origem) == ("cuda", False, "checkpoint")


def test_device_diferente_do_da_calibracao_e_recusado(cenario):
    with pytest.raises(ValueError, match="calibra"):
        cenario.avaliar("binaria", device="cuda")
    assert not (cenario.tmp_path / "avaliado").exists()


def test_calibracao_em_cuda_sem_cuda_e_recusada(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ckpt = {"device_calibracao": "cuda", "amp_calibracao": True, "configuracao": {}}
    with pytest.raises(ValueError, match="CUDA"):
        modulo.resolver_precisao(ckpt, None)


def test_checkpoint_sem_precisao_alguma_e_recusado():
    with pytest.raises(ValueError, match="precisão"):
        modulo.resolver_precisao({"configuracao": {"treino": {}}}, None)


# --- --so-metricas: refazer tabelas sem ler o teste ---------------------------------


def test_so_metricas_nao_le_o_teste_nem_sobrescreve(cenario, monkeypatch, capsys):
    raiz = cenario.avaliar("binaria")
    resultados = raiz.parent.parent / "resultados" / "teste"
    with pytest.raises(ValueError, match="não sobrescreve"):
        modulo.principal(
            ["--checkpoint", str(cenario.tmp_path / "melhor-binaria.pth"), "--config", "x.yaml",
             "--destino", str(cenario.tmp_path / "avaliado"), "--so-metricas"]
        )
    antigo = (resultados / "resultados.json").read_text(encoding="utf-8")
    for arquivo in resultados.iterdir():
        arquivo.unlink()
    resultados.rmdir()

    def proibido(*args, **kwargs):
        raise AssertionError("--so-metricas leu o split de avaliação")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", proibido)
    codigo = modulo.principal(
        ["--checkpoint", str(cenario.tmp_path / "melhor-binaria.pth"), "--config", "x.yaml",
         "--destino", str(cenario.tmp_path / "avaliado"), "--so-metricas"]
    )
    assert codigo == 0
    novo = json.loads((resultados / "resultados.json").read_text(encoding="utf-8"))
    anterior = json.loads(antigo)
    assert novo["linhas"] == anterior["linhas"] and novo["acuracia"] == anterior["acuracia"]
    assert "Trilha A" in capsys.readouterr().out


# --- Phase 06.1: registro global e guarda de split (D-80, D-91, D-92) ----------------


def test_classificacao_reserva_antes_de_ler(cenario, monkeypatch):
    """A reserva vem ANTES da leitura do teste: etapa `inferencia+avaliacao`, CSV interno."""
    ordem = _espiar_ordem(monkeypatch)
    ckpt = cenario.checkpoint("binaria")
    cenario.avaliar("binaria", ckpt=ckpt)

    assert ordem == ["reserva", "leitura"]
    assert len(cenario.reservas()) == 1
    corpo = cenario.reservas()[0][1]
    assert corpo["etapa"] == "inferencia+avaliacao"
    assert corpo["split"] == "teste"
    assert corpo["origem"] == registro_leituras.ORIGEM_CLI
    assert corpo["sha256_split"] == registro_leituras.sha256_de_arquivo(cenario.csv_interno)
    assert corpo["sha256_checkpoint"] == registro_leituras.sha256_de_arquivo(ckpt)
    assert corpo["caminho_split"] == cenario.csv_interno.as_posix()
    assert corpo["destino"] == str((cenario.tmp_path / "avaliado").resolve())
    assert corpo["tarefa"] == "binaria"
    assert corpo["commit"]


def test_classificacao_externo_reserva_o_csv_externo(cenario, monkeypatch):
    """No externo a chave é a do `split_externo.csv`, e o split registrado é `externo`:
    ler o externo não gasta a leitura do teste, e vice-versa."""
    ordem = _espiar_ordem(monkeypatch)
    ckpt = cenario.checkpoint("binaria")
    cenario.avaliar("binaria", split="externo", destino=cenario.tmp_path / "e-binaria", ckpt=ckpt)

    assert ordem == ["reserva", "leitura"]
    corpo = cenario.reservas()[0][1]
    assert corpo["split"] == "externo"
    assert corpo["etapa"] == "inferencia+avaliacao"
    assert corpo["sha256_split"] == registro_leituras.sha256_de_arquivo(cenario.csv_externo)
    assert corpo["caminho_split"] == cenario.csv_externo.as_posix()

    # O mesmo checkpoint ainda lê o teste: é outra chave.
    cenario.avaliar("binaria", split="teste", destino=cenario.tmp_path / "t-binaria", ckpt=ckpt)
    assert {c["split"] for _, c in cenario.reservas()} == {"teste", "externo"}


def test_classificacao_segunda_leitura_outro_destino_recusada(cenario, monkeypatch):
    """O furo WR-01 na Trilha A: outro `--destino` não reabre a leitura do teste."""
    ckpt = cenario.checkpoint("binaria")
    cenario.avaliar("binaria", ckpt=ckpt)
    antes = cenario.reservas()

    ordem = _espiar_ordem(monkeypatch)
    segundo = cenario.tmp_path / "avaliado-dois"
    with pytest.raises(LeituraJaRegistrada):
        cenario.avaliar("binaria", ckpt=ckpt, destino=segundo)
    # A reserva foi TENTADA e recusada pelo registro; o teste não foi lido.
    assert ordem == ["reserva"]
    assert not segundo.exists()
    assert cenario.reservas() == antes


def test_classificacao_checkpoint_de_outro_split_recusado(cenario, monkeypatch):
    """D-92: checkpoint treinado no split A não lê o teste do split B.

    `exigir_pre_processamento_compativel` ignora o caminho do split de propósito
    (conjunto `fora`), então só a guarda do registro pega este caso.
    """
    outro = cenario.tmp_path / "outro-split" / "split_interno.csv"
    outro.parent.mkdir()
    outro.write_bytes(cenario.csv_interno.read_bytes())
    ckpt = cenario.checkpoint("binaria", config=cenario.config("binaria", csv_interno=outro))

    ordem = _espiar_ordem(monkeypatch)
    with pytest.raises(CheckpointDeOutroSplit):
        cenario.avaliar("binaria", ckpt=ckpt)
    assert ordem == []
    assert cenario.reservas() == []
    assert not (cenario.tmp_path / "avaliado").exists()


def test_classificacao_checkpoint_sem_split_gravado_e_recusado(cenario, monkeypatch):
    """Falha fechada: um checkpoint que não grava o split de treino não prova nada."""
    ckpt = cenario.checkpoint("binaria")
    conteudo = torch.load(ckpt, weights_only=True, map_location="cpu")
    del conteudo["configuracao"]["preprocessamento"]["caminho_split_interno"]
    torch.save(conteudo, ckpt)

    ordem = _espiar_ordem(monkeypatch)
    with pytest.raises(ValueError, match="caminho_split_interno"):
        cenario.avaliar("binaria", ckpt=ckpt)
    assert ordem == []
    assert cenario.reservas() == []


def test_principal_liga_o_registro_a_raiz_de_saida(cenario, monkeypatch):
    """Fiação do `principal`: o registro mora em `<raiz_saida>/registro-leituras`.

    `avaliar` é trocada por um dublê que só captura os argumentos.
    """
    config = cenario.config("binaria")
    capturado: dict = {}

    def dubla(caminho_checkpoint, config_recebida, **nomeados):
        capturado.update(nomeados)
        capturado["config"] = config_recebida
        raise RuntimeError("dublê: não segue adiante")

    monkeypatch.setattr(modulo, "avaliar", dubla)
    monkeypatch.setattr(
        modulo, "carregar_configuracao", lambda caminho, overrides: config
    )
    with pytest.raises(RuntimeError, match="dublê"):
        modulo.principal(["--checkpoint", "x.pth", "--config", "x.yaml"])
    assert capturado["raiz_registro"] == registro_leituras.raiz_do_registro(
        cenario.cache.raiz_saida.resolve()
    )


def test_quatro_clis_chamam_reserva_e_leitura():
    """T-06.1-12, por construção: cada porta de leitura do teste/externo reserva ANTES de
    ler, e nenhuma conhece outro caminho ao split que o de avaliação.

    Varredura AST nas quatro CLIs. A ORDEM real é provada pelos espiões de cada
    arquivo de teste; aqui se prova que nenhuma CLI deixou de ter a reserva, a
    guarda do D-92 e o carregador autorizado, nem usa o `carregar_split` de treino.
    """
    pasta = SCRIPT.parent
    guardas = {
        "inferir_teste.py": "exigir_checkpoint_treinado_neste_split",
        "converter_teste_nnunet.py": "exigir_checkpoint_do_dataset",
        "avaliar.py": "exigir_checkpoint_treinado_neste_split",
        "avaliar_classificacao.py": "exigir_checkpoint_treinado_neste_split",
    }
    for nome, guarda in guardas.items():
        chamados = _nomes_chamados(pasta / nome)
        assert "reservar_leitura" in chamados, nome
        assert "carregar_split_de_avaliacao" in chamados, nome
        assert guarda in chamados, (nome, guarda)
        assert "carregar_split" not in chamados, nome
        assert "ler_registros" not in chamados, nome


def test_nenhuma_cli_de_avaliacao_define_configuracao_padrao():
    """D-92: `unet-base.yaml` (v1) como padrão silencioso lia o teste v1 ao esquecer o `--config`."""
    for caminho in sorted(SCRIPT.parent.glob("*.py")):
        atribuidos = {
            alvo.id
            for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8")))
            if isinstance(no, ast.Assign)
            for alvo in no.targets
            if isinstance(alvo, ast.Name)
        }
        assert "CONFIGURACAO_PADRAO" not in atribuidos, caminho.name


# --- Phase 06.1-13: IC por pseudo-paciente como sensibilidade (D-79) -----------------

CHAVE = "sensibilidade_por_pseudo_paciente"

# (grupo, id) -> (pseudo_paciente, classe_do_grupo) das seis imagens do cenário.
PSEUDOS_DO_TESTE = {
    ("Normal", "91007"): ("pp1", "Normal"),
    ("Normal", "91008"): ("pp1", "Normal"),
    ("Ischemia", "91009"): ("pp2", "Ischemia"),
    ("Ischemia", "91010"): ("pp3", "Ischemia"),
    ("Bleeding", "91011"): ("pp4", "Bleeding"),
    ("Bleeding", "91012"): ("pp4", "Bleeding"),
}
# No externo os grupos são outros (pe*) e a classe do grupo é a do externo (D-61).
PSEUDOS_DO_EXTERNO = {
    ("Normal", "91007"): ("pe1", "externo_negativo"),
    ("Normal", "91008"): ("pe2", "externo_negativo"),
    ("Ischemia", "91009"): ("pe3", "externo_positivo"),
    ("Ischemia", "91010"): ("pe3", "externo_positivo"),
    ("Bleeding", "91011"): ("pe4", "externo_positivo"),
    ("Bleeding", "91012"): ("pe5", "externo_positivo"),
}


def _escrever_pseudo_pacientes(caminho: Path, *, sem: tuple[tuple[str, str], ...] = ()) -> Path:
    colunas = (
        "id", "grupo", "pseudo_paciente", "classe_do_grupo", "tercil_do_grupo",
        "estrato_do_grupo", "tamanho_do_grupo", "assinatura", "split",
    )
    linhas = [
        {
            "id": id_, "grupo": grupo, "pseudo_paciente": pseudo, "classe_do_grupo": classe,
            "tercil_do_grupo": "1", "estrato_do_grupo": f"{classe}_t1", "tamanho_do_grupo": "1",
            "assinatura": "x", "split": split,
        }
        for split, mapa in (("teste", PSEUDOS_DO_TESTE), ("externo", PSEUDOS_DO_EXTERNO))
        for (grupo, id_), (pseudo, classe) in mapa.items()
        if (grupo, id_) not in sem
    ]
    with caminho.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)
    return caminho


def _sintetico_com_grupos():
    """12 imagens, 8 pseudo-pacientes; a classe do grupo NÃO é o rótulo da imagem."""
    gerador = np.random.default_rng(7)
    rotulos = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    logits = gerador.normal(size=(12, 2)).astype(np.float32)
    logits[:, 1] += rotulos * 1.5
    grupos = ["g0", "g0", "g1", "g2", "g3", "g3", "g4", "g5", "g5", "g6", "g7", "g7"]
    classes = ["Normal"] * 6 + ["Ischemia", "Ischemia", "Ischemia", "Bleeding", "Bleeding", "Bleeding"]
    return rotulos, logits, grupos, classes


def test_classificacao_sem_pseudo_pacientes_inalterada(cenario):
    """Sem o argumento: nenhuma chave, nenhuma coluna e nenhuma seção de tabela novas."""
    raiz = cenario.avaliar("binaria")
    resultado = _resultados(raiz)
    pasta = raiz.parent.parent / "resultados" / "teste"
    assert CHAVE not in resultado and "proveniencia_pseudo_pacientes" not in resultado
    assert "n_grupos" not in json.dumps(resultado)
    with (pasta / "resultados.csv").open(encoding="utf-8", newline="") as fh:
        assert tuple(csv.DictReader(fh).fieldnames) == modulo.COLUNAS_RESULTADOS_CSV
    tabela = (pasta / "TABELA.md").read_text(encoding="utf-8")
    assert "pseudo" not in tabela

    rotulos, logits, _grupos, _classes = _sintetico_com_grupos()
    direto = modulo.calcular_resultados(
        rotulos, logits, nomes_classes=NOMES["binaria"], limiar=0.4, n_reamostragens=30
    )
    assert CHAVE not in direto


def test_classificacao_bloco_por_grupo(cenario, tmp_path):
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    sem = _resultados(cenario.avaliar("binaria", destino=tmp_path / "sem", raiz_registro=tmp_path / "reg-sem"))
    raiz = cenario.avaliar(
        "binaria", destino=tmp_path / "com", raiz_registro=tmp_path / "reg-com",
        caminho_pseudo_pacientes=csv_pseudo,
    )
    com = _resultados(raiz)

    # O bloco principal (IC por imagem) é o mesmo com e sem o argumento (T-06.1-47).
    assert com["linhas"] == sem["linhas"] and com["acuracia"] == sem["acuracia"]
    assert com["bootstrap"] == sem["bootstrap"]

    bloco = com[CHAVE]
    assert bloco["unidade_de_reamostragem"] == "pseudo_paciente"
    assert bloco["estratificado_por"] == "classe_do_grupo"
    assert "D-79" in bloco["nota"] and "D-67" in bloco["nota"]
    assert bloco["n_grupos"] == 4
    assert [l["nome"] for l in bloco["linhas"]] == ["global"]
    for metrica, celula in bloco["linhas"][0]["metricas"].items():
        assert celula["n_grupos"] == 4, metrica
        # A estimativa pontual é a mesma; só o IC muda.
        assert celula["valor"] == com["linhas"][0]["metricas"][metrica]["valor"]
        assert celula["inferior"] <= celula["superior"]
    for nome, celula in bloco["acuracia"].items():
        assert celula["valor"] == com["acuracia"][nome]["valor"]
    assert com["proveniencia_pseudo_pacientes"]["split"] == "teste"
    assert len(com["proveniencia_pseudo_pacientes"]["sha256"]) == 64


def test_classificacao_ic_por_grupo_bate_com_o_bootstrap_direto():
    """Mesma função de bootstrap, estrato = classe do grupo (e não o rótulo da imagem)."""
    from avaliacao.bootstrap import ic_de_metrica
    from treinamento.laco_classificacao import predizer_classes
    from treinamento.metricas_classificacao import auc_binaria, matriz_de_confusao, sensibilidade

    rotulos, logits, grupos, classes = _sintetico_com_grupos()
    resultado = modulo.calcular_resultados(
        rotulos, logits, nomes_classes=NOMES["binaria"], limiar=0.4,
        semente=42, n_reamostragens=40, unidades=(grupos, classes),
    )
    probabilidades = modulo._softmax(logits)
    preditos = predizer_classes(probabilidades, limiar=0.4)
    kw = {"semente": 42, "n_reamostragens": 40, "grupos": grupos, "estratificar_por": classes}

    esperado = ic_de_metrica(
        np.arange(12), lambda i: sensibilidade(matriz_de_confusao(rotulos[i], preditos[i], 2), 1), **kw
    )
    celula = resultado[CHAVE]["linhas"][0]["metricas"]["sensibilidade"]
    assert (celula["inferior"], celula["superior"], celula["n_descartes"]) == (
        esperado.inferior, esperado.superior, esperado.n_descartes
    )
    assert celula["n_grupos"] == esperado.n_grupos == 8
    esperado = ic_de_metrica(
        np.arange(12), lambda i: auc_binaria(rotulos[i], probabilidades[:, 1][i]), **kw
    )
    celula = resultado[CHAVE]["linhas"][0]["metricas"]["auc"]
    assert (celula["inferior"], celula["superior"]) == (esperado.inferior, esperado.superior)
    # O IC por imagem do mesmo cálculo não foi tocado.
    sem = modulo.calcular_resultados(
        rotulos, logits, nomes_classes=NOMES["binaria"], limiar=0.4, semente=42, n_reamostragens=40
    )
    assert resultado["linhas"] == sem["linhas"]


def test_classificacao_ternaria_tem_bloco_por_classe_e_macro():
    rotulos, logits, grupos, classes = _sintetico_com_grupos()
    rotulos3 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    logits3 = np.random.default_rng(3).normal(size=(12, 3)).astype(np.float32)
    logits3[np.arange(12), rotulos3] += 2.0
    resultado = modulo.calcular_resultados(
        rotulos3, logits3, nomes_classes=NOMES["ternaria"], limiar=None,
        n_reamostragens=30, unidades=(grupos, classes),
    )
    bloco = resultado[CHAVE]
    assert [l["nome"] for l in bloco["linhas"]] == [l["nome"] for l in resultado["linhas"]]
    assert bloco["linhas"][-1]["nome"] == modulo.NOME_DA_LINHA_MACRO
    for linha, original in zip(bloco["linhas"], resultado["linhas"]):
        for metrica, celula in linha["metricas"].items():
            assert celula["n_grupos"] == 8
            assert celula["valor"] == original["metricas"][metrica]["valor"]


def test_externo_usa_grupos_externos(cenario, tmp_path):
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    raiz = cenario.avaliar(
        "binaria", split="externo", destino=tmp_path / "e-binaria", caminho_pseudo_pacientes=csv_pseudo
    )
    resultado = _resultados(raiz)
    bloco = resultado[CHAVE]
    # Cinco pe* (e não os quatro pp* do teste): os grupos do split externo.
    assert bloco["n_grupos"] == 5
    assert resultado["proveniencia_pseudo_pacientes"]["split"] == "externo"
    # D-61: a tabela externa continua sem quebra por classe.
    assert [l["nome"] for l in resultado["linhas"]] == [l["nome"] for l in bloco["linhas"]] == ["global"]
    pasta = raiz.parent.parent / "resultados" / "externo"
    with (pasta / "resultados.csv").open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        assert "classe" not in leitor.fieldnames
        assert {linha["linha"] for linha in leitor} == {"global"}
    assert "sem quebra por classe" in (pasta / "TABELA.md").read_text(encoding="utf-8")


def test_classificacao_imagem_sem_grupo_e_erro(cenario, tmp_path):
    """Falha fechada (T-06.1-48). A leitura já foi gasta, mas os logits ficam: `--so-metricas` refaz."""
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv", sem=(("Bleeding", "91012"),))
    destino = tmp_path / "avaliado"
    with pytest.raises(ValueError, match=r"91012") as erro:
        cenario.avaliar("binaria", destino=destino, caminho_pseudo_pacientes=csv_pseudo)
    assert "Bleeding" in str(erro.value) and "pseudo-paciente" in str(erro.value)
    # Os logits estão gravados (a leitura do teste não se repete) e as tabelas não nasceram.
    assert (destino / "predicoes" / "teste" / "predicoes.csv").is_file()
    assert not (destino / "resultados").exists()

    corrigido = _escrever_pseudo_pacientes(tmp_path / "corrigido.csv")
    resultado = modulo.gravar_resultados(
        destino / "predicoes" / "teste", destino / "resultados" / "teste",
        repositorio=cenario.repositorio, n_reamostragens=REPAMOSTRAGENS_DE_TESTE,
        caminho_pseudo_pacientes=corrigido,
    )
    assert resultado[CHAVE]["n_grupos"] == 4


def test_pseudo_pacientes_ausente_nao_consome_a_reserva(cenario, tmp_path):
    with pytest.raises(FileNotFoundError, match="pseudo_pacientes.csv"):
        cenario.avaliar(
            "binaria", destino=tmp_path / "avaliado", caminho_pseudo_pacientes=tmp_path / "nao-existe.csv"
        )
    assert cenario.reservas() == []
    assert not (tmp_path / "avaliado").exists()


def test_tabela_markdown_mostra_as_duas_unidades(cenario, tmp_path):
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    raiz = cenario.avaliar("binaria", destino=tmp_path / "com", caminho_pseudo_pacientes=csv_pseudo)
    tabela = (raiz.parent.parent / "resultados" / "teste" / "TABELA.md").read_text(encoding="utf-8")
    assert "IC por imagem (unidade = imagem)" in tabela
    assert "IC por pseudo-paciente (unidade = pseudo_paciente)" in tabela
    assert "análise de sensibilidade (D-79)" in tabela
    assert "| global | sensibilidade |" in tabela
    # As tabelas principais (por imagem) continuam as de antes.
    assert "| Linha | Sensibilidade | Especificidade | AUC |" in tabela

    resultado = _resultados(raiz)
    with (raiz.parent.parent / "resultados" / "teste" / "resultados.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        linhas = list(csv.DictReader(fh))
    assert tuple(linhas[0]) == modulo.COLUNAS_RESULTADOS_CSV_COM_GRUPOS
    assert {l["unidade"] for l in linhas} == {"imagem", "pseudo_paciente"}
    por_grupo = [l for l in linhas if l["unidade"] == "pseudo_paciente"]
    assert all(l["n_grupos"] == "4" for l in por_grupo)
    assert len(por_grupo) == len(linhas) // 2
    assert resultado[CHAVE]["n_grupos"] == 4


def test_so_metricas_aceita_pseudo_pacientes(cenario, tmp_path, monkeypatch):
    csv_pseudo = _escrever_pseudo_pacientes(tmp_path / "pseudo_pacientes.csv")
    raiz = cenario.avaliar("binaria", destino=tmp_path / "avaliado", caminho_pseudo_pacientes=csv_pseudo)
    completo = _resultados(raiz)
    pasta = raiz.parent.parent / "resultados" / "teste"
    for arquivo in pasta.iterdir():
        arquivo.unlink()
    pasta.rmdir()

    def proibido(*args, **kwargs):
        raise AssertionError("--so-metricas leu o split de avaliação")

    monkeypatch.setattr(modulo, "carregar_split_de_avaliacao", proibido)
    refeito = modulo.gravar_resultados(
        raiz, pasta, repositorio=cenario.repositorio, n_reamostragens=REPAMOSTRAGENS_DE_TESTE,
        caminho_pseudo_pacientes=csv_pseudo,
    )
    assert refeito[CHAVE] == completo[CHAVE]
    assert refeito["linhas"] == completo["linhas"]

    # Pela CLI: `--so-metricas --pseudo-pacientes <csv>` com o bloco presente na saída.
    for arquivo in pasta.iterdir():
        arquivo.unlink()
    pasta.rmdir()
    codigo = modulo.principal(
        ["--checkpoint", str(cenario.tmp_path / "melhor-binaria.pth"), "--config", "x.yaml",
         "--destino", str(tmp_path / "avaliado"), "--so-metricas",
         "--pseudo-pacientes", str(csv_pseudo)]
    )
    assert codigo == 0
    pela_cli = json.loads((pasta / "resultados.json").read_text(encoding="utf-8"))
    assert pela_cli[CHAVE]["n_grupos"] == 4


def test_parser_tem_pseudo_pacientes_opcional():
    parser = modulo.construir_parser()
    assert parser.parse_args(["--checkpoint", "x.pth", "--config", "x.yaml"]).pseudo_pacientes is None
    assert parser.parse_args(
        ["--checkpoint", "x.pth", "--config", "x.yaml", "--pseudo-pacientes", "p.csv"]
    ).pseudo_pacientes == "p.csv"
