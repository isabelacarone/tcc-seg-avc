"""Testes do registro global de leituras do teste (D-80, D-91, D-92) — PREP-06, SEG-04b, CLS-04.

Por que estes testes existem
----------------------------
Até a Phase 06.1 a trava de "o teste é lido uma vez" valia por `--destino`:
quem relia com outro diretório de saída passava (WR-01 do 05-REVIEW, o furo
achado na auditoria do 06-04), e `avaliar.py` não tinha trava nenhuma. O
registro global fecha isso por construção — um arquivo por chave, criado com
`O_CREAT | O_EXCL`, que o sistema de arquivos recusa a segunda vez —, e a guarda
da D-92 impede que um checkpoint treinado em outro split leia este teste sem
erro visível. Uma reserva que não recusa, ou uma guarda que deixa passar, não
quebra nada: só entrega um número que o protocolo não pode defender.

Sem torch, sem GPU e sem a base real: o módulo só hasheia arquivos e cria
arquivos, e é assim que os testes o exercitam. A concorrência entre processos
usa `subprocess` (e não `multiprocessing`) para que cada processo faça o
próprio `import` e a corrida seja a do mundo real.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from avaliacao import registro_leituras as modulo
from avaliacao.registro_leituras import (
    CheckpointDeOutroSplit,
    LeituraJaRegistrada,
    caminho_split_do_checkpoint,
    chave_de_leitura,
    consultar_leitura,
    exigir_checkpoint_treinado_neste_split,
    principal,
    raiz_do_registro,
    reservar_leitura,
    sha256_de_arquivo,
)
# Raiz deduzida deste arquivo (04-experimentos/testes/), não do cwd.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
PASTA_PYTHONPATH = RAIZ_REPOSITORIO / "04-experimentos"
SCRIPT = Path(modulo.__file__).resolve()

# Hashes fixos de fantasia: o que importa é o formato (64 hex minúsculos) e que
# dois valores diferentes produzam chaves diferentes.
HASH_A = hashlib.sha256(b"checkpoint-a").hexdigest()
HASH_B = hashlib.sha256(b"checkpoint-b").hexdigest()


@pytest.fixture
def csv_de_split(tmp_path) -> Path:
    """CSV de split de fantasia: só o conteúdo (o hash) interessa ao registro."""
    caminho = tmp_path / "split_interno.csv"
    caminho.write_bytes(b"grupo,id,split\nNormal,1,teste\n")
    return caminho


@pytest.fixture
def raiz_registro(tmp_path) -> Path:
    return raiz_do_registro(tmp_path / "saida")


def _reservar(raiz_registro: Path, csv_de_split: Path, **sobrescritas):
    argumentos = dict(
        caminho_split=csv_de_split,
        split="teste",
        sha256_checkpoint=HASH_A,
        etapa="inferencia",
        contexto={"destino": "destino-1"},
    )
    argumentos.update(sobrescritas)
    return reservar_leitura(raiz_registro, **argumentos)


# ---------------------------------------------------------------------------
# Reserva atômica (D-80) e chave (D-91)
# ---------------------------------------------------------------------------


def test_raiz_do_registro_e_subpasta_da_raiz_de_saida(tmp_path):
    assert raiz_do_registro(tmp_path) == tmp_path / "registro-leituras"


def test_primeira_reserva_grava_json(raiz_registro, csv_de_split):
    caminho = _reservar(raiz_registro, csv_de_split)

    assert caminho.parent == raiz_registro and caminho.is_file()
    corpo = json.loads(caminho.read_text(encoding="utf-8"))
    assert corpo["sha256_split"] == sha256_de_arquivo(csv_de_split)
    assert corpo["split"] == "teste"
    assert corpo["sha256_checkpoint"] == HASH_A
    assert corpo["etapa"] == "inferencia"
    assert corpo["caminho_split"] == csv_de_split.as_posix()
    assert corpo["origem"] == "cli"
    assert corpo["destino"] == "destino-1"
    assert corpo["instante"]
    # O nome do arquivo é a chave: quem lista o diretório já lê o que foi reservado.
    assert caminho.name == chave_de_leitura(
        sha256_split=corpo["sha256_split"],
        split="teste",
        sha256_checkpoint=HASH_A,
        etapa="inferencia",
    )
    # `newline="\n"` explícito: o registro não pode sair com CRLF no Windows.
    assert b"\r\n" not in caminho.read_bytes()


def test_segunda_reserva_mesma_chave_e_recusada(raiz_registro, csv_de_split):
    primeira = _reservar(raiz_registro, csv_de_split, contexto={"destino": "primeiro-destino"})

    with pytest.raises(LeituraJaRegistrada) as erro:
        _reservar(raiz_registro, csv_de_split, contexto={"destino": "outro-destino"})

    mensagem = str(erro.value)
    # O furo do WR-01: outro --destino não pode abrir uma segunda leitura.
    assert primeira.name in mensagem
    assert "primeiro-destino" in mensagem
    # E a reserva original continua intacta, com o destino original.
    assert json.loads(primeira.read_text(encoding="utf-8"))["destino"] == "primeiro-destino"
    assert len(list(raiz_registro.iterdir())) == 1


def test_a_recusa_nao_oferece_forma_de_forcar():
    """Reabrir a leitura é apagar o arquivo à mão, nunca um argumento."""
    parametros = inspect.signature(reservar_leitura).parameters
    assert not any("forc" in nome for nome in parametros)


def test_chave_muda_com_etapa_split_checkpoint_e_csv():
    base = dict(
        sha256_split=HASH_A,
        split="teste",
        sha256_checkpoint=HASH_B,
        etapa="inferencia",
    )
    outro_csv = hashlib.sha256(b"outro-csv").hexdigest()
    variantes = [
        {**base, "etapa": "avaliacao"},
        {**base, "split": "externo"},
        {**base, "sha256_checkpoint": HASH_A},
        {**base, "sha256_split": outro_csv},
    ]
    chaves = {chave_de_leitura(**base)} | {chave_de_leitura(**v) for v in variantes}
    assert len(chaves) == 5, "cada um dos quatro componentes da D-91 tem de mudar a chave"
    # A etapa composta sai com `-`: `+` num nome de arquivo é possível, mas feio.
    nome = chave_de_leitura(**{**base, "etapa": "inferencia+avaliacao"})
    assert "+" not in nome and "inferencia-avaliacao" in nome


def test_chave_identifica_o_conteudo_do_csv_nao_o_caminho(raiz_registro, tmp_path, csv_de_split):
    """Copiar o CSV para outro lugar não abre uma chave nova (D-91)."""
    copia = tmp_path / "pasta-outra" / "split_copiado.csv"
    copia.parent.mkdir()
    copia.write_bytes(csv_de_split.read_bytes())

    _reservar(raiz_registro, csv_de_split)
    with pytest.raises(LeituraJaRegistrada):
        _reservar(raiz_registro, copia)


def test_reserva_vazia_conta_como_reserva(raiz_registro, csv_de_split):
    """Queda entre a criação e a escrita deixa um arquivo vazio, que ainda é reserva."""
    raiz_registro.mkdir(parents=True)
    nome = chave_de_leitura(
        sha256_split=sha256_de_arquivo(csv_de_split),
        split="teste",
        sha256_checkpoint=HASH_A,
        etapa="inferencia",
    )
    (raiz_registro / nome).write_bytes(b"")

    with pytest.raises(LeituraJaRegistrada, match="reserva vazia"):
        _reservar(raiz_registro, csv_de_split)
    assert (raiz_registro / nome).read_bytes() == b"", "a reserva órfã não pode ser sobrescrita"


def test_consultar_leitura_so_le(raiz_registro, csv_de_split):
    chave = dict(
        sha256_split=sha256_de_arquivo(csv_de_split),
        split="teste",
        sha256_checkpoint=HASH_A,
        etapa="inferencia",
    )
    assert consultar_leitura(raiz_registro, **chave) is None
    assert not raiz_registro.exists(), "consultar não pode criar o diretório do registro"

    _reservar(raiz_registro, csv_de_split)
    corpo = consultar_leitura(raiz_registro, **chave)
    assert corpo is not None and corpo["destino"] == "destino-1"
    assert len(list(raiz_registro.iterdir())) == 1


def test_consultar_reserva_vazia_devolve_marcador_verdadeiro(raiz_registro, csv_de_split):
    raiz_registro.mkdir(parents=True)
    chave = dict(
        sha256_split=sha256_de_arquivo(csv_de_split),
        split="teste",
        sha256_checkpoint=HASH_A,
        etapa="inferencia",
    )
    (raiz_registro / chave_de_leitura(**chave)).write_bytes(b"")
    corpo = consultar_leitura(raiz_registro, **chave)
    # Quem testa `if consultar_leitura(...)` precisa ver uma reserva, não um dict vazio.
    assert corpo and corpo.get("reserva_vazia") is True


def test_contexto_nao_sobrescreve_campos_da_chave(raiz_registro, csv_de_split):
    with pytest.raises(ValueError, match="sha256_checkpoint"):
        _reservar(raiz_registro, csv_de_split, contexto={"sha256_checkpoint": HASH_B})
    assert not raiz_registro.exists(), "erro de pré-condição não pode consumir reserva"


def test_contexto_nao_serializavel_nao_consome_reserva(raiz_registro, csv_de_split):
    """O JSON é montado ANTES de criar o arquivo: falha de serialização não deixa reserva vazia."""

    class Opaco:
        def __str__(self):
            raise RuntimeError("não serializa")

    with pytest.raises(RuntimeError):
        _reservar(raiz_registro, csv_de_split, contexto={"x": Opaco()})
    assert not raiz_registro.exists() or not list(raiz_registro.iterdir())


@pytest.mark.parametrize(
    "ajuste, citado",
    [
        ({"split": "validacao"}, "validacao"),
        ({"split": "treino"}, "treino"),
        ({"etapa": "treino"}, "treino"),
        ({"etapa": "inferencia+conversao"}, "inferencia+conversao"),
        ({"sha256_checkpoint": "abc123"}, "abc123"),
        ({"sha256_checkpoint": HASH_A.upper()}, HASH_A.upper()),
        ({"sha256_split": HASH_A + "0"}, HASH_A + "0"),
        ({"sha256_split": "zz" * 32}, "zz" * 32),
    ],
)
def test_chave_valida_componentes(ajuste, citado):
    argumentos = dict(
        sha256_split=HASH_A, split="teste", sha256_checkpoint=HASH_B, etapa="inferencia"
    )
    argumentos.update(ajuste)
    with pytest.raises(ValueError) as erro:
        chave_de_leitura(**argumentos)
    assert citado in str(erro.value)


def test_origem_desconhecida_e_recusada(raiz_registro, csv_de_split):
    with pytest.raises(ValueError, match="manual"):
        _reservar(raiz_registro, csv_de_split, origem="manual")
    assert not raiz_registro.exists()


_SCRIPT_CONCORRENTE = """
import sys, time
from pathlib import Path
from avaliacao.registro_leituras import LeituraJaRegistrada, reservar_leitura

sinal, raiz, csv, destino = sys.argv[1:5]
# Barreira: os dois processos já importaram tudo e esperam o mesmo sinal, para
# que as duas chamadas de os.open saiam juntas, e não uma depois da outra.
while not Path(sinal).exists():
    time.sleep(0.001)
try:
    reservar_leitura(
        Path(raiz),
        caminho_split=Path(csv),
        split="teste",
        sha256_checkpoint="{hash_a}",
        etapa="inferencia",
        contexto={{"destino": destino}},
    )
except LeituraJaRegistrada as erro:
    print(erro)
    sys.exit(3)
""".format(hash_a=HASH_A)


def test_concorrencia_entre_processos(tmp_path, raiz_registro, csv_de_split):
    sinal = tmp_path / "largar"
    ambiente = {**os.environ, "PYTHONPATH": str(PASTA_PYTHONPATH)}
    processos = [
        subprocess.Popen(
            [sys.executable, "-c", _SCRIPT_CONCORRENTE, str(sinal), str(raiz_registro),
             str(csv_de_split), f"destino-{indice}"],
            env=ambiente,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for indice in range(2)
    ]
    time.sleep(1.5)  # tempo para os dois importarem e chegarem à barreira
    sinal.write_text("go", encoding="utf-8")
    resultados = [(p.wait(timeout=60), p.stdout.read(), p.stderr.read()) for p in processos]

    codigos = sorted(codigo for codigo, _, _ in resultados)
    assert codigos == [0, 3], f"exatamente um vence e o outro é recusado: {resultados}"
    assert len(list(raiz_registro.iterdir())) == 1
    perdedor = next(saida for codigo, saida, _ in resultados if codigo == 3)
    assert "já" in perdedor and ".json" in perdedor


# ---------------------------------------------------------------------------
# Guarda "checkpoint treinado neste split" (D-92)
# ---------------------------------------------------------------------------


def test_guarda_mesmo_split_relativo_e_absoluto(tmp_path):
    repositorio = tmp_path / "repo"
    (repositorio / "02-dados" / "splits").mkdir(parents=True)
    relativo = "02-dados/splits/split_interno.csv"
    absoluto = repositorio / "02-dados" / "splits" / "split_interno.csv"

    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=relativo, caminho_split_checkpoint=relativo, repositorio=repositorio
    )
    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=relativo, caminho_split_checkpoint=absoluto, repositorio=repositorio
    )
    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=absoluto, caminho_split_checkpoint=relativo, repositorio=repositorio
    )


def test_guarda_resolve_contra_o_repositorio_nao_contra_o_cwd(tmp_path, monkeypatch):
    repositorio = tmp_path / "repo"
    repositorio.mkdir()
    outro_cwd = tmp_path / "outro"
    outro_cwd.mkdir()
    monkeypatch.chdir(outro_cwd)

    exigir_checkpoint_treinado_neste_split(
        caminho_split_config="02-dados/splits/split_interno.csv",
        caminho_split_checkpoint=repositorio / "02-dados" / "splits" / "split_interno.csv",
        repositorio=repositorio,
    )


def test_guarda_split_diferente_e_recusada(tmp_path, raiz_registro):
    repositorio = tmp_path / "repo"
    repositorio.mkdir()

    with pytest.raises(CheckpointDeOutroSplit) as erro:
        exigir_checkpoint_treinado_neste_split(
            caminho_split_config="02-dados/splits/v2/split_interno.csv",
            caminho_split_checkpoint="02-dados/splits/split_interno.csv",
            repositorio=repositorio,
            descricao="checkpoint da U-Net",
        )

    mensagem = str(erro.value)
    assert "02-dados" in mensagem and "v2" in mensagem
    assert "split_interno.csv" in mensagem
    # Mostra os dois caminhos, e diz por que o número seria inválido.
    assert mensagem.count("split_interno.csv") >= 2
    assert "checkpoint da U-Net" in mensagem
    assert "treino" in mensagem
    # A guarda roda ANTES de reservar: não toca o registro.
    assert not raiz_registro.exists()


def test_checkpoint_de_outro_split_e_um_value_error():
    """As CLIs já tratam `ValueError` como erro de pré-condição."""
    assert issubclass(CheckpointDeOutroSplit, ValueError)
    assert issubclass(LeituraJaRegistrada, ValueError)


def test_caminho_split_do_checkpoint_le_o_campo_gravado():
    ckpt = {"configuracao": {"preprocessamento": {"caminho_split_interno": "02-dados/splits/split_interno.csv"}}}
    assert caminho_split_do_checkpoint(ckpt) == "02-dados/splits/split_interno.csv"


@pytest.mark.parametrize(
    "ckpt, campo_citado",
    [
        ({}, "configuracao"),
        ({"configuracao": {}}, "preprocessamento"),
        ({"configuracao": {"preprocessamento": {}}}, "caminho_split_interno"),
        ({"configuracao": {"preprocessamento": {"caminho_split_interno": ""}}}, "caminho_split_interno"),
    ],
)
def test_caminho_split_do_checkpoint_sem_campo(ckpt, campo_citado):
    with pytest.raises(ValueError) as erro:
        caminho_split_do_checkpoint(ckpt)
    assert campo_citado in str(erro.value)


# ---------------------------------------------------------------------------
# Direção de import (D-22): sem torch, sem as CLIs de avaliação
# ---------------------------------------------------------------------------


def _modulos_importados(arvore: ast.AST) -> set[str]:
    nomes: set[str] = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            nomes.update(alias.name for alias in no.names)
        elif isinstance(no, ast.ImportFrom):
            base = no.module or ""
            nomes.add(base)
            nomes.update(f"{base}.{alias.name}" for alias in no.names)
    return nomes


def test_modulo_nao_importa_torch_nem_clis():
    arvore = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    proibidos = {"torch", "avaliacao.inferir_teste", "avaliacao.avaliar_classificacao"}
    for nome in _modulos_importados(arvore):
        assert nome.split(".")[0] != "torch", f"importa {nome!r}"
        assert nome not in proibidos, (
            f"importa {nome!r}: traz torch ou CUBLAS_WORKSPACE_CONFIG para quem só quer reservar"
        )


def test_importar_o_modulo_nao_carrega_torch():
    """A prova transitiva: nenhuma dependência do módulo arrasta o torch."""
    codigo = (
        "import sys; import avaliacao.registro_leituras; "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    resultado = subprocess.run(
        [sys.executable, "-c", codigo],
        env={**os.environ, "PYTHONPATH": str(PASTA_PYTHONPATH)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0, resultado.stderr


# ---------------------------------------------------------------------------
# CLI `semear` / `listar` (semeadura retroativa das leituras v1, D-91)
# ---------------------------------------------------------------------------


@pytest.fixture
def checkpoint_de_fantasia(tmp_path) -> Path:
    """`.pth` de fantasia: a semeadura só hasheia bytes, nunca desserializa."""
    caminho = tmp_path / "melhor.pth"
    caminho.write_bytes(b"pesos-de-fantasia")
    return caminho


def _semear(raiz_registro: Path, csv_de_split: Path, *extras: str) -> int:
    return principal(
        [
            "semear",
            "--raiz-registro", str(raiz_registro),
            "--caminho-split", str(csv_de_split),
            "--split", "teste",
            "--etapa", "inferencia",
            "--descricao", "leitura v1 do 05-01",
            *extras,
        ]
    )


def _semear_sem_raiz(csv_de_split: Path) -> int:
    return principal(
        [
            "semear",
            "--caminho-split", str(csv_de_split),
            "--split", "teste",
            "--etapa", "inferencia",
            "--sha256-checkpoint", HASH_A,
            "--descricao", "via ambiente",
        ]
    )


def test_semear_grava_origem_retroativa(raiz_registro, csv_de_split, checkpoint_de_fantasia):
    codigo = _semear(raiz_registro, csv_de_split, "--checkpoint", str(checkpoint_de_fantasia))

    assert codigo == 0
    (arquivo,) = list(raiz_registro.iterdir())
    corpo = json.loads(arquivo.read_text(encoding="utf-8"))
    assert corpo["origem"] == "retroativa"
    assert corpo["sha256_checkpoint"] == sha256_de_arquivo(checkpoint_de_fantasia)
    assert corpo["sha256_split"] == sha256_de_arquivo(csv_de_split)
    assert corpo["descricao"] == "leitura v1 do 05-01"
    assert corpo["caminho_checkpoint"] == checkpoint_de_fantasia.as_posix()
    assert corpo["split"] == "teste" and corpo["etapa"] == "inferencia"


def test_semear_aceita_sha256_explicito(raiz_registro, csv_de_split, checkpoint_de_fantasia):
    assert _semear(raiz_registro, csv_de_split, "--sha256-checkpoint", HASH_B) == 0
    (arquivo,) = list(raiz_registro.iterdir())
    corpo = json.loads(arquivo.read_text(encoding="utf-8"))
    assert corpo["sha256_checkpoint"] == HASH_B
    assert corpo["origem"] == "retroativa"

    # --checkpoint e --sha256-checkpoint são mutuamente exclusivos: dois
    # critérios de identidade do modelo poderiam discordar sem ninguém notar.
    with pytest.raises(SystemExit) as saida:
        _semear(
            raiz_registro, csv_de_split,
            "--checkpoint", str(checkpoint_de_fantasia), "--sha256-checkpoint", HASH_B,
        )
    assert saida.value.code == 2


def test_semear_exige_um_dos_dois_identificadores_de_modelo(raiz_registro, csv_de_split):
    with pytest.raises(SystemExit) as saida:
        _semear(raiz_registro, csv_de_split)
    assert saida.value.code == 2
    assert not raiz_registro.exists()


def test_semear_checkpoint_inexistente_nao_reserva(raiz_registro, csv_de_split, tmp_path, capsys):
    codigo = _semear(raiz_registro, csv_de_split, "--checkpoint", str(tmp_path / "nao-existe.pth"))
    assert codigo == 1
    assert "nao-existe.pth" in capsys.readouterr().err
    assert not raiz_registro.exists() or not list(raiz_registro.iterdir())


def test_semear_sha256_invalido_nao_reserva(raiz_registro, csv_de_split, capsys):
    assert _semear(raiz_registro, csv_de_split, "--sha256-checkpoint", "abc123") == 1
    assert "abc123" in capsys.readouterr().err
    assert not raiz_registro.exists() or not list(raiz_registro.iterdir())


def test_semear_duplicada_e_recusada(raiz_registro, csv_de_split, checkpoint_de_fantasia, capsys):
    assert _semear(raiz_registro, csv_de_split, "--checkpoint", str(checkpoint_de_fantasia)) == 0
    capsys.readouterr()

    codigo = _semear(raiz_registro, csv_de_split, "--checkpoint", str(checkpoint_de_fantasia))

    assert codigo == 1
    mensagem = capsys.readouterr().err
    assert "já foi lido" in mensagem and "leitura v1 do 05-01" in mensagem
    assert len(list(raiz_registro.iterdir())) == 1


def test_a_semeadura_fecha_a_releitura(raiz_registro, csv_de_split, checkpoint_de_fantasia):
    """O objetivo da semeadura: uma leitura posterior da mesma chave é recusada."""
    _semear(raiz_registro, csv_de_split, "--checkpoint", str(checkpoint_de_fantasia))

    with pytest.raises(LeituraJaRegistrada):
        reservar_leitura(
            raiz_registro,
            caminho_split=csv_de_split,
            split="teste",
            sha256_checkpoint=sha256_de_arquivo(checkpoint_de_fantasia),
            etapa="inferencia",
            contexto={"destino": "qualquer-outro"},
        )


def test_listar_mostra_as_reservas(raiz_registro, csv_de_split, checkpoint_de_fantasia, capsys):
    _semear(raiz_registro, csv_de_split, "--checkpoint", str(checkpoint_de_fantasia))
    _reservar(raiz_registro, csv_de_split, etapa="avaliacao", sha256_checkpoint=HASH_B)
    capsys.readouterr()

    codigo = principal(["listar", "--raiz-registro", str(raiz_registro)])

    assert codigo == 0
    linhas = [linha for linha in capsys.readouterr().out.splitlines() if linha.strip()]
    assert len(linhas) == 2, "uma linha por reserva, sem cabeçalho nem rodapé"
    retroativa = next(linha for linha in linhas if "retroativa" in linha)
    assert "inferencia" in retroativa and "teste" in retroativa
    assert sha256_de_arquivo(checkpoint_de_fantasia)[:16] in retroativa
    assert sha256_de_arquivo(csv_de_split)[:16] in retroativa
    assert csv_de_split.as_posix() in retroativa
    cli = next(linha for linha in linhas if "retroativa" not in linha)
    assert " cli " in cli and "avaliacao" in cli and HASH_B[:16] in cli


def test_listar_registro_inexistente_e_vazio_e_nao_cria_nada(raiz_registro, capsys):
    assert principal(["listar", "--raiz-registro", str(raiz_registro)]) == 0
    assert capsys.readouterr().out.strip() == ""
    assert not raiz_registro.exists()


def test_listar_aponta_reserva_vazia(raiz_registro, capsys):
    raiz_registro.mkdir(parents=True)
    (raiz_registro / "teste__inferencia__split-aaaa__ckpt-bbbb.json").write_bytes(b"")

    principal(["listar", "--raiz-registro", str(raiz_registro)])

    assert "reserva vazia" in capsys.readouterr().out


def test_raiz_registro_ausente_usa_tcc_raiz_saida(tmp_path, monkeypatch, capsys, csv_de_split):
    raiz_saida = tmp_path / "saida-env"
    monkeypatch.setenv("TCC_RAIZ_SAIDA", str(raiz_saida))
    assert _semear_sem_raiz(csv_de_split) == 0
    assert len(list(raiz_do_registro(raiz_saida).iterdir())) == 1

    capsys.readouterr()
    assert principal(["listar"]) == 0
    assert "retroativa" in capsys.readouterr().out


def test_sem_raiz_e_sem_ambiente_nao_assume_default(csv_de_split, monkeypatch, capsys):
    monkeypatch.delenv("TCC_RAIZ_SAIDA", raising=False)
    assert principal(["listar"]) == 1
    assert "TCC_RAIZ_SAIDA" in capsys.readouterr().err
    assert _semear_sem_raiz(csv_de_split) == 1


def test_semear_nao_le_o_teste():
    """A semeadura só hasheia arquivos: nenhum carregador de split é alcançável daqui."""
    arvore = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    nomes = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Name):
            nomes.add(no.id)
        elif isinstance(no, ast.Attribute):
            nomes.add(no.attr)
        elif isinstance(no, (ast.Import, ast.ImportFrom)):
            nomes.update(alias.name.split(".")[-1] for alias in no.names)
    assert not {n for n in nomes if n.startswith("carregar_split")}, (
        "o registro não pode alcançar o carregador de split: semear não lê o teste"
    )
    assert not {n for n in nomes if n in {"Image", "imread", "pydicom", "dcmread"}}
