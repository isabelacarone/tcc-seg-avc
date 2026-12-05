"""Janela de GPU da rodada noturna do nnU-Net (plano 04-06).

A pesquisadora fixou em 2026-11-17 que o treino longo só pode ocupar a GPU das
18:30 às 08:00 do dia seguinte. Estes testes provam que a regra está no
CÓDIGO que dispara o treino (`01-ambiente/rodada_noturna_nnunet.sh`) e no
agendamento (`01-ambiente/agendar_rodada_nnunet.ps1`), não na disciplina de
quem roda.

NENHUM TESTE AQUI CHAMA O nnU-Net NEM USA A GPU
-----------------------------------------------
Todo teste do lançador usa `--simular`, que imprime as checagens e o comando
sem executá-lo. A hora falsa (`TCC_AGORA_HHMM`) só é honrada junto de
`--simular`; sem ele o lançador sai com código 6 antes de qualquer outra
checagem, de modo que a variável nunca libera uma rodada real. Os testes do
agendamento usam `-Simular` e nunca registram tarefa no Agendador do Windows.
`TCC_RAIZ_SAIDA` aponta sempre para `tmp_path`: a rodada real em disco não é
tocada.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
LANCADOR = RAIZ_REPOSITORIO / "01-ambiente" / "rodada_noturna_nnunet.sh"
GUARDA_NNUNET = RAIZ_REPOSITORIO / "01-ambiente" / "guarda_nnunet.sh"
AGENDADOR = RAIZ_REPOSITORIO / "01-ambiente" / "agendar_rodada_nnunet.ps1"

# Comando do 04-03, Tarefa 2. Contrato: -p e fold 0 não mudam (F2/P2).
COMANDO_04_03 = (
    "nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz"
)
SUBCAMINHO_FOLD = (
    Path("nnunet")
    / "results"
    / "Dataset501_AVCTC2D"
    / "nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d"
    / "fold_0"
)

TIMEOUT = 120


def _resolver_bash() -> str | None:
    # O Git Bash primeiro: em Windows, `shutil.which("bash")` pode achar o
    # bash do WSL em System32, que não enxerga os caminhos C:/... do teste.
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if sys.platform == "win32" and git_bash.exists():
        return str(git_bash)
    return shutil.which("bash")


BASH = _resolver_bash()

exige_bash = pytest.mark.skipif(BASH is None, reason="bash ausente nesta máquina")
exige_win32 = pytest.mark.skipif(
    sys.platform != "win32", reason="win32: depende de tasklist/taskkill e do Agendador"
)


def _posix(caminho: Path) -> str:
    return str(caminho).replace("\\", "/")


def _rodar(tmp_path: Path, *args: str, hhmm: str | None = None):
    ambiente = dict(os.environ)
    ambiente["TCC_RAIZ_SAIDA"] = _posix(tmp_path)
    ambiente.pop("TCC_AGORA_HHMM", None)
    if hhmm is not None:
        ambiente["TCC_AGORA_HHMM"] = hhmm
    return subprocess.run(
        [BASH, _posix(LANCADOR), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ambiente,
        timeout=TIMEOUT,
    )


def _saida(resultado) -> str:
    return resultado.stdout + resultado.stderr


@exige_bash
def test_janela_recusa_o_dia(tmp_path):
    resultado = _rodar(tmp_path, "inicio", "--simular", hhmm="1200")
    assert resultado.returncode == 3, _saida(resultado)
    assert "18:30" in _saida(resultado)
    assert "08:00" in _saida(resultado)


@exige_bash
def test_fora_da_janela_dispensa_so_com_a_opcao_explicita(tmp_path):
    resultado = _rodar(tmp_path, "inicio", "--simular", "--fora-da-janela", hhmm="1200")
    assert resultado.returncode == 0, _saida(resultado)
    assert "dispensada pela pesquisadora" in _saida(resultado)
    assert COMANDO_04_03 in _saida(resultado)
    sem_opcao = _rodar(tmp_path, "inicio", "--simular", hhmm="1200")
    assert sem_opcao.returncode == 3, _saida(sem_opcao)


@exige_bash
@pytest.mark.parametrize(
    ("hhmm", "codigo"), [("1830", 0), ("0759", 0), ("0800", 3), ("1829", 3)]
)
def test_janela_aceita_1830_e_madrugada(tmp_path, hhmm, codigo):
    resultado = _rodar(tmp_path, "inicio", "--simular", hhmm=hhmm)
    assert resultado.returncode == codigo, _saida(resultado)


@exige_bash
def test_comando_inicio_e_o_do_04_03(tmp_path):
    resultado = _rodar(tmp_path, "inicio", "--simular", hhmm="1830")
    assert resultado.returncode == 0, _saida(resultado)
    linhas = [l for l in resultado.stdout.splitlines() if "nnUNetv2_train" in l]
    assert len(linhas) == 1, resultado.stdout
    assert linhas[0].rstrip().endswith(COMANDO_04_03), linhas[0]
    assert "--c" not in linhas[0]
    assert "--val_best" not in resultado.stdout


@exige_bash
def test_retomada_acrescenta_c(tmp_path):
    fold = tmp_path / SUBCAMINHO_FOLD
    fold.mkdir(parents=True)
    (fold / "checkpoint_latest.pth").write_bytes(b"falso")
    resultado = _rodar(tmp_path, "retomada", "--simular", hhmm="2300")
    assert resultado.returncode == 0, _saida(resultado)
    assert COMANDO_04_03 + " --c" in resultado.stdout


@exige_bash
def test_inicio_recusa_fold_existente(tmp_path):
    (tmp_path / SUBCAMINHO_FOLD).mkdir(parents=True)
    resultado = _rodar(tmp_path, "inicio", "--simular", hhmm="1830")
    assert resultado.returncode == 4, _saida(resultado)
    assert "fold_0" in _saida(resultado)


@exige_bash
def test_retomada_exige_latest_e_recusa_final(tmp_path):
    fold = tmp_path / SUBCAMINHO_FOLD
    fold.mkdir(parents=True)
    sem_latest = _rodar(tmp_path, "retomada", "--simular", hhmm="1830")
    assert sem_latest.returncode == 4, _saida(sem_latest)
    assert "checkpoint_latest.pth" in _saida(sem_latest)

    (fold / "checkpoint_latest.pth").write_bytes(b"falso")
    (fold / "checkpoint_final.pth").write_bytes(b"falso")
    com_final = _rodar(tmp_path, "retomada", "--simular", hhmm="1830")
    assert com_final.returncode == 4, _saida(com_final)
    assert "já terminou" in _saida(com_final)


@exige_bash
def test_horario_falso_exige_simular(tmp_path):
    # Sem --simular a hora falsa nunca pode liberar uma rodada real: o script
    # sai com 6 antes de qualquer outra checagem (guarda, fold, uv).
    resultado = _rodar(tmp_path, "inicio", hhmm="1830")
    assert resultado.returncode == 6, _saida(resultado)
    assert "--simular" in _saida(resultado)
    assert not (tmp_path / "nnunet").exists()


@exige_bash
@exige_win32
def test_parar_encerra_a_arvore(tmp_path):
    dir_rodada = tmp_path / "nnunet" / "rodada-noturna"
    dir_rodada.mkdir(parents=True)
    arq_pid = dir_rodada / "rodada.winpid"
    vitima = subprocess.Popen([BASH, "-c", "sleep 600"])
    try:
        arq_pid.write_text(str(vitima.pid), encoding="ascii")
        resultado = _rodar(tmp_path, "parar")
        assert resultado.returncode == 0, _saida(resultado)
        vitima.wait(timeout=30)
    finally:
        if vitima.poll() is None:
            vitima.kill()
    assert not arq_pid.exists()
    logs = list(dir_rodada.glob("*.log"))
    assert logs, "o parador não registrou a parada em log"
    assert any(
        "parada pela janela de GPU" in log.read_text(encoding="utf-8") for log in logs
    )


@exige_bash
def test_parar_sem_rodada_nao_falha(tmp_path):
    resultado = _rodar(tmp_path, "parar")
    assert resultado.returncode == 0, _saida(resultado)
    assert "nada a parar" in resultado.stdout


@exige_bash
def test_guarda_limpa_exportacoes_quando_falha(tmp_path):
    # IN-05: uma guarda que já rodou antes no mesmo shell não pode deixar
    # nnUNet_raw velho vivo quando a guarda de base recusa a raiz.
    ambiente = dict(os.environ)
    ambiente["TCC_RAIZ_SAIDA"] = _posix(tmp_path / "OneDrive" / "saida")
    roteiro = (
        "export nnUNet_raw=/velho; "
        f"source '{_posix(GUARDA_NNUNET)}'; "
        'echo "[$nnUNet_raw]"'
    )
    resultado = subprocess.run(
        [BASH, "-c", roteiro],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=ambiente,
        timeout=TIMEOUT,
    )
    assert "[]" in resultado.stdout, _saida(resultado)
    assert "[/velho]" not in resultado.stdout


# --- Agendamento one-shot (Tarefa 2). Sempre -Simular: nada é registrado. ---


def _agendar(*args: str):
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(AGENDADOR),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )


def _data(dias: int) -> str:
    return (dt.date.today() + dt.timedelta(days=dias)).isoformat()


@exige_win32
def test_agendar_recusa_data_passada():
    ontem = _data(-1)
    resultado = _agendar("-Data", ontem, "-Modo", "inicio", "-Simular")
    assert resultado.returncode != 0, _saida(resultado)
    assert ontem in _saida(resultado)


@exige_win32
def test_agendar_simulado_mostra_1830_e_0800():
    amanha = _data(1)
    depois = _data(2)
    resultado = _agendar("-Data", amanha, "-Modo", "inicio", "-Simular")
    assert resultado.returncode == 0, _saida(resultado)
    saida = resultado.stdout
    assert f"{amanha} 18:30" in saida
    assert f"{depois} 08:00" in saida
    assert "TCC-nnUNet-rodada" in saida
    assert "TCC-nnUNet-parar" in saida
    assert "rodada_noturna_nnunet.sh" in saida
    assert "inicio" in saida


@exige_win32
def test_agendar_recusa_modo_invalido():
    resultado = _agendar("-Data", _data(1), "-Modo", "outro", "-Simular")
    assert resultado.returncode != 0, _saida(resultado)


@exige_win32
def test_agendar_retomada():
    resultado = _agendar("-Data", _data(1), "-Modo", "retomada", "-Simular")
    assert resultado.returncode == 0, _saida(resultado)
    acoes = [l for l in resultado.stdout.splitlines() if "rodada_noturna_nnunet.sh" in l]
    assert any("retomada" in l for l in acoes), resultado.stdout

# --- 06.1-18: --dataset (Dataset502 do protocolo v2) ---------------------------

COMANDO_502 = (
    "nnUNetv2_train 502 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz"
)


@exige_bash
def test_rodada_padrao_501_inalterado(tmp_path):
    resultado = _rodar(tmp_path, "inicio", "--simular", hhmm="1830")
    assert resultado.returncode == 0, _saida(resultado)
    linhas = [l for l in resultado.stdout.splitlines() if "nnUNetv2_train" in l]
    assert len(linhas) == 1, resultado.stdout
    assert linhas[0].rstrip().endswith(COMANDO_04_03), linhas[0]
    assert "rodada-noturna/rodada.winpid" in resultado.stdout.replace("\\", "/")
    assert "rodada-noturna-" not in resultado.stdout


@exige_bash
@pytest.mark.parametrize("ordem", ["antes", "depois"])
def test_rodada_dataset_502(tmp_path, ordem):
    # A ordem dos argumentos opcionais não importa.
    if ordem == "antes":
        args = ("inicio", "--dataset", "Dataset502_AVCTC2D", "--simular")
    else:
        args = ("inicio", "--simular", "--dataset", "Dataset502_AVCTC2D")
    resultado = _rodar(tmp_path, *args, hhmm="1830")
    assert resultado.returncode == 0, _saida(resultado)
    linhas = [l for l in resultado.stdout.splitlines() if "nnUNetv2_train" in l]
    assert len(linhas) == 1, resultado.stdout
    assert linhas[0].rstrip().endswith(COMANDO_502), linhas[0]
    saida = resultado.stdout.replace("\\", "/")
    assert "rodada-noturna-502/rodada.winpid" in saida
    assert "Dataset502_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0" in saida


@exige_bash
def test_rodada_dataset_502_retomada_e_parar(tmp_path):
    fold = (
        tmp_path / "nnunet" / "results" / "Dataset502_AVCTC2D"
        / "nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d" / "fold_0"
    )
    fold.mkdir(parents=True)
    (fold / "checkpoint_latest.pth").write_bytes(b"falso")
    retomada = _rodar(
        tmp_path, "retomada", "--dataset", "Dataset502_AVCTC2D", "--simular", hhmm="2300"
    )
    assert retomada.returncode == 0, _saida(retomada)
    assert COMANDO_502 + " --c" in retomada.stdout
    parar = _rodar(tmp_path, "parar", "--dataset", "Dataset502_AVCTC2D")
    assert parar.returncode == 0, _saida(parar)
    assert "rodada-noturna-502" in parar.stdout.replace("\\", "/")


@exige_bash
@pytest.mark.parametrize(
    "dataset",
    ["Dataset5_AVCTC2D", "Dataset5020_AVCTC2D", "dataset502_AVCTC2D", "Dataset502_", "502", "Dataset502_A B", "Dataset502_A;rm"],
)
def test_rodada_dataset_invalido(tmp_path, dataset):
    resultado = _rodar(tmp_path, "inicio", "--dataset", dataset, "--simular", hhmm="1830")
    assert resultado.returncode == 1, _saida(resultado)
    assert "nnUNetv2_train" not in resultado.stdout


@exige_bash
def test_rodada_dataset_sem_valor_e_argumento_extra(tmp_path):
    sem_valor = _rodar(tmp_path, "inicio", "--simular", "--dataset", hhmm="1830")
    assert sem_valor.returncode == 1, _saida(sem_valor)
    extra = _rodar(tmp_path, "inicio", "--simular", "lixo", hhmm="1830")
    assert extra.returncode == 1, _saida(extra)


@exige_win32
def test_agendar_repassa_dataset():
    resultado = _agendar(
        "-Data", _data(1), "-Modo", "inicio", "-Dataset", "Dataset502_AVCTC2D", "-Simular"
    )
    assert resultado.returncode == 0, _saida(resultado)
    acoes = [l for l in resultado.stdout.splitlines() if "acao:" in l]
    assert len(acoes) == 2, resultado.stdout
    assert all("--dataset Dataset502_AVCTC2D" in l for l in acoes), resultado.stdout
    assert any("inicio --dataset Dataset502_AVCTC2D" in l for l in acoes)
    assert any("parar --dataset Dataset502_AVCTC2D" in l for l in acoes)


@exige_win32
def test_agendar_sem_dataset_acoes_de_antes():
    resultado = _agendar("-Data", _data(1), "-Modo", "inicio", "-Simular")
    assert resultado.returncode == 0, _saida(resultado)
    acoes = [l for l in resultado.stdout.splitlines() if "acao:" in l]
    assert len(acoes) == 2, resultado.stdout
    assert not any("--dataset" in l for l in acoes), resultado.stdout


@exige_win32
def test_agendar_recusa_dataset_invalido():
    resultado = _agendar(
        "-Data", _data(1), "-Modo", "inicio", "-Dataset", "qualquer coisa", "-Simular"
    )
    assert resultado.returncode != 0, _saida(resultado)
