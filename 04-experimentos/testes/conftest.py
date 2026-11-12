"""Fixtures compartilhadas da suíte (D-17).

Os testes desta fase são puros: só `tmp_path`, sem GPU e sem a base real. Um
teste que falha por falta de GPU seria um teste ruim — as verificações de
ambiente vivem nas tarefas de verificação do plano, não aqui.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Raiz do repositorio deduzida deste arquivo (04-experimentos/testes/), nao do
# diretorio de trabalho: pytest pode ser chamado de qualquer pasta.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

# Semente do protocolo (D-15), repetida aqui de proposito: a amostra de teste
# nao pode mudar porque o modulo de sementes mudou.
SEMENTE_AMOSTRA = 42


@pytest.fixture
def base_minima(tmp_path):
    """Mini-base determinística: 3 arquivos em 2 subpastas, bytes fixos.

    O caminho aninhado `Bleeding/OVERLAY/0003.png` é deliberado: é o caso que
    pega bugs de normalização de separador de caminho no Windows. Os digests
    são calculados aqui, não escritos à mão, para que a fixture não possa
    discordar de si mesma.
    """
    arquivos = {
        "Normal/0001.dcm": b"dicom-falso-0001",
        "Normal/0002.png": b"png-falso-0002",
        "Bleeding/OVERLAY/0003.png": b"overlay-falso-0003",
    }
    for relativo, conteudo in arquivos.items():
        destino = tmp_path / relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(conteudo)
    esperado = {
        relativo: hashlib.sha256(conteudo).hexdigest()
        for relativo, conteudo in arquivos.items()
    }
    return tmp_path, esperado


@pytest.fixture
def repositorio_git(tmp_path_factory):
    """Repositorio git temporario com um arquivo commitado e arvore limpa.

    Existe para que os testes de proveniencia NUNCA leiam o repositorio real:
    o estado da arvore de trabalho do projeto varia conforme o trabalho em
    andamento, e um teste de "arvore suja" que o lesse passaria ou falharia por
    motivo sem relacao com o que ele verifica.

    `user.email`/`user.name` sao gravados no escopo local e `commit.gpgsign` e
    desligado: sem isso o commit depende da configuracao global da maquina e o
    teste falharia em outro ambiente.
    """
    raiz = tmp_path_factory.mktemp("repositorio")

    def git(*argumentos):
        return subprocess.run(
            ("git", *argumentos),
            cwd=raiz,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )

    git("init", "--initial-branch=principal")
    git("config", "user.email", "teste@exemplo.invalid")
    git("config", "user.name", "Teste Automatizado")
    git("config", "commit.gpgsign", "false")
    (raiz / "rastreado.txt").write_text("conteudo inicial\n", encoding="utf-8")
    git("add", "rastreado.txt")
    git("commit", "-m", "chore: commit inicial da fixture")
    return raiz


@pytest.fixture
def raiz_base():
    """Raiz da base real, ou `skip` quando ela não está presente.

    A base é gitignored (D-08): quem clona o repositório não a tem. Se os
    testes que a leem falhassem em vez de pular, a suíte ficaria vermelha por
    um motivo que não é defeito do código, e o sinal de teste se tornaria
    inútil exatamente para quem acabou de clonar.
    """
    raiz = RAIZ_REPOSITORIO / "02-dados" / "dataset" / "Brain_Stroke_CT_Dataset"
    if not raiz.is_dir():
        pytest.skip(f"base real ausente em {raiz} (gitignored, ver D-08)")
    return raiz


@pytest.fixture
def amostra_deterministica(raiz_base):
    """Fábrica de amostras reprodutíveis de DICOM, `n_por_grupo` por grupo.

    Sorteia com um `default_rng(42)` **próprio**, e não com o estado global
    fixado por `fixar_sementes`: a amostra precisa ser a mesma independente de
    quanto do RNG global já foi consumido por outro teste ou por outra ordem
    de coleta. O sorteio é feito sobre a lista ordenada de caminhos, porque a
    ordem de `os.scandir` não é garantida pelo sistema de arquivos.
    """

    def sortear(n_por_grupo: int) -> list[Path]:
        if n_por_grupo < 1:
            raise ValueError(f"n_por_grupo deve ser >= 1, recebido: {n_por_grupo}")
        gerador = np.random.default_rng(SEMENTE_AMOSTRA)
        escolhidos: list[Path] = []
        for grupo in sorted(p.name for p in raiz_base.iterdir() if p.is_dir()):
            pasta_dicom = raiz_base / grupo / "DICOM"
            if not pasta_dicom.is_dir():
                continue
            candidatos = sorted(
                (p for p in pasta_dicom.iterdir() if p.is_file()),
                key=lambda caminho: caminho.name,
            )
            if not candidatos:
                continue
            quantidade = min(n_por_grupo, len(candidatos))
            indices = gerador.choice(len(candidatos), size=quantidade, replace=False)
            escolhidos.extend(candidatos[i] for i in sorted(indices))
        return escolhidos

    return sortear


@pytest.fixture
def par_overlay_png_sintetico(tmp_path):
    """Par PNG/OVERLAY sintético com um retângulo de lesão em posição conhecida.

    Existe para que a derivação de máscara (D-25) e a geometria (D-27) possam
    ser testadas sem a base real e sem depender de anotação humana: aqui a
    resposta certa é conhecida por construção, e qualquer divergência é
    defeito do código, não do dado.

    O fundo é cinza (R=G=B) e o retângulo tem salto de 255 em um único canal,
    para que a regra "qualquer pixel onde OVERLAY difere de PNG" tenha um
    resultado exato e não dependa de tolerância.
    """
    base = np.full((512, 512, 4), 90, dtype=np.uint8)
    base[..., 3] = 255
    linha_inicial, linha_final = 120, 168
    coluna_inicial, coluna_final = 200, 290

    overlay = base.copy()
    overlay[linha_inicial:linha_final, coluna_inicial:coluna_final, 0] = 255

    caminho_png = tmp_path / "0001.png"
    caminho_overlay = tmp_path / "0001_overlay.png"
    Image.fromarray(base, mode="RGBA").save(caminho_png)
    Image.fromarray(overlay, mode="RGBA").save(caminho_overlay)

    retangulo = {
        "linha_inicial": linha_inicial,
        "linha_final": linha_final,
        "coluna_inicial": coluna_inicial,
        "coluna_final": coluna_final,
        "pixels": (linha_final - linha_inicial) * (coluna_final - coluna_inicial),
    }
    return caminho_png, caminho_overlay, retangulo


@pytest.fixture
def indice_sintetico():
    """Índice de imagens com estratos de contagem deliberadamente "feia".

    As contagens (17, 23, 11, 29, 40) foram escolhidas para que 70/15/15 caia
    em fração não trivial em mais de um estrato — é o caso que exercita o
    maior-resto do split (D-21). Contagens múltiplas de 20 passariam mesmo com
    um arredondamento errado, e o teste não valeria nada.
    """
    estratos = (
        ("Normal", 0, 40),
        ("Ischemia", 1, 17),
        ("Ischemia", 2, 23),
        ("Bleeding", 1, 11),
        ("Bleeding", 3, 29),
    )
    registros: list[dict] = []
    identificador = 0
    for grupo, tercil, quantidade in estratos:
        for _ in range(quantidade):
            identificador += 1
            registros.append(
                {
                    "id": f"{identificador:05d}",
                    "grupo": grupo,
                    "area_mm2": 0.0 if tercil == 0 else float(tercil) * 125.0,
                    "spacing_linha": 0.44,
                    "spacing_coluna": 0.44,
                    "linhas": 512,
                    "colunas": 512,
                }
            )
    return registros
