"""Smoke test de CPU do pipeline fim a fim (D-46; critério 4 do ROADMAP).

O que este módulo prova, em segundos e sem GPU: que a cadeia
treino → checkpoint → calibração de limiar → inferência → máscara `.npy`
roda inteira, pelos **pontos de entrada reais** (`execucao.principal` e
`inferencia.principal`), sobre o cache sintético do 03-01.

Regras de construção, e o porquê de cada uma (03-RESEARCH §10):

- **64×64, e não um brinquedo menor.** 64 é divisível por 2⁵, então o teste
  exercita a **mesma** U-Net de 5 níveis do protocolo, sem ramificação de
  código. Um lado não divisível exigiria um caminho alternativo, e o teste
  deixaria de provar a arquitetura real.
- **Nunca pula.** Ao contrário da fixture `raiz_base`, que faz `pytest.skip`
  porque a base é gitignored, aqui o dado é sintético e auto-contido. Um smoke
  que pula quando o cache real falta não protege quem acabou de clonar o
  repositório — e é exatamente essa pessoa que mais precisa dele (D-46).
- **`treino.n_workers=0`.** No Windows, `num_workers > 0` dentro do pytest
  reimporta o módulo de teste via spawn, e isso é fonte conhecida de
  travamento. Consequência aceita e declarada: com `n_workers=0` a augmentação
  não varia entre épocas (apontado no 03-03). O smoke não afirma nada sobre
  variação de augmentação — ele afirma que a cadeia roda.
- **`treino.usar_amp=false` explícito.** `GradScaler("cuda", enabled=False)`
  funciona em CPU como passagem direta, mas forçar deixa escrito o que está
  sendo exercitado.
- **Nenhum caminho especial de código (W4).** A CLI é apontada para o cache
  sintético exclusivamente por `--set`, porque a fixture do 03-01 devolve
  `raiz_saida` e `versao` no mesmo layout que `materializar.raiz_do_cache`
  compõe. Se fosse preciso inventar um atalho em `execucao.py` só para o teste
  enxergar o cache, algo teria divergido do contrato do 03-01 — o conserto
  seria lá, não um contorno aqui.

RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: `inferencia.principal` chamado in-process
liga `use_deterministic_algorithms(True)` para a sessão INTEIRA do pytest, e a
D-15 exige que o treino rode SEM determinismo estrito. Por isso a fixture
`flags_torch_restaurados` (03-01) está pendurada em `treino_smoke`, por onde
**todo** teste deste módulo passa — proteção por construção, e não por
lembrança. A mesma proibição declarada no 03-06 vale aqui.

Este módulo não usa a fixture `repositorio_git`: `execucao.principal` grava a
proveniência contra `RAIZ_REPOSITORIO`, sem parâmetro de injeção, e isso é
inofensivo porque `--exigir-arvore-limpa` fica desligado. Quem exercita a
proveniência com repositório controlado é `test_registro.py`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from treinamento.execucao import principal as principal_treino
from treinamento.inferencia import (
    ARQUIVO_INDICE_PREDICOES,
    COLUNAS_PREDICOES,
    ARQUIVO_METADADOS_PREDICOES,
    SUBPASTA_MASCARA,
    SUBPASTA_PREDICOES,
    SUBPASTA_PROBABILIDADE,
)
from treinamento.inferencia import principal as principal_inferencia
from treinamento.laco import ARQUIVO_CALIBRACAO, ARQUIVO_MELHOR, ARQUIVO_ULTIMO
from treinamento.registro import ARTEFATOS_D13, COLUNAS_METRICAS
from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes

pytestmark = pytest.mark.smoke

NOME_EXPERIMENTO_SMOKE = "smoke-cpu"
EPOCAS_SMOKE = 2


@pytest.fixture(autouse=True)
def sementes_fixadas():
    """As sementes aplicadas antes de qualquer coisa, como em `test_registro`."""
    fixar_sementes(SEMENTE_PROTOCOLO)


def _overrides_do_cache(cache) -> list[str]:
    """Os `--set` que apontam a CLI real para o cache sintético.

    Em lista separada porque a inferência precisa **dos mesmos**: ela compara o
    bloco `preprocessamento` inteiro com o gravado no checkpoint, e um override
    aplicado só no treino faria a comparação acusar divergência (03-06).
    """
    return [
        f"saida.raiz={cache.raiz_saida}",
        f"preprocessamento.versao_cache={cache.versao}",
        f"preprocessamento.caminho_split_interno={cache.caminho_csv}",
    ]


@pytest.fixture
def treino_smoke(cache_sintetico, flags_torch_restaurados):
    """Roda o treino fim a fim em CPU e devolve o diretório da execução.

    `flags_torch_restaurados` é dependência desta fixture, e não de cada teste,
    de propósito: todo teste do módulo passa por aqui, então o vazamento de
    determinismo estrito fica contido por construção (ver docstring do módulo).
    """
    argumentos: list[str] = []
    for override in (
        *_overrides_do_cache(cache_sintetico),
        f"nome_experimento={NOME_EXPERIMENTO_SMOKE}",
        f"treino.epocas={EPOCAS_SMOKE}",
        "treino.device=cpu",
        "treino.usar_amp=false",
        "treino.n_workers=0",
        "treino.batch_size=2",
    ):
        argumentos.extend(("--set", override))

    codigo = principal_treino(argumentos)
    assert codigo == 0

    # O diretório traz carimbo de tempo no nome; é localizado pelo prefixo, e a
    # unicidade é exigida — duas execuções no destino tornariam qualquer
    # asserção abaixo ambígua.
    candidatos = sorted(cache_sintetico.raiz_saida.glob(f"{NOME_EXPERIMENTO_SMOKE}-*"))
    assert len(candidatos) == 1, f"esperada 1 execução, encontradas {candidatos}"
    return candidatos[0]


def test_smoke_treino_fim_a_fim(treino_smoke, cache_sintetico):
    """Os 4 artefatos da D-13, as colunas novas do CSV e os 3 artefatos do laço."""
    for nome in ARTEFATOS_D13:
        assert (treino_smoke / nome).is_file(), f"artefato da D-13 ausente: {nome}"
    assert (treino_smoke / "metricas.jsonl").is_file()

    with (treino_smoke / "metricas.csv").open(encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        cabecalho = tuple(leitor.fieldnames or ())
        linhas = list(leitor)

    # Cabeçalho comparado com a CONSTANTE, não com uma lista literal: a tupla
    # de `registro.py` é a fonte única, e literalizá-la aqui criaria a segunda.
    assert cabecalho == COLUNAS_METRICAS
    for nova in ("taxa_fp_validacao", "perda_ce_treino", "perda_dice_treino"):
        assert nova in cabecalho
    assert len(linhas) == EPOCAS_SMOKE
    assert [linha["epoca"] for linha in linhas] == [
        str(n) for n in range(1, EPOCAS_SMOKE + 1)
    ]

    for nome in (ARQUIVO_MELHOR, ARQUIVO_ULTIMO, ARQUIVO_CALIBRACAO):
        assert (treino_smoke / nome).is_file(), f"artefato do laço ausente: {nome}"


def test_smoke_grava_melhor_e_ultimo_pth(treino_smoke):
    """Os dois checkpoints carregam com `weights_only=True` (T-03-14).

    E a assimetria do limiar é exigida: só a calibração final regrava
    `melhor.pth` com o limiar real; `ultimo.pth` carrega `None` para sempre, e
    é esse o estado que a inferência precisa recusar (D-44).
    """
    import torch

    melhor = torch.load(treino_smoke / ARQUIVO_MELHOR, weights_only=True)
    ultimo = torch.load(treino_smoke / ARQUIVO_ULTIMO, weights_only=True)

    assert melhor["limiar"] is not None
    assert 0.0 < float(melhor["limiar"]) < 1.0
    assert ultimo["limiar"] is None

    calibracao = json.loads(
        (treino_smoke / ARQUIVO_CALIBRACAO).read_text(encoding="utf-8")
    )
    assert float(calibracao["limiar"]) == pytest.approx(float(melhor["limiar"]))


def test_smoke_inferencia_grava_mascara(treino_smoke, cache_sintetico, tmp_path):
    """Máscara `uint8` em {0,1} com o shape da entrada, e o índice completo."""
    split = "validacao"
    destino = tmp_path / "predicoes-smoke"

    argumentos = ["--checkpoint", str(treino_smoke / ARQUIVO_MELHOR)]
    for override in _overrides_do_cache(cache_sintetico):
        argumentos.extend(("--set", override))
    argumentos.extend(
        ["--split", split, "--destino", str(destino), "--device", "cpu"]
    )

    assert principal_inferencia(argumentos) == 0

    raiz_split = destino / SUBPASTA_PREDICOES / split
    with (raiz_split / ARQUIVO_INDICE_PREDICOES).open(
        encoding="utf-8", newline=""
    ) as fh:
        linhas = list(csv.DictReader(fh))

    # D-48: a contagem vem do CSV sintético, nunca de um literal. Um número
    # escrito à mão aqui continuaria "passando" se a fixture mudasse de
    # tamanho, e o teste pararia de falar sobre o dado que existe.
    esperados = sorted(cache_sintetico.esperado["ids_por_split"][split])
    assert sorted(linha["id"] for linha in linhas) == esperados
    assert tuple(linhas[0]) == COLUNAS_PREDICOES

    lado = cache_sintetico.esperado["lado"]
    for linha in linhas:
        caminho = Path(linha["caminho_predicao"])
        mascara = np.load(caminho if caminho.is_absolute() else destino / caminho)
        assert mascara.dtype == np.uint8
        assert mascara.shape == (lado, lado)
        assert set(np.unique(mascara)).issubset({0, 1})

    assert (raiz_split / ARQUIVO_METADADOS_PREDICOES).is_file()
    # A validação é o único split com mapa de probabilidade (decisão da
    # pesquisadora no checkpoint do 03-06); aqui ela deve existir.
    assert (raiz_split / SUBPASTA_MASCARA).is_dir()
    assert (raiz_split / SUBPASTA_PROBABILIDADE).is_dir()
