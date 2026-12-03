"""Avaliação da Trilha A no teste congelado e na validação externa (CLS-04, D-60, D-61).

Mede as três tarefas de classificação (`binaria`, `ternaria`, `subtipo`) com
sensibilidade, especificidade e AUC, cada número com IC por bootstrap, e a
tarefa binária também sobre as 200 imagens do `split_externo.csv`. É o
entregável que o artigo cita, e cada decisão abaixo é contrato.

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/avaliacao/avaliar_classificacao.py \\
        --checkpoint <raiz_saida>/<execucao>/melhor.pth \\
        --config 04-experimentos/configuracoes/resnet50-binaria.yaml \\
        [--split teste|externo] [--destino <pasta>] [--device cuda]

POR QUE ESTA CLI MORA EM `avaliacao/`, E NÃO EM `treinamento/` (D-22)
--------------------------------------------------------------------
O teste congelado só é legível por `avaliacao.dados_avaliacao`, e a direção de
import é fixa: `avaliacao` importa `treinamento`, nunca o contrário (teste AST
em `test_dados.py`). Um `--split teste` em `treinamento/` exigiria abrir a
guarda de `carregar_split`, e a guarda deixaria de existir. Aqui nada é
reimplementado: modelo, conjunto de dados, decisão por limiar e métricas vêm de
`treinamento`, e os ICs vêm do bootstrap único do plano 05-02. A única coisa
nova é a ORIGEM dos registros.

POR QUE NÃO EXISTE OPÇÃO DE FORÇAR
---------------------------------
O teste é lido uma vez por modelo. A segunda execução no mesmo destino é
barrada por erro, e reavaliar exige apagar o diretório à mão: um ato
deliberado, visível no histórico do shell, e que cabe à pesquisadora, não à
execução. Uma flag tornaria a segunda leitura uma digitação. O diretório de
predições é criado ANTES da leitura do split, de propósito: uma falha no meio
da leitura deixa o diretório, e a tentativa seguinte é barrada em vez de ler o
teste de novo em silêncio.

A trava protege a LEITURA do teste, não o cálculo das métricas. As predições
(logits) ficam gravadas, e `--so-metricas` refaz as tabelas a partir delas sem
tocar imagem nem checkpoint — um defeito na tabela não custa uma segunda
leitura.

REGISTRO GLOBAL E GUARDA DE SPLIT (Phase 06.1: D-80, D-91, D-92)
----------------------------------------------------------------
A trava por diretório só vale para o MESMO `--destino`: quem reavaliava com outro
destino lia o teste de novo (WR-01 do 05-REVIEW). Depois das validações baratas e
ANTES do `mkdir` e de `carregar_split_de_avaliacao`, esta CLI (1) recusa
checkpoint treinado noutro split que o do `--config`
(`exigir_checkpoint_treinado_neste_split`: `exigir_pre_processamento_compativel`
ignora o caminho do split de propósito) e (2) reserva a leitura no registro
global (`reservar_leitura`, etapa `inferencia+avaliacao`), com o CSV do split
PEDIDO: o interno para `teste`, o `split_externo.csv` para `externo` — ler o
externo não gasta a leitura do teste. A recusa de (1) não consome a reserva; uma
falha depois dela a mantém. `--so-metricas` não lê o teste e não passa pelo
registro.

O QUE CADA TAREFA REPORTA
-------------------------
- `binaria` (positiva `AVC`) e `subtipo` (positiva `Bleeding = 1`, para manter
  coerência com a Trilha B, cuja positiva é hemorragia): sensibilidade,
  especificidade e AUC, mais a acurácia NA REGRA que decidiu (limiar).
- `ternaria`: sens/esp one-vs-rest (OvR) POR CLASSE, as três linhas, mais a
  macro-média; a AUC principal é a OvR macro, com a AUC por classe junto.
  Nunca só a média: ela esconderia a sensibilidade de `Ischemia`. `weighted`
  não é reportado (inflado pela `Normal`, 67%).
- `externo` (só binária, D-61): tabela SEPARADA e nunca quebrada por classe. O
  `labels.csv` da External_Test é `image_id,Stroke` e não tem subtipo; a
  ausência vai para as limitações do artigo.

A CLS-03 é isquemia vs. hemorragia entre as positivas (D-60): a base não tem
rótulo de subtipo de hemorragia, e o texto do artigo precisa dizer QUAL
subtipo, com a limitação declarada.

LIMIAR, PRECISÃO E ÁRVORE LIMPA
-------------------------------
- O limiar vem do checkpoint (calibrado na validação, D-44). Sem limiar numa
  tarefa de 2 classes é erro, nunca um 0,5 implícito.
- A inferência usa a precisão (device e AMP) com que o limiar foi calibrado: a
  curva de Youden da binária é um platô (0,14 em AMP/GPU, 0,17 em FP32/CPU por
  duas imagens a ~0,001 da grade), e outra precisão muda a decisão de imagens
  na fronteira. Checkpoints novos gravam `device_calibracao`/`amp_calibracao`;
  os de 18-19/11 são anteriores e usam `treino.device`/`treino.usar_amp` da
  configuração gravada. `--device` diferente do da calibração é erro. Este
  módulo não importa `treinamento.inferencia` de propósito: ela fixa
  `CUBLAS_WORKSPACE_CONFIG` ao ser importada, e a calibração rodou sem ela.
- O teste só é lido com a árvore git limpa (D-13). Árvore suja é erro, sem
  opção que contorne, antes de qualquer registro ser lido.

Bootstrap (D-67): 2.000 reamostragens, percentil, IC de 95%, unidade = imagem,
estratificado pelo rótulo verdadeiro, semente 42. Sem PatientID, fatias do
mesmo paciente entram como independentes e a largura do IC é SUBESTIMADA —
declarável, não corrigível pelo IC por imagem.

IC POR PSEUDO-PACIENTE (Phase 06.1-13: D-79, ao lado do D-67)
-------------------------------------------------------------
Com `--pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv` (também em
`--so-metricas`), cada métrica ganha, no bloco `sensibilidade_por_pseudo_paciente`,
o IC que reamostra pseudo-pacientes (unidade = `pseudo_paciente`), estratificado
pela CLASSE DO GRUPO (D-74), não pelo rótulo da imagem — mesma função
`ic_de_metrica`, só com `grupos=`. A estimativa pontual é a mesma e o IC por imagem
não muda. No externo valem os grupos `pe*` (`externo_positivo`/`externo_negativo`),
e a tabela continua sem quebra por classe (D-61). Imagem sem pseudo-paciente é erro,
nunca grupo unitário implícito; como a cobertura só se confere depois de ler o split,
o erro vem com os logits já gravados e `--so-metricas` refaz as tabelas.

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

# D-16: `04-experimentos` começa com dígito e nunca pode ser pacote; rodado
# como script, o diretório pai precisa entrar no sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avaliacao.bootstrap import (  # noqa: E402
    METODO,
    N_REAMOSTRAGENS,
    NIVEL_CONFIANCA,
    SEMENTE_PADRAO,
    UNIDADE_DE_REAMOSTRAGEM,
    UNIDADE_DE_REAMOSTRAGEM_GRUPO,
    ResultadoIC,
    ic_de_metrica,
)
from avaliacao.dados_avaliacao import (  # noqa: E402
    SPLITS_DE_AVALIACAO,
    carregar_split_de_avaliacao,
)
from avaliacao.mapa_pseudo_pacientes import (  # noqa: E402
    ler_pseudo_pacientes,
    unidades_das_imagens,
)
from avaliacao.registro_leituras import (  # noqa: E402
    caminho_split_do_checkpoint,
    exigir_checkpoint_treinado_neste_split,
    raiz_do_registro,
    reservar_leitura,
)
from preprocessamento.materializar import raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoExperimento,
    carregar_configuracao,
    configuracao_como_dicionario,
    resolver_raiz_saida,
)
from treinamento.conjunto_dados import (  # noqa: E402
    ConjuntoClassificacao,
    rotulos_da_tarefa,
)
from treinamento.dados import RegistroSplit  # noqa: E402
from treinamento.laco_classificacao import (  # noqa: E402
    exigir_limiar_coerente,
    predizer_classes,
)
from treinamento.metricas_classificacao import (  # noqa: E402
    auc_binaria,
    auc_ovr_macro,
    auc_ovr_por_classe,
    especificidade,
    matriz_de_confusao,
    sensibilidade,
)
from treinamento.modelo_classificacao import (  # noqa: E402
    construir_resnet50,
    normalizar_imagenet,
)
from treinamento.proveniencia import commit_git, estado_da_arvore  # noqa: E402
from treinamento.sementes import fixar_sementes, semear_worker  # noqa: E402

# Derivada da localização deste módulo, nunca do cwd.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

SPLIT_PADRAO: str = "teste"
SPLIT_EXTERNO: str = "externo"
# Etapa da chave do registro (D-91): esta CLI infere e avalia numa passada só.
ETAPA_REGISTRO: str = "inferencia+avaliacao"
# D-61: a External_Test só tem rótulo binário.
TAREFA_DO_EXTERNO: str = "binaria"
ARQUIVO_SPLIT_EXTERNO: str = "split_externo.csv"

SUBPASTA_PREDICOES: str = "predicoes"
SUBPASTA_RESULTADOS: str = "resultados"
ARQUIVO_PREDICOES: str = "predicoes.csv"
ARQUIVO_METADADOS: str = "predicoes.json"
ARQUIVO_RESULTADOS_JSON: str = "resultados.json"
ARQUIVO_RESULTADOS_CSV: str = "resultados.csv"
ARQUIVO_RESULTADOS_MD: str = "TABELA.md"

CLASSE_POSITIVA_DO_SUBTIPO: str = "Bleeding"
ESQUEMA_MULTICLASSE: str = "OvR"
NOME_DA_LINHA_MACRO: str = "macro (OvR)"
NOME_DA_LINHA_GLOBAL: str = "global"

# IC por pseudo-paciente (Phase 06.1-13, D-79): bloco OPCIONAL ao lado do IC por
# imagem, que é o principal (D-67) e não muda.
CHAVE_SENSIBILIDADE: str = "sensibilidade_por_pseudo_paciente"
NOTA_SENSIBILIDADE: str = "análise de sensibilidade (D-79); o IC principal é por imagem (D-67)"
ESTRATO_DA_SENSIBILIDADE: str = "classe_do_grupo"
NOME_DA_UNIDADE_PRINCIPAL: str = UNIDADE_DE_REAMOSTRAGEM


# ---------------------------------------------------------------------------
# Guardas anteriores à leitura do teste
# ---------------------------------------------------------------------------


def exigir_arvore_limpa(repositorio: Path) -> None:
    """D-13: a leitura única do teste só acontece com a árvore git limpa.

    A mesma regra e a mesma mensagem de `inferir_teste.exigir_arvore_limpa`,
    reescritas aqui porque importar aquele módulo traria `CUBLAS_WORKSPACE_CONFIG`
    para este processo (ver a docstring do módulo).
    """
    estado = estado_da_arvore(repositorio)
    if estado["arvore_suja"]:
        sujos = "\n  ".join(estado["arquivos_sujos"])
        raise RuntimeError(
            f"a árvore git em {repositorio} está suja; o teste congelado só é "
            "lido com a árvore limpa, para que os números sejam rastreáveis até "
            "um commit (D-13). Commite ou remova as pendências e rode de novo. "
            f"Pendências (git status --porcelain):\n  {sujos}"
        )


def exigir_split_da_cli(split: str) -> None:
    """Falha fechada (D-18): só `teste` e `externo`, sem normalizar."""
    if split not in SPLITS_DE_AVALIACAO:
        raise ValueError(
            f"split deve ser um de {sorted(SPLITS_DE_AVALIACAO)}; recebido {split!r}. "
            "Treino e validação nunca são avaliados por esta CLI."
        )


def exigir_split_compativel_com_a_tarefa(split: str, tarefa: str) -> None:
    """D-61: o externo é só da binária; ternária e subtipo não têm rótulo lá."""
    if split == SPLIT_EXTERNO and tarefa != TAREFA_DO_EXTERNO:
        raise ValueError(
            f"o split externo só se avalia na tarefa {TAREFA_DO_EXTERNO!r} (D-61): "
            "o labels.csv da External_Test é binário e não tem subtipo; "
            f"recebido checkpoint da tarefa {tarefa!r}."
        )


def carregar_checkpoint_classificacao(caminho: Path) -> dict[str, Any]:
    """Lê o checkpoint com `weights_only=True` e exige os campos que a avaliação usa."""
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"checkpoint ausente em {caminho}")
    ckpt = torch.load(caminho, weights_only=True, map_location="cpu")
    ausentes = [
        chave
        for chave in ("estado_modelo", "tarefa", "n_classes", "nomes_classes", "configuracao")
        if chave not in ckpt
    ]
    if ausentes:
        raise ValueError(
            f"o checkpoint {caminho.name} não grava {ausentes}; não é um "
            "checkpoint da Trilha A deste laço"
        )
    return ckpt


def exigir_tarefa_coerente(config: ConfiguracaoExperimento, ckpt: dict[str, Any]) -> None:
    """A tarefa e o `n_classes` vêm do checkpoint; o `--config` tem de concordar."""
    if config.classificacao is None:
        raise ValueError("--config não declara o bloco `classificacao`; recebido None")
    if config.classificacao.tarefa != ckpt["tarefa"]:
        raise ValueError(
            f"o --config é da tarefa {config.classificacao.tarefa!r} e o checkpoint "
            f"da tarefa {ckpt['tarefa']!r}"
        )
    if int(config.classificacao.n_classes) != int(ckpt["n_classes"]):
        raise ValueError(
            f"o --config tem n_classes={config.classificacao.n_classes} e o "
            f"checkpoint {ckpt['n_classes']}"
        )


def _comparavel(bloco: Any, ignorar: frozenset[str] = frozenset()) -> Any:
    """Round-trip de JSON (tuplas viram listas, como no checkpoint) sem caminhos."""
    conteudo = json.loads(json.dumps(bloco))
    if ignorar and isinstance(conteudo, dict):
        conteudo = {k: v for k, v in conteudo.items() if k not in ignorar}
    return conteudo


def exigir_pre_processamento_compativel(
    config: ConfiguracaoExperimento, ckpt: dict[str, Any]
) -> None:
    """`janela` e `preprocessamento` do --config têm de ser os que o modelo viu.

    Mesma regra de `inferencia.exigir_configuracao_compativel`, sem importar
    aquele módulo (ver a docstring). Os dois caminhos de arquivo ficam de fora:
    mudam QUAIS imagens, não COMO.
    """
    atual = configuracao_como_dicionario(config)
    gravada = ckpt["configuracao"]
    fora = frozenset({"caminho_exclusoes", "caminho_split_interno"})
    for bloco in ("janela", "preprocessamento"):
        if bloco not in gravada:
            raise ValueError(f"o checkpoint não grava o bloco {bloco!r} da configuração")
        ignorar = fora if bloco == "preprocessamento" else frozenset()
        do_config, do_ckpt = _comparavel(atual[bloco], ignorar), _comparavel(gravada[bloco], ignorar)
        if do_config != do_ckpt:
            raise ValueError(
                f"o bloco {bloco!r} do --config diverge do gravado no checkpoint; "
                "as entradas sairiam de um pré-processamento que o modelo nunca viu.\n"
                f"  no --config:   {json.dumps(do_config, sort_keys=True, ensure_ascii=False)}\n"
                f"  no checkpoint: {json.dumps(do_ckpt, sort_keys=True, ensure_ascii=False)}"
            )


@dataclass(frozen=True)
class Precisao:
    """Precisão da inferência: a da calibração do limiar, não uma escolha livre."""

    device: str
    amp: bool
    origem: str  # "checkpoint" | "configuracao_gravada"


def resolver_precisao(ckpt: dict[str, Any], device_pedido: str | None) -> Precisao:
    """Precisão com que o limiar foi calibrado; `--device` divergente é `ValueError`.

    Com `device_calibracao` e `amp_calibracao` no checkpoint, são eles. Sem
    eles (execuções anteriores ao commit 6876dc6), `treino.device` e
    `treino.usar_amp` da configuração gravada, com AMP efetivo só em `cuda` —
    a regra que `laco_classificacao.treinar` aplicou.
    """
    if "device_calibracao" in ckpt and "amp_calibracao" in ckpt:
        device = torch.device(str(ckpt["device_calibracao"])).type
        amp = bool(ckpt["amp_calibracao"])
        origem = "checkpoint"
    else:
        treino = ckpt["configuracao"].get("treino")
        if not isinstance(treino, dict) or "device" not in treino or "usar_amp" not in treino:
            raise ValueError(
                "o checkpoint não declara a precisão da calibração (device_calibracao/"
                "amp_calibracao) nem treino.device/treino.usar_amp na configuração gravada"
            )
        device = torch.device(str(treino["device"])).type
        amp = bool(treino["usar_amp"]) and device == "cuda"
        origem = "configuracao_gravada"
    if device_pedido is not None and torch.device(device_pedido).type != device:
        raise ValueError(
            f"--device {device_pedido!r} difere do device da calibração do limiar "
            f"({device!r}): outra precisão muda a decisão de imagens na fronteira do limiar"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "o limiar foi calibrado em cuda e CUDA não está disponível; "
            "inferir em outro device mudaria a decisão na fronteira"
        )
    return Precisao(device=device, amp=amp, origem=origem)


def caminho_do_split(
    config: ConfiguracaoExperimento, split: str, repositorio: Path
) -> Path:
    """CSV do split: o interno para `teste`; o irmão `split_externo.csv` para `externo`."""
    interno = Path(config.preprocessamento.caminho_split_interno)
    if not interno.is_absolute():
        interno = Path(repositorio) / interno
    return interno if split != SPLIT_EXTERNO else interno.with_name(ARQUIVO_SPLIT_EXTERNO)


# ---------------------------------------------------------------------------
# Inferência: logits, na precisão da calibração
# ---------------------------------------------------------------------------


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Mesma conta de `laco_classificacao._softmax`: float32 → torch → float64."""
    return torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float32)), dim=1).numpy().astype(
        np.float64
    )


def inferir_logits(
    modelo: torch.nn.Module,
    registros: Sequence[RegistroSplit],
    rotulos: Sequence[int],
    *,
    config: ConfiguracaoExperimento,
    raiz_cache: Path,
    precisao: Precisao,
) -> np.ndarray:
    """Logits `(n, n_classes)` float32, na ordem dos `registros`.

    Espelha `laco_classificacao._avaliar` — mesmo conjunto sem augmentação,
    mesmo `batch_size`, `autocast` no mesmo device, logits em float32 — para que
    a decisão no limiar reproduza a da calibração imagem a imagem.
    """
    dispositivo = torch.device(precisao.device)
    conjunto = ConjuntoClassificacao(
        list(registros), list(rotulos), raiz_cache, config.janela,
        normalizar=normalizar_imagenet,
    )
    carregador = DataLoader(
        conjunto, batch_size=config.treino.batch_size, shuffle=False,
        num_workers=config.treino.n_workers, worker_init_fn=semear_worker,
        pin_memory=dispositivo.type == "cuda",
    )
    modelo = modelo.to(dispositivo)
    modelo.eval()
    saidas: list[np.ndarray] = []
    with torch.no_grad():
        for entradas, _alvos in carregador:
            entradas = entradas.to(dispositivo, non_blocking=True)
            with autocast(dispositivo.type, enabled=precisao.amp):
                logits = modelo(entradas)
            saidas.append(logits.float().cpu().numpy())
    return np.concatenate(saidas)


# ---------------------------------------------------------------------------
# Métricas com IC
# ---------------------------------------------------------------------------


def _ic(
    metrica: Callable[[np.ndarray], float],
    rotulos: np.ndarray,
    *,
    semente: int,
    n_reamostragens: int,
    unidades: tuple[Sequence[str], Sequence[str]] | None = None,
) -> ResultadoIC:
    """IC da métrica pela máquina única do 05-02, estratificado pelo rótulo.

    A unidade é o ÍNDICE da imagem: a métrica fecha sobre os vetores já
    calculados (rótulos, predições, probabilidades) e recebe os índices
    reamostrados. A estratificação garante que nenhuma réplica fique sem uma
    classe, o que tornaria a AUC indefinida.

    Com `unidades = (pseudo-paciente, classe do grupo)` por imagem (D-79), a
    unidade reamostrada passa a ser o pseudo-paciente e o estrato, a classe do
    GRUPO (D-74), não o rótulo da imagem: a mesma função, só com `grupos=`.
    """
    if unidades is None:
        return ic_de_metrica(
            np.arange(len(rotulos)), metrica, semente=semente,
            n_reamostragens=n_reamostragens, estratificar_por=rotulos,
        )
    return ic_de_metrica(
        np.arange(len(rotulos)), metrica, semente=semente,
        n_reamostragens=n_reamostragens, grupos=list(unidades[0]),
        estratificar_por=list(unidades[1]),
    )


def _celula(resultado: ResultadoIC) -> dict[str, Any]:
    celula = {
        "valor": resultado.estimativa,
        "inferior": resultado.inferior,
        "superior": resultado.superior,
        "n_descartes": resultado.n_descartes,
    }
    # Só o IC por pseudo-paciente tem `n_grupos`: a célula por imagem não muda.
    if resultado.n_grupos is not None:
        celula["n_grupos"] = resultado.n_grupos
    return celula


def nome_da_acuracia(limiar: float | None) -> str:
    """A acurácia SEMPRE nomeia a regra: nunca `acuracia` sozinha."""
    return "acuracia_argmax" if limiar is None else f"acuracia_no_limiar_{limiar:.2f}"


def calcular_resultados(
    rotulos: Sequence[int],
    logits: np.ndarray,
    *,
    nomes_classes: Sequence[str],
    limiar: float | None,
    semente: int = SEMENTE_PADRAO,
    n_reamostragens: int = N_REAMOSTRAGENS,
    unidades: tuple[Sequence[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Linhas de resultado, cada métrica com `(valor, inferior, superior)`. Pura.

    `unidades = (pseudo-paciente, classe do grupo)`, um de cada por imagem na ordem
    dos `rotulos`, acrescenta o bloco `sensibilidade_por_pseudo_paciente` (D-79):
    as MESMAS métricas, com o IC que reamostra pseudo-pacientes. A estimativa
    pontual é a mesma; o bloco principal (por imagem, D-67) é calculado igual,
    com ou sem `unidades`.
    """
    rotulos = np.asarray(rotulos, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float32)
    n_classes = len(nomes_classes)
    if logits.ndim != 2 or logits.shape != (len(rotulos), n_classes):
        raise ValueError(
            f"logits deve ter forma ({len(rotulos)}, {n_classes}); recebido {logits.shape}"
        )
    if unidades is not None and not (len(unidades[0]) == len(unidades[1]) == len(rotulos)):
        raise ValueError(
            f"unidades deve ter um pseudo-paciente e uma classe do grupo por imagem "
            f"({len(rotulos)}); recebido {len(unidades[0])} e {len(unidades[1])}"
        )
    probabilidades = _softmax(logits)
    preditos = predizer_classes(probabilidades, limiar=limiar)
    kw = {"semente": semente, "n_reamostragens": n_reamostragens}

    def confusao(indices: np.ndarray) -> np.ndarray:
        return matriz_de_confusao(rotulos[indices], preditos[indices], n_classes)

    def acuracia(indices: np.ndarray) -> float:
        return float((preditos[indices] == rotulos[indices]).mean())

    nome_acuracia = nome_da_acuracia(limiar)

    def montar(
        celula_de: Callable[[Callable[[np.ndarray], float]], dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Linhas e acurácia, com a unidade de IC que `celula_de` aplica a cada métrica."""
        acuracia_global = {nome_acuracia: celula_de(acuracia)}
        if n_classes == 2:
            prob_positiva = probabilidades[:, 1]
            metricas = {
                "sensibilidade": celula_de(lambda i: sensibilidade(confusao(i), 1)),
                "especificidade": celula_de(lambda i: especificidade(confusao(i), 1)),
                "auc": celula_de(lambda i: auc_binaria(rotulos[i], prob_positiva[i])),
            }
            return [{"nome": NOME_DA_LINHA_GLOBAL, "metricas": metricas}], acuracia_global

        linhas = []
        for classe, nome in enumerate(nomes_classes):
            linhas.append(
                {
                    "nome": nome,
                    "metricas": {
                        "sensibilidade": celula_de(lambda i, c=classe: sensibilidade(confusao(i), c)),
                        "especificidade": celula_de(
                            lambda i, c=classe: especificidade(confusao(i), c)
                        ),
                        "auc": celula_de(
                            lambda i, c=classe: auc_ovr_por_classe(rotulos[i], probabilidades[i])[c]
                        ),
                    },
                }
            )

        def macro(funcao: Callable[[np.ndarray, int], float]) -> Callable[[np.ndarray], float]:
            return lambda i: float(np.mean([funcao(confusao(i), c) for c in range(n_classes)]))

        linhas.append(
            {
                "nome": NOME_DA_LINHA_MACRO,
                "metricas": {
                    "sensibilidade": celula_de(macro(sensibilidade)),
                    "especificidade": celula_de(macro(especificidade)),
                    "auc": celula_de(lambda i: auc_ovr_macro(rotulos[i], probabilidades[i])),
                },
            }
        )
        return linhas, acuracia_global

    linhas, acuracia_global = montar(lambda metrica: _celula(_ic(metrica, rotulos, **kw)))
    matriz = confusao(np.arange(len(rotulos)))
    resultado: dict[str, Any] = {
        "linhas": linhas,
        "acuracia": acuracia_global,
        "matriz_de_confusao": matriz.tolist(),
        "contagens_verdadeiras": np.bincount(rotulos, minlength=n_classes).tolist(),
        "regra_de_decisao": "argmax" if limiar is None else "limiar_na_positiva",
        "limiar": limiar,
    }
    if unidades is not None:
        linhas_g, acuracia_g = montar(
            lambda metrica: _celula(_ic(metrica, rotulos, unidades=unidades, **kw))
        )
        resultado[CHAVE_SENSIBILIDADE] = {
            "unidade_de_reamostragem": UNIDADE_DE_REAMOSTRAGEM_GRUPO,
            "estratificado_por": ESTRATO_DA_SENSIBILIDADE,
            "nota": NOTA_SENSIBILIDADE,
            "n_grupos": len(set(unidades[0])),
            "linhas": linhas_g,
            "acuracia": acuracia_g,
        }
    return resultado


# ---------------------------------------------------------------------------
# Apresentação
# ---------------------------------------------------------------------------


def _fmt(celula: dict[str, Any]) -> str:
    def numero(valor: float) -> str:
        return f"{valor:.4f}".replace(".", ",")

    return f"{numero(celula['valor'])} [{numero(celula['inferior'])}; {numero(celula['superior'])}]"


def tabela_markdown(resultado: dict[str, Any]) -> str:
    """Tabela do artigo: `valor [IC inf; IC sup]` em toda célula de métrica."""
    meta = resultado["identificacao"]
    boot = resultado["bootstrap"]
    tarefa, split = meta["tarefa"], meta["split"]
    titulo = "Validação externa" if split == SPLIT_EXTERNO else "Teste congelado"
    linhas = [
        f"# Trilha A, tarefa `{tarefa}`: {titulo}",
        "",
        f"- Imagens: {meta['n_imagens']} (contagem por classe: "
        + ", ".join(
            f"{nome} {n}"
            for nome, n in zip(meta["nomes_classes"], resultado["contagens_verdadeiras"])
        )
        + ")",
    ]
    if resultado["limiar"] is None:
        linhas.append(
            f"- Decisão: `argmax` sobre os logits; esquema multiclasse {ESQUEMA_MULTICLASSE}, "
            "macro-média simples (sem `weighted`)."
        )
    else:
        positiva = meta["nomes_classes"][1]
        linhas.append(
            f"- Decisão: limiar {str(resultado['limiar']).replace('.', ',')} na probabilidade "
            f"da classe positiva, calibrado na validação (Youden)."
        )
        linhas.append(f"- Classe positiva: `{positiva} = 1`.")
        if tarefa == "subtipo":
            linhas.append(
                "- Subtipo = isquemia vs. hemorragia entre as positivas (D-60); `Bleeding = 1`, "
                "coerente com a Trilha B."
            )
    if split == SPLIT_EXTERNO:
        linhas.append(
            "- Só a tarefa binária, sem quebra por classe (D-61): a External_Test não tem subtipo."
        )
    linhas.append(
        f"- IC de {int(boot['nivel_confianca'] * 100)}% por bootstrap {boot['metodo']}, "
        f"{boot['n_reamostragens']} reamostragens, unidade = {boot['unidade_de_reamostragem']}, "
        f"estratificado pelo rótulo verdadeiro, semente {boot['semente']}."
    )
    linhas.append(
        f"- Precisão da inferência: device `{meta['device']}`, AMP "
        f"{'ligado' if meta['amp'] else 'desligado'} (a da calibração do limiar)."
    )
    linhas += [
        "",
        "| Linha | Sensibilidade | Especificidade | AUC |",
        "|---|---|---|---|",
    ]
    for linha in resultado["linhas"]:
        m = linha["metricas"]
        linhas.append(
            f"| {linha['nome']} | {_fmt(m['sensibilidade'])} | {_fmt(m['especificidade'])} "
            f"| {_fmt(m['auc'])} |"
        )
    linhas += ["", "| Acurácia (regra) | Valor [IC inf; IC sup] |", "|---|---|"]
    for nome, celula in resultado["acuracia"].items():
        linhas.append(f"| `{nome}` | {_fmt(celula)} |")
    if CHAVE_SENSIBILIDADE in resultado:
        linhas += _secao_por_pseudo_paciente(resultado)
    linhas.append("")
    return "\n".join(linhas)


def _secao_por_pseudo_paciente(resultado: dict[str, Any]) -> list[str]:
    """As duas unidades lado a lado, cada coluna nomeando a sua (D-79 ao lado de D-67)."""
    bloco = resultado[CHAVE_SENSIBILIDADE]
    por_imagem = f"IC por imagem (unidade = {NOME_DA_UNIDADE_PRINCIPAL})"
    por_grupo = f"IC por pseudo-paciente (unidade = {bloco['unidade_de_reamostragem']})"
    linhas = [
        "",
        "## IC por pseudo-paciente: análise de sensibilidade (D-79)",
        "",
        f"- IC principal: por imagem (D-67). Sensibilidade: reamostra {bloco['n_grupos']} "
        f"pseudo-pacientes, estratificado pela {bloco['estratificado_por'].replace('_', ' ')}, "
        "com as mesmas reamostragens e a mesma semente; a estimativa pontual é a mesma.",
        "",
        f"| Linha | Métrica | {por_imagem} | {por_grupo} |",
        "|---|---|---|---|",
    ]
    for linha, linha_g in zip(resultado["linhas"], bloco["linhas"], strict=True):
        for metrica, celula in linha["metricas"].items():
            linhas.append(
                f"| {linha['nome']} | {metrica} | {_fmt(celula)} "
                f"| {_fmt(linha_g['metricas'][metrica])} |"
            )
    for nome, celula in resultado["acuracia"].items():
        linhas.append(f"| {NOME_DA_LINHA_GLOBAL} | `{nome}` | {_fmt(celula)} | {_fmt(bloco['acuracia'][nome])} |")
    return linhas


COLUNAS_RESULTADOS_CSV: tuple[str, ...] = (
    "tarefa", "split", "linha", "metrica", "valor", "inferior", "superior", "n_descartes",
)
# Só quando há o bloco por pseudo-paciente: o cabeçalho sem o argumento não muda.
COLUNAS_RESULTADOS_CSV_COM_GRUPOS: tuple[str, ...] = (*COLUNAS_RESULTADOS_CSV, "unidade", "n_grupos")


def linhas_csv(resultado: dict[str, Any]) -> list[dict[str, Any]]:
    """Linhas do CSV. Com o bloco por pseudo-paciente, toda linha ganha `unidade` e `n_grupos`."""
    meta = resultado["identificacao"]
    com_grupos = CHAVE_SENSIBILIDADE in resultado

    def registro(nome_linha: str, metrica: str, celula: dict[str, Any], unidade: str) -> dict[str, Any]:
        saida = {
            "tarefa": meta["tarefa"], "split": meta["split"], "linha": nome_linha,
            "metrica": metrica, **celula,
        }
        if com_grupos:
            saida["unidade"] = unidade
            saida.setdefault("n_grupos", "")
        return saida

    def percorrer(origem: dict[str, Any], unidade: str) -> list[dict[str, Any]]:
        saida = [
            registro(linha["nome"], metrica, celula, unidade)
            for linha in origem["linhas"]
            for metrica, celula in linha["metricas"].items()
        ]
        saida += [
            registro(NOME_DA_LINHA_GLOBAL, metrica, celula, unidade)
            for metrica, celula in origem["acuracia"].items()
        ]
        return saida

    saida = percorrer(resultado, NOME_DA_UNIDADE_PRINCIPAL)
    if com_grupos:
        bloco = resultado[CHAVE_SENSIBILIDADE]
        saida += percorrer(bloco, bloco["unidade_de_reamostragem"])
    return saida


# ---------------------------------------------------------------------------
# Escrita de artefatos
# ---------------------------------------------------------------------------


def _gravar_texto(destino: Path, conteudo: str) -> None:
    """UTF-8, `\\n` explícito, atômica (temporário + `replace`)."""
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        with temporario.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(conteudo)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def _gravar_csv(destino: Path, colunas: Sequence[str], linhas: Sequence[dict[str, Any]]) -> None:
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        with temporario.open("w", encoding="utf-8", newline="") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(colunas), lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(linhas)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def _sha256(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with Path(caminho).open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def colunas_de_logits(n_classes: int) -> list[str]:
    return [f"logit_{k}" for k in range(n_classes)]


def gravar_predicoes(
    raiz_split: Path,
    registros: Sequence[RegistroSplit],
    rotulos: Sequence[int],
    logits: np.ndarray,
    metadados: dict[str, Any],
) -> None:
    """`predicoes.csv` com LOGITS por amostra (nunca só a classe) e `predicoes.json`.

    Cada logit é gravado com `repr` do float: o float32 volta bit a bit na
    leitura, e é o que permite refazer a decisão e o IC sem reinferir.
    """
    n_classes = logits.shape[1]
    colunas = ["id", "grupo", "classe", "rotulo", *colunas_de_logits(n_classes)]
    linhas = []
    for registro, rotulo, vetor in zip(registros, rotulos, logits):
        linha: dict[str, Any] = {
            "id": registro.id, "grupo": registro.grupo, "classe": registro.classe,
            "rotulo": int(rotulo),
        }
        linha.update({f"logit_{k}": repr(float(v)) for k, v in enumerate(vetor)})
        linhas.append(linha)
    _gravar_csv(raiz_split / ARQUIVO_PREDICOES, colunas, linhas)
    _gravar_texto(
        raiz_split / ARQUIVO_METADADOS,
        json.dumps(metadados, ensure_ascii=False, indent=2) + "\n",
    )


def ler_predicoes(raiz_split: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, dict[str, Any]]:
    """Linhas, rótulos, logits float32 e metadados de um diretório de predições."""
    metadados = json.loads((raiz_split / ARQUIVO_METADADOS).read_text(encoding="utf-8"))
    with (raiz_split / ARQUIVO_PREDICOES).open(encoding="utf-8", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    colunas = colunas_de_logits(int(metadados["n_classes"]))
    rotulos = np.array([int(linha["rotulo"]) for linha in linhas], dtype=np.int64)
    logits = np.array(
        [[float(linha[c]) for c in colunas] for linha in linhas], dtype=np.float32
    )
    if len(linhas) != int(metadados["n_imagens"]):
        raise ValueError(
            f"{ARQUIVO_PREDICOES} tem {len(linhas)} linhas e o metadado diz "
            f"{metadados['n_imagens']}"
        )
    return linhas, rotulos, logits, metadados


def gravar_resultados(
    raiz_predicoes: Path,
    raiz_resultados: Path,
    *,
    repositorio: Path = RAIZ_REPOSITORIO,
    n_reamostragens: int = N_REAMOSTRAGENS,
    caminho_pseudo_pacientes: Path | None = None,
) -> dict[str, Any]:
    """Métricas e tabelas a partir das predições gravadas — não toca imagem.

    Recusa um destino de resultados que já exista: as tabelas citáveis não são
    sobrescritas em silêncio (apague o diretório à mão se for refazer).

    Com `caminho_pseudo_pacientes` (o `pseudo_pacientes.csv` do split v2), cada
    métrica ganha também o IC por pseudo-paciente (D-79), com os grupos do split
    das predições (`pe*` no externo). Imagem sem pseudo-paciente é `ValueError`
    ANTES de criar o destino: os logits já estão gravados e esta função refaz as
    tabelas sem uma segunda leitura do teste.
    """
    if raiz_resultados.exists():
        raise ValueError(
            f"já existem resultados em {raiz_resultados}; esta CLI não sobrescreve. "
            "Para refazê-los a partir das predições, apague esse diretório à mão."
        )
    linhas_predicoes, rotulos, logits, meta = ler_predicoes(raiz_predicoes)
    limiar = None if meta["limiar"] is None else float(meta["limiar"])
    unidades = None
    if caminho_pseudo_pacientes is not None:
        caminho_pseudo_pacientes = Path(caminho_pseudo_pacientes).absolute()
        mapa = ler_pseudo_pacientes(caminho_pseudo_pacientes, str(meta["split"]))
        grupos, classes = unidades_das_imagens(
            [(linha["grupo"], linha["id"]) for linha in linhas_predicoes], mapa
        )
        unidades = (grupos, classes)
    resultado = calcular_resultados(
        rotulos, logits, nomes_classes=meta["nomes_classes"], limiar=limiar,
        semente=int(meta["semente"]), n_reamostragens=n_reamostragens, unidades=unidades,
    )
    resultado["identificacao"] = {
        chave: meta[chave]
        for chave in ("tarefa", "split", "n_imagens", "nomes_classes", "device", "amp")
    }
    resultado["bootstrap"] = {
        "n_reamostragens": n_reamostragens,
        "metodo": METODO,
        "nivel_confianca": NIVEL_CONFIANCA,
        "unidade_de_reamostragem": UNIDADE_DE_REAMOSTRAGEM,
        "semente": int(meta["semente"]),
        "estratificado_por": "rotulo_verdadeiro",
    }
    if resultado["limiar"] is None:
        resultado["esquema_multiclasse"] = ESQUEMA_MULTICLASSE
    resultado["proveniencia_das_predicoes"] = meta
    if caminho_pseudo_pacientes is not None:
        # D-79: de onde saíram os grupos do bloco de sensibilidade (congelado no 06.1-11).
        resultado["proveniencia_pseudo_pacientes"] = {
            "caminho": str(caminho_pseudo_pacientes),
            "sha256": _sha256(caminho_pseudo_pacientes),
            "split": str(meta["split"]),
        }
    estado = estado_da_arvore(repositorio)
    resultado["proveniencia_das_metricas"] = {
        "commit_git": commit_git(repositorio)["commit"],
        "arvore_suja": bool(estado["arvore_suja"]),
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    raiz_resultados.mkdir(parents=True, exist_ok=False)
    _gravar_texto(
        raiz_resultados / ARQUIVO_RESULTADOS_JSON,
        json.dumps(resultado, ensure_ascii=False, indent=2) + "\n",
    )
    colunas = COLUNAS_RESULTADOS_CSV_COM_GRUPOS if unidades is not None else COLUNAS_RESULTADOS_CSV
    _gravar_csv(raiz_resultados / ARQUIVO_RESULTADOS_CSV, colunas, linhas_csv(resultado))
    _gravar_texto(raiz_resultados / ARQUIVO_RESULTADOS_MD, tabela_markdown(resultado))
    return resultado


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------


def _resolver_caminho(valor: str) -> Path:
    """Relativo resolvido contra o REPOSITÓRIO, nunca contra o cwd."""
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho


def avaliar(
    caminho_checkpoint: Path,
    config: ConfiguracaoExperimento,
    *,
    split: str = SPLIT_PADRAO,
    destino: Path | None = None,
    device: str | None = None,
    repositorio: Path = RAIZ_REPOSITORIO,
    n_reamostragens: int = N_REAMOSTRAGENS,
    raiz_registro: Path,
    caminho_pseudo_pacientes: Path | None = None,
) -> Path:
    """Infere o split uma única vez, grava logits e tabelas; devolve a raiz das predições.

    `caminho_pseudo_pacientes` (o `pseudo_pacientes.csv` do split v2) acrescenta o
    IC por pseudo-paciente às tabelas (D-79). O arquivo é lido e validado ANTES da
    reserva (ausente ou malformado não consome a leitura); a cobertura das imagens,
    só depois de ler o split, e então com os logits já gravados.

    A ordem é contrato: split, árvore limpa, checkpoint (tarefa, limiar,
    precisão), compatibilidade tarefa/split, trava de execução única por
    diretório, guarda de split do checkpoint (D-92) e reserva no registro global
    (D-80) são conferidos ANTES de `carregar_split_de_avaliacao` — um erro em
    qualquer um deles não pode custar a leitura, e a reserva é o último passo:
    as recusas de pré-condição não a consomem. `repositorio` e `n_reamostragens`
    são parâmetros para que os testes apontem para um repositório git temporário
    e reduzam o bootstrap; a CLI usa os padrões do protocolo. `raiz_registro` é
    obrigatório e sem padrão: quem chama diz onde mora o registro global.
    """
    exigir_split_da_cli(split)
    exigir_arvore_limpa(Path(repositorio))

    caminho_checkpoint = Path(caminho_checkpoint).resolve()
    ckpt = carregar_checkpoint_classificacao(caminho_checkpoint)
    exigir_tarefa_coerente(config, ckpt)
    exigir_pre_processamento_compativel(config, ckpt)
    limiar = exigir_limiar_coerente(ckpt)
    precisao = resolver_precisao(ckpt, device)
    exigir_split_compativel_com_a_tarefa(split, str(ckpt["tarefa"]))
    if caminho_pseudo_pacientes is not None:
        caminho_pseudo_pacientes = Path(caminho_pseudo_pacientes).resolve()
        ler_pseudo_pacientes(caminho_pseudo_pacientes, split)

    destino = Path(destino).resolve() if destino else caminho_checkpoint.parent
    raiz_predicoes = destino / SUBPASTA_PREDICOES / split
    raiz_resultados = destino / SUBPASTA_RESULTADOS / split
    for raiz in (raiz_predicoes, raiz_resultados):
        if raiz.exists():
            raise ValueError(
                f"o split {split!r} já foi avaliado neste destino ({raiz}). Esta CLI não "
                "oferece opção de forçar: reavaliar é uma segunda leitura, e apagar o "
                "diretório à mão é decisão da pesquisadora."
            )

    # Mesmo ambiente da calibração: sementes do protocolo, cudnn como no treino.
    fixar_sementes(config.semente)
    modelo = construir_resnet50(int(ckpt["n_classes"]), None)
    modelo.load_state_dict(ckpt["estado_modelo"])

    commit_avaliacao = commit_git(Path(repositorio))["commit"]
    caminho_csv = caminho_do_split(config, split, Path(repositorio))
    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )

    # D-92, ANTES da reserva: o checkpoint foi treinado neste mesmo split? O que
    # se compara é o split INTERNO do config (o do treino), mesmo quando a
    # leitura é a do externo.
    exigir_checkpoint_treinado_neste_split(
        caminho_split_config=config.preprocessamento.caminho_split_interno,
        caminho_split_checkpoint=caminho_split_do_checkpoint(ckpt),
        repositorio=Path(repositorio),
    )
    # D-80: a trava é do split lido (o CSV do split pedido) e do modelo que o
    # lê, não do `--destino`.
    reservar_leitura(
        raiz_registro,
        caminho_split=caminho_csv,
        split=split,
        sha256_checkpoint=_sha256(caminho_checkpoint),
        etapa=ETAPA_REGISTRO,
        contexto={
            "destino": str(destino),
            "tarefa": str(ckpt["tarefa"]),
            "commit": commit_avaliacao,
        },
    )

    # O diretório nasce ANTES da leitura (ver a docstring do módulo).
    raiz_predicoes.mkdir(parents=True, exist_ok=False)
    # A ÚNICA leitura do split congelado neste módulo.
    brutos = carregar_split_de_avaliacao(caminho_csv, split)
    registros, rotulos, nomes = rotulos_da_tarefa(brutos, str(ckpt["tarefa"]))
    if list(nomes) != list(ckpt["nomes_classes"]):
        raise ValueError(
            f"as classes da tarefa ({list(nomes)}) divergem das do checkpoint "
            f"({list(ckpt['nomes_classes'])})"
        )
    logits = inferir_logits(
        modelo, registros, rotulos, config=config, raiz_cache=raiz_cache, precisao=precisao
    )
    metadados = {
        "tarefa": str(ckpt["tarefa"]),
        "nomes_classes": list(nomes),
        "n_classes": int(ckpt["n_classes"]),
        "split": split,
        "n_imagens": len(registros),
        "limiar": limiar,
        "regra_de_decisao": "argmax" if limiar is None else "limiar_na_positiva",
        "logits_gravados": True,
        "device": precisao.device,
        "amp": precisao.amp,
        "origem_da_precisao": precisao.origem,
        "device_calibracao": ckpt.get("device_calibracao"),
        "amp_calibracao": ckpt.get("amp_calibracao"),
        "batch_size": int(config.treino.batch_size),
        "semente": int(config.semente),
        "checkpoint": str(caminho_checkpoint),
        "checkpoint_sha256": _sha256(caminho_checkpoint),
        "epoca_do_checkpoint": int(ckpt["epoca"]),
        "nome_execucao": str(ckpt.get("nome_execucao")),
        "commit_git_treino": str(ckpt.get("commit_git")),
        "commit_git_avaliacao": commit_avaliacao,
        "arvore_suja_avaliacao": False,
        "versao_torch": str(torch.__version__),
        "caminho_split": str(caminho_csv),
        "sha256_split": _sha256(caminho_csv),
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    gravar_predicoes(raiz_predicoes, registros, rotulos, logits, metadados)
    gravar_resultados(
        raiz_predicoes, raiz_resultados, repositorio=Path(repositorio),
        n_reamostragens=n_reamostragens, caminho_pseudo_pacientes=caminho_pseudo_pacientes,
    )
    return raiz_predicoes


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso.

    Sem opção de forçar, sem limiar e sem tarefa: ver a docstring do módulo.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Avalia uma tarefa da Trilha A no teste congelado (ou a binária no "
            "externo) UMA vez, com IC por bootstrap (CLS-04, D-61)."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="melhor.pth CALIBRADO da tarefa")
    parser.add_argument("--config", required=True, help="YAML citável do experimento")
    parser.add_argument(
        "--split", default=SPLIT_PADRAO, choices=sorted(SPLITS_DE_AVALIACAO),
        help="`teste` (padrão) ou `externo` (só a binária, D-61)",
    )
    parser.add_argument(
        "--destino", default=None,
        help="raiz de predicoes/ e resultados/; por padrão, o diretório do checkpoint",
    )
    parser.add_argument(
        "--device", default=None,
        help="só pode coincidir com o device da calibração; por padrão, o dela",
    )
    parser.add_argument(
        "--pseudo-pacientes", default=None,
        help=(
            "pseudo_pacientes.csv do split v2 (02-dados/splits/v2/pseudo_pacientes.csv): "
            "acrescenta o IC por pseudo-paciente (sensibilidade, D-79) ao lado do IC por "
            "imagem, que não muda (D-67). Vale também com --so-metricas."
        ),
    )
    parser.add_argument(
        "--so-metricas", dest="so_metricas", action="store_true", default=False,
        help="refaz as tabelas das predições já gravadas; não lê imagem nem checkpoint",
    )
    return parser


def principal(argumentos: list[str] | None = None) -> int:
    opcoes = construir_parser().parse_args(argumentos)
    exigir_split_da_cli(opcoes.split)
    destino = Path(opcoes.destino).resolve() if opcoes.destino else Path(opcoes.checkpoint).resolve().parent
    caminho_pseudo_pacientes = (
        None if opcoes.pseudo_pacientes is None else _resolver_caminho(opcoes.pseudo_pacientes)
    )
    if opcoes.so_metricas:
        resultado = gravar_resultados(
            destino / SUBPASTA_PREDICOES / opcoes.split,
            destino / SUBPASTA_RESULTADOS / opcoes.split,
            caminho_pseudo_pacientes=caminho_pseudo_pacientes,
        )
        print(tabela_markdown(resultado))
        return 0
    config = carregar_configuracao(str(_resolver_caminho(opcoes.config)), [])
    raiz = avaliar(
        Path(opcoes.checkpoint), config, split=opcoes.split,
        destino=Path(opcoes.destino) if opcoes.destino else None, device=opcoes.device,
        raiz_registro=raiz_do_registro(resolver_raiz_saida(config.saida.raiz)),
        caminho_pseudo_pacientes=caminho_pseudo_pacientes,
    )
    print(f"avaliar_classificacao: predições (logits) em {raiz}")
    print((raiz.parent.parent / SUBPASTA_RESULTADOS / opcoes.split / ARQUIVO_RESULTADOS_MD).read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
