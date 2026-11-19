"""Inferência determinística da Trilha B: máscaras preditas da SEG-04 (D-42, D-44).

Critério 3 do ROADMAP, e o único da fase que precisa ser **provado** em vez de
declarado: rodar este script duas vezes sobre a mesma entrada produz `.npy`
byte a byte idênticos. Nesta fase a inferência roda só sobre `treino` e
`validacao` — o teste congelado é da Phase 5, por `avaliacao/` (D-22).

Uso
---
    source 01-ambiente/guarda_ambiente.sh && uv run python \\
        04-experimentos/treinamento/inferencia.py \\
        --checkpoint <raiz_saida>/<execucao>/melhor.pth \\
        --config 04-experimentos/configuracoes/unet-base.yaml \\
        --split validacao

O QUE É GRAVADO, E A ASSIMETRIA DELIBERADA DA PROBABILIDADE
-----------------------------------------------------------
Decisão de PROTOCOLO (checkpoint humano do plano 03-06, 2026-11-13), não de
implementação, e por isso escrita aqui em voz alta:

- **Máscara binária** `uint8` em {0, 1} para TODOS os splits, em
  `<destino>/predicoes/<split>/mascara/<grupo>/<id>.npy`.
- **Mapa de probabilidade** `float32` da classe hemorragia APENAS para o split
  `validacao`, em `<destino>/predicoes/<split>/probabilidade/<grupo>/<id>.npy`.
  NUNCA para o teste.

O porquê da assimetria: a probabilidade **na validação** é o que permite
produzir curva ROC/PR e discutir a escolha do limiar sem reinferir — que é o
que um revisor costuma pedir. Já a probabilidade **do teste** é exatamente o
artefato que torna fácil, meses depois, "experimentar outro limiar no teste" —
o garimpo que o congelamento do teste (D-22) existe para impedir. O que
protege o teste é o arquivo **não existir**, não a disciplina de quem o leria.
Por isso a autorização mora numa função única, `deve_gravar_probabilidade`, e
não há caminho de código que grave float32 sem passar por ela.

Ao lado das máscaras, dois artefatos por split:

- `predicoes.csv` — índice com `COLUNAS_PREDICOES`, no idioma de
  `materializar.escrever_csv` (`lineterminator="\\n"`). A coluna
  `caminho_probabilidade` existe SEMPRE e fica vazia quando não há: um CSV que
  mudasse de forma entre splits obrigaria a Phase 5 a sniffar o cabeçalho.
- `predicoes.json` — proveniência (T-03-17): limiar, checkpoint, época,
  commit, versão do torch, split, nº de imagens, device, determinismo,
  `caminho_split_interno` e `probabilidade_gravada`. É o que permite à Phase 5
  saber de onde veio cada máscara sem abrir o `.pth`, e sem adivinhar pelo
  disco se a probabilidade existe.

Sem pós-processamento morfológico (D-45).

DETERMINISMO: ESTA FUNÇÃO MORA AQUI E **NÃO** EM `sementes.py`
---------------------------------------------------------------
`fixar_determinismo` complementa `fixar_sementes` SÓ NA INFERÊNCIA (D-42).
`sementes.fixar_sementes` define deliberadamente o OPOSTO dos dois flags de
cuDNN (`benchmark=True`, `deterministic=False`) por causa da D-15, e a
docstring daquele módulo manda não trocar isso sem reabrir a decisão: no treino
o ganho de velocidade do autotuner vale mais que a reprodutibilidade bit a bit
de uma época intermediária. Na inferência é o contrário — o número é publicado.
Mover esta função para `sementes.py` ligaria determinismo estrito no treino.

A ordem no `principal` é `fixar_sementes(config.semente)` → `fixar_determinismo()`.

O LIMIAR VEM DO CHECKPOINT, E SÓ DELE
--------------------------------------
Não existe `--limiar` nesta CLI, de propósito: a D-44 diz que o limiar é
artefato da execução, calibrado na validação e congelado antes do teste.
Aceitá-lo na linha de comando permitiria garimpar um número melhor sem que
nada registrasse a tentativa. E `limiar is None` é ERRO, nunca um 0,5
implícito: esse é exatamente o estado de um treino interrompido antes da
calibração (`ultimo.pth` grava `None` para sempre — 03-05), e inferir assim
produziria máscaras indistinguíveis das calibradas.

Falha fechada (D-18): nenhum `try/except` largo.
"""

from __future__ import annotations

import os

# PRIMEIRA linha executável do módulo, antes de QUALQUER `import torch`: o
# cuBLAS lê esta variável na INICIALIZAÇÃO da biblioteca, e defini-la depois do
# import pode não ter efeito algum — o mesmo motivo já documentado para
# `PYTHONHASHSEED` em `sementes.py`. `setdefault` e não atribuição: um valor
# herdado do ambiente é checado (e recusado) por `fixar_determinismo`, em vez
# de sobrescrito em silêncio.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

# Rodado como script, o Python coloca `04-experimentos/treinamento/` em
# sys.path[0], e `from treinamento...` não resolve. Inserir o diretório pai
# (`04-experimentos/`) corrige isso. É a mesma consequência da D-16 já tratada
# em 04-experimentos/integridade/gerar_manifesto.py: `04-experimentos` começa
# com dígito e nunca pode ser um pacote.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessamento.materializar import escrever_csv, raiz_do_cache  # noqa: E402
from treinamento.configuracao import (  # noqa: E402
    ConfiguracaoExperimento,
    carregar_configuracao,
    configuracao_como_dicionario,
    resolver_contido,
    resolver_raiz_saida,
)
from treinamento.conjunto_dados import ConjuntoSegmentacao  # noqa: E402
from treinamento.dados import RegistroSplit, carregar_split  # noqa: E402
from treinamento.modelo import UNet, construir_modelo  # noqa: E402
from treinamento.sementes import fixar_sementes  # noqa: E402

CONFIGURACAO_PADRAO = "04-experimentos/configuracoes/unet-base.yaml"

# Raiz do repositório derivada da localização DESTE módulo, nunca do diretório
# corrente: o script é invocável por caminho absoluto de qualquer pasta.
RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]

VALOR_CUBLAS = ":4096:8"
VAR_CUBLAS = "CUBLAS_WORKSPACE_CONFIG"

SUBPASTA_PREDICOES = "predicoes"
SUBPASTA_MASCARA = "mascara"
SUBPASTA_PROBABILIDADE = "probabilidade"

ARQUIVO_INDICE_PREDICOES = "predicoes.csv"
ARQUIVO_METADADOS_PREDICOES = "predicoes.json"

COLUNAS_PREDICOES = (
    "id",
    "grupo",
    "classe",
    "split",
    "caminho_predicao",
    "caminho_probabilidade",
    "area_predita_px",
)

# Chaves do `predicoes.json`, NA ORDEM em que `principal` as grava. Extraída do
# literal inline (plano 04-03) para que o exportador da Trilha B possa afirmar
# ser SUPERCONJUNTO deste contrato por asserção estrutural, e não por uma
# segunda lista de 14 strings que envelheceria sozinha do lado errado.
#
# O literal de `principal` NÃO foi refatorado para ser construído a partir
# daqui, de propósito: a refatoração poderia alterar valor ou ordem das chaves,
# e a execução de referência da U-Net já está em disco com a ordem atual. A
# invariante é provada DE FORA, por teste que executa o caminho de escrita e
# compara `list(metadados) == list(CHAVES_PREDICOES_JSON)` — igualdade na
# ordem, porque é a ordem que o diff do artefato preserva.
CHAVES_PREDICOES_JSON: tuple[str, ...] = (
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
)

# Único split autorizado a receber o mapa de probabilidade. Constante, e não
# parâmetro: um parâmetro seria a porta pela qual o teste congelado ganharia
# float32 "só desta vez".
SPLIT_COM_PROBABILIDADE = "validacao"

# Blocos da configuração que afetam o conteúdo do cache e, portanto, as
# máscaras. Comparados INTEIROS contra o checkpoint — ver
# `exigir_configuracao_compativel`.
BLOCOS_COMPARADOS = ("janela", "preprocessamento")

# Chaves de `preprocessamento` que NÃO afetam o pré-processamento: são caminhos
# de arquivo. `caminho_split_interno` muda QUAIS imagens são inferidas, não
# COMO — por isso vai gravado em `predicoes.json` em vez de barrar a execução.
CHAVES_FORA_DA_COMPARACAO = frozenset(
    {"caminho_exclusoes", "caminho_split_interno"}
)


def fixar_determinismo() -> None:
    """Liga o determinismo estrito do torch. SÓ NA INFERÊNCIA (D-42).

    Ver o bloco em caixa alta da docstring do módulo: esta função é o oposto
    do que `sementes.fixar_sementes` faz com os flags de cuDNN, e isso é
    deliberado — a D-15 quer o treino rápido, a D-42 quer a inferência
    reprodutível bit a bit.

    `CUBLAS_WORKSPACE_CONFIG` herdada do ambiente com outro valor é RuntimeError
    e não sobrescrita: o valor já foi lido pelo cuBLAS na inicialização, então
    corrigi-lo agora produziria um processo que *declara* determinismo e não o
    tem — a pior das três saídas possíveis.

    ATENÇÃO: os três flags são globais do PROCESSO. Chamar esta função dentro
    de um teste contamina a sessão inteira do pytest; use a fixture
    `flags_torch_restaurados`.
    """
    encontrado = os.environ.get(VAR_CUBLAS)
    if encontrado is not None and encontrado != VALOR_CUBLAS:
        raise RuntimeError(
            f"{VAR_CUBLAS} já está no ambiente com valor {encontrado!r}, mas a "
            f"inferência determinística exige {VALOR_CUBLAS!r}. O cuBLAS lê essa "
            "variável na inicialização: corrigi-la agora não teria efeito, e o "
            "processo declararia um determinismo que não tem. Remova a variável "
            "do ambiente ou defina-a com o valor esperado antes de iniciar."
        )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def deve_gravar_probabilidade(split: str) -> bool:
    """Autorização ÚNICA para gravar float32. Ver a docstring do módulo.

    Comparação exata contra `SPLIT_COM_PROBABILIDADE`, sem `strip` nem
    `lower`: normalizar a entrada é como `"Teste "` passaria a valer `"teste"`
    e, um dia, como um nome quase certo passaria a valer `"validacao"`.
    """
    return split == SPLIT_COM_PROBABILIDADE


def carregar_checkpoint(caminho: Path) -> tuple[UNet, dict[str, Any]]:
    """Abre um `.pth` do 03-05 e reconstrói o modelo só do dict `arquitetura`.

    `weights_only=True` SEMPRE, e nunca há flag para desligá-la (T-03-14): um
    checkpoint que exigisse desligá-la obrigaria a Phase 5 a executar código
    arbitrário para abrir o arquivo que produz os números do artigo.

    A arquitetura vem do checkpoint, não do YAML: os pesos só encaixam na rede
    que os gerou, e ler o YAML aqui permitiria carregar `melhor.pth` numa rede
    com outro `canais_por_nivel` — que falharia no `load_state_dict`, mas por
    uma mensagem sobre shapes, não sobre a causa.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"checkpoint ausente em {caminho}")

    ckpt = torch.load(caminho, weights_only=True, map_location="cpu")

    if ckpt.get("limiar") is None:
        raise ValueError(
            f"o checkpoint {caminho} não tem limiar calibrado (limiar=None). Esse é "
            "o estado normal de 'ultimo.pth' e o de um treino interrompido antes da "
            "calibração (D-44). Conclua a calibração — ela regrava 'melhor.pth' — e "
            "use o arquivo calibrado. Inferir com um 0,5 implícito produziria "
            "máscaras indistinguíveis das calibradas."
        )

    modelo = construir_modelo(ckpt["arquitetura"])
    modelo.load_state_dict(ckpt["estado_modelo"])
    return modelo, ckpt


def _bloco_comparavel(configuracao: dict[str, Any], bloco: str) -> Any:
    """Bloco pronto para comparação: round-trip de JSON e caminhos removidos.

    O round-trip existe porque o checkpoint guarda a configuração já passada
    por `json.dumps` (tuplas viram listas, 03-05): comparar a config viva, com
    tuplas, contra ela acusaria divergência onde não há.

    A ausência do bloco é recusada com mensagem própria, e não com o `KeyError`
    nu que o acesso direto produziria. Num módulo cujo contrato é "um erro
    ruidoso ensina, um parâmetro ignorado não", `KeyError: 'preprocessamento'`
    diria o nome da chave e nada sobre a causa — um checkpoint gravado por uma
    versão do laço anterior ao bloco, ou por uma que o renomeou.
    """
    if bloco not in configuracao:
        raise ValueError(
            f"o checkpoint não grava o bloco {bloco!r} da configuração e não "
            "pode ser comparado com o --config; foi produzido por outra versão "
            "do laço. Reinfira a partir de um checkpoint desta versão."
        )
    conteudo = json.loads(json.dumps(configuracao[bloco]))
    if bloco == "preprocessamento":
        return {
            chave: valor
            for chave, valor in conteudo.items()
            if chave not in CHAVES_FORA_DA_COMPARACAO
        }
    return conteudo


def exigir_configuracao_compativel(
    config: ConfiguracaoExperimento, configuracao_do_checkpoint: dict[str, Any]
) -> None:
    """Recusa um `--config` cujo pré-processamento divirja do que o modelo viu.

    Um YAML divergente produziria máscaras com janelamento — ou lado, ou clamp
    de HU — diferente do do treino, e o Dice da Phase 5 cairia sem que nada
    apontasse a causa. O `--config` continua necessário para o que NÃO está no
    checkpoint (destino, device, batch), então ignorá-lo em silêncio seria pior
    que comparar: um erro ruidoso ensina, um parâmetro ignorado não.

    POR QUE BLOCOS INTEIROS, E NÃO UMA LISTA DE CHAVES: além das janelas,
    divergem em silêncio `lado_alvo`, `hu_minimo`/`hu_maximo` e
    `limiar_diferenca` — todas mudam o conteúdo do cache e, portanto, as
    máscaras. E `versao_cache` sozinha não basta: é só um nome de pasta, não
    prova do conteúdo. O bloco inteiro resiste a uma chave nova acrescentada
    depois; uma lista enumerada envelheceria em silêncio, que é exatamente o
    defeito que ela deveria pegar.
    """
    atual = configuracao_como_dicionario(config)
    for bloco in BLOCOS_COMPARADOS:
        do_config = _bloco_comparavel(atual, bloco)
        do_checkpoint = _bloco_comparavel(configuracao_do_checkpoint, bloco)
        if do_config != do_checkpoint:
            raise ValueError(
                f"o bloco {bloco!r} do --config diverge do gravado no checkpoint; "
                "as máscaras sairiam de um pré-processamento que o modelo nunca "
                f"viu.\n  no --config:    {json.dumps(do_config, sort_keys=True, ensure_ascii=False)}"
                f"\n  no checkpoint:  {json.dumps(do_checkpoint, sort_keys=True, ensure_ascii=False)}"
            )


def exigir_predicoes_ausentes(raiz_split: Path, forcar: bool) -> None:
    """Idempotência no molde de `materializar.exigir_cache_ausente` (T-03-15).

    Duas execuções no mesmo destino produziriam um conjunto meio de uma versão
    e meio de outra, com o índice descrevendo apenas a última — e nada no disco
    denunciando a mistura.

    POR QUE `--forcar` APAGA O DIRETÓRIO INTEIRO, E NÃO SÓ O ÍNDICE: olhar
    apenas para `predicoes.csv` deixava os `.npy` da execução anterior que não
    fossem reescritos. Inferir `validacao` com um split de 200 imagens e depois
    reinferir com `--forcar` sobre um split menor — ou outro checkpoint —
    deixava o diretório com máscaras de duas rodadas misturadas, e só o CSV
    sabia quais eram da atual. Qualquer consumidor da Phase 5 que varra o
    diretório (como o `rglob("*.npy")` dos testes de identidade byte a byte)
    lia a mistura: exatamente o defeito que esta função existe para evitar.

    Sem `ignore_errors=True`: um diretório que não se consegue apagar (handle
    aberto, antivírus do Windows) tem de parar a execução, não virar a mesma
    mistura silenciosa por outro caminho.
    """
    destino_indice = raiz_split / ARQUIVO_INDICE_PREDICOES
    if destino_indice.is_file() and not forcar:
        raise ValueError(
            f"já existem predições neste destino: {destino_indice}. Use --forcar "
            "para regerar, ou aponte --destino para outro diretório."
        )
    if forcar and raiz_split.is_dir():
        shutil.rmtree(raiz_split)


def _inferir_lote(
    modelo: UNet, entradas: torch.Tensor, *, dispositivo: torch.device
) -> np.ndarray:
    """Probabilidade `float32` da classe hemorragia, `(B, H, W)`, já na CPU.

    `softmax(logits.float())` — o `.float()` é o mesmo de `laco.avaliar`: sob
    AMP os logits viriam em fp16 e o softmax perderia resolução justo na faixa
    em que o limiar calibrado decide.
    """
    logits = modelo(entradas.to(dispositivo))
    probabilidade = torch.softmax(logits.float(), dim=1)[:, 1]
    return probabilidade.cpu().numpy().astype(np.float32)


def _gravar_npy(destino: Path, arranjo: np.ndarray) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.save(destino, arranjo)


def inferir(
    modelo: UNet,
    registros: list[RegistroSplit],
    *,
    config: ConfiguracaoExperimento,
    raiz_cache: Path,
    destino: Path,
    split: str,
    limiar: float,
    device: str,
) -> list[dict[str, str]]:
    """Uma passada sobre `registros`, gravando máscaras (e, na validação, probas).

    O DataLoader usa `shuffle=False` e `num_workers=0`: a ordem das predições é
    a ordem do CSV, e o custo de workers é irrelevante numa passada só — além
    de evitar o travamento conhecido de `spawn` no Windows. A associação
    predição↔registro é POSICIONAL e só é correta porque não há embaralhamento.
    """
    dispositivo = torch.device(device)
    modelo = modelo.to(dispositivo)
    modelo.eval()

    conjunto = ConjuntoSegmentacao(
        registros,
        raiz_cache,
        config.janela,
        # Propriedade da ARQUITETURA, injetada: importar a constante dentro de
        # `conjunto_dados` criaria dependência entre módulos que o 03-03
        # separou de propósito (B1).
        multiplo_de_lado=modelo.divisor_do_lado,
    )
    carregador = DataLoader(
        conjunto,
        batch_size=config.treino.batch_size,
        shuffle=False,
        num_workers=0,
    )

    grava_probabilidade = deve_gravar_probabilidade(split)
    linhas: list[dict[str, str]] = []
    posicao = 0

    with torch.no_grad():
        for entradas, _alvos in carregador:
            for probabilidade in _inferir_lote(
                modelo, entradas, dispositivo=dispositivo
            ):
                registro = registros[posicao]
                posicao += 1

                mascara = (probabilidade >= limiar).astype(np.uint8)
                relativo_mascara = (
                    f"{SUBPASTA_PREDICOES}/{split}/{SUBPASTA_MASCARA}/"
                    f"{registro.grupo}/{registro.id}.npy"
                )
                # `grupo` e `id` vêm do CSV, e `_gravar_npy` cria os diretórios
                # no caminho: sem a contenção, um `id` como `../../melhor`
                # escreveria fora do destino (mesma guarda de `versao_cache` e
                # de `resolver_diretorio_execucao`).
                _gravar_npy(
                    resolver_contido(
                        destino,
                        relativo_mascara,
                        descricao=f"a máscara predita do registro {registro.id!r}",
                    ),
                    mascara,
                )

                relativo_probabilidade = ""
                if grava_probabilidade:
                    relativo_probabilidade = (
                        f"{SUBPASTA_PREDICOES}/{split}/{SUBPASTA_PROBABILIDADE}/"
                        f"{registro.grupo}/{registro.id}.npy"
                    )
                    _gravar_npy(
                        resolver_contido(
                            destino,
                            relativo_probabilidade,
                            descricao=(
                                f"a probabilidade do registro {registro.id!r}"
                            ),
                        ),
                        probabilidade,
                    )

                linhas.append(
                    {
                        "id": registro.id,
                        "grupo": registro.grupo,
                        "classe": registro.classe,
                        "split": split,
                        "caminho_predicao": relativo_mascara,
                        "caminho_probabilidade": relativo_probabilidade,
                        "area_predita_px": str(int(mascara.sum())),
                    }
                )

    if posicao != len(registros):
        raise RuntimeError(
            f"o DataLoader devolveu {posicao} imagens para {len(registros)} "
            "registros; a associação posicional predição↔registro estaria errada"
        )
    return linhas


def construir_parser() -> argparse.ArgumentParser:
    """Parser da CLI, exposto para que o teste o exercite sem subprocesso.

    Não há `--limiar`, e isso é contrato: ver a docstring do módulo (D-44).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Gera as máscaras preditas da Trilha B a partir de um checkpoint "
            "calibrado, de forma determinística (SEG-04, D-42, D-44)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="caminho do melhor.pth CALIBRADO; um limiar ausente é erro",
    )
    parser.add_argument(
        "--config",
        default=CONFIGURACAO_PADRAO,
        help=(
            "YAML do experimento. Janela e pré-processamento são COMPARADOS "
            "com o checkpoint; divergência é erro."
        ),
    )
    parser.add_argument(
        "--split",
        default=SPLIT_COM_PROBABILIDADE,
        help=(
            "split a inferir. 'teste' é recusado por carregar_split (D-22): o "
            "teste congelado só é legível por avaliacao/, na Phase 5."
        ),
    )
    parser.add_argument(
        "--destino",
        default=None,
        help=(
            "diretório raiz das predições; por padrão, o diretório do próprio "
            "checkpoint, para que as máscaras fiquem junto da execução que as gerou"
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="dispositivo do torch; por padrão, o declarado em treino.device",
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        default=False,
        help="regerar predições já existentes no destino (T-03-15)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="CHAVE=VALOR",
        help="override de configuração, repetível. Chave inexistente é erro.",
    )
    return parser


def _resolver_caminho(valor: str) -> Path:
    """Relativo resolvido contra o REPOSITÓRIO, nunca contra o `cwd`."""
    caminho = Path(valor)
    return caminho if caminho.is_absolute() else RAIZ_REPOSITORIO / caminho


def principal(argumentos: list[str] | None = None) -> int:
    parser = construir_parser()
    opcoes = parser.parse_args(argumentos)

    config = carregar_configuracao(opcoes.config, opcoes.overrides)
    # Ordem obrigatória (D-42): as sementes primeiro, o determinismo estrito
    # depois. Invertê-la deixaria `fixar_sementes` desligar os flags de cuDNN
    # que acabaram de ser ligados — ela os define ao contrário por causa da
    # D-15, e o processo sairia declarando um determinismo que não tem.
    fixar_sementes(config.semente)
    fixar_determinismo()

    caminho_checkpoint = Path(opcoes.checkpoint).resolve()
    modelo, ckpt = carregar_checkpoint(caminho_checkpoint)
    exigir_configuracao_compativel(config, ckpt["configuracao"])

    # `carregar_split`, nunca `ler_registros`: a guarda da D-22 mora na
    # primeira, e é ela que torna o teste congelado inalcançável daqui.
    caminho_split = _resolver_caminho(config.preprocessamento.caminho_split_interno)
    registros = carregar_split(caminho_split, opcoes.split)

    destino = (
        Path(opcoes.destino).resolve()
        if opcoes.destino
        else caminho_checkpoint.parent
    )
    raiz_split = destino / SUBPASTA_PREDICOES / opcoes.split
    exigir_predicoes_ausentes(raiz_split, opcoes.forcar)

    raiz_cache = raiz_do_cache(
        resolver_raiz_saida(config.saida.raiz), config.preprocessamento.versao_cache
    )
    device = opcoes.device or config.treino.device
    limiar = float(ckpt["limiar"])

    linhas = inferir(
        modelo,
        registros,
        config=config,
        raiz_cache=raiz_cache,
        destino=destino,
        split=opcoes.split,
        limiar=limiar,
        device=device,
    )

    raiz_split.mkdir(parents=True, exist_ok=True)
    escrever_csv(
        raiz_split / ARQUIVO_INDICE_PREDICOES, COLUNAS_PREDICOES, linhas
    )

    metadados = {
        "limiar": limiar,
        "checkpoint": str(caminho_checkpoint),
        "epoca_do_checkpoint": int(ckpt["epoca"]),
        "commit_git": str(ckpt["commit_git"]),
        "versao_torch": str(torch.__version__),
        "split": opcoes.split,
        "n_imagens": len(linhas),
        "device": device,
        # Estado OBSERVADO, nunca a intenção: `fixar_determinismo` liga os
        # flags, mas `CUBLAS_WORKSPACE_CONFIG` só tem efeito se tiver sido
        # definida ANTES de o torch inicializar o cuBLAS. Chamada in-process
        # (o smoke test faz isso), o `setdefault` do topo do módulo roda depois
        # de outro módulo já ter importado o torch, e a variável não vale.
        # Gravar `true` literal aqui faria o artefato de proveniência afirmar
        # um determinismo que o processo pode não ter.
        "determinismo": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get(VAR_CUBLAS),
        # Não entra na comparação com o checkpoint (não muda o
        # pré-processamento), mas muda QUAIS imagens foram inferidas — e isso a
        # Phase 5 precisa saber sem adivinhar.
        "caminho_split_interno": str(caminho_split),
        "probabilidade_gravada": deve_gravar_probabilidade(opcoes.split),
    }
    # `newline="\n"` explícito: no Windows o padrão gravaria `\r\n` e o artefato
    # de proveniência ficaria sujo para diff.
    with (raiz_split / ARQUIVO_METADADOS_PREDICOES).open(
        "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n")

    print(
        f"inferencia: {len(linhas)} máscaras do split {opcoes.split!r} com limiar "
        f"{limiar} em {raiz_split}"
        + ("" if metadados["probabilidade_gravada"] else " (sem probabilidade)")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
