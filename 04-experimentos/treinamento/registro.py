"""Registro de cada execução de experimento (D-13, D-14; REPRO-03).

`criar_execucao` prepara o diretório de uma execução dentro da raiz de saída
resolvida por `configuracao.py` (fora de qualquer pasta sincronizada, por
construção) e grava os **quatro artefatos da D-13**:

| Artefato | Arquivo | CLAIM 2024 |
|---|---|---|
| (a) configuração efetiva após overrides (pura e recarregável) | `configuracao_efetiva.yaml` | item 25 |
| (b) commit git, estado da árvore e semente efetivamente aplicada | `proveniencia_git.json` | item 42 |
| (c) versões de pacotes e ambiente (Python, torch, CUDA, GPU) | `ambiente.json` | item 23 |
| (d) métricas por época | `metricas.csv` + `metricas.jsonl` | item 25 |

Árvore suja: avisa por padrão, falha por opção
----------------------------------------------
Com `exigir_arvore_limpa=False` (padrão), uma árvore suja **não interrompe** a
execução: grava o aviso no artefato (b), emite no console e segue — exploração
diária não pode ser bloqueada por um arquivo não commitado. Com
`exigir_arvore_limpa=True`, levanta `RuntimeError` citando os caminhos sujos. A
flag é exposta na CLI como `--exigir-arvore-limpa` e existe para a Phase 5
poder garantir que **nenhum número do artigo vem de código não commitado**.

Logging local, sem terceiros (D-14)
-----------------------------------
O registro é CSV/JSONL + console, e isso é uma restrição, não uma preferência:
é **proibido** importar ou configurar TensorBoard, Weights & Biases ou qualquer
serviço remoto. São dados médicos, e o protocolo precisa ser auditável sem
depender de terceiros — nenhum metadado de experimento sai para a nuvem. As
figuras do artigo são geradas depois, com matplotlib, a partir destes arquivos.

Exemplo de uso
--------------
    config = carregar_configuracao("04-experimentos/configuracoes/unet-base.yaml")
    execucao = criar_execucao(config)
    for epoca in range(1, config.treino.epocas + 1):
        registrar_metricas_da_epoca(execucao, {"epoca": epoca, "dice_val": 0.78})
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from treinamento.configuracao import (
    ConfiguracaoExperimento,
    configuracao_como_dicionario,
    resolver_diretorio_execucao,
    resolver_raiz_saida,
)
from treinamento.proveniencia import (
    ambiente_execucao,
    distribuicoes_instaladas,
    proveniencia_git,
    serializar,
    versoes_pacotes,
)
from treinamento.sementes import SEMENTE_PROTOCOLO

ARQUIVO_CONFIGURACAO_EFETIVA = "configuracao_efetiva.yaml"
ARQUIVO_PROVENIENCIA_GIT = "proveniencia_git.json"
ARQUIVO_AMBIENTE = "ambiente.json"
ARQUIVO_METRICAS_CSV = "metricas.csv"
ARQUIVO_METRICAS_JSONL = "metricas.jsonl"

# Os quatro artefatos exigidos pela D-13, na ordem da tabela da docstring.
ARTEFATOS_D13 = (
    ARQUIVO_CONFIGURACAO_EFETIVA,
    ARQUIVO_PROVENIENCIA_GIT,
    ARQUIVO_AMBIENTE,
    ARQUIVO_METRICAS_CSV,
)

# Cabeçalho do CSV de métricas: é a tabela de curvas citável do artigo
# (CLAIM 2024, item 25). A Phase 3 acrescentou as três últimas colunas AQUI, e
# não no ponto de chamada de `criar_execucao` (que aceita `colunas_metricas`),
# de propósito: com a tupla no módulo há uma fonte de verdade só, testável por
# nome; passada no call site, dois chamadores divergiriam em silêncio e dois
# experimentos teriam cabeçalhos diferentes.
#
# `taxa_fp_validacao` acompanha o Dice mas NÃO participa do critério de parada
# (D-38). `perda_ce_treino` e `perda_dice_treino` vêm de
# `PerdaCombinada(..., detalhar=True)`: uma perda total que cai pode esconder o
# termo de Dice estagnado, e só os termos separados mostram isso.
#
# As métricas diagnósticas do laço (passos pulados pelo GradScaler, pico de
# VRAM, segundos por época, taxa de aprendizado atual, contagem de positivas e
# negativas da época) vão apenas para o JSONL, conforme a docstring de
# `registrar_metricas_da_epoca` — não renegociam este cabeçalho.
COLUNAS_METRICAS = (
    "epoca",
    "perda_treino",
    "perda_validacao",
    "dice_validacao",
    "taxa_fp_validacao",
    "perda_ce_treino",
    "perda_dice_treino",
)

# Formato do sufixo do diretório: ordenável lexicograficamente e sem caractere
# proibido em nome de arquivo no Windows (nada de ':').
FORMATO_CARIMBO = "%Y%m%d-%H%M%S"


@dataclass(frozen=True)
class Execucao:
    """Diretório preparado de uma execução e seus artefatos."""

    diretorio: Path
    semente: int
    arvore_suja: bool

    @property
    def metricas_csv(self) -> Path:
        return self.diretorio / ARQUIVO_METRICAS_CSV

    @property
    def metricas_jsonl(self) -> Path:
        return self.diretorio / ARQUIVO_METRICAS_JSONL


def _gravar_texto(destino: Path, conteudo: str) -> None:
    """Escrita UTF-8 atômica com `\\n` explícito.

    `newline="\\n"`: no Windows o padrão gravaria `\\r\\n` e o artefato ficaria
    sujo para diff.

    Atômica (CR-02): estes são os artefatos citáveis da execução — proveniência,
    configuração efetiva, curva de calibração. Abrir em `"w"` trunca o arquivo
    ANTES de escrever, então uma interrupção no meio deixa um artefato vazio ou
    pela metade no lugar do que já estava certo, e um JSON truncado só é
    descoberto quando a Phase 5 tenta lê-lo. `replace` no mesmo volume é
    atômico: ou fica o antigo inteiro, ou aparece o novo inteiro.
    """
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        with temporario.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(conteudo)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def _inicializar_metricas(destino: Path, colunas: tuple[str, ...]) -> None:
    """Cria o CSV de métricas com cabeçalho.

    `newline=""` no `open` e `lineterminator="\\n"` no writer: sem os dois, o
    Windows grava `\\r\\r\\n` e o arquivo fica sujo para diff e para leitura.
    """
    with destino.open("w", encoding="utf-8", newline="") as fh:
        csv.DictWriter(fh, fieldnames=colunas, lineterminator="\n").writeheader()


def criar_execucao(
    config: ConfiguracaoExperimento,
    exigir_arvore_limpa: bool = False,
    repositorio: Path | None = None,
    colunas_metricas: tuple[str, ...] = COLUNAS_METRICAS,
) -> Execucao:
    """Prepara o diretório da execução e grava os quatro artefatos da D-13.

    `repositorio` (`None` = diretório corrente) é repassado à coleta de
    proveniência para que os testes apontem para um repositório git temporário
    em vez de lerem o estado real do projeto. A CLI passa a raiz do repositório
    derivada do próprio módulo, nunca `None` (ver `execucao.py`).

    ORDEM OBRIGATÓRIA: `fixar_sementes(config.semente)` tem de ser chamada
    ANTES desta função. A verificação é explícita e levanta `RuntimeError` —
    um artefato de proveniência que afirma uma semente nunca aplicada é pior
    que uma execução interrompida.

    Não treina nada: esta função apenas prepara e registra. O laço de treino é
    da Phase 3.
    """
    # Prova de que a semente foi aplicada, antes de gravar qualquer artefato:
    # `torch.initial_seed()` reflete o último `manual_seed`, não o que a
    # configuração afirma. Sem esta verificação, um chamador que esquecesse
    # `fixar_sementes` gravaria `semente_aplicada: 42` sobre geradores nunca
    # semeados — e `ambiente_execucao` registraria os defaults do PyTorch em
    # vez dos flags de cuDNN do treino. Import local: ver proveniencia.py.
    import torch

    semente_efetiva = int(torch.initial_seed())
    if semente_efetiva != config.semente:
        raise RuntimeError(
            "as sementes não foram fixadas antes de criar a execução; "
            f"config.semente={config.semente}, "
            f"torch.initial_seed()={semente_efetiva}. "
            "Chame fixar_sementes(config.semente) antes de criar_execucao (D-15)."
        )

    raiz = resolver_raiz_saida(config.saida.raiz)
    carimbo = datetime.now().strftime(FORMATO_CARIMBO)
    diretorio = resolver_diretorio_execucao(
        raiz, f"{config.nome_experimento}-{carimbo}"
    )
    # Criação EXCLUSIVA: com exist_ok=True, duas execuções do mesmo
    # experimento iniciadas no mesmo segundo (o carimbo tem resolução de 1 s)
    # compartilhariam o diretório, e a segunda truncaria metricas.csv e
    # sobrescreveria os artefatos (a), (b) e (c) da primeira em silêncio.
    # Falhar é mais fiel ao estilo do módulo que inventar um sufixo.
    diretorio.parent.mkdir(parents=True, exist_ok=True)
    try:
        diretorio.mkdir()
    except FileExistsError as erro:
        raise RuntimeError(
            f"diretório de execução já existe; recebido {diretorio}. "
            "Duas execuções no mesmo segundo sobrescreveriam os artefatos da "
            "D-13; aguarde um segundo ou use outro nome_experimento."
        ) from erro

    git = proveniencia_git(repositorio)
    if git["arvore_suja"]:
        aviso = (
            "AVISO: a árvore de trabalho estava SUJA no início desta execução. "
            "O resultado não é rastreável até um commit (D-13). "
            f"Caminhos sujos: {git['arquivos_sujos']}"
        )
        if exigir_arvore_limpa:
            raise RuntimeError(
                "--exigir-arvore-limpa está ligada e a árvore de trabalho está "
                f"suja; recebido {git['arquivos_sujos']}. Commite ou descarte "
                "as pendências antes de uma rodada de resultados."
            )
        git["aviso"] = aviso
        # stderr, não stdout: o aviso de que o resultado NÃO é rastreável até
        # um commit não pode se perder entre milhares de linhas de progresso
        # de um treino com stdout redirecionado para arquivo.
        print(aviso, file=sys.stderr)

    # Metadados de semente ficam FORA do schema citável (ver (a) abaixo).
    git["semente_aplicada"] = config.semente
    git["semente_padrao_do_protocolo"] = SEMENTE_PROTOCOLO
    git["torch_initial_seed"] = semente_efetiva
    # O instante da execucao vivia APENAS no nome do diretorio: renomear ou
    # copiar a pasta apagava a informacao que o item 42 do CLAIM pede. ISO com
    # fuso, para nao depender do fuso de quem le o artefato depois.
    git["inicio_execucao"] = datetime.now(timezone.utc).astimezone().isoformat()

    # (a) configuração efetiva, PURA e recarregável por carregar_configuracao.
    # Nada é acrescentado aqui: `_construir` recusa chaves desconhecidas, e
    # metadados misturados ao schema tornariam o YAML citável do artigo
    # impossível de re-executar sem edição manual (D-13). A semente efetiva
    # vive no artefato (b), junto da prova de que foi aplicada.
    efetiva = configuracao_como_dicionario(config)
    _gravar_texto(
        diretorio / ARQUIVO_CONFIGURACAO_EFETIVA,
        yaml.safe_dump(efetiva, allow_unicode=True, sort_keys=False),
    )

    # (b) commit e estado da árvore.
    _gravar_texto(diretorio / ARQUIVO_PROVENIENCIA_GIT, serializar(git))

    # (c) versões de pacotes e ambiente.
    _gravar_texto(
        diretorio / ARQUIVO_AMBIENTE,
        serializar(
            {
                "pacotes_relevantes": versoes_pacotes(),
                "ambiente": ambiente_execucao(),
                "distribuicoes_instaladas": distribuicoes_instaladas(),
            }
        ),
    )

    # (d) métricas por época, apenas com cabeçalho.
    _inicializar_metricas(diretorio / ARQUIVO_METRICAS_CSV, colunas_metricas)

    print(f"registro: execução preparada em {diretorio}")
    return Execucao(
        diretorio=diretorio,
        semente=config.semente,
        arvore_suja=bool(git["arvore_suja"]),
    )


# Último conjunto de colunas desconhecidas já avisado, por CSV de execução.
# Chaveado pelo CAMINHO, e não por um contador global, para que duas execuções
# no mesmo processo (o smoke test faz isso) não calem o aviso uma da outra.
_DESCONHECIDAS_AVISADAS: dict[Path, list[str]] = {}


def registrar_metricas_da_epoca(
    execucao: Execucao, metricas: Mapping[str, Any]
) -> None:
    """Apenda uma linha de métricas ao CSV e ao JSONL da execução (D-14).

    O CSV é a tabela do artigo; o JSONL aceita campos extras que a Phase 3
    quiser registrar sem renegociar o cabeçalho.
    """
    destino_csv = execucao.metricas_csv
    if not destino_csv.is_file():
        raise RuntimeError(
            f"CSV de métricas não existe; recebido {destino_csv}. "
            "Chame criar_execucao antes de registrar métricas."
        )
    with destino_csv.open("r", encoding="utf-8", newline="") as fh:
        # `next` com default: um CSV de 0 byte (execução interrompida entre o
        # mkdir e a inicialização) levantaria `StopIteration` nua, que dentro
        # de gerador ou código assíncrono é engolida e abortaria o laço de
        # treino sem mensagem alguma.
        colunas = next(csv.reader(fh), None)
    if not colunas:
        raise RuntimeError(
            f"CSV de métricas está sem cabeçalho; recebido {destino_csv}. "
            "Chame criar_execucao antes de registrar métricas."
        )

    desconhecidas = sorted(set(metricas) - set(colunas))
    with destino_csv.open("a", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(
            fh, fieldnames=colunas, lineterminator="\n", extrasaction="ignore"
        )
        escritor.writerow({chave: metricas.get(chave) for chave in colunas})

    with execucao.metricas_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(dict(metricas), ensure_ascii=False) + "\n")

    if desconhecidas and _DESCONHECIDAS_AVISADAS.get(destino_csv) != desconhecidas:
        # Não é erro: o JSONL guardou tudo. Mas avisar evita a surpresa de uma
        # métrica que existe no JSONL e não aparece na tabela do artigo.
        #
        # Só quando o conjunto MUDA em relação à chamada anterior desta mesma
        # execução: o laço envia as diagnósticas em toda época, e o aviso saía
        # idêntico 100 vezes por rodada, afogando as linhas de progresso. Um
        # aviso que aparece sempre deixa de ser aviso.
        _DESCONHECIDAS_AVISADAS[destino_csv] = desconhecidas
        print(
            "registro: métricas fora do cabeçalho do CSV foram gravadas apenas "
            f"no JSONL; recebido {desconhecidas}"
        )


def ler_metricas(execucao: Execucao) -> list[dict[str, str]]:
    """Lê de volta o CSV de métricas — usado na verificação e nas figuras."""
    with execucao.metricas_csv.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
