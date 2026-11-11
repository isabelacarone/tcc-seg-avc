"""Fixação de sementes de aleatoriedade do protocolo (Seção 2.6; D-15, REPRO-03).

O protocolo fixa a semente 42 em `random`, `numpy` e `torch`. A semente e as
versões de pacotes constam do registro de cada execução (D-13), de modo que um
número do artigo seja rastreável até a configuração que o produziu (CLAIM 2024,
itens 23, 25 e 42).

ATENÇÃO — AS EXECUÇÕES NÃO SÃO BIT A BIT IDÊNTICAS
--------------------------------------------------
A D-15 mantém `torch.backends.cudnn.benchmark = True` (o cuDNN escolhe
automaticamente o algoritmo de convolução mais rápido para cada forma de
entrada) e **não** ativa determinismo estrito
(`torch.use_deterministic_algorithms`). A consequência é declarada, não
acidental: a seleção automática de algoritmo introduz variação numérica
residual entre execuções, e a prioridade do protocolo é velocidade de treino.
A variação é registrada como limitação no artigo. Não trocar para determinismo
estrito sem reabrir a D-15.

Alcance real de `PYTHONHASHSEED`
--------------------------------
Este módulo **não** define `PYTHONHASHSEED`, e isso é deliberado: a
randomização de hash do CPython é fixada na **inicialização do processo**.
Atribuir `os.environ["PYTHONHASHSEED"]` aqui não teria efeito algum sobre o
interpretador já em execução — afetaria apenas subprocessos e workers do
DataLoader lançados depois. Nenhuma parte deste pipeline depende da ordem de
iteração de `set` ou do valor de `hash()`, portanto a variável é irrelevante
para a reprodutibilidade do protocolo. Quem precisar dela deve exportá-la
**antes** de invocar o Python.

Exemplo de uso no laço de treinamento
-------------------------------------
    from treinamento.sementes import SEMENTE_PROTOCOLO, fixar_sementes, semear_worker

    gerador = fixar_sementes()                 # semente 42 do protocolo
    gerador = fixar_sementes(SEMENTE_PROTOCOLO)

    carregador = DataLoader(
        conjunto,
        batch_size=4,
        num_workers=4,
        worker_init_fn=semear_worker,   # obrigatório com num_workers > 0
        generator=gerador,              # obrigatório com num_workers > 0
    )
"""

from __future__ import annotations

import random

import numpy as np
import torch

# Semente definida pelo protocolo do artigo (Seção 2.6), não escolha de
# implementação. Este é o ÚNICO módulo Python do repositório onde a constante é
# definida; `configuracao.py` e `registro.py` a importam daqui.
SEMENTE_PROTOCOLO = 42

# RESTRIÇÃO DE BIBLIOTECA: `torch.manual_seed` aceita até 2**64-1, mas
# `np.random.seed` exige [0, 2**32). Validar a faixa menor aqui faz um estudo
# de sensibilidade com semente fora do intervalo falhar com mensagem citando o
# valor, e falhar ANTES de `random.seed` deixar o processo parcialmente semeado.
LIMITE_SEMENTE = 2**32


def fixar_sementes(semente: int = SEMENTE_PROTOCOLO) -> torch.Generator:
    """Semeia `random`, `numpy` e `torch` e devolve o gerador do DataLoader.

    `torch.manual_seed` semeia CPU e todas as GPUs conforme a documentação do
    PyTorch; `torch.cuda.manual_seed_all` é redundante, mas explícito.

    O `torch.Generator` devolvido **deve** ser passado ao DataLoader junto de
    `semear_worker` — ver a docstring daquela função.
    """
    if not 0 <= semente < LIMITE_SEMENTE:
        raise ValueError(
            f"semente deve estar em [0, {LIMITE_SEMENTE}); recebido {semente}"
        )

    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)

    # D-15: velocidade de treino acima de reprodução bit a bit.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    gerador = torch.Generator()
    gerador.manual_seed(semente)
    return gerador


def semear_worker(id_worker: int) -> None:
    """`worker_init_fn` do DataLoader (snippet oficial do PyTorch).

    RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA: sem o par `worker_init_fn` +
    `generator`, um DataLoader com `num_workers > 0` deixa de ser reproduzível
    **mesmo com `torch.manual_seed` chamado**. Cada worker é um processo novo,
    cujas sementes de `numpy` e `random` não são herdadas do processo pai; a
    augmentação de dados passaria a variar de execução para execução sem
    controle. O `torch.initial_seed()` de dentro do worker já traz uma semente
    derivada do gerador do DataLoader, e é ela que propagamos.

    `id_worker` é exigido pela assinatura que o DataLoader chama e não é usado:
    a derivação por worker já vem embutida em `torch.initial_seed()`.
    """
    semente_worker = torch.initial_seed() % 2**32
    np.random.seed(semente_worker)
    random.seed(semente_worker)
