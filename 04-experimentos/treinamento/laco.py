"""Laço de treino da Trilha B: época, AMP, parada antecipada e checkpoints.

Implementa o critério 2 do ROADMAP — "um treino completo, registrado e
reprodutível" — encaixando peças que já existem, sem inventar logger novo
(D-14 proíbe TensorBoard/W&B) e sem reimplementar métrica nenhuma: o Dice que
escolhe o checkpoint é `metricas.dice_medio_por_imagem`, a mesma chamada de
função que a Phase 5 reporta no artigo.

Ordem de uma época, e o porquê de cada passo
--------------------------------------------
1. `amostrador.definir_epoca(epoca)` **antes** de iterar o DataLoader. É a
   única linha deste módulo cujo esquecimento não produz sintoma algum:
   as negativas ficariam congeladas no sorteio da época 0 e a D-37 passaria a
   ser violada sem erro, sem aviso e sem mudança de shape.
2. Treino sob `torch.amp` (API nova; `torch.cuda.amp` está depreciado desde o
   2.4). O `enabled=` é o que faz o MESMO código rodar no smoke de CPU sem
   ramificação. A perda **não** é embrulhada em `autocast(enabled=False)`: a
   política do autocast já põe `softmax` e `cross_entropy` em fp32, e há um
   teste marcado `gpu` que trava essa medição (03-04, Tarefa 3).
3. Validação **sem amostragem** (D-38), sobre todas as `Bleeding` e `Normal`
   da validação, com a binarização por `treino.limiar_validacao` — chave do
   YAML, citável (CLAIM 2024, item 25). Um limiar embutido no código
   escolheria o checkpoint sem aparecer na configuração nem na curva.
4. Registro da época: as colunas do cabeçalho mais as diagnósticas, que vão só
   para o JSONL (passos pulados pelo `GradScaler`, segundos, taxa de
   aprendizado, pico de VRAM e as contagens de positivas/negativas **contadas
   do lote efetivamente iterado**, nunca de constante — D-48).
5. `ReduceLROnPlateau` sobre o Dice de validação, com paciência menor que a da
   parada: reduzir a taxa depois de a parada ter disparado não reduz nada.
6. Parada antecipada por `deve_parar` (D-40), símbolo separado de propósito —
   é o ponto de injeção que permite provar o critério sem treinar rede alguma.

O limiar durante o treino, em três regras
-----------------------------------------
- A binarização da validação por época usa `config.treino.limiar_validacao`.
- `melhor.pth` e `ultimo.pth` gravam `limiar=None` o treino inteiro: o limiar
  da D-44 **não existe** antes da calibração, e gravar o de validação no campo
  errado faria um treino interrompido parecer calibrado.
- Só a calibração final regrava `melhor.pth` com o limiar real. O pacote de
  inferência recusa qualquer checkpoint com `limiar is None`.

Retomada: limite declarado
--------------------------
`ultimo.pth` é **gravado** com `estado_otimizador`, `estado_escalonador`,
`estado_agendador` e `epocas_sem_ganho`, mas NENHUM código desta fase o
consome. A retomada da D-41 fica deferida; o arquivo existe para que uma
interrupção na época 80 seja recuperável por trabalho futuro.

Falha fechada (D-18): não há `try/except` largo aqui. Um OOM ou um `nan`
capturado e seguido em frente produziria número de artigo vindo de um treino
que não aconteceu. A promessa é CUMPRIDA por duas verificações explícitas de
finitude — a perda de cada lote, antes do backward, e as métricas da época,
antes do registro — porque nenhuma delas é automática: sem AMP não existe nem a
contagem de passos pulados do `GradScaler`, e `softmax(nan)` seguido de
`prob >= limiar` devolve máscara vazia, o que faz o Dice valer 0,0 (não `nan`)
e torna um treino divergido indistinguível de um treino ruim.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from treinamento.configuracao import (
    ConfiguracaoExperimento,
    ConfiguracaoGradeLimiares,
    configuracao_como_dicionario,
)
from treinamento.conjunto_dados import (
    AmostradorBalanceado,
    ConjuntoSegmentacao,
    indices_por_classe,
)
from treinamento.dados import RegistroSplit
from treinamento.metricas import (
    GRADE_LIMIARES_PADRAO,
    ResultadoCalibracao,
    area_media_predita_px,
    calibrar_limiar,
    dice_agregado,
    dice_medio_por_imagem,
    taxa_falso_positivo,
)
from treinamento.modelo import UNet, construir_modelo, descrever_arquitetura
from treinamento.perdas import PerdaCombinada
from treinamento.registro import (
    ARQUIVO_PROVENIENCIA_GIT,
    Execucao,
    _gravar_texto,
    registrar_metricas_da_epoca,
)
from treinamento.sementes import semear_worker

ARQUIVO_MELHOR = "melhor.pth"
ARQUIVO_ULTIMO = "ultimo.pth"
ARQUIVO_CALIBRACAO = "calibracao_limiar.json"

# Arquitetura, otimizador e agendador implementados. São declarativos pelo
# mesmo motivo de `descrever_arquitetura`: um YAML que peça outra coisa acusa a
# divergência em vez de treinar com algo diferente do que o artigo declara.
# `arquitetura` ficou de fora até o 03-05 e era o caso mais caro dos três:
# `treinar` instancia `UNet` incondicionalmente, então
# `--set modelo.arquitetura=vnet` passava a validação, ia para
# `configuracao_efetiva.yaml` e para dentro do checkpoint, e uma U-Net treinava
# do mesmo jeito — proveniência falsa a custo zero.
ARQUITETURA_IMPLEMENTADA = "unet"
OTIMIZADOR_IMPLEMENTADO = "adam"
AGENDADOR_IMPLEMENTADO = "reduce_lr_on_plateau"


@dataclass(frozen=True)
class ResultadoTreino:
    """Desfecho de um treino, para o chamador e para os planos seguintes."""

    melhor_epoca: int
    melhor_dice: float
    epocas_executadas: int
    caminho_melhor: Path
    caminho_ultimo: Path
    calibracao: ResultadoCalibracao | None = None


def exigir_grade_declarada(grade: ConfiguracaoGradeLimiares) -> None:
    """Recusa um `treino.grade_limiares` que divirja de `GRADE_LIMIARES_PADRAO`.

    A chave é DECLARATIVA (ver a docstring de `ConfiguracaoGradeLimiares`): a
    fonte de verdade operacional é a constante de `metricas`, e o YAML a repete
    só para ficar citável (CLAIM 2024, item 25). O espelho existia, mas só no
    teste e só sobre o YAML de REFERÊNCIA — a configuração efetiva da execução
    nunca era conferida.

    Sem esta guarda, `--set treino.grade_limiares.passo=0.05` era aceito,
    gravado em `configuracao_efetiva.yaml` e dentro do checkpoint, e a
    calibração varria a grade da constante assim mesmo: exatamente o
    descasamento "o artigo cita uma grade e a calibração varre outra" que o
    teste de espelho dizia impedir. Uma chave declarativa pode não ter efeito;
    o que ela não pode é mentir na proveniência.
    """
    esperado = (
        GRADE_LIMIARES_PADRAO[0],
        GRADE_LIMIARES_PADRAO[-1],
        round(GRADE_LIMIARES_PADRAO[1] - GRADE_LIMIARES_PADRAO[0], 10),
    )
    recebido = (
        float(grade.inicio),
        float(grade.fim),
        round(float(grade.passo), 10),
    )
    if recebido != esperado:
        raise ValueError(
            "treino.grade_limiares é declarativa (D-44): a grade varrida é "
            f"metricas.GRADE_LIMIARES_PADRAO, que vale (inicio, fim, passo) = "
            f"{esperado}. Recebido {recebido}. Um override aqui não mudaria a "
            "calibração, só a proveniência — o artigo citaria uma grade e a "
            "calibração varreria outra."
        )


def exigir_calibracao_nao_degenerada(calibracao: ResultadoCalibracao) -> None:
    """Recusa uma curva de calibração plana — o limiar seria só o desempate.

    Símbolo separado pelo mesmo motivo de `deve_parar`: dá para provar o
    critério sem treinar rede nenhuma.

    Quando todos os pontos da grade têm o mesmo Dice — tipicamente `0.0`, o
    caso de um modelo que não prediz nada —, `max` mais o desempate pelo maior
    limiar devolvem `0.95`, e o `ResultadoCalibracao` fica indistinguível de
    uma calibração legítima. Esse limiar é gravado dentro de `melhor.pth`,
    aceito pela inferência e levado à Phase 5: o artigo citaria um "limiar
    calibrado de 0,95" que é artefato da regra de desempate sobre uma curva
    plana, e não medida nenhuma.

    Como o Dice é não-negativo por construção, "curva constante em 0,0" já é o
    caso do modelo que não prediz nada; não há uma segunda checagem de
    `melhor <= 0`, que seria inalcançável.

    Falha fechada, no mesmo espírito da D-18: a curva inteira já foi gravada
    em `calibracao_limiar.json`, então o diagnóstico está em disco.
    """
    distintos = set(calibracao.dice_medio)
    if len(distintos) > 1:
        return
    constante = distintos.pop()
    # O Dice é não-negativo por construção, então "constante em 0,0" e "o
    # melhor da grade é 0,0" são o MESMO caso: o modelo que não prediz lesão
    # alguma. Uma checagem só, com a causa escrita quando ela é conhecida.
    causa = (
        " Nenhum pixel predito em limiar nenhum: o modelo não prediz lesão."
        if constante == 0.0
        else ""
    )
    raise RuntimeError(
        f"curva de calibração degenerada: Dice médio por imagem constante em "
        f"{constante} nos {len(calibracao.grade)} limiares da grade "
        f"[{calibracao.grade[0]}, {calibracao.grade[-1]}], sobre "
        f"{calibracao.n_imagens_positivas} positivas de validação. O limiar "
        f"{calibracao.limiar} seria apenas a regra de desempate "
        f"({calibracao.regra_desempate}), não uma calibração.{causa} A curva "
        f"inteira está em {ARQUIVO_CALIBRACAO} na execução."
    )


def deve_parar(historico_dice: Sequence[float], paciencia: int) -> bool:
    """`True` quando `paciencia` épocas se passaram sem superar o melhor Dice.

    Símbolo separado DE PROPÓSITO: é o único ponto de injeção que permite
    provar o critério 2 do ROADMAP sem treinar rede nenhuma. O empate conta
    como "sem ganho" — repetir o melhor valor não é progresso —, e por isso a
    referência é a PRIMEIRA posição em que o máximo apareceu: tomar a última
    faria cada empate reiniciar a contagem, que é contar o empate como ganho,
    o oposto do critério. Num platô a paciência passaria a nunca se esgotar.
    Primeira posição também é o que a seleção de checkpoint usa, ao trocar o
    melhor só com `>` estrito — as duas leem o mesmo histórico e precisam
    concordar sobre qual época é a melhor.
    """
    if paciencia <= 0:
        raise ValueError(f"paciencia deve ser > 0; recebido {paciencia}")
    if not historico_dice:
        return False
    melhor = max(historico_dice)
    primeira_melhora = min(
        indice for indice, valor in enumerate(historico_dice) if valor == melhor
    )
    return (len(historico_dice) - 1 - primeira_melhora) >= paciencia


def salvar_checkpoint(
    destino: Path,
    *,
    modelo: UNet,
    config: ConfiguracaoExperimento,
    arquitetura: Mapping[str, Any],
    epoca: int,
    melhor_dice: float,
    limiar: float | None,
    commit_git: str,
    nome_execucao: str,
    extras: Mapping[str, Any] | None = None,
) -> None:
    """Grava um checkpoint com **só tipos primitivos e tensores**.

    Desde o torch 2.6 `torch.load` usa `weights_only=True` por padrão, e um
    checkpoint que exija desligá-la obrigaria a Phase 5 a executar código
    arbitrário para abrir um `.pth` (T-03-10). Por isso a configuração entra
    como dicionário, e passa por um round-trip de JSON: ele converte tuplas em
    listas e faz qualquer tipo exótico sobrevivente falhar AQUI, na gravação,
    em vez de na desserialização do próximo plano.

    `limiar=None` é o estado NORMAL durante o treino: ver a docstring do
    módulo.
    """
    conteudo: dict[str, Any] = {
        "estado_modelo": modelo.state_dict(),
        "epoca": int(epoca),
        "melhor_dice_validacao": float(melhor_dice),
        "limiar": None if limiar is None else float(limiar),
        "configuracao": json.loads(json.dumps(configuracao_como_dicionario(config))),
        "arquitetura": json.loads(json.dumps(dict(arquitetura))),
        "versao_torch": str(torch.__version__),
        "commit_git": str(commit_git),
        "nome_execucao": str(nome_execucao),
    }
    if extras:
        conteudo.update(dict(extras))
    # Escrita atômica (CR-02): `melhor.pth` e `ultimo.pth` são reescritos a
    # cada época de uma rodada de ~100, e `ultimo.pth` passa de 240 MB com o
    # estado do Adam. Gravar in-place significa que uma queda de energia, um
    # Ctrl-C ou um OOM no meio do `torch.save` destrói a ÚNICA cópia do
    # artefato central da fase — e a de ontem, que ainda servia, já não existe.
    # O `replace` é atômico no mesmo volume, então ou o arquivo antigo
    # permanece inteiro ou o novo aparece inteiro; nunca um meio-termo.
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        torch.save(conteudo, temporario)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def avaliar(
    modelo: UNet,
    carregador: DataLoader,
    criterio: PerdaCombinada,
    *,
    device: str,
    limiar: float,
    n_positivas_esperadas: int | None = None,
) -> dict[str, float]:
    """Uma passada de validação, sem gradiente e sem amostragem (D-38).

    A separação entre positivas e negativas é feita pela máscara de
    REFERÊNCIA: `treinar` só alimenta esta função com a validação filtrada por
    `indices_por_classe`, de modo que as imagens de referência vazia são
    exatamente as `Normal`. O Dice é calculado apenas sobre as positivas (uma
    imagem sadia com predição vazia valeria Dice 1,0 e inflaria a métrica de
    parada); a taxa de FP é registrada ao lado, **fora** do critério.

    `n_positivas_esperadas` fecha o acoplamento (WR-02). O parágrafo acima
    descreve um invariante que NÃO vive aqui: ele vem da construção do split
    congelado, onde nenhuma `Bleeding` tem máscara vazia (D-26, plano 02-04 —
    as 7 exclusões por `mascara_vazia` são todas da External_Test). Enquanto
    isso valer, separar por `alvo.any()` e separar por classe dão o mesmo
    resultado. Se um dia não valer — outra derivação de máscara, outro cache —,
    uma `Bleeding` de máscara vazia sairia do denominador das positivas e
    **inflaria o Dice sem erro nenhum**. Conferir a contagem contra quem
    conhece as classes transforma esse silêncio em falha ruidosa; não muda
    número algum enquanto o invariante se sustenta.
    """
    dispositivo = torch.device(device)
    modelo.eval()

    soma_perda = 0.0
    n_imagens = 0
    preditas_positivas: list[np.ndarray] = []
    referencias: list[np.ndarray] = []
    preditas_negativas: list[np.ndarray] = []

    with torch.no_grad():
        for entradas, alvos in carregador:
            entradas = entradas.to(dispositivo)
            alvos = alvos.to(dispositivo)
            logits = modelo(entradas)
            soma_perda += float(criterio(logits, alvos)) * entradas.shape[0]
            n_imagens += entradas.shape[0]

            probabilidade = torch.softmax(logits.float(), dim=1)[:, 1]
            for prob, alvo in zip(
                probabilidade.cpu().numpy(), alvos.cpu().numpy(), strict=True
            ):
                predita = prob >= limiar
                if alvo.any():
                    preditas_positivas.append(predita)
                    referencias.append(alvo)
                else:
                    preditas_negativas.append(predita)

    if (
        n_positivas_esperadas is not None
        and len(preditas_positivas) != n_positivas_esperadas
    ):
        raise RuntimeError(
            f"a validação separou {len(preditas_positivas)} positivas pela máscara "
            f"de referência, mas a classe diz {n_positivas_esperadas}. Alguma "
            "imagem da classe positiva tem máscara vazia no cache: ela sairia do "
            "denominador do Dice e inflaria a métrica que escolhe o checkpoint "
            "(WR-02). O invariante vem do split congelado (D-26)."
        )

    return {
        "perda_validacao": soma_perda / n_imagens if n_imagens else float("nan"),
        "dice_validacao": dice_medio_por_imagem(preditas_positivas, referencias),
        "dice_agregado_validacao": dice_agregado(preditas_positivas, referencias),
        "taxa_fp_validacao": taxa_falso_positivo(preditas_negativas),
        "area_media_predita_px_negativas": area_media_predita_px(preditas_negativas),
        "n_positivas_validacao": float(len(preditas_positivas)),
        "n_negativas_validacao": float(len(preditas_negativas)),
    }


def _commit_da_execucao(execucao: Execucao) -> str:
    """Commit já coletado pelo artefato (b) da D-13 — nunca recoletado aqui.

    Recoletar chamaria o git de novo, horas depois do início, e um checkpoint
    poderia declarar um commit diferente do da proveniência da mesma execução.
    """
    caminho = execucao.diretorio / ARQUIVO_PROVENIENCIA_GIT
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    return str(dados["commit"])


def _conjuntos(
    config: ConfiguracaoExperimento,
    *,
    registros_treino: Sequence[RegistroSplit],
    registros_validacao: Sequence[RegistroSplit],
    raiz_cache: Path,
    multiplo_de_lado: int,
) -> tuple[ConjuntoSegmentacao, AmostradorBalanceado, Subset]:
    """Monta Dataset de treino + amostrador e o Subset de validação.

    `multiplo_de_lado` é composto aqui, e não dentro do Dataset: este é o único
    lugar que conhece a arquitetura e o Dataset ao mesmo tempo (03-03, B1).
    """
    conjunto_treino = ConjuntoSegmentacao(
        registros_treino,
        raiz_cache,
        config.janela,
        multiplo_de_lado=multiplo_de_lado,
        augmentacao=config.treino.augmentacao,
    )
    positivas, negativas = indices_por_classe(registros_treino)
    amostrador = AmostradorBalanceado(
        positivas,
        negativas,
        proporcao_negativas=config.treino.proporcao_negativas,
        semente_base=config.semente,
    )

    # Validação sem augmentação (D-38) e restrita a Bleeding + Normal: as
    # demais classes não são nem positivas nem negativas (D-35) e medir Dice
    # sobre uma isquemia reportaria a Trilha B sobre o que ela não segmenta.
    conjunto_validacao = ConjuntoSegmentacao(
        registros_validacao,
        raiz_cache,
        config.janela,
        multiplo_de_lado=multiplo_de_lado,
    )
    positivas_val, negativas_val = indices_por_classe(registros_validacao)
    if not positivas_val:
        raise ValueError(
            "a validação não tem nenhuma imagem da classe positiva; o Dice de "
            "parada seria indefinido e o treino escolheria o checkpoint no escuro"
        )
    subconjunto = Subset(conjunto_validacao, sorted([*positivas_val, *negativas_val]))
    return conjunto_treino, amostrador, subconjunto


def treinar(
    config: ConfiguracaoExperimento,
    execucao: Execucao,
    *,
    registros_treino: Sequence[RegistroSplit],
    registros_validacao: Sequence[RegistroSplit],
    raiz_cache: Path,
    gerador: torch.Generator,
    device: str,
) -> ResultadoTreino:
    """Treina a U-Net de referência e devolve o desfecho.

    Puro quanto a caminho e a I/O de split: recebe os registros já carregados
    por `dados.carregar_split` (que recusa `"teste"` por construção, D-22), a
    raiz do cache e o `torch.Generator` devolvido por `fixar_sementes`. Quem
    resolve caminho é `execucao.principal`.
    """
    if config.modelo.arquitetura != ARQUITETURA_IMPLEMENTADA:
        raise ValueError(
            f"arquitetura {config.modelo.arquitetura!r} não implementada; este "
            f"módulo só implementa {ARQUITETURA_IMPLEMENTADA!r}"
        )
    exigir_grade_declarada(config.treino.grade_limiares)
    if config.treino.otimizador != OTIMIZADOR_IMPLEMENTADO:
        raise ValueError(
            f"otimizador {config.treino.otimizador!r} não implementado; este "
            f"módulo só implementa {OTIMIZADOR_IMPLEMENTADO!r}"
        )
    if config.treino.agendador.tipo != AGENDADOR_IMPLEMENTADO:
        raise ValueError(
            f"agendador {config.treino.agendador.tipo!r} não implementado; este "
            f"módulo só implementa {AGENDADOR_IMPLEMENTADO!r}"
        )
    if config.treino.agendador.paciencia >= config.treino.paciencia_parada:
        raise ValueError(
            "a paciência do agendador deve ser MENOR que a da parada antecipada; "
            f"recebido agendador={config.treino.agendador.paciencia} e "
            f"parada={config.treino.paciencia_parada}. Reduzir a taxa depois de "
            "a parada ter disparado não reduziria nada."
        )

    dispositivo = torch.device(device)
    tipo_dispositivo = dispositivo.type
    # AMP só faz sentido nos Tensor Cores; `enabled=` mantém um caminho de
    # código único entre o treino real e o smoke de CPU (D-46).
    amp_ligada = bool(config.treino.usar_amp) and tipo_dispositivo == "cuda"

    modelo = UNet(
        canais_entrada=config.modelo.canais_entrada,
        n_classes=config.modelo.n_classes,
        canais_por_nivel=config.modelo.canais_por_nivel,
    ).to(dispositivo)
    arquitetura = descrever_arquitetura(modelo)

    conjunto_treino, amostrador, validacao = _conjuntos(
        config,
        registros_treino=registros_treino,
        registros_validacao=registros_validacao,
        raiz_cache=raiz_cache,
        multiplo_de_lado=modelo.divisor_do_lado,
    )
    carregador_treino = DataLoader(
        conjunto_treino,
        batch_size=config.treino.batch_size,
        sampler=amostrador,
        num_workers=config.treino.n_workers,
        worker_init_fn=semear_worker,
        generator=gerador,
        pin_memory=tipo_dispositivo == "cuda",
    )
    carregador_validacao = DataLoader(
        validacao,
        batch_size=config.treino.batch_size,
        shuffle=False,
        num_workers=config.treino.n_workers,
        worker_init_fn=semear_worker,
        pin_memory=tipo_dispositivo == "cuda",
    )

    criterio = PerdaCombinada(peso_hemorragia=config.treino.peso_hemorragia)
    otimizador = torch.optim.Adam(
        modelo.parameters(), lr=config.treino.taxa_aprendizado
    )
    agendador = ReduceLROnPlateau(
        otimizador,
        mode="max",
        factor=config.treino.agendador.fator,
        patience=config.treino.agendador.paciencia,
    )
    escalador = GradScaler(tipo_dispositivo, enabled=amp_ligada)

    commit = _commit_da_execucao(execucao)
    caminho_melhor = execucao.diretorio / ARQUIVO_MELHOR
    caminho_ultimo = execucao.diretorio / ARQUIVO_ULTIMO

    historico: list[float] = []
    melhor_dice = float("-inf")
    melhor_epoca = 0
    epocas_executadas = 0
    mede_vram = tipo_dispositivo == "cuda"

    for epoca in range(1, config.treino.epocas + 1):
        # D-37: SEM esta linha as negativas ficam congeladas o treino inteiro.
        amostrador.definir_epoca(epoca)
        modelo.train()
        inicio = time.perf_counter()
        # O pico de VRAM é medido POR FASE, e a separação não é cosmética: um
        # único `max_memory_allocated()` lido no fim da época é um máximo
        # acumulado do processo, que não diz se a memória foi do passo de
        # treino (ativações guardadas para o backward) ou da validação (sob
        # `no_grad`, que não as guarda e deveria consumir MENOS). Sem a
        # separação, um número alto não distingue "o treino cabe com folga" de
        # "a rodada de 100 épocas vai estourar na hora 3".
        if mede_vram:
            torch.cuda.reset_peak_memory_stats()

        soma_total = 0.0
        soma_ce = 0.0
        soma_dice = 0.0
        n_lotes = 0
        passos_pulados = 0
        n_positivas = 0
        n_negativas = 0

        for entradas, alvos in carregador_treino:
            entradas = entradas.to(dispositivo, non_blocking=True)
            alvos = alvos.to(dispositivo, non_blocking=True)
            # D-48: contado do lote efetivamente iterado, nunca de constante.
            com_lesao = alvos.sum(dim=(1, 2)) > 0
            n_positivas += int(com_lesao.sum())
            n_negativas += int((~com_lesao).sum())

            otimizador.zero_grad(set_to_none=True)
            with autocast(tipo_dispositivo, enabled=amp_ligada):
                logits = modelo(entradas)
                perda, termos = criterio(logits, alvos, detalhar=True)
            # Falha fechada (D-18), ANTES do backward: um `nan` aqui entraria
            # nos gradientes e, de lá, nos pesos. Sem AMP — o caminho do smoke
            # e de qualquer rodada em CPU — nem o `GradScaler` existe para
            # pular o passo, e o treino divergido atravessaria as 100 épocas
            # gravando `melhor.pth`, calibrando um limiar e produzindo um
            # pacote de inferência indistinguível de um treino que deu certo.
            if not torch.isfinite(perda):
                raise RuntimeError(
                    f"perda não-finita na época {epoca}, lote {n_lotes + 1}: "
                    f"{float(perda.detach())}. O treino divergiu; seguir em frente "
                    "produziria número de artigo vindo de um treino que não "
                    "aconteceu (D-18)."
                )
            escalador.scale(perda).backward()
            escala_antes = escalador.get_scale()
            escalador.step(otimizador)
            escalador.update()
            # O GradScaler pula o passo quando detecta inf/nan e baixa a
            # escala. Vários passos pulados por época significam que o número
            # do artigo veio de MENOS atualizações do que o log de épocas
            # sugere — por isso a contagem é registrada, não ignorada.
            if escalador.get_scale() < escala_antes:
                passos_pulados += 1

            soma_total += float(perda.detach())
            soma_ce += float(termos["ce"])
            soma_dice += float(termos["dice"])
            n_lotes += 1

        if mede_vram:
            # `allocated` é o que os tensores ocupam; `reserved` é o que o
            # allocator do torch pediu ao driver e mantém em cache. É a
            # segunda que o `nvidia-smi` mostra e a que precisa caber nos
            # 6.144 MiB da placa — por isso as duas são registradas.
            pico_treino_alocado = int(torch.cuda.max_memory_allocated())
            pico_treino_reservado = int(torch.cuda.max_memory_reserved())
            torch.cuda.reset_peak_memory_stats()

        metricas_validacao = avaliar(
            modelo,
            carregador_validacao,
            criterio,
            device=device,
            limiar=config.treino.limiar_validacao,
            n_positivas_esperadas=len(indices_por_classe(registros_validacao)[0]),
        )
        dice = metricas_validacao["dice_validacao"]
        perda_treino = soma_total / n_lotes
        perda_validacao = metricas_validacao["perda_validacao"]
        # Segunda guarda de finitude: a perda de cada lote já foi checada, mas
        # a média da época e as métricas de validação passam por reduções
        # próprias. Um `nan` que chegasse ao CSV seria a ÚNICA pista de que o
        # treino divergiu, e nenhum código a lê.
        if not (
            np.isfinite(perda_treino)
            and np.isfinite(perda_validacao)
            and np.isfinite(dice)
        ):
            raise RuntimeError(
                f"métricas não-finitas na época {epoca}: perda_treino="
                f"{perda_treino}, perda_validacao={perda_validacao}, "
                f"dice_validacao={dice}. Falha fechada (D-18)."
            )
        historico.append(dice)
        epocas_executadas = epoca

        linha: dict[str, Any] = {
            "epoca": epoca,
            "perda_treino": perda_treino,
            "perda_ce_treino": soma_ce / n_lotes,
            "perda_dice_treino": soma_dice / n_lotes,
            **metricas_validacao,
            "passos_pulados": passos_pulados,
            "n_positivas_epoca": n_positivas,
            "n_negativas_epoca": n_negativas,
            "segundos": time.perf_counter() - inicio,
            "taxa_aprendizado": float(otimizador.param_groups[0]["lr"]),
        }
        if mede_vram:
            # Registrado em TODA época, e não só na primeira: o consumo pode
            # crescer ao longo da rodada longa (fragmentação do allocator), e
            # um pico medido só na época 1 não mostraria isso. Custo zero, e
            # vira dado do artigo — o pico contra os 6 GiB da placa é o que
            # justifica o batch pequeno declarado no YAML.
            pico_validacao_alocado = int(torch.cuda.max_memory_allocated())
            pico_validacao_reservado = int(torch.cuda.max_memory_reserved())
            # `mem_get_info` vem do DRIVER, não do allocator: é o único número
            # que já inclui o contexto CUDA (algumas centenas de MiB que o
            # torch nunca contabiliza). É ele que responde "sobra quanto na
            # placa", e sem ele a margem seria estimada em vez de medida.
            livre, total = torch.cuda.mem_get_info()
            linha["pico_vram_treino_bytes"] = pico_treino_alocado
            linha["pico_vram_treino_reservado_bytes"] = pico_treino_reservado
            linha["pico_vram_validacao_bytes"] = pico_validacao_alocado
            linha["pico_vram_validacao_reservado_bytes"] = pico_validacao_reservado
            linha["vram_livre_bytes"] = int(livre)
            linha["vram_total_bytes"] = int(total)
            # Mantido para continuidade com as execuções anteriores: é o pico
            # da época inteira, agora como MÁXIMO das duas fases medidas.
            linha["pico_vram_bytes"] = max(
                pico_treino_alocado, pico_validacao_alocado
            )
        registrar_metricas_da_epoca(execucao, linha)

        agendador.step(dice)

        if dice > melhor_dice:
            melhor_dice = dice
            melhor_epoca = epoca
            salvar_checkpoint(
                caminho_melhor,
                modelo=modelo,
                config=config,
                arquitetura=arquitetura,
                epoca=epoca,
                melhor_dice=melhor_dice,
                limiar=None,
                commit_git=commit,
                nome_execucao=execucao.diretorio.name,
            )

        epocas_sem_ganho = epoca - melhor_epoca
        salvar_checkpoint(
            caminho_ultimo,
            modelo=modelo,
            config=config,
            arquitetura=arquitetura,
            epoca=epoca,
            melhor_dice=melhor_dice,
            limiar=None,
            commit_git=commit,
            nome_execucao=execucao.diretorio.name,
            extras={
                # Estado da retomada da D-41: gravado, NÃO consumido nesta fase.
                "estado_otimizador": otimizador.state_dict(),
                "estado_escalonador": escalador.state_dict(),
                "estado_agendador": agendador.state_dict(),
                "epocas_sem_ganho": epocas_sem_ganho,
            },
        )

        print(
            f"laco: época {epoca}/{config.treino.epocas} "
            f"perda_treino={linha['perda_treino']:.4f} "
            f"dice_validacao={dice:.4f} (melhor {melhor_dice:.4f} na época "
            f"{melhor_epoca})"
        )

        if deve_parar(historico, config.treino.paciencia_parada):
            print(
                f"laco: parada antecipada na época {epoca} — "
                f"{config.treino.paciencia_parada} épocas sem superar o Dice da "
                f"época {melhor_epoca} (D-40)."
            )
            break

    calibracao = calibrar_e_gravar(
        execucao,
        config=config,
        carregador_validacao=carregador_validacao,
        caminho_melhor=caminho_melhor,
        commit_git=commit,
        device=device,
    )

    return ResultadoTreino(
        melhor_epoca=melhor_epoca,
        melhor_dice=melhor_dice,
        epocas_executadas=epocas_executadas,
        caminho_melhor=caminho_melhor,
        caminho_ultimo=caminho_ultimo,
        calibracao=calibracao,
    )


def _probabilidades(
    modelo: UNet, carregador: DataLoader, *, device: str
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Mapas de probabilidade da classe hemorragia, separados por referência.

    Devolve `(prob_positivas, referencias, prob_negativas)` — probabilidades
    cruas, sem limiar: quem binariza é a varredura da calibração.
    """
    dispositivo = torch.device(device)
    modelo.eval()
    prob_positivas: list[np.ndarray] = []
    referencias: list[np.ndarray] = []
    prob_negativas: list[np.ndarray] = []

    with torch.no_grad():
        for entradas, alvos in carregador:
            logits = modelo(entradas.to(dispositivo))
            probabilidade = torch.softmax(logits.float(), dim=1)[:, 1]
            for prob, alvo in zip(
                probabilidade.cpu().numpy(), alvos.cpu().numpy(), strict=True
            ):
                if alvo.any():
                    prob_positivas.append(prob)
                    referencias.append(alvo)
                else:
                    prob_negativas.append(prob)
    return prob_positivas, referencias, prob_negativas


def calibrar_e_gravar(
    execucao: Execucao,
    *,
    config: ConfiguracaoExperimento,
    carregador_validacao: DataLoader,
    caminho_melhor: Path,
    commit_git: str,
    device: str,
) -> ResultadoCalibracao:
    """Calibra o limiar de inferência NA VALIDAÇÃO e o grava em dois lugares.

    O modelo é recarregado de `melhor.pth` (e não reaproveitado da última
    época): o checkpoint escolhido é o que a Phase 5 vai usar, e calibrar
    sobre pesos diferentes daqueles produziria um limiar que nunca foi medido
    para o modelo publicado.

    LIMITAÇÃO A DECLARAR NO ARTIGO: a varredura usa as MESMAS imagens de
    validação que selecionaram o checkpoint (D-40), o que é um pequeno
    otimismo na validação. É aceitável porque o número publicado vem do teste
    congelado, que nunca participa nem da parada nem desta varredura (D-22).

    A curva inteira vai para `calibracao_limiar.json` (D-44): devolver só o
    limiar esconderia a diferença entre um pico estreito e um platô largo. O
    mesmo valor é regravado DENTRO de `melhor.pth`, para que a inferência não
    dependa de dois arquivos casados.
    """
    if not caminho_melhor.is_file():
        raise RuntimeError(
            f"nenhum checkpoint melhor para calibrar; esperado {caminho_melhor}. "
            "A calibração só existe depois de ao menos uma época concluída."
        )

    ckpt = torch.load(caminho_melhor, weights_only=True, map_location="cpu")
    modelo = construir_modelo(ckpt["arquitetura"]).to(torch.device(device))
    modelo.load_state_dict(ckpt["estado_modelo"])

    prob_positivas, referencias, prob_negativas = _probabilidades(
        modelo, carregador_validacao, device=device
    )
    calibracao = calibrar_limiar(
        prob_positivas, referencias, prob_negativas=prob_negativas
    )

    # `_gravar_texto` com `newline="\n"` explícito: no Windows o padrão
    # gravaria `\r\n` e o artefato ficaria sujo para diff.
    _gravar_texto(
        execucao.diretorio / ARQUIVO_CALIBRACAO,
        json.dumps(calibracao.como_dicionario(), ensure_ascii=False, indent=2) + "\n",
    )

    # Depois de gravar a curva e ANTES de carimbar o limiar no checkpoint: a
    # evidência do diagnóstico sobrevive em disco, o artefato envenenado não.
    exigir_calibracao_nao_degenerada(calibracao)

    salvar_checkpoint(
        caminho_melhor,
        modelo=modelo,
        config=config,
        arquitetura=ckpt["arquitetura"],
        epoca=int(ckpt["epoca"]),
        melhor_dice=float(ckpt["melhor_dice_validacao"]),
        limiar=calibracao.limiar,
        commit_git=commit_git,
        nome_execucao=execucao.diretorio.name,
    )
    print(
        f"laco: limiar calibrado em {calibracao.limiar} "
        f"({calibracao.criterio}, desempate por {calibracao.regra_desempate}) "
        f"sobre {calibracao.n_imagens_positivas} positivas de validação"
    )
    return calibracao
