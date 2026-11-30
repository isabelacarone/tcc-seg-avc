"""Laço de treino da Trilha A — irmão de `laco.py`, não ramificação (D-60, D-64).

Copia o PADRÃO de `laco.py`, não o código: AMP com `GradScaler` (6 GB de VRAM),
parada antecipada, `melhor.pth`/`ultimo.pth` gravados atomicamente,
`ReduceLROnPlateau` e os artefatos da D-13 por `registro.criar_execucao`.
Enfiar classificação em `laco.py` criaria uma função com metade do corpo morta
em cada chamada, e um bug da Trilha A poderia mudar números da Trilha B.

Diferenças, explícitas
----------------------
- A métrica de parada e de seleção do checkpoint é a **AUC de validação**
  (binária/subtipo: AUC da positiva; ternária: AUC one-vs-rest macro).
- A perda é `CrossEntropyLoss(weight=...)`, com pesos de `pesos_de_classe`
  calculados SÓ sobre o treino, ou sem peso quando o YAML declara
  `pesos_classe: null`. Não há amostrador balanceado: toda época vê todas as
  imagens de treino.
- Descongelamento progressivo (D-64): a cada época, `aplicar_descongelamento`
  e `preparar_epoca` antes dos lotes. O otimizador é construído UMA vez, antes
  da primeira época, com todos os grupos. O `batch_size` é o do pior caso
  (tudo liberado, medido em `medicoes/vram_resnet50_512.md`) e não muda entre
  fases: batch variável mudaria a estatística da BN e o número de passos por
  época, e viraria hiperparâmetro não declarado.

Limiar de decisão — significado restrito
----------------------------------------
Só as tarefas de DUAS classes têm limiar: `binaria` (positiva `AVC`) e
`subtipo` (positiva `Bleeding`). Ele é calibrado na VALIDAÇÃO, sobre o
`melhor.pth`, maximizando o índice de Youden (sensibilidade + especificidade
− 1; empate → o menor limiar da grade), e gravado no checkpoint e em
`calibracao_limiar.json`. Na **ternária** a decisão é `argmax` sobre os três
logits: o checkpoint grava `limiar: null`. Um número de limiar gravado para a
ternária seria hiperparâmetro sem semântica viajando até o artigo.
Mesma limitação declarada da D-44: a varredura usa as imagens de validação
que também selecionaram o checkpoint.

O registro da calibração declara o split por nome, a precisão usada (AMP e
device) e duas acurácias: por argmax (a mesma regra da coluna
`acuracia_validacao` do CSV) e no limiar calibrado. A precisão importa porque
a curva de Youden costuma ser um platô: na binária de 18-19/11, o ótimo muda
de 0,14 (AMP/GPU) para 0,17 (FP32/CPU) por duas imagens a ~0,001 da grade, e
a avaliação no teste precisa reproduzir a decisão imagem a imagem.

Prazo (janela de GPU)
---------------------
`prazo` opcional: antes de cada época, se a época seguinte (estimada pela
mais longa já vista) mais a calibração final não couberem até o prazo, o laço
para de forma limpa, calibra e grava — em vez de ser morto no meio de uma
época sem limiar no checkpoint. O motivo da parada vai para o resultado.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from treinamento.configuracao import (
    ConfiguracaoExperimento,
    ConfiguracaoGradeLimiares,
    configuracao_como_dicionario,
)
from treinamento.conjunto_dados import (
    ConjuntoClassificacao,
    pesos_de_classe,
    rotulos_da_tarefa,
)
from treinamento.dados import RegistroSplit
from treinamento.metricas_classificacao import (
    auc_binaria,
    auc_ovr_macro,
    especificidade,
    matriz_de_confusao,
    sensibilidade,
)
from treinamento.modelo_classificacao import (
    aplicar_descongelamento,
    construir_otimizador,
    construir_resnet50,
    normalizar_imagenet,
    preparar_epoca,
)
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
SPLIT_CALIBRACAO = "validacao"
ARQUITETURA_IMPLEMENTADA = "resnet50"
OTIMIZADOR_IMPLEMENTADO = "adam"
AGENDADOR_IMPLEMENTADO = "reduce_lr_on_plateau"

COLUNAS_METRICAS_CLASSIFICACAO: tuple[str, ...] = (
    "epoca",
    "perda_treino",
    "perda_validacao",
    "auc_validacao",
    "acuracia_validacao",
    "grupos_ativos",
)

# Folga, além da calibração estimada, antes do prazo. Cobre gravar
# checkpoints e encerrar os workers do DataLoader.
FOLGA_PRAZO_SEGUNDOS: float = 120.0


@dataclass(frozen=True)
class ResultadoTreinoClassificacao:
    melhor_epoca: int
    melhor_auc: float
    epocas_executadas: int
    motivo_parada: str
    limiar: float | None
    caminho_melhor: Path
    caminho_ultimo: Path


def deve_parar_por_auc(historico_auc: Sequence[float], paciencia: int) -> bool:
    """`True` quando `paciencia` épocas se passaram sem superar a melhor AUC.

    Mesma regra de `laco.deve_parar` (empate não é ganho; referência é a
    PRIMEIRA ocorrência do máximo), reescrita aqui para que a Trilha A não
    importe o módulo da U-Net.
    """
    if paciencia <= 0:
        raise ValueError(f"paciencia deve ser > 0; recebido {paciencia}")
    if not historico_auc:
        return False
    melhor = max(historico_auc)
    primeira = min(i for i, valor in enumerate(historico_auc) if valor == melhor)
    return (len(historico_auc) - 1 - primeira) >= paciencia


def grade_de_limiares(grade: ConfiguracaoGradeLimiares) -> np.ndarray:
    n = int(round((float(grade.fim) - float(grade.inicio)) / float(grade.passo))) + 1
    return np.round(float(grade.inicio) + float(grade.passo) * np.arange(n), 6)


def calibrar_limiar_youden(
    verdadeiros: Sequence[int], prob_positiva: Sequence[float], grade: np.ndarray
) -> tuple[float, list[dict[str, float]]]:
    """Limiar que maximiza Youden na validação; empate → o menor da grade."""
    verdadeiros = np.asarray(verdadeiros)
    prob_positiva = np.asarray(prob_positiva)
    curva: list[dict[str, float]] = []
    melhor_j, melhor_limiar = -np.inf, None
    for limiar in grade:
        preditos = (prob_positiva >= limiar).astype(int)
        matriz = matriz_de_confusao(verdadeiros, preditos, 2)
        sens, esp = sensibilidade(matriz, 1), especificidade(matriz, 1)
        j = sens + esp - 1.0
        curva.append({"limiar": float(limiar), "sensibilidade": sens,
                      "especificidade": esp, "youden": j})
        if j > melhor_j:
            melhor_j, melhor_limiar = j, float(limiar)
    if melhor_limiar is None or not np.isfinite(melhor_j):
        raise ValueError(
            f"calibração degenerada: nenhum limiar finito; recebido Youden {melhor_j}"
        )
    return melhor_limiar, curva


def exigir_limiar_coerente(checkpoint: Mapping[str, Any]) -> float | None:
    """Guarda da inferência: 2 classes exigem limiar; a ternária o proíbe."""
    n_classes = int(checkpoint["n_classes"])
    limiar = checkpoint.get("limiar")
    if n_classes == 2 and limiar is None:
        raise ValueError(
            f"checkpoint da tarefa {checkpoint.get('tarefa')!r} sem limiar calibrado; "
            "a decisão nunca usa 0,5 implícito"
        )
    if n_classes > 2 and limiar is not None:
        raise ValueError(
            f"checkpoint de {n_classes} classes não pode ter limiar (decisão por "
            f"argmax); recebido {limiar}"
        )
    return None if limiar is None else float(limiar)


def predizer_classes(probabilidades: np.ndarray, *, limiar: float | None) -> np.ndarray:
    """Limiar sobre a positiva (2 classes) ou `argmax` (ternária)."""
    probabilidades = np.asarray(probabilidades)
    if limiar is None:
        if probabilidades.shape[1] == 2:
            raise ValueError("tarefa de 2 classes exige limiar; recebido None")
        return probabilidades.argmax(axis=1)
    return (probabilidades[:, 1] >= limiar).astype(int)


def _auc(verdadeiros: np.ndarray, probabilidades: np.ndarray) -> float:
    if probabilidades.shape[1] == 2:
        return auc_binaria(verdadeiros, probabilidades[:, 1])
    return auc_ovr_macro(verdadeiros, probabilidades)


def _commit(execucao: Execucao) -> str:
    """Commit já coletado pelo artefato (b) da D-13 — nunca recoletado aqui."""
    caminho = execucao.diretorio / ARQUIVO_PROVENIENCIA_GIT
    return str(json.loads(caminho.read_text(encoding="utf-8"))["commit"])


def salvar_checkpoint(
    destino: Path,
    *,
    modelo: nn.Module,
    config: ConfiguracaoExperimento,
    nomes_classes: Sequence[str],
    epoca: int,
    melhor_auc: float,
    limiar: float | None,
    commit_git: str,
    nome_execucao: str,
    extras: Mapping[str, Any] | None = None,
) -> None:
    """Checkpoint só com tipos primitivos e tensores (`weights_only=True`), atômico."""
    assert config.classificacao is not None
    conteudo: dict[str, Any] = {
        "estado_modelo": modelo.state_dict(),
        "epoca": int(epoca),
        "melhor_auc_validacao": float(melhor_auc),
        "limiar": None if limiar is None else float(limiar),
        "tarefa": config.classificacao.tarefa,
        "n_classes": int(config.classificacao.n_classes),
        "nomes_classes": list(nomes_classes),
        "configuracao": json.loads(json.dumps(configuracao_como_dicionario(config))),
        "versao_torch": str(torch.__version__),
        "commit_git": str(commit_git),
        "nome_execucao": str(nome_execucao),
    }
    if extras:
        conteudo.update(dict(extras))
    temporario = destino.with_name(destino.name + ".tmp")
    try:
        torch.save(conteudo, temporario)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def _validar_config(config: ConfiguracaoExperimento) -> None:
    if config.classificacao is None:
        raise ValueError("configuração sem bloco `classificacao`; recebido None")
    if config.modelo.arquitetura != ARQUITETURA_IMPLEMENTADA:
        raise ValueError(
            f"arquitetura {config.modelo.arquitetura!r} não implementada; este "
            f"módulo só implementa {ARQUITETURA_IMPLEMENTADA!r}"
        )
    if config.janela.terceira is None or config.modelo.canais_entrada != 3:
        raise ValueError(
            "a Trilha A exige 3 canais (D-62): janela.terceira declarada e "
            f"modelo.canais_entrada=3; recebido terceira={config.janela.terceira} "
            f"e canais_entrada={config.modelo.canais_entrada}"
        )
    if config.treino.otimizador != OTIMIZADOR_IMPLEMENTADO:
        raise ValueError(
            f"otimizador {config.treino.otimizador!r} não implementado; recebido"
        )
    if config.treino.agendador.tipo != AGENDADOR_IMPLEMENTADO:
        raise ValueError(
            f"agendador {config.treino.agendador.tipo!r} não implementado"
        )


def _avaliar(
    modelo: nn.Module,
    carregador: DataLoader,
    criterio: nn.Module,
    dispositivo: torch.device,
    amp_ligada: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Perda média, LOGITS e rótulos verdadeiros da validação."""
    modelo.eval()
    soma, n = 0.0, 0
    logits_todos: list[np.ndarray] = []
    verdadeiros: list[np.ndarray] = []
    with torch.no_grad():
        for entradas, alvos in carregador:
            entradas = entradas.to(dispositivo, non_blocking=True)
            alvos = alvos.to(dispositivo, non_blocking=True)
            with autocast(dispositivo.type, enabled=amp_ligada):
                logits = modelo(entradas)
            logits = logits.float()
            soma += float(criterio(logits, alvos)) * len(alvos)
            n += len(alvos)
            logits_todos.append(logits.cpu().numpy())
            verdadeiros.append(alvos.cpu().numpy())
    return soma / n, np.concatenate(logits_todos), np.concatenate(verdadeiros)


def _softmax(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float64)


def treinar(
    config: ConfiguracaoExperimento,
    execucao: Execucao,
    *,
    registros_treino: Sequence[RegistroSplit],
    registros_validacao: Sequence[RegistroSplit],
    raiz_cache: Path,
    gerador: torch.Generator,
    device: str,
    prazo: datetime | None = None,
    relogio: Callable[[], datetime] = datetime.now,
) -> ResultadoTreinoClassificacao:
    """Treina uma tarefa da Trilha A e devolve o desfecho.

    Puro quanto a caminho e split: recebe os registros já carregados por
    `dados.carregar_split` (que recusa `"teste"`, D-22).
    """
    _validar_config(config)
    cls = config.classificacao
    assert cls is not None
    dispositivo = torch.device(device)
    amp_ligada = bool(config.treino.usar_amp) and dispositivo.type == "cuda"

    regs_treino, rot_treino, nomes = rotulos_da_tarefa(registros_treino, cls.tarefa)
    regs_val, rot_val, _ = rotulos_da_tarefa(registros_validacao, cls.tarefa)
    conjunto_treino = ConjuntoClassificacao(
        regs_treino, rot_treino, raiz_cache, config.janela,
        normalizar=normalizar_imagenet, augmentacao=config.treino.augmentacao,
    )
    conjunto_val = ConjuntoClassificacao(
        regs_val, rot_val, raiz_cache, config.janela, normalizar=normalizar_imagenet,
    )
    pin = dispositivo.type == "cuda"
    carregador_treino = DataLoader(
        conjunto_treino, batch_size=config.treino.batch_size, shuffle=True,
        num_workers=config.treino.n_workers, worker_init_fn=semear_worker,
        generator=gerador, pin_memory=pin,
    )
    carregador_val = DataLoader(
        conjunto_val, batch_size=config.treino.batch_size, shuffle=False,
        num_workers=config.treino.n_workers, worker_init_fn=semear_worker, pin_memory=pin,
    )

    modelo = construir_resnet50(cls.n_classes, cls.pesos).to(dispositivo)
    if cls.pesos_classe == "inversa":
        pesos = pesos_de_classe(rot_treino, cls.n_classes)
    elif cls.pesos_classe is None:
        pesos = None
    else:
        pesos = [float(p) for p in cls.pesos_classe]
    criterio = nn.CrossEntropyLoss(
        weight=None if pesos is None else torch.tensor(pesos, dtype=torch.float32, device=dispositivo)
    )
    otimizador = construir_otimizador(modelo, cls.taxas_por_grupo)
    agendador = ReduceLROnPlateau(
        otimizador, mode="max", factor=config.treino.agendador.fator,
        patience=config.treino.agendador.paciencia,
    )
    escalador = GradScaler(dispositivo.type, enabled=amp_ligada)

    commit = _commit(execucao)
    caminho_melhor = execucao.diretorio / ARQUIVO_MELHOR
    caminho_ultimo = execucao.diretorio / ARQUIVO_ULTIMO
    historico: list[float] = []
    melhor_auc, melhor_epoca, epocas_executadas = float("-inf"), 0, 0
    motivo = "epocas_esgotadas"
    duracao_max_epoca, duracao_max_validacao = 0.0, 0.0
    mede_vram = dispositivo.type == "cuda"
    print(
        f"laco_classificacao: tarefa {cls.tarefa}, classes {nomes}, "
        f"{len(regs_treino)} treino / {len(regs_val)} validação, pesos de classe {pesos}"
    )

    for epoca in range(1, config.treino.epocas + 1):
        if prazo is not None and epoca > 1:
            necessario = duracao_max_epoca + 1.5 * duracao_max_validacao + FOLGA_PRAZO_SEGUNDOS
            restante = (prazo - relogio()).total_seconds()
            if restante < necessario:
                motivo = "prazo"
                print(
                    f"laco_classificacao: parada por prazo antes da época {epoca} — "
                    f"restam {restante:.0f} s, a época seguinte + calibração pedem "
                    f"~{necessario:.0f} s (prazo {prazo.isoformat()})."
                )
                break
        inicio = time.perf_counter()
        # Época do cronograma conta de 0 (ver ConfiguracaoDescongelamento).
        ativos = aplicar_descongelamento(modelo, epoca - 1, cls.descongelamento)
        preparar_epoca(modelo, ativos, congelar_bn=cls.congelar_bn)
        if mede_vram:
            torch.cuda.reset_peak_memory_stats()

        soma, n_lotes, passos_pulados = 0.0, 0, 0
        for entradas, alvos in carregador_treino:
            entradas = entradas.to(dispositivo, non_blocking=True)
            alvos = alvos.to(dispositivo, non_blocking=True)
            otimizador.zero_grad(set_to_none=True)
            with autocast(dispositivo.type, enabled=amp_ligada):
                perda = criterio(modelo(entradas).float(), alvos)
            if not torch.isfinite(perda):
                raise RuntimeError(
                    f"perda não-finita na época {epoca}, lote {n_lotes + 1}: "
                    f"{float(perda.detach())}. Falha fechada (D-18)."
                )
            escalador.scale(perda).backward()
            escala_antes = escalador.get_scale()
            escalador.step(otimizador)
            escalador.update()
            if escalador.get_scale() < escala_antes:
                passos_pulados += 1
            soma += float(perda.detach())
            n_lotes += 1
        pico_treino = int(torch.cuda.max_memory_allocated()) if mede_vram else None

        inicio_val = time.perf_counter()
        perda_val, logits_val, verdadeiros_val = _avaliar(
            modelo, carregador_val, criterio, dispositivo, amp_ligada
        )
        probabilidades = _softmax(logits_val)
        auc = _auc(verdadeiros_val, probabilidades)
        acuracia = float((probabilidades.argmax(axis=1) == verdadeiros_val).mean())
        perda_treino = soma / n_lotes
        if not (np.isfinite(perda_treino) and np.isfinite(perda_val) and np.isfinite(auc)):
            raise RuntimeError(
                f"métricas não-finitas na época {epoca}: perda_treino={perda_treino}, "
                f"perda_validacao={perda_val}, auc_validacao={auc}. Falha fechada (D-18)."
            )
        fim = time.perf_counter()
        duracao_max_validacao = max(duracao_max_validacao, fim - inicio_val)
        duracao_max_epoca = max(duracao_max_epoca, fim - inicio)
        historico.append(auc)
        epocas_executadas = epoca

        linha: dict[str, Any] = {
            "epoca": epoca,
            "perda_treino": perda_treino,
            "perda_validacao": perda_val,
            "auc_validacao": auc,
            "acuracia_validacao": acuracia,
            "grupos_ativos": "+".join(sorted(ativos)),
            "passos_pulados": passos_pulados,
            "segundos": fim - inicio,
            "segundos_validacao": fim - inicio_val,
            "taxas_aprendizado": [float(g["lr"]) for g in otimizador.param_groups],
        }
        if mede_vram:
            linha["pico_vram_treino_bytes"] = pico_treino
            linha["pico_vram_bytes"] = int(torch.cuda.max_memory_allocated())
            linha["pico_vram_reservado_bytes"] = int(torch.cuda.max_memory_reserved())
        registrar_metricas_da_epoca(execucao, linha)
        agendador.step(auc)

        if auc > melhor_auc:
            melhor_auc, melhor_epoca = auc, epoca
            salvar_checkpoint(
                caminho_melhor, modelo=modelo, config=config, nomes_classes=nomes,
                epoca=epoca, melhor_auc=melhor_auc, limiar=None, commit_git=commit,
                nome_execucao=execucao.diretorio.name,
            )
        salvar_checkpoint(
            caminho_ultimo, modelo=modelo, config=config, nomes_classes=nomes,
            epoca=epoca, melhor_auc=melhor_auc, limiar=None, commit_git=commit,
            nome_execucao=execucao.diretorio.name,
            extras={
                "estado_otimizador": otimizador.state_dict(),
                "estado_escalonador": escalador.state_dict(),
                "estado_agendador": agendador.state_dict(),
            },
        )
        print(
            f"laco_classificacao: época {epoca}/{config.treino.epocas} "
            f"perda_treino={perda_treino:.4f} auc_validacao={auc:.4f} "
            f"(melhor {melhor_auc:.4f} na época {melhor_epoca}) grupos={linha['grupos_ativos']} "
            f"{fim - inicio:.0f} s",
            flush=True,
        )
        if deve_parar_por_auc(historico, config.treino.paciencia_parada):
            motivo = "parada_antecipada"
            print(f"laco_classificacao: parada antecipada na época {epoca}.")
            break

    limiar = calibrar_e_gravar(
        execucao, config=config, carregador_validacao=carregador_val,
        caminho_melhor=caminho_melhor, criterio=criterio, dispositivo=dispositivo,
        amp_ligada=amp_ligada, commit_git=commit, nomes_classes=nomes,
    )
    return ResultadoTreinoClassificacao(
        melhor_epoca=melhor_epoca, melhor_auc=melhor_auc,
        epocas_executadas=epocas_executadas, motivo_parada=motivo, limiar=limiar,
        caminho_melhor=caminho_melhor, caminho_ultimo=caminho_ultimo,
    )


def calibrar_e_gravar(
    execucao: Execucao,
    *,
    config: ConfiguracaoExperimento,
    carregador_validacao: DataLoader,
    caminho_melhor: Path,
    criterio: nn.Module,
    dispositivo: torch.device,
    amp_ligada: bool,
    commit_git: str,
    nomes_classes: Sequence[str],
) -> float | None:
    """Calibra o limiar na validação sobre o `melhor.pth` (só 2 classes) e regrava."""
    cls = config.classificacao
    assert cls is not None
    if not caminho_melhor.is_file():
        raise RuntimeError(f"nenhum checkpoint melhor para calibrar; esperado {caminho_melhor}")
    ckpt = torch.load(caminho_melhor, weights_only=True, map_location="cpu")
    modelo = construir_resnet50(cls.n_classes, None).to(dispositivo)
    modelo.load_state_dict(ckpt["estado_modelo"])
    _, logits, verdadeiros = _avaliar(modelo, carregador_validacao, criterio, dispositivo, amp_ligada)
    probabilidades = _softmax(logits)
    procedencia = {
        "split": SPLIT_CALIBRACAO,
        "n_validacao": int(len(verdadeiros)),
        "amp": bool(amp_ligada),
        "device": dispositivo.type,
        "acuracia_argmax": float((probabilidades.argmax(axis=1) == verdadeiros).mean()),
    }
    if cls.grade_limiares is None:
        limiar = None
        registro = {"tarefa": cls.tarefa, "limiar": None, "decisao": "argmax", **procedencia}
    else:
        limiar, curva = calibrar_limiar_youden(
            verdadeiros, probabilidades[:, 1], grade_de_limiares(cls.grade_limiares)
        )
        no_limiar = predizer_classes(probabilidades, limiar=limiar) == verdadeiros
        registro = {"tarefa": cls.tarefa, "limiar": limiar, "criterio": "youden",
                    "desempate": "menor_limiar", "positiva": nomes_classes[1],
                    **procedencia, "acuracia_no_limiar": float(no_limiar.mean()),
                    "curva": curva}
    _gravar_texto(
        execucao.diretorio / ARQUIVO_CALIBRACAO,
        json.dumps(registro, ensure_ascii=False, indent=2) + "\n",
    )
    salvar_checkpoint(
        caminho_melhor, modelo=modelo, config=config, nomes_classes=nomes_classes,
        epoca=int(ckpt["epoca"]), melhor_auc=float(ckpt["melhor_auc_validacao"]),
        limiar=limiar, commit_git=commit_git, nome_execucao=execucao.diretorio.name,
        extras={
            "split_calibracao": SPLIT_CALIBRACAO,
            "amp_calibracao": bool(amp_ligada),
            "device_calibracao": dispositivo.type,
        },
    )
    print(f"laco_classificacao: limiar calibrado {limiar} ({cls.tarefa})")
    return limiar
