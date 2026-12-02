---
phase: 06-trilha-a-classifica-o-resnet-50
plan: 02
subsystem: treinamento (Trilha A)
tags: [resnet50, classificacao, descongelamento, auc]
requires: [06-01]
provides:
  - "modelo_classificacao: construir_resnet50, grupos_de_parametros, construir_otimizador, aplicar_descongelamento, preparar_epoca, normalizar_imagenet"
  - "conjunto_dados: rotulos_da_tarefa, pesos_de_classe, ConjuntoClassificacao"
  - "metricas_classificacao (puro): matriz_de_confusao, sensibilidade, especificidade, auc_binaria, auc_ovr_macro, auc_ovr_por_classe"
  - "laco_classificacao.treinar com parada por AUC, limiar Youden só em 2 classes e --prazo"
  - "execucao_classificacao (CLI, --config obrigatório)"
  - "bloco opcional `classificacao` no schema"
affects: [06-03, 06-04]
key-files:
  created:
    - 04-experimentos/treinamento/modelo_classificacao.py
    - 04-experimentos/treinamento/metricas_classificacao.py
    - 04-experimentos/treinamento/laco_classificacao.py
    - 04-experimentos/treinamento/execucao_classificacao.py
    - 04-experimentos/testes/test_modelo_classificacao.py
    - 04-experimentos/testes/test_metricas_classificacao.py
    - 04-experimentos/testes/test_smoke_cpu_classificacao.py
  modified:
    - 04-experimentos/treinamento/configuracao.py
    - 04-experimentos/treinamento/conjunto_dados.py
    - 04-experimentos/testes/conftest.py
    - 04-experimentos/testes/test_conjunto_dados.py
decisions:
  - "Cronograma de descongelamento conta épocas a partir de 0; o laço chama aplicar_descongelamento(epoca - 1)"
  - "Limiar das tarefas de 2 classes: máximo de Youden na validação, empate → menor limiar; ternária grava limiar null e recusa grade_limiares"
  - "grade_limiares é obrigatória em binaria/subtipo (falha fechada, nunca 0,5 implícito)"
  - "--prazo (ISO local) encerra entre épocas quando a próxima + calibração não cabem; motivo_parada registrado"
metrics:
  completed: 2026-11-18
  tasks: 3
---

# Phase 6 Plan 02: infraestrutura de classificação da Trilha A

A ResNet-50 de 3 canais tem descongelamento progressivo, otimizador único e BN congelada nos grupos parados. As três tarefas saem de uma função pura. As métricas são puras e o laço é irmão do da Trilha B: para por AUC e calibra o limiar só nas tarefas de 2 classes. Um treino de 1 época roda em CPU sobre cache sintético.

## Tarefas

| Tarefa | Commits | Resultado |
|---|---|---|
| T1 modelo + schema | f3f596a (test), bc12879 (feat) | `modelo_classificacao.py`; `ConfiguracaoDescongelamento`/`ConfiguracaoClassificacao`; `ConfiguracaoExperimento.classificacao` opcional |
| T2 rótulos, Dataset, métricas | 09c9adf (test), 26117be (feat) | `rotulos_da_tarefa`, `pesos_de_classe`, `ConjuntoClassificacao`; `metricas_classificacao.py`; fixture `cache_sintetico_classificacao` |
| T3 laço e CLI | 6318f55 (test), 63b0731 (feat) | `laco_classificacao.py`, `execucao_classificacao.py`; smoke com binária, ternária, subtipo e prazo |

## Desvios em relação ao plano

### Corrigidos automaticamente

**1. [Regra 3 - Bloqueio] `--set` não atravessava bloco opcional**
- `_tipo_do_campo` parava em `ConfiguracaoClassificacao | None`, e `--set classificacao.x=...` falhava. Agora ele desembrulha `Optional` nos níveis intermediários, que é o mesmo tratamento que `_construir` recebeu no 06-01. Coberto por `test_override_atravessa_o_bloco_opcional`. Commit bc12879.

**2. [Regra 2 - Funcionalidade crítica] `--prazo` no laço e na CLI**
- O orquestrador autorizou a GPU só até 08:25. Sem parada limpa entre épocas, um encerramento forçado deixaria `melhor.pth` sem limiar calibrado. Coberto por `test_prazo_vencido_para_antes_da_segunda_epoca`. Commit 63b0731.

**3. [Refatoração de fixture] `cache_sintetico` ganhou o construtor `_construir_cache_sintetico`**, compartilhado com a fixture da Trilha A. O comportamento da fixture antiga não mudou e a suíte da Trilha B continua verde.

### TDD
Os testes de cada tarefa foram commitados antes da implementação (commits `test` → `feat`), mas foram escritos e rodados junto com o código. A fase RED não foi observada isoladamente.

## Verificação

- `uv run pytest -q`: cerca de 472 testes, 0 falhas.
- `laco.py`, `modelo.py`, `perdas.py` e `metricas.py` sem diff. O teste AST `test_nenhum_modulo_de_treinamento_importa_avaliacao` cobre os módulos novos.
- Nenhuma chamada a `.transforms()` nem `pretrained` em `modelo_classificacao.py`.

## Self-Check: PASSED
