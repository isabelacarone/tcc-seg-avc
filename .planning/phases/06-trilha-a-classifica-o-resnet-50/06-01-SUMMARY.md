---
phase: 06-trilha-a-classifica-o-resnet-50
plan: 01
subsystem: treinamento/configuracao, treinamento/imagem, ambiente
tags: [trilha-a, janela, vram, configuracao]
requires: []
provides:
  - "ConfiguracaoJanelas.terceira (Janela | None)"
  - "_construir recursivo em Optional[Dataclass] e list[Dataclass]"
  - "montar_canais com 2 ou 3 canais"
  - "scikit-learn como dependência direta"
  - "pico de VRAM da ResNet-50 a 512 medido"
affects: [06-02, 06-03]
tech-stack:
  added: [scikit-learn 1.9.1 (promovida de transitiva a direta)]
  patterns: [desembrulho de Optional antes da recursão em listas]
key-files:
  created:
    - 04-experimentos/medicoes/medir_vram_resnet50.py
    - 04-experimentos/medicoes/vram_resnet50_512.md
  modified:
    - 04-experimentos/treinamento/configuracao.py
    - 04-experimentos/treinamento/imagem.py
    - 04-experimentos/testes/test_configuracao.py
    - 04-experimentos/testes/test_imagem.py
    - pyproject.toml
    - uv.lock
    - .planning/phases/06-trilha-a-classifica-o-resnet-50/06-CONTEXT.md
decisions:
  - "D-65A: terceira janela = stroke window WL 32 / WW 8 (Lev et al., Radiology 1999;213(1):150-155)"
  - "Variante 'treinar com A e com B e comparar AUC de validação' recusada pela usuária em 18/11/2026"
  - "Batch 16 cabe a 512 com AMP na RTX 2060 (3.935 MiB alocados / 4.462 MiB reservados)"
metrics:
  completed: 2026-11-18
  tasks: 3
---

# Phase 6 Plan 01: fundações da Trilha A (terceira janela, schema, VRAM)

A terceira janela chega ao código como `Janela`, e não como `dict`. Um item de `list[Dataclass]` também chega tipado. A Trilha B continua em 2 canais com os mesmos números. O scikit-learn passou a dependência direta, e o batch_size tem pico de VRAM medido na RTX 2060.

## Tarefas

| Tarefa | Commit | Resultado |
|---|---|---|
| T1 RED | 69f8d6f | 9 testes: terceira janela, listas de dataclass em YAML real, regressão de 2 canais e caso de 3 canais |
| T1 GREEN | d891a80 | `_construir` desembrulha `Optional` antes de tratar listas e recursa item a item, com o índice no prefixo do erro; `terceira: Janela \| None = None`; `montar_canais` devolve 2 ou 3 canais |
| T2 (checkpoint de decisão) | - | Decidida pela usuária em 17/11 e registrada na D-65A: **stroke window, WL 32 / WW 8**, Lev MH et al., *Radiology* 1999;213(1):150-155. Variante A+B **recusada** (resposta literal: "Recuso"), registrada no 06-CONTEXT.md. Nenhum YAML declara `terceira` ainda |
| T3a | 2a9f04b | `scikit-learn==1.9.1` direto; lock com +2 linhas; `uv lock --check` passa |
| T3b script | 0f1530f | `medir_vram_resnet50.py` com guarda de GPU livre |
| T3b medição | 62374b6 | `vram_resnet50_512.md` (feito pelo orquestrador) |

## Medição de VRAM (512 px, AMP, tudo descongelado, Adam)

| batch_size | pico alocado (MiB) | pico reservado (MiB) |
|---|---|---|
| 4 | 1244 | 1384 |
| 8 | 2163 | 2376 |
| 12 | 3050 | 3276 |
| 16 | 3935 | 4462 |

## Desvios em relação ao plano

### Corrigidos automaticamente

**1. [Regra 1 - Bug] Guarda de GPU livre impossível de satisfazer**
- **Encontrado em:** T3b
- **Problema:** `LIVRE_MINIMO_GIB = 5.0`, mas `torch.cuda.mem_get_info()` já desconta o contexto CUDA (cerca de 0,8 GiB). Com a placa ociosa, a leitura era 4,99 GiB e o script abortava sempre.
- **Correção:** a guarda baixou para 4,5 GiB. A falha continua fechada para GPU ocupada de verdade.
- **Arquivo:** `04-experimentos/medicoes/medir_vram_resnet50.py`
- **Commit:** 0f37161 (orquestrador)

Commit de pausa intermediário: 6ab148e (wip, máquina liberada para a pesquisadora).

## Verificação

- `uv run pytest -q`: 430 testes coletados, 0 falhas.
- `grep -rn 'centro=[0-9]' 04-experimentos/treinamento/` vazio; `unet-base.yaml` sem `terceira`.

## Self-Check: PASSED
