---
phase: 04-trilha-b-nnu-net-2d
plan: 09
subsystem: nnunet-trilha-b
tags: [nnunet, treino, exportacao, sanidade, gap-closure, cr-01]
requires:
  - "04-07 (dataset sem CR-01, plano nnUNetPlans_6GB equivalente, janela HU [15, 89])"
  - "04-08 (pré-voo e agendamento da noite de 2026-11-17)"
provides:
  - "execução de referência do nnU-Net pós-CR-01 em C:\\dev\\uvv\\tcc-runs\\nnunet\\execucao-referencia (997 predições pareadas com a U-Net)"
  - "artefatos citáveis em 04-experimentos/configuracoes/nnunet/treino/"
  - "figura 04-checkpoint-mascaras-pos-cr01.png"
affects:
  - "Phase 5 (AVAL-01/AVAL-02 consomem $TCC_EXECUCAO_NNUNET)"
  - "fechamento da Phase 4 (arquivamento em D: concluído em 2026-11-18; falta /gsd-verify-work 4)"
tech-stack:
  added: []
  patterns:
    - "Dice do summary.json do nnU-Net decomposto por grupo e anotado como sanidade (P5)"
key-files:
  created:
    - 04-experimentos/configuracoes/nnunet/treino/training_log_2026_11_17_18_30_36.txt
    - 04-experimentos/configuracoes/nnunet/treino/debug.json
    - 04-experimentos/configuracoes/nnunet/treino/progress.png
    - 04-experimentos/configuracoes/nnunet/treino/summary_validacao_nnunet.json
    - .planning/phases/04-trilha-b-nnu-net-2d/04-checkpoint-mascaras-pos-cr01.png
  modified:
    - .planning/phases/04-trilha-b-nnu-net-2d/04-MEDICAO.md
    - .planning/STATE.md
decisions:
  - "Arquivamento em D: adiado (SSD ausente) e concluído no mesmo dia, 2026-11-18: 2003 arquivos, md5 sem divergências"
  - "Dice 0,6839 do summary.json é sanidade (P5), decomposto: Bleeding 0,836 em 162 casos + 36 falsos positivos em GT vazio contados como 0"
metrics:
  duration: "manhã de 2026-11-18 (treino: 2026-11-17 18:30 → 2026-11-18 04:32, ≈ 10 h 02 min)"
  completed: 2026-11-18
  tasks: 3
---

# Phase 4 Plan 09: rodada pós-CR-01 do nnU-Net — desfecho, exportação e conferência Summary

nnU-Net 2D (nnUNetTrainer_250epochs, nnUNetPlans_6GB, fold 0) retreinado 250 épocas sobre o dataset
sem CR-01 numa única noite, sem retomada; 997 predições de validação reexportadas no formato da
U-Net, testes de artefato estritos com 0 skips, e rodada aprovada pela pesquisadora. Arquivamento
em D: concluído em 2026-11-18 (2003 arquivos, md5 sem divergências).

## Tarefas

| # | Tarefa | Commits |
| --- | --- | --- |
| 1 | Desfecho da noite (caso A), remoção das tarefas agendadas | `7ac5b5c` |
| 2 | Artefatos versionados, exportação, testes, sanidade; D: adiado | `20d577d`, `4c86cc0`, `b54bf41` |
| 3 | Checkpoint: figura e conferência da pesquisadora | `6af3e41`, `696ffe4` |

## Resultados

- Treino: 18:30:02 → 04:29 (época 249), validação até 04:32; ≈ 141,7 s/época no fim; 1 noite,
  0 retomadas, 0 épocas refeitas; "fim: código 0"; tarefas `TCC-nnUNet-*` removidas e ausentes.
- Split: "This split has 1500 training and 997 validation cases." no log; nenhum split próprio;
  nenhum artefato de pós-processamento (D-45).
- Exportação: `predicoes.csv` com 997 linhas; `predicoes.json` com `checkpoint` = caminho completo
  do `checkpoint_final.pth`, época 250, torch 2.14.1+cu130, `limiar` null, `pos_processamento` false.
- Testes: artefatos treino + conversão com `--exigir-execucao`: **16 passed, 0 skips**; suíte
  completa: **407 passed, 14 skipped, 0 falhas**.
- **Sanidade (P5, nunca resultado):** Dice `foreground_mean` 0,6839 (rodada invalidada: 0,3925).
  Bleeding n=162: média 0,8359, mediana 0,9161, pooled 0,8891, 4 sem predição. Ischemia 171 e
  Normal 664 com GT vazio: 799 NaN excluídos, 36 FP (≈ 238 px) contados como 0.

## Arquivamento em D: — CONCLUÍDO (2026-11-18)

Adiado de manhã (SSD externo ausente, com autorização da pesquisadora) e concluído no mesmo dia com
o SSD montado: `D:\tcc-runs-arquivo\nnunet-250epocas-fold0-pos-cr01\`, 2003 arquivos (checkpoints, logs, debug.json, progress.png,
summary_validacao_nnunet.json, log do lançador e `execucao-referencia/` inteira; sem `.npz`), md5
origem contra destino com 0 divergências. `INVALIDADO-CR01.txt` na pasta antiga já existia desde o
04-07. Tabela de md5 no 04-MEDICAO.

## As seis assimetrias deliberadas (atualizadas)

1. **Canais de entrada (D-49):** a U-Net vê duas janelas do protocolo; o nnU-Net vê um canal
   normalizado por ele, com clipe efetivo agora em **[15, 89] HU** (D-58; era [9, 88] na rodada
   invalidada).
2. **Negativas (D-51):** fixas na U-Net, resorteadas por época no nnU-Net.
3. **Orçamento de iterações (D-53):** 62.500 contra 24.375 (2,6×).
4. **TTA por espelhamento (D-55):** ligado só no nnU-Net.
5. **Spacing uniforme (D-54):** desliga a normalização de resolução do nnU-Net.
6. **Seleção de checkpoint (D-56):** `checkpoint_final` por época contra `melhor.pth` por Dice.

## Notas para a Phase 5

- A validação embutida do nnU-Net contém as 171 Ischemia com GT vazio: isso afeta só o
  pseudo-Dice/`checkpoint_best` (não usado, D-56) e o summary.json de sanidade.
- Contrato de handoff: `limiar` null, decisão por argmax; quem calibrar limiar é a Phase 5.
- A chave `checkpoint` do `predicoes.json` é agora caminho completo, igual à U-Net (WR-05).

## Limitações (herdadas do 04-03)

- Sem determinismo bit a bit (D-57); proveniência documental, não reprodutiva.
- Vazamento da estatística de intensidade da validação para o fingerprint.
- Ausência de limiar calibrado no nnU-Net.
- "Época" do nnU-Net são 250 iterações fixas, não uma passada pelo dataset.

## Conferência da pesquisadora

Resposta literal: **"Aprovado, pode prosseguir."**

## Deviations from Plan

- Arquivamento em D: (Tarefa 2, passo 7) não executado: SSD ausente; adiado com autorização da
  pesquisadora, registrado como pendente bloqueante da fase.
- Push ao fim (seção verification) não feito por instrução do coordenador.

## Self-Check: PASSED

Arquivos criados existem; commits 7ac5b5c, 20d577d, 4c86cc0, b54bf41, 6af3e41, 696ffe4 presentes.
