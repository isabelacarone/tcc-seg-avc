---
phase: 04-trilha-b-nnu-net-2d
plan: 08
subsystem: nnunet-trilha-b
tags: [nnunet, pre-voo, agendamento, janela-gpu, gap-closure]
requires:
  - "04-06 (lançador rodada_noturna_nnunet.sh e agendador agendar_rodada_nnunet.ps1)"
  - "04-07 (dataset sem CR-01, plano nnUNetPlans_6GB equivalente, janela HU [15, 89])"
provides:
  - "pré-voo da rodada pós-CR-01 registrado no 04-MEDICAO.md (9 itens, comando e saída)"
  - "tarefas de disparo único TCC-nnUNet-rodada (2026-11-17 18:30, inicio) e TCC-nnUNet-parar (2026-11-18 08:00)"
affects:
  - "04-09 (lê o log da rodada na manhã de 2026-11-18, decide entre resultado e --c, remove as tarefas)"
tech-stack:
  added: []
  patterns:
    - "pré-voo por máquina antes de checkpoint humano para gasto irreversível de GPU"
key-files:
  created:
    - .planning/phases/04-trilha-b-nnu-net-2d/04-08-SUMMARY.md
  modified:
    - .planning/phases/04-trilha-b-nnu-net-2d/04-MEDICAO.md
decisions:
  - "Rodada de 250 épocas pós-CR-01 agendada para 2026-11-17 18:30, com parada às 08:00 de 2026-11-18; commit de código da rodada 03576e1"
  - "Estimativa corrigida: mesmo a 162,8 s/época a rodada termina por volta de 05:51; só passaria das 08:00 acima de ~193 s/época"
metrics:
  duration: "~1 h 36 min (inclui a espera no checkpoint)"
  completed: 2026-11-17
---

# Phase 4 Plan 08: Pré-voo, aprovação e agendamento da rodada pós-CR-01 — Summary

O pré-voo passou em todos os itens conferidos por máquina. A pesquisadora fez os passos manuais
e pausou o Windows Update até 01/12/2026. A rodada de 250 épocas está agendada como disparo único
às **18:30 de 2026-11-17**, com parada às **08:00 de 2026-11-18**. Nenhum treino foi iniciado por
este plano.

## Tarefa 1: pré-voo (commit `8c32bf1`)

Feito entre 11:12 e 11:21 (-03:00). A seção "Pré-voo da rodada pós-CR-01 (2026-11-17)" do
04-MEDICAO.md tem os comandos e as saídas.

| # | Item | Resultado |
| --- | --- | --- |
| 1 | Git | Branch publicada (22 commits locais enviados sem `--force`, depois `0 0`); árvore de código limpa; **HEAD da rodada `03576e10ac6e9499c6f447ec2e77357e73d9efde`** |
| 2 | Suíte | 407 passed, 14 skipped, 0 falhas; teste de artefatos da conversão com `--exigir-execucao`: 6 passed, 0 skips |
| 3 | Disco | fold_0 novo e `execucao-referencia` ausentes; `nnUNetPlans_6GB_2d` existe; equivalência no 04-07-SUMMARY, linhas 106–115; 248 GiB livres |
| 4 | GPU | 982/6144 MiB, 0%; só `dwm.exe` e `explorer.exe` (gráficos WDDM), nenhum processo de computação |
| 5 | Update/reinício | Sem reinício pendente. No pré-voo o Update **não** estava pausado; a pesquisadora pausou antes da aprovação |
| 6 | Energia | Suspender e hibernar em "Nunca" na tomada |
| 7 | Tarefas antigas | Nenhuma |
| 8 | Data | Candidata 2026-11-17; agendador `-Simular` e lançador `--simular` OK |
| 9 | Estimativa | Esperado ≈ 9 h 53 min, fim ≈ 04:23; pior caso ≈ 11 h 21 min, fim ≈ 05:51 |

## Checkpoint: aprovação

- **Resposta da pesquisadora, literal:** `feito`. Ela respondeu depois de fazer os passos manuais
  do checkpoint, incluindo a pausa do Windows Update. A resposta chegou pelo orquestrador, que a
  tratou como aprovação para a noite de 2026-11-17, a única data candidata apresentada.
- **Windows Update:** a pesquisadora confirmou a pausa até 01/12/2026. O registro do sistema mostra
  o mesmo: `PauseUpdatesExpiryTime = 2026-12-01T15:46:34Z` (12:46 local), pausa iniciada em
  `2026-11-17T15:46:43Z`. Não há divergência.
- Itens 5 e 6 relidos às 12:47: sem reinício pendente, suspender e hibernar em CA = 0, na tomada.

## Tarefa 3: agendamento (commit `0e6f9ec`)

Registro feito às 12:47:40 com
`agendar_rodada_nnunet.ps1 -Data 2026-11-17 -Modo inicio`.

| Tarefa | NextRunTime | Ação | Principal |
| --- | --- | --- | --- |
| TCC-nnUNet-rodada | **2026-11-17 18:30** (gatilho `2026-11-17T18:30:00-03:00`) | `bash.exe -l "C:\dev\uvv\tcc\01-ambiente\rodada_noturna_nnunet.sh" inicio` | isabela carone, Interactive, Limited |
| TCC-nnUNet-parar | **2026-11-18 08:00** (gatilho `2026-11-18T08:00:00-03:00`) | `bash.exe -l "C:\dev\uvv\tcc\01-ambiente\rodada_noturna_nnunet.sh" parar` | isabela carone, Interactive, Limited |

As duas tarefas estão em `Ready`, com WakeToRun=True, StopIfGoingOnBatteries=False, limite de 14 h
e StartWhenAvailable=False. No fim do plano, `nvidia-smi` não mostrava nenhum processo de
computação e não havia processo `uv`/`nnUNet`.

## Desvios do plano

**1. Formato da aprovação.** O plano pedia `aprovado AAAA-MM-DD`; a resposta foi `feito`. O
agendamento seguiu por instrução explícita do orquestrador, que repassou a resposta como aprovação
da única data apresentada (2026-11-17). Antes de agendar, a pausa do Update e a energia foram
relidas no sistema. Se a pesquisadora não quiser a rodada nesta noite, basta rodar
`agendar_rodada_nnunet.ps1 -Remover` antes das 18:30.

**2. Estimativa do pior caso corrigida.** O plano dizia que, a 162,8 s/época, a rodada "não
terminaria na primeira noite". A janela tem 13 h 30 min, então o pior caso termina por volta de
05:51. O limite para passar das 08:00 é cerca de 193 s/época.

**3. Contagem da suíte.** `pytest -q` somado ao `-q` do `addopts` suprime a linha de resumo. A
suíte foi rodada de novo sem o `-q` extra para registrar as contagens.

## Lembretes para a noite

- Deixar a sessão logada e bloquear só com Win+L; não sair, não desligar. Deixar o notebook na
  tomada e não usar a máquina entre 18:30 e 08:00.
- De preferência, fechar o VS Code antes das 18:30, para liberar VRAM da área de trabalho.
- O 04-09 começa na manhã de 2026-11-18.

## Self-Check: PASSED

- 04-MEDICAO.md com "Pré-voo da rodada pós-CR-01": FOUND
- Commits 8c32bf1 e 0e6f9ec: FOUND
- TCC-nnUNet-rodada NextRunTime 2026-11-17 18:30 e TCC-nnUNet-parar 2026-11-18 08:00: FOUND
