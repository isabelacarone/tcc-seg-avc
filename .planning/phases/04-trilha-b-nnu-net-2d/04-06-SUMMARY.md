---
phase: 04-trilha-b-nnu-net-2d
plan: 06
subsystem: ambiente/rodada-noturna
tags: [nnunet, agendador-windows, janela-gpu, gap-closure, IN-05]
requires:
  - 01-ambiente/guarda_nnunet.sh (exportações do nnU-Net)
  - comando da rodada do 04-03, Tarefa 2
provides:
  - 01-ambiente/rodada_noturna_nnunet.sh (inicio | retomada | parar, --simular)
  - 01-ambiente/agendar_rodada_nnunet.ps1 (-Data -Modo -Simular -Remover)
  - guarda_nnunet.sh com unset prévio (IN-05)
affects:
  - 04-08 (agenda a rodada real com este script, depois da aprovação)
  - 04-09 (exige as tarefas TCC-nnUNet-* ausentes ao fim)
tech-stack:
  added: []
  patterns:
    - "Regra operacional imposta no código que dispara o treino, não por disciplina"
    - "Hora falsa de teste honrada só em modo simulado (sai com 6 antes de tudo)"
key-files:
  created:
    - 01-ambiente/rodada_noturna_nnunet.sh
    - 01-ambiente/agendar_rodada_nnunet.ps1
    - 04-experimentos/testes/test_rodada_noturna.py
  modified:
    - 01-ambiente/guarda_nnunet.sh
    - 01-ambiente/AMBIENTE.md
decisions:
  - "Janela de GPU 18:30–08:00 (pesquisadora, 2026-11-17) imposta pelo lançador: inicio/retomada fora dela saem com 3"
  - "Agendamento one-shot via Register-ScheduledTask com data ParseExact yyyy-MM-dd, sem StartWhenAvailable e sem sobrescrita"
  - "Parada das 08:00 por taskkill /T /F na árvore do PID Windows do bash do lançador; a retomada custa até 49 épocas (save_every 50)"
metrics:
  duration: "~35 min"
  completed: 2026-11-17
  tasks: 2
  files: 5
---

# Phase 4 Plan 06: Rodada noturna do nnU-Net com janela de GPU imposta — Summary

Lançador bash que só treina entre 18:30 e 08:00, só com o comando do 04-03 via
`guarda_nnunet.sh`, recusa estado de fold incoerente e registra log e PID; parador
que encerra a árvore do treino às 08:00; agendamento one-shot no Agendador do
Windows testado só em modo simulado; IN-05 na guarda; seção no AMBIENTE.md.

## O que foi feito

**Tarefa 1 — lançador/parador e IN-05**
- `rodada_noturna_nnunet.sh {inicio|retomada|parar} [--simular]`. Códigos: 1 uso,
  2 guarda/uv, 3 fora da janela, 4 fold incoerente, 5 rodada viva, 6 hora falsa
  sem `--simular`. Raiz do repositório pelo caminho do script; `10#$HHMM` para
  "0759" não virar octal. O comando é montado em array e impresso por `--simular`
  byte a byte como o do 04-03 (`--c` só na retomada). Nenhuma linha não comentada
  cita find_best_configuration, apply_postprocessing ou predict (D-45).
- Rodada real: log `rodada-<modo>-<ts>.log` em `$TCC_RAIZ_SAIDA/nnunet/rodada-noturna/`
  com data, modo, HEAD, linhas de `git status --porcelain`, comando, `nvidia-smi`,
  saída do treino, código final e última linha `Epoch`; `rodada.winpid` só existe
  durante a rodada. `PYTHONUNBUFFERED=1` para o log não perder o fim se a rodada cair
  (variável de ambiente, os argumentos não mudam).
- Parar: sem PID → "nada a parar"; PID não numérico → recusa sem matar nada; PID vivo
  (`tasklist`) → `taskkill //PID N //T //F`; linha "parada pela janela de GPU às
  HH:MM; …; última época: …" no log mais recente (ou num `rodada-parar-*.log` novo);
  remove o PID.
- IN-05: `unset` das seis exportações na primeira linha de `_guarda_nnunet`.

**Tarefa 2 — agendamento e documentação**
- `agendar_rodada_nnunet.ps1`: `TCC-nnUNet-rodada` às 18:30 da data e
  `TCC-nnUNet-parar` às 08:00 seguinte; ação `bash.exe -l "<script>" <modo>` com
  WorkingDirectory na raiz; bateria permitida, WakeToRun, IgnoreNew, limite 14 h,
  sem StartWhenAvailable; principal Interactive/Limited. Recusa data passada,
  data malformada, modo inválido e tarefa existente. `-Remover` confere ausência.
  Arquivo em ASCII (o PowerShell 5.1 lê .ps1 sem BOM como ANSI).
- AMBIENTE.md: seção "Janela de GPU e rodada noturna do nnU-Net" (regra, comandos de
  simular/agendar/remover, log e PID, parada e custo da retomada, pré-voo, remoção
  depois da rodada).

## Verificação

- `test_rodada_noturna.py`: 17 testes passando (13 do lançador/guarda, 4 do
  agendamento), nenhum skip nesta máquina.
- `TCC_AGORA_HHMM=1200 ... inicio --simular` → código 3; `1830` imprime o comando do 04-03.
- Invocação como o Agendador faria (`bash.exe -l 'C:\...\rodada_noturna_nnunet.sh'
  parar --simular` a partir do PowerShell) resolve a guarda corretamente: o Git Bash
  converte o caminho Windows.
- Suíte completa (`uv run pytest`): 407 passed, 14 skipped, 0 falhas (skips são os testes de artefato real/base, pré-existentes).
- `Get-ScheduledTask -TaskName "TCC-*"` não lista nada: nenhuma tarefa foi registrada.
  A rodada real em `tcc-runs` não foi tocada (testes e verificações manuais usaram
  `tmp_path` e o scratchpad).

## Commits

| Tarefa | Commit | Mensagem |
|---|---|---|
| 1 RED | 5168e62 | test(04-06): exigir janela 18:30-08:00, comando do 04-03 e recusas do lancador noturno |
| 1 IN-05 | c4291a2 | fix(04-06): guarda nnU-Net limpa exportacoes antigas antes de checar (IN-05) |
| 1 GREEN | f20fc0c | feat(04-06): lancador noturno do nnU-Net impoe a janela de GPU 18:30-08:00 |
| 2 RED | 98a426f | test(04-06): exigir agendamento one-shot 18:30/08:00 simulado e recusas |
| 2 GREEN | ab48ad9 | feat(04-06): agendamento one-shot 18:30/08:00 da rodada noturna no Agendador |
| 2 docs | 56ae9f2 | docs(04-06): documentar janela de GPU, agendamento e pre-voo da rodada noturna |

## Deviations from Plan

### Auto-fixed / acréscimos

**1. [Rule 2 - Correção] Validação de formato da hora e do PID**
- A hora (real ou falsa) precisa casar `HHMM` válido, senão código 1; o conteúdo de
  `rodada.winpid` precisa ser numérico, senão o parador recusa sem `taskkill`
  (T-04-26: nunca matar um PID derivado de lixo).

**2. [Rule 2 - Correção] Parada sem log prévio cria `rodada-parar-<ts>.log`**
- O plano manda anexar ao log mais recente; se nenhum existe, a parada ainda fica
  registrada num log próprio.

**3. [Rule 3] Testes usam o Git Bash explicitamente em Windows**
- `shutil.which("bash")` pode achar o bash do WSL em System32; os testes preferem
  `C:\Program Files\Git\bin\bash.exe` e só caem para `which` fora dele.

**4. `-Remover -Simular` e checagem de tarefa existente também no modo simulado**
- Leituras apenas (`Get-ScheduledTask`); o simulado informa o conflito em vez de só
  imprimir o plano.

### Observação de TDD
- No RED da Tarefa 2, `test_agendar_recusa_modo_invalido` passou trivialmente (o
  script ainda não existia, então qualquer chamada saía ≠ 0). Os outros três falharam
  como esperado; depois do GREEN ele exercita o ValidateSet de fato.

## TDD Gate Compliance

RED → GREEN em ambas as tarefas (`test` 5168e62 → `feat` f20fc0c; `test` 98a426f → `feat` ab48ad9).

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície além do `<threat_model>` do plano (T-04-24 a T-04-28 mitigados
como planejado).

## Self-Check: PASSED

Arquivos criados e os seis commits conferidos no repositório.
