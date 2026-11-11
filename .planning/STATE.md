---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: executing
stopped_at: "Plano 01-02 completo; Phase 1 executada (checkpoint humano da Task 5 do plano 01-01 em aberto)"
last_updated: "2026-11-11T14:11:04.612Z"
last_activity: 2026-11-11
progress:
  total_phases: 7
  completed_phases: 1
  total_plans: 2
  completed_plans: 2
  percent: 14
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-10)

**Core value:** Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado
**Current focus:** Phase 01 — funda-o-e-reprodutibilidade

## Current Position

Phase: 01 (funda-o-e-reprodutibilidade) — EXECUTING
Plan: 2 of 2
Status: Plans 01-01 e 01-02 executados; pronto para /gsd-verify-work 1
Last activity: 2026-11-11

Progress: [██████████] 100%

## Performance Metrics

**Velocity:**

- Total plans completed: 0
- Average duration: -
- Total execution time: -

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**

- Last 5 plans: -
- Trend: -

*Updated after each plan completion*
| Phase 01 P01 | 30m | 4 tasks | 16 files |
| Phase 01 P02 | ~40 min | 4 tasks | 12 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Init: nnU-Net via framework oficial (nnunetv2), não implementação própria
- Init: treino em GPU local; smoke tests em CPU
- Init: estrutura horizontal — splits congelados (Phase 2) antes de qualquer treino

### Pending Todos

None yet.

### Blockers/Concerns

- [Init] Duplicatas exatas na base (20 grupos) — tratadas na Phase 2 (PREP-03) antes do split
- [RESOLVIDO 2026-11-11] ~~Projeto em pasta OneDrive~~ — o projeto foi movido para `C:\tcc`, fora de qualquer pasta sincronizada. Base copiada com integridade verificada pelo manifesto (zero divergências nos 16.324 arquivos). A cópia antiga em `OneDrive\Desktop\tcc` foi deletada em 2026-11-11, conferida antes (base byte a byte idêntica, árvore limpa, nenhum commit exclusivo). Confirmado por registro que a única raiz de sync é `C:\Users\<usuária>\OneDrive`, logo as raízes de escrita estão fora dela — isso fecha o checkpoint humano da Task 5 do plano 01-01.
- [RESOLVIDO 2026-11-11] ~~Único backup off-machine é o git~~ — backup de três pernas: máquina, GitHub privado e SSD externo via `01-ambiente/backup-ssd.ps1` (verificado contra o manifesto). **Risco residual aceito:** as três cópias ficam no mesmo local físico, então incêndio/roubo não estão cobertos; o GitHub é a única perna fora de casa e não contém a base. Mitigação: a base é redownloadável do Kaggle e o manifesto versionado prova a identidade bit a bit. **Hábito necessário:** `git push` ao fim de cada sessão — commit não enviado é trabalho sem cópia fora da máquina.
- [Init] Sem PatientID nos DICOMs — split por imagem; limitação declarada em todo relatório
- [Phase 1] **GPU de treino: RTX 2060, 6144 MiB (verificado por `nvidia-smi`, driver 610.88, Turing sm_75).** 6 GB de VRAM é restrição dura para as Phases 3 e 4: U-Net 2D em 512×512 exige batch pequeno + AMP, e o nnU-Net autoconfigura a partir da VRAM disponível. O schema YAML da Phase 1 já deve prever `batch_size` e `usar_amp` para a Phase 3 não precisar alterar artefato versionado e citável.
- [Phase 1 — RESOLVIDO] O `.venv` nasceria dentro do repositório (~3,4 GB; a wheel do torch cu130 sozinha tem 1,99 GB). Resolvido por `UV_PROJECT_ENVIRONMENT` → `C:\tcc-venv\venv-tcc` mais a guarda `01-ambiente/guarda_ambiente.sh`, que falha fechado. **Regra permanente:** todo comando `uv` roda como `source 01-ambiente/guarda_ambiente.sh && uv ...` na MESMA invocação de shell — estado de shell não persiste entre chamadas.
- [Phase 1] **Par torch/torchvision é frágil:** só `cu130` oferece par completo para cp312/win (`torch==2.14.1` + `torchvision==0.29.1`). Pinar com `==`, não `>=` — um `uv lock` posterior subiria para 2.15 e quebraria o par. Revalidar a tabela de índices se a fase não for executada em ~2 semanas.

## Quick Tasks Completed

| Date | Slug | What | Commit |
|------|------|------|--------|
| 2026-11-11 | backup-ssd | Backup verificado para SSD versionado em `01-ambiente/backup-ssd.ps1` + estratégia de três pernas e evidência do sync no `AMBIENTE.md` | `a377afb` |

## Deferred Items

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| *(none)* | | | |

## Session Continuity

Last session: 2026-11-11T14:10:59.207Z
Stopped at: Phase 1 context gathered
Resume file: None
