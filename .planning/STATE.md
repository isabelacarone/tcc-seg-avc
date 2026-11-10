---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: planning
stopped_at: Phase 1 context gathered
last_updated: "2026-11-10T15:00:58.541Z"
last_activity: 2026-11-10 — Projeto inicializado (PROJECT.md, REQUIREMENTS.md, ROADMAP.md)
progress:
  total_phases: 7
  completed_phases: 0
  total_plans: 0
  completed_plans: 0
  percent: 0
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-10)

**Core value:** Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado
**Current focus:** Phase 1 — Fundação e Reprodutibilidade

## Current Position

Phase: 1 of 7 (Fundação e Reprodutibilidade)
Plan: 0 of 2 in current phase
Status: Ready to plan
Last activity: 2026-11-10 — Projeto inicializado (PROJECT.md, REQUIREMENTS.md, ROADMAP.md)

Progress: [░░░░░░░░░░] 0%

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
- [Init] Projeto em pasta OneDrive — checkpoints devem ir para pasta gitignored fora do sync (Phase 1)
- [Init] Sem PatientID nos DICOMs — split por imagem; limitação declarada em todo relatório
- [Phase 1] **GPU de treino: RTX 2060, 6144 MiB (verificado por `nvidia-smi`, driver 610.88, Turing sm_75).** 6 GB de VRAM é restrição dura para as Phases 3 e 4: U-Net 2D em 512×512 exige batch pequeno + AMP, e o nnU-Net autoconfigura a partir da VRAM disponível. O schema YAML da Phase 1 já deve prever `batch_size` e `usar_amp` para a Phase 3 não precisar alterar artefato versionado e citável.
- [Phase 1] **O `.venv` nasceria dentro do OneDrive (~5 GB; a wheel do torch cu130 sozinha tem 1,99 GB).** OneDrive não lê `.gitignore`, então tentaria sincronizar tudo. Resolvido via `UV_PROJECT_ENVIRONMENT` apontando para fora do sync — tarefa própria na Phase 1, junto da raiz de saída.
- [Phase 1] **Par torch/torchvision é frágil:** só `cu130` oferece par completo para cp312/win (`torch==2.14.1` + `torchvision==0.29.1`). Pinar com `==`, não `>=` — um `uv lock` posterior subiria para 2.15 e quebraria o par. Revalidar a tabela de índices se a fase não for executada em ~2 semanas.

## Deferred Items

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| *(none)* | | | |

## Session Continuity

Last session: 2026-11-10T15:00:58.527Z
Stopped at: Phase 1 context gathered
Resume file: .planning/phases/01-funda-o-e-reprodutibilidade/01-CONTEXT.md
