---
phase: 01-funda-o-e-reprodutibilidade
verified: 2026-11-11T18:00:00Z
status: passed
score: 4/4 must-haves verified
overrides_applied: 0
---

# Phase 1: Fundação e reprodutibilidade — Relatório de verificação

**Objetivo:** Qualquer experimento futuro roda em ambiente pinado, com sementes e configuração registradas, e a integridade da base é auditável por manifesto commitado.
**Re-verificação:** Não (inicial)

| # | Critério (ROADMAP) | Status | Evidência (executada nesta verificação) |
|---|---|---|---|
| 1 | pyproject.toml + uv.lock fixam Python 3.12 e versões exatas; `uv sync` reproduz | VERIFICADO | `requires-python = "==3.12.*"`, `.python-version`=3.12, todas as dependências com `==`; `uv lock --check` resolve 107 pacotes; `uv sync --frozen --dry-run` = "no changes" (37 pacotes); venv real com Python 3.12.15, torch 2.14.1+cu130, CUDA disponível |
| 2 | Manifesto CSV commitado e script que verifica contra `02-dados/dataset/` | VERIFICADO | `02-dados/manifesto_integridade.csv` com 16324 linhas + cabeçalho, versionado (`git check-ignore` sai 1); `verificar_integridade.py 02-dados/dataset <manifesto>` retornou 0 faltando / 0 sobrando / 0 divergente, "OK", rc=0 |
| 3 | Sementes + config efetiva + commit git + versões + métricas por execução | VERIFICADO | `execucao.py --exigir-arvore-limpa` real criou `C:\tcc-runs\unet-base-20261111-175149` com `ambiente.json`, `configuracao_efetiva.yaml`, `metricas.csv`, `proveniencia_git.json` (commit 17c8e28 completo, árvore limpa, semente_aplicada 42, torch_initial_seed 42) |
| 4 | Checkpoints/saídas pesadas em pasta gitignored fora do OneDrive | VERIFICADO | Raiz de saída vem de `TCC_RAIZ_SAIDA` (sem default silencioso), `C:\tcc-runs` fora da única raiz OneDrive (`C:\Users\isabela carone\OneDrive`, por evidência de registro); `.gitignore` cobre `saidas/`, `runs/`, `*.pt/*.pth/*.ckpt`, `.venv*/`; venv em `C:\tcc-venv` |

**Pontuação:** 4/4

## Correções da revisão de código
`uv run pytest` com as variáveis indicadas: **58 passed** (17,85 s). Os commits `deaf1ca`..`17c8e28` (CR-01..CR-04, WR-01..WR-11) estão no histórico. A prova comportamental de CR-01 (git derivado do módulo, não do cwd) e CR-04 (semente comprovada) aparece no `proveniencia_git.json` gerado. Sem marcadores TBD/FIXME/XXX no código da fase (a única ocorrência é uma docstring sobre `\uXXXX`).

## Checkpoint humano (Task 5 do 01-01)
Aceito como satisfeito. A evidência de registro (HKCU OneDrive Accounts) é melhor do que a heurística de caminho, e eu a reproduzi só indiretamente: confirmei que `C:\tcc` e `C:\tcc-runs` estão fora de `...\OneDrive`; não reli a chave do registro. Não discordo. Observação: se a conta Business1 passar a ter UserFolder, a premissa deve ser reavaliada.

## Requisitos
| ID | Status | Evidência |
|---|---|---|
| REPRO-01 | SATISFEITO | pyproject.toml/uv.lock pinados, ambiente documentado em `01-ambiente/AMBIENTE.md`. Nota de redação: REQUIREMENTS.md fala em "requirements.txt"; o contrato efetivo é pyproject+uv.lock (critério 1 do ROADMAP) e `requirements.txt` existe exportado do lock. |
| REPRO-02 | SATISFEITO | manifesto + verificador executado com sucesso |
| REPRO-03 | SATISFEITO | execucao.py + quatro artefatos por execução |

Sem requisitos órfãos: os três IDs mapeados à Fase 1 aparecem nos planos.

## Avisos não bloqueantes
- O laço de treino e o preenchimento de `metricas.csv` são da Fase 3 (declarado no código); nesta fase o arquivo só é criado com cabeçalho, o que atende "grava por execução" no nível de infraestrutura.
- `verificar_integridade.py` exige argumentos posicionais (sem default); documentado, não é falha.
- Dois itens residuais de sessão (backup em `D:\backup-tcc` e push ao GitHub) não foram verificados por mim; não afetam os critérios.

## Itens para verificação humana
Nenhum pendente.

_Verificado: 2026-11-11 — Verifier: Claude (gsd-verifier)_
