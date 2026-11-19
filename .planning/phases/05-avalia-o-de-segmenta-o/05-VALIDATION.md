---
phase: 5
slug: avalia-o-de-segmenta-o
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-11-16
---

# Phase 5 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Derivado de `05-RESEARCH.md` §Validation Architecture.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 (`[dependency-groups].dev`), `--strict-markers` |
| **Config file** | `pyproject.toml` → `[tool.pytest.ini_options]`, `testpaths = ["04-experimentos/testes"]` |
| **Quick run command** | `uv run pytest 04-experimentos/testes/test_distancias.py 04-experimentos/testes/test_bootstrap.py -x -q` |
| **Full suite command** | `uv run pytest` |
| **Estimated runtime** | ~5 s (quick) · suíte completa em 308 testes, 0 falhas na última medição |

---

## Sampling Rate

- **After every task commit:** o arquivo de teste da tarefa, com `-x -q`
- **After every plan wave:** `uv run pytest` completo — o CLAUDE.md proíbe mergear código não testado
- **Before `/gsd:verify-work`:** suíte completa verde **e maior do que antes** — nenhuma métrica
  nova entra sem teste com resultado analítico
- **Max feedback latency:** ~10 s

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 5-01-xx | 01 | 1 | SEG-04b | — | O teste congelado é lido só por `dados_avaliacao`; a 2ª execução é barrada por `exigir_predicoes_ausentes` | unit + AST | `uv run pytest 04-experimentos/testes/test_inferir_teste.py 04-experimentos/testes/test_dados.py -q` | ❌ W0 (o AST já existe) | ⬜ pending |
| 5-02-xx | 02 | 1 | AVAL-03 | — | HD95/ASSD corretos nos casos analíticos; convenção de agregação provada por bordas assimétricas | unit | `uv run pytest 04-experimentos/testes/test_distancias.py -q` | ❌ W0 | ⬜ pending |
| 5-02-xx | 02 | 1 | AVAL-03 | — | Caso degenerado levanta `ValueError` (D-65 + D-18, falha fechada) | unit | `uv run pytest 04-experimentos/testes/test_distancias.py -q` | ❌ W0 | ⬜ pending |
| 5-02-xx | 02 | 1 | AVAL-04 | — | Bootstrap: diferença constante → IC de largura 0; n=1; determinismo pela semente; antissimetria; pareado ≠ independente | unit | `uv run pytest 04-experimentos/testes/test_bootstrap.py -q` | ❌ W0 | ⬜ pending |
| 5-01/02 | — | 1 | AVAL-01, AVAL-02 | — | Dice, FP e erro de área vêm de `metricas.py` **sem reimplementação** | unit | `uv run pytest 04-experimentos/testes/test_metricas.py -q` | ✅ existe | ⬜ pending |
| 5-03-xx | 03 | 2 | AVAL-04 | — | Alinhamento dos pares por `(grupo, id)`, nunca por ordem de diretório | unit | `uv run pytest 04-experimentos/testes/test_avaliar.py -q` | ❌ W0 | ⬜ pending |
| 5-03-xx | 03 | 2 | AVAL-05 | — | As três declarações obrigatórias estão no relatório (N efetivo das distâncias; limite de interpretação do IC da diferença; bootstrap por imagem subestima a largura do IC por ausência de PatientID) | manual | revisão humana no checkpoint da fase | — | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `04-experimentos/testes/test_distancias.py` — AVAL-03 (HD95/ASSD)
- [ ] `04-experimentos/testes/test_bootstrap.py` — AVAL-04 (bootstrap percentil e pareado)
- [ ] `04-experimentos/testes/test_inferir_teste.py` — SEG-04b e a garantia de execução única
- [ ] `04-experimentos/testes/test_avaliar.py` — alinhamento e serialização dos resultados
- [ ] Fixture em `conftest.py`: par de máscaras sintéticas com **bordas de tamanhos diferentes**
      — é o único caso que distingue as duas convenções de agregação de HD95/ASSD, e sem ele a
      escolha de convenção fica indistinguível de um bug
- [ ] Instalação de framework: **nenhuma**. pytest já está no grupo `dev`.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| As três declarações obrigatórias constam do relatório consolidado | AVAL-05 | É texto científico: um teste pode achar a string, mas não julgar se a limitação foi declarada com honestidade | No checkpoint da fase, ler o relatório e confirmar: (1) o N efetivo ao lado de **toda** métrica de distância; (2) o limite de interpretação do IC da diferença (um split, sem PatientID); (3) que o bootstrap por imagem subestima a largura do IC |
| O número do nnU-Net está na faixa do da U-Net | — | Sanidade, nunca resultado (P5 do 04-VALIDATION) | Comparar com o Dice 0,8487 de `unet-base-20261115-202130`. A pergunta é "está na faixa?", não "qual ganhou?" |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
