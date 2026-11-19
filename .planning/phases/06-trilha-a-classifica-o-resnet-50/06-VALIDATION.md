---
phase: 6
slug: trilha-a-classifica-o-resnet-50
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-11-16
---

# Phase 6 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Derivado de `06-RESEARCH.md` §Validation Architecture.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 (`[dependency-groups].dev`), `--strict-markers`, marcador `gpu` declarado |
| **Config file** | `pyproject.toml` → `[tool.pytest.ini_options]`; fixtures em `04-experimentos/testes/conftest.py` |
| **Quick run command** | `uv run pytest 04-experimentos/testes/test_<modulo_tocado>.py -x -q` |
| **Full suite command** | `uv run pytest` |
| **Estimated runtime** | ~5 s (rápido) · suíte completa em ~308 testes |
| **Convenção estabelecida** | Testes são **puros**: só `tmp_path`, sem GPU e sem a base real. Verificação de ambiente vive em tarefa do plano, nunca na suíte |

---

## Sampling Rate

- **After every task commit:** `uv run pytest 04-experimentos/testes/test_<modulo_tocado>.py -x -q`
- **After every plan wave:** `uv run pytest` completo
- **Before `/gsd:verify-work`:** suíte completa verde
- **Max feedback latency:** ~10 s

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 6-01-xx | 01 | 1 | CLS-01 | — | ResNet-50 com 3 canais e cabeça de 2 classes produz logits `(B, 2)` | unit | `uv run pytest 04-experimentos/testes/test_modelo_classificacao.py -x` | ❌ W0 | ⬜ pending |
| 6-01-xx | 01 | 1 | CLS-01 | — | Smoke de treino em CPU: 1 época sobre base sintética mínima conclui e grava checkpoint | integration | `uv run pytest 04-experimentos/testes/test_smoke_cpu_classificacao.py -x` | ❌ W0 | ⬜ pending |
| 6-01-xx | 01 | 1 | D-64 | — | `aplicar_descongelamento` libera exatamente os grupos pedidos e **não** reconstrói o otimizador | unit | `uv run pytest 04-experimentos/testes/test_modelo_classificacao.py -k descongelamento -x` | ❌ W0 | ⬜ pending |
| 6-01-xx | 01 | 1 | D-63 | — | `_construir` desembrulha `Janela \| None` e devolve uma `Janela`, **não** um `dict` (bug latente confirmado na linha 577) | unit | `uv run pytest 04-experimentos/testes/test_configuracao.py -k terceira -x` | parcial | ⬜ pending |
| 6-01-xx | 01 | 1 | D-62 | — | `montar_canais` com `terceira` preenchida devolve `(3, H, W)` **e com `unet-base.yaml` continua `(2, H, W)`** — regressão da Trilha B | unit | `uv run pytest 04-experimentos/testes/test_imagem.py -k canais -x` | parcial | ⬜ pending |
| 6-02-xx | 02 | 2 | CLS-01/02/03 | — | `rotulos_da_tarefa` filtra e rotula as três tarefas; o subtipo **exclui `Normal`** | unit | `uv run pytest 04-experimentos/testes/test_conjunto_dados.py -k tarefa -x` | parcial | ⬜ pending |
| 6-02-xx | 02 | 2 | CLS-02 | — | `n_classes=3`: matriz de confusão com `labels=` fixo mantém a ordem mesmo com classe ausente no lote | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -x` | ❌ W0 | ⬜ pending |
| 6-03-xx | 03 | 3 | CLS-04 | — | sens/esp/AUC com valor analítico conhecido: separador perfeito → AUC 1,0; aleatório → 0,5 | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -k analitico -x` | ❌ W0 | ⬜ pending |
| 6-03-xx | 03 | 3 | CLS-04 | — | IC por bootstrap de proporção conhecida contém o valor verdadeiro; semente fixa reproduz o IC | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -k bootstrap -x` | ❌ W0 | ⬜ pending |
| 6-03-xx | 03 | 3 | D-61 | — | `carregar_split_de_avaliacao(..., "externo")` devolve 200 registros | unit | `uv run pytest 04-experimentos/testes/test_dados.py -k externo -x` | a função existe; o teste pode faltar | ⬜ pending |
| todas | — | — | D-22 | — | Nenhum módulo novo de `treinamento/` importa `avaliacao` — o teste AST se estende sozinho | unit | `uv run pytest 04-experimentos/testes/test_dados.py -k importa -x` | ✅ existe | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `04-experimentos/testes/test_modelo_classificacao.py` — CLS-01 e D-64
- [ ] `04-experimentos/testes/test_metricas_classificacao.py` — CLS-04
- [ ] `04-experimentos/testes/test_smoke_cpu_classificacao.py` — CLS-01 fim a fim em CPU
- [ ] Fixture de cache sintético com **alvo escalar** (estender `conftest.py`; a atual é de máscaras)
- [ ] Promover `scikit-learn` a dependência **direta** em `pyproject.toml` + `uv lock` — hoje ela
      entra por transitividade, e o CLAIM 2024 exige dependência declarada, não herdada
- [ ] **Tarefa de medição, não é teste:** pico de VRAM da ResNet-50 a 512×512 com AMP, varrendo
      `batch_size` ∈ {4, 8, 12, 16}, com o resultado gravado em artefato versionado.
      **Só pode rodar com a GPU livre** — a estimativa de ~5,2 GiB disponíveis e `batch_size` 8
      é cálculo, não medição, porque a GPU estava ocupada com a Phase 4 durante a pesquisa.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Escolha da terceira janela (PENDENTE-06A) | D-62/D-63 | É mudança de protocolo, não implementação: a decisão é da usuária e precisa de citação | Checkpoint bloqueante antes do 06-01. Opção A: *stroke window*, Lev et al. 1999, **WL 32 / WW 8**. Opção B: janela óssea, WL 600 / WW 2000-2800. A janela ampla do protocolo já é a de sangue/subdural — não repetir |
| Plausibilidade clínica dos números das três tarefas | CLS-04 | Sensibilidade alta com especificidade baixa pode ser artefato de desbalanceamento, e isso um teste não julga | No checkpoint da fase, conferir sens/esp/AUC das três tarefas contra a prevalência de cada uma |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
