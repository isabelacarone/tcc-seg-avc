---
phase: 1
slug: funda-o-e-reprodutibilidade
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-11-10
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Derived from `01-RESEARCH.md` § Validation Architecture (verified by execution on this machine).

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.2.0 — **new in this phase** (D-17) |
| **Config file** | `pyproject.toml` → `[tool.pytest.ini_options]` (to be created — Wave 0) |
| **Quick run command** | `uv run pytest -q` |
| **Full suite command** | `uv run pytest -q` (same — suite is deliberately small per D-17) |
| **Rootdir** | repository root (where `pyproject.toml` lives) |
| **Import mechanism** | `pythonpath = ["04-experimentos"]`, `testpaths = ["04-experimentos/testes"]` — verified working |
| **Estimated runtime** | < 5 seconds (pure functions + `tmp_path` only) |

**Two distinct verification levels — the plan MUST keep them separate:**

- **Environment verifications** — shell assertions about *this machine*, run once. These must NOT become pytest tests: a test that fails for lack of a GPU is a bad test. They belong in plan verification tasks.
- **pytest unit tests** — assertions about pure functions, runnable on any machine with no GPU and no dataset. This is where D-17 invests.

---

## Sampling Rate

- **After every task commit:** `uv run pytest -q` (< 5 s)
- **After every plan wave:** `uv run pytest -q` **+** the non-GPU environment verifications (`uv sync --frozen`, Python version, `requirements.txt` diff, `git check-ignore`)
- **Before `/gsd-verify-work`:** suite green **+** integrity verification against the real dataset (~50 s) **+** GPU verification (`sm_75`, device name) — the last one only on the RTX 2060 machine
- **Max feedback latency:** 5 seconds (task level); ~60 seconds (phase gate)

---

## Per-Task Verification Map

| Req | Behavior | Test Type | Automated Command | File Exists | Status |
|-----|----------|-----------|-------------------|-------------|--------|
| REPRO-01 | `uv sync` reproduces the environment from the lock | environment | `uv sync --frozen` (must succeed; `--frozen` fails if lock is stale) | ❌ W0 | ⬜ pending |
| REPRO-01 | The lock pins Python 3.12 | environment | `uv run python -c "import sys; assert sys.version_info[:2]==(3,12), sys.version"` | ❌ W0 | ⬜ pending |
| REPRO-01 | `requirements.txt` has not drifted from the lock | environment | `uv export --format requirements-txt --no-hashes --no-emit-project -o - \| diff - requirements.txt` | ❌ W0 | ⬜ pending |
| REPRO-01 | The CUDA index did not contaminate non-torch packages | environment | inspect `uv.lock`: every `download.pytorch.org` entry must be torch/torchvision/`nvidia-*` | ❌ W0 | ⬜ pending |
| REPRO-01 | The GPU build works on the training machine | environment (GPU only) | `uv run python -c "import torch; assert torch.cuda.is_available(); assert 'sm_75' in torch.cuda.get_arch_list()"` | ❌ W0 | ⬜ pending |
| REPRO-01 | `.venv` is NOT inside the OneDrive-synced folder | environment | assert `UV_PROJECT_ENVIRONMENT` is set and `uv run python -c "import sys; print(sys.prefix)"` resolves outside `OneDrive` | ❌ W0 | ⬜ pending |
| REPRO-02 | `sha256_do_arquivo` matches a known reference value | unit | `pytest .../test_integridade.py::test_sha256_de_conteudo_conhecido` | ❌ W0 | ⬜ pending |
| REPRO-02 | Manifest paths use `/`, never `\` | unit (tmp_path) | `...::test_manifesto_usa_separador_posix` | ❌ W0 | ⬜ pending |
| REPRO-02 | Manifest is deterministic: generating twice yields identical bytes | unit (tmp_path) | `...::test_manifesto_e_deterministico` | ❌ W0 | ⬜ pending |
| REPRO-02 | Verifier distinguishes **missing**, **extra** and **divergent** separately | unit (tmp_path) | `...::test_verificador_detecta_faltando` / `_sobrando` / `_divergente` | ❌ W0 | ⬜ pending |
| REPRO-02 | Verifier exits non-zero on divergence | unit | `...::test_verificador_codigo_de_saida` | ❌ W0 | ⬜ pending |
| REPRO-02 | The real manifest matches the real dataset | environment (~50 s) | `uv run python 04-experimentos/integridade/verificar_integridade.py 02-dados/dataset 02-dados/manifesto_integridade.csv` | ❌ W0 | ⬜ pending |
| REPRO-02 | The manifest is committed, not ignored | environment | `git check-ignore -v 02-dados/manifesto_integridade.csv` must exit 1 | ❌ W0 | ⬜ pending |
| REPRO-03 | Valid YAML loads into a validated dataclass | unit | `pytest .../test_configuracao.py::test_carrega_yaml_de_referencia` | ❌ W0 | ⬜ pending |
| REPRO-03 | Invalid value raises an error **including the received value** (D-18) | unit | `...::test_batch_size_invalido_cita_valor` (`pytest.raises(ValueError, match=r"recebido -1")`) | ❌ W0 | ⬜ pending |
| REPRO-03 | CLI override applies with correct type (`true`→bool, `4`→int) | unit | `...::test_override_preserva_tipo` | ❌ W0 | ⬜ pending |
| REPRO-03 | Override of a nonexistent key **fails** (a typo must not create a parameter) | unit | `...::test_override_de_chave_inexistente_falha` | ❌ W0 | ⬜ pending |
| REPRO-03 | Output root missing from all sources → explanatory error | unit (monkeypatch env) | `...::test_raiz_saida_ausente_falha` | ❌ W0 | ⬜ pending |
| REPRO-03 | Output root inside OneDrive is **rejected** (D-12) | unit (monkeypatch `OneDrive`) | `...::test_raiz_saida_dentro_do_onedrive_falha` | ❌ W0 | ⬜ pending |
| REPRO-03 | Precedence CLI > YAML > env var | unit | `...::test_precedencia_da_raiz_de_saida` | ❌ W0 | ⬜ pending |
| REPRO-03 | `fixar_sementes` makes a random sequence reproducible | unit (CPU, no GPU) | `pytest .../test_sementes.py::test_sequencia_reproduzivel` | ❌ W0 | ⬜ pending |
| REPRO-03 | `fixar_sementes` returns a seeded `Generator` | unit | `...::test_devolve_gerador_semeado` | ❌ W0 | ⬜ pending |
| REPRO-03 | Git provenance captures the commit and flags a dirty tree | unit (tmp repo via `git init`) | `pytest .../test_proveniencia.py::test_arvore_suja_detectada` | ❌ W0 | ⬜ pending |
| REPRO-03 | `versoes_pacotes` returns `None` for an absent package without raising | unit | `...::test_pacote_ausente_vira_none` | ❌ W0 | ⬜ pending |
| REPRO-03 | A run's registry produces the 4 artifacts of D-13 | integration (tmp_path, no training) | `pytest .../test_registro.py::test_execucao_grava_quatro_artefatos` | ❌ W0 | ⬜ pending |
| REPRO-03 | Per-epoch metrics append and read back correctly | unit | `...::test_metricas_csv_ida_e_volta` | ❌ W0 | ⬜ pending |
| D-17 | `PerdaCombinada` rejects wrong tensor shapes | unit | `pytest .../test_perdas.py` | ❌ W0 | ⬜ pending |
| D-17 | Dice of a perfect prediction → loss ≈ 0; perfect negative image → ≈ 0 | unit | `.../test_perdas.py::test_dice_predicao_perfeita` | ❌ W0 | ⬜ pending |
| D-17 | `calcular_peso_hemorragia` saturates in [1, 20] | unit | `.../test_perdas.py::test_peso_saturado` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

**Scope note (MUST appear in the plan).** D-17 lists "HU conversion, windowing, metrics, losses" as test targets. **HU conversion and windowing do not exist yet** — they are PREP-01/PREP-02 in Phase 2. This phase can only test **losses** (existing code) plus the modules it creates itself. Deliver the pytest *infrastructure* here plus tests for `perdas.py` and the new modules; HU and windowing tests are born in Phase 2 alongside the code they test. This is not a D-17 violation — it is the only possible ordering. Stating it explicitly prevents phase verification from hunting for tests of nonexistent code.

---

## Wave 0 Requirements

Nothing exists today — there is no test framework in the repository (`STACK.md`: "Nenhum framework").

- [ ] Install the framework: `[dependency-groups] dev = ["pytest==9.2.0"]` + `uv sync`
- [ ] `pyproject.toml` → `[tool.pytest.ini_options]` with `pythonpath` / `testpaths` / `addopts`
- [ ] `04-experimentos/treinamento/__init__.py` — **without this, no test imports anything**
- [ ] `04-experimentos/testes/conftest.py` — shared fixtures: a mini-dataset in `tmp_path` (3 files of known bytes) and a temporary git repo for the provenance tests
- [ ] `04-experimentos/testes/test_perdas.py` — covers D-17 against existing code
- [ ] `04-experimentos/testes/test_integridade.py` — covers REPRO-02
- [ ] `04-experimentos/testes/test_configuracao.py` — covers REPRO-03 (config, overrides, output root)
- [ ] `04-experimentos/testes/test_sementes.py` — covers REPRO-03 (D-15)
- [ ] `04-experimentos/testes/test_proveniencia.py` — covers REPRO-03 (D-13)
- [ ] `04-experimentos/testes/test_registro.py` — covers REPRO-03 (D-13/D-14)
- [ ] Remove `04-experimentos/treinamento/__pycache__/` (stale Python 3.14 bytecode)

**High-value fixture** — known bytes with known hashes avoid hand-computing digests. The nested `Bleeding/OVERLAY/0003.png` path is deliberate: it is the case that catches path-separator normalization bugs.

```python
import hashlib

import pytest


@pytest.fixture
def base_minima(tmp_path):
    """Mini-base determinística: 3 arquivos em 2 subpastas, bytes fixos."""
    arquivos = {
        "Normal/0001.dcm": b"dicom-falso-0001",
        "Normal/0002.png": b"png-falso-0002",
        "Bleeding/OVERLAY/0003.png": b"overlay-falso-0003",
    }
    for relativo, conteudo in arquivos.items():
        destino = tmp_path / relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(conteudo)
    esperado = {
        relativo: hashlib.sha256(conteudo).hexdigest()
        for relativo, conteudo in arquivos.items()
    }
    return tmp_path, esperado
```

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| GPU build actually trains on the RTX 2060 | REPRO-01 | Requires the physical GPU; unavailable in any CI and meaningless on a CPU-only machine | On the training machine, run the `sm_75` + `torch.cuda.is_available()` assertion; record driver and device name in the run registry |
| Output root is genuinely outside OneDrive sync | REPRO-03 / D-12 | Depends on local OneDrive configuration, which no test can inspect portably | Confirm the configured root resolves outside the synced tree and that OneDrive does not list it as a synced folder |

---

## Validation Sign-Off

- [ ] All tasks have an `<automated>` verify or a declared Wave 0 dependency
- [ ] Sampling continuity: no 3 consecutive tasks without automated verification
- [ ] Wave 0 covers all MISSING references (11 items above)
- [ ] No watch-mode flags
- [ ] Feedback latency < 5 s at task level
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
