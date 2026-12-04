# Testing Patterns

**Analysis Date:** 2026-12-03 (substitui a análise de 2026-11-10, anterior à suíte)

## Test Framework

**Runner:** pytest 9.2.0, no grupo `dev` do `pyproject.toml`. `addopts = "-q --strict-markers"`:
um marcador não declarado derruba a coleta inteira.

**Marcadores** (declarados em `[tool.pytest.ini_options]`):

| Marcador | O que exige | Sem o recurso |
|---|---|---|
| `smoke` | nada: pipeline treino → inferência em CPU sobre cache sintético (D-46) | nunca pula |
| `base` | a base real em `02-dados/dataset/` (gitignored) | pula |
| `gpu` | `torch.cuda.is_available()` | pula |

**Opção `--exigir-execucao`** (em `conftest.py`): os testes de artefato de uma execução real (U-Net
por `TCC_EXECUCAO_UNET`, nnU-Net por `TCC_EXECUCAO_NNUNET` via `guarda_nnunet.sh`) pulam sem ela. Com
ela, o pulo vira erro, para a suíte não ficar verde sem ter conferido nada.

## Test File Organization

- Uma pasta só: `04-experimentos/testes/`, com um `test_<modulo>.py` por módulo do pipeline (cerca
  de 50 arquivos, cerca de 1.000 testes em dezembro de 2026).
- `conftest.py` concentra as fixtures, todas sobre `tmp_path` e dados sintéticos:
  - `base_minima` e `par_overlay_png_sintetico`;
  - `cache_sintetico` e `cache_sintetico_classificacao`;
  - `cache_sintetico_com_gemeos`, para os pseudo-pacientes da 06.1;
  - `repositorio_git`.
- A base real entra só pelos testes `base` (`raiz_base`, `amostra_deterministica`, semente 42).

## Padrões

- Semente 42 fixa em todo teste estocástico (D-15), repetida no `conftest.py` de propósito.
- Guardas do protocolo são testadas como contrato:
  - teste congelado lido uma vez (registro global de leituras);
  - checkpoint avaliado só no split do treino (D-92);
  - YAMLs v2 diferentes dos v1 só nas três chaves do split;
  - v1 intacto por sha256.
- Comparação bit a bit contra o comportamento anterior quando um módulo ganha parâmetro novo (ex.:
  `grupos=None` no bootstrap).

## Run Commands

```bash
source 01-ambiente/guarda_ambiente.sh && uv run pytest              # suíte completa
source 01-ambiente/guarda_ambiente.sh && uv run pytest -m smoke     # CPU, sem a base
source 01-ambiente/guarda_ambiente.sh && uv run pytest -m "gpu or base"   # máquina com GPU e base

# Artefatos reais do nnU-Net (máquina local)
source 01-ambiente/guarda_nnunet.sh && TCC_EXECUCAO_UNET=<execução da U-Net>     uv run pytest -k "artefatos_treino_nnunet or artefatos_conversao_nnunet" --exigir-execucao
```

## CI

- `.github/workflows/testes.yml`, a cada PR e a cada push na `master`.
- Job `pytest-linux`: runner self-hosted `[self-hosted, linux-wsl]` no Ubuntu do WSL2 do mini PC.
  Roda o smoke e depois a suíte completa, sem GPU e sem a base.
- Job `pytest-windows`: só sob `workflow_dispatch` com `windows: true`, num runner `windows-latest`
  do GitHub. Roda os 5 testes de `test_rodada_noturna.py` que dependem do Agendador do Windows.
- Por que não o Windows do mini PC: o Smart App Control bloqueia binários não assinados do venv
  (`os error 4551`). Detalhes em `01-ambiente/AMBIENTE.md`.
- O que o CI pula (`gpu`, `base`, `--exigir-execucao`) roda na máquina local antes de cada merge.
  Em 02/12/2026: 995 passados, 14 pulados, 0 falhas.

## Coverage

- Não medida. A cobertura é guiada pelos requisitos e pelas decisões de cada plano.
