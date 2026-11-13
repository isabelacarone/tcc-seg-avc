---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 01
subsystem: infraestrutura-de-teste
tags: [pytest, fixtures, wave-0, smoke-test]
requires: []
provides:
  - "marcadores pytest `smoke`, `gpu` e `cache`"
  - "fixture `cache_sintetico` (dataclass `CacheSintetico`)"
  - "fixture `flags_torch_restaurados`"
affects: [03-02, 03-03, 03-04, 03-05, 03-06, 03-07]
tech-stack:
  added: []
  patterns: ["fixture sintética com resposta certa calculada", "layout composto por raiz_do_cache"]
key-files:
  created:
    - 04-experimentos/testes/test_fixtures_wave0.py (ampliado)
  modified:
    - pyproject.toml
    - 04-experimentos/testes/conftest.py
decisions:
  - "A fixture compõe o caminho do cache chamando `materializar.raiz_do_cache`, em vez de montar `preproc/<versao>` à mão — se o layout mudar, a fixture muda junto"
  - "Dos 8 pares, 1 é `Ischemia` com `alvo_trilha_b=true` (em vez de 4 Bleeding + 4 Normal): sem essa linha o teste da armadilha da D-35 no 03-03 passaria vazio"
metrics:
  duration: ~25min
  completed: 2026-11-13
---

# Phase 03 Plan 01: Infraestrutura de teste da Wave 0 — Summary

Marcadores `smoke`/`gpu`/`cache` declarados sob `--strict-markers` e fixture `cache_sintetico`
entregando um cache materializado falso de 8 pares 64×64 no layout real da CLI, exercitada por
cinco testes que podem falhar.

## O que foi feito

| Tarefa | O quê | Commit |
|---|---|---|
| 1 | Três marcadores em `[tool.pytest.ini_options].markers` | `3b56aa1` |
| 2 | `CacheSintetico` + fixtures `cache_sintetico` e `flags_torch_restaurados` | `aee026e` |
| 3 | Cinco testes consumindo a fixture em `test_fixtures_wave0.py` | `3cd036c` |

### Conteúdo da fixture

- 8 pares 64×64 (`64 % 2**5 == 0`, então a U-Net de 5 níveis do protocolo roda sem ramificação
  de código — é isso que faz o smoke test do 03-07 provar a arquitetura real).
- 4 imagens com lesão (3 `Bleeding` + 1 `Ischemia`) e 4 `Normal`, retângulos de lados "feios"
  (17×23, 13×19, 19×17, 17×19), `hu` em `int16` e `mascara` em `uint8` ∈ {0,1}.
- `split_interno.csv` com as 19 colunas reais de `RegistroSplit`, na mesma ordem, gravado com
  `newline=""` + `lineterminator="\n"`; `treino` e `validacao` têm ambos `Bleeding` e `Normal`.
- `spacing_efetivo_*` em 0,43 × 0,47 — 1 px ≠ 1 mm² é contrato (D-27).
- `esperado` inteiramente calculado da geometria gravada; nenhum número literal.

`flags_torch_restaurados` salva e restaura `are_deterministic_algorithms_enabled`,
`cudnn.deterministic` e `cudnn.benchmark` — mora no `conftest.py` porque 03-06 e 03-07 são planos
diferentes e ambos chamam código de inferência no processo do pytest.

## Verificação

- `uv run pytest --markers` lista `smoke`, `gpu` e `cache`.
- `uv run pytest --collect-only -q`: coleta intacta.
- `uv run pytest -k fixtures_wave0`: 7 passam.
- `uv run pytest -m "not gpu and not cache"`: 189 passam.
- `uv run pytest` (suíte completa): **189 passam**, 0 falhas (eram 184 antes do plano).

## Desvios do plano

**1. [Rule 3 — contradição interna do plano] Composição dos 8 pares**

- **Encontrado em:** Tarefa 2.
- **Questão:** o plano pedia "4 `Bleeding` e 4 `Normal`" **e**, duas linhas abaixo, "pelo menos
  uma linha de classe `Ischemia` com `alvo_trilha_b=true`". As duas exigências não cabem em 8
  pares ao mesmo tempo.
- **Resolução:** 3 `Bleeding` + 1 `Ischemia` (todas com lesão) + 4 `Normal`. A exigência da
  `Ischemia` prevaleceu porque é dela que depende o teste da armadilha da D-35 no 03-03
  (`alvo_trilha_b` vs. `classe == "Bleeding"`); a contagem 4/4 era descritiva. O conjunto
  "com lesão / sem lesão" continua 4/4.
- **Arquivo:** `04-experimentos/testes/conftest.py` — commit `aee026e`.

Nenhum outro desvio. Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`).

## Known Stubs

Nenhum.

## TDD Gate Compliance

As tarefas 2 e 3 estão marcadas `tdd="true"`, mas o próprio plano fixa a ordem inversa do ciclo
RED→GREEN (a Tarefa 2 cria a fixture e seu `<done>` diz explicitamente "a verificação de que ela
funciona é a Tarefa 3"). Os commits refletem essa ordem: `feat` (`aee026e`) antes de `test`
(`3cd036c`). O efeito prático é preservado — a fixture não fica sem consumidor no fim do plano —
mas não houve um RED observado antes da implementação.

## Self-Check: PASSED

- `pyproject.toml` — FOUND
- `04-experimentos/testes/conftest.py` — FOUND (`def cache_sintetico`, `def flags_torch_restaurados`)
- `04-experimentos/testes/test_fixtures_wave0.py` — FOUND
- Commits `3b56aa1`, `aee026e`, `3cd036c` — FOUND
