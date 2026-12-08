---
phase: 07-analises-exploratorias
plan: 01
subsystem: analises-exploratorias
tags: [pre-registro, posicao-da-lesao, guarda-d97, numpy, scipy, pytest]

requires:
  - phase: 06.1-protocolo-v2-split-agrupado-por-pseudo-paciente
    provides: split v2 com pseudo-paciente, `mapa_pseudo_pacientes`, `carregar_split` que recusa o teste
provides:
  - "DEFINICAO-POSICAO.md aprovado e commitado sozinho antes de qualquer código ou número (D-96)"
  - "analises/posicao_lesao.py: coordenadas normalizadas, categoria, centroide e células do mapa (R1 a R7)"
  - "analises/leitura_treino_validacao.py: única porta do pacote para o split v2, só treino e validação (D-97)"
  - "guarda D-97 em teste (AST + comportamental) e teste que confere as constantes contra o pré-registro"
affects: [07-02, 07-03, 07-04, 07-05]

tech-stack:
  added: []
  patterns:
    - "pré-registro commitado antes do código, com constantes conferidas por teste contra o bloco de parâmetros"
    - "comparação da faixa central em aritmética inteira (d2 = 2j + 1 - 2*c0 - colunas_validas), sem ruído de ponto flutuante"
    - "pacote analises/ sem torch: LADO_ALVO redeclarado, teste confere a igualdade com treinamento.geometria"

key-files:
  created:
    - 04-experimentos/analises/DEFINICAO-POSICAO.md
    - 04-experimentos/analises/__init__.py
    - 04-experimentos/analises/posicao_lesao.py
    - 04-experimentos/analises/leitura_treino_validacao.py
    - 04-experimentos/testes/test_analises_posicao.py
    - 04-experimentos/testes/test_analises_guarda_teste.py
  modified: []

key-decisions:
  - "A faixa central é comparada em inteiros: com a faixa de 20% um centro de pixel nunca cai exatamente em |x| = 0,10, então o teste de borda usa o último pixel dentro e o primeiro fora"
  - "Pacote analises/ não importa treinamento.geometria nem torch; LADO_ALVO é redeclarado (512) e conferido por teste"
  - "A recusa de split fora de treino/validação acontece antes de abrir arquivo, e a leitura usa só carregar_split"

patterns-established:
  - "Guarda D-97: AST sobre analises/*.py (imports proibidos, ler_registros, literais de teste/externo fora de docstring) mais teste comportamental com split sintético contendo teste e externo"

requirements-completed: []  # EXP-01 e EXP-02 só fecham com as análises executadas (07-02 a 07-05); este plano entrega a base

duration: sessão única (retomada na Task 3)
completed: 2026-12-08
---

# Phase 7 Plan 01: Pré-registro da posição e guarda do teste Summary

**Pré-registro da definição de posição (centro da área válida, faixa central de 20%, bilateral por pixel além da faixa) commitado sozinho em 89338ec, seguido das funções puras de posição e da leitura de treino+validação v2 que não tem caminho para o teste.**

## Performance

- **Duration:** sessão única; Tasks 1 e 2 em sessão anterior, Task 3 retomada em 2026-12-08
- **Completed:** 2026-12-08
- **Tasks:** 3 (Task 2 foi o checkpoint de aprovação da pesquisadora)
- **Files modified:** 6 arquivos criados, nenhum existente alterado

## Accomplishments

- `DEFINICAO-POSICAO.md` aprovado pela pesquisadora em 2026-12-08 e commitado sozinho: fixa R1 a R8, a estatística (D-100) e as tabelas TD1 a TD5, TB1 e TA1 antes de qualquer número.
- `posicao_lesao.py` classifica máscaras exatamente como o pré-registro manda, inclusive pad assimétrico, e falha fechada para pixel no pad, máscara 3D e shape diferente de 512x512.
- `leitura_treino_validacao.py` entrega `ImagemDescritiva` (registro, pseudo-paciente, classe do grupo) lendo só por `carregar_split`, e recusa qualquer outro split antes de abrir arquivo.
- A guarda D-97 falha se um módulo de `analises/` importar o teste, a GPU ou o registro, usar `ler_registros` ou tiver o literal de teste/externo fora de docstring; um teste da própria guarda prova que ela enxerga a violação.

## Evidência do pré-registro (D-96)

| Item | Valor |
|------|-------|
| Commit do pré-registro | `89338ec` (`docs(07-01): pré-registrar a definição de posição e as tabelas exploratórias antes de calcular`), só esse arquivo |
| sha256 de `DEFINICAO-POSICAO.md` | `1520ac1f5bdeb281118e36e81c7d2a7391f739363a011dd6cc1d2cff0160ead5` |
| Ordem | `git merge-base --is-ancestor 89338ec <último commit de posicao_lesao.py>` sai 0 |
| Resultados | não existe `04-experimentos/analises/resultados/` |

O arquivo não foi editado depois do commit.

## Task Commits

1. **Task 1: Redigir o pré-registro** e **Task 2: aprovação e commit sozinho** - `89338ec` (docs)
2. **Task 3, módulos** - `c2732b4` (feat): `__init__.py`, `posicao_lesao.py`, `leitura_treino_validacao.py`
3. **Task 3, testes** - `764d0eb` (test): `test_analises_posicao.py` (31 testes) e `test_analises_guarda_teste.py` (13 testes)
4. **Task 3, ajuste de docstring** - `dd4e267` (refactor): ver desvios

**Plan metadata:** commit `docs(07-01)` seguinte a este arquivo.

## Files Created/Modified

- `04-experimentos/analises/DEFINICAO-POSICAO.md` - pré-registro (não editar: invalidaria o pré-registro)
- `04-experimentos/analises/__init__.py` - docstring do pacote (parte descritiva, só treino e validação)
- `04-experimentos/analises/posicao_lesao.py` - `coordenadas_normalizadas`, `categoria_de_posicao`, `centroide_normalizado`, `celulas_do_mapa`, constantes do pré-registro
- `04-experimentos/analises/leitura_treino_validacao.py` - `carregar_treino_validacao`, `ImagemDescritiva`, `SPLITS_DESCRITIVOS`
- `04-experimentos/testes/test_analises_posicao.py` - 31 testes (oráculo exato com `Fraction`)
- `04-experimentos/testes/test_analises_guarda_teste.py` - 13 testes (AST, comportamental, sem torch)

## Verificações de aceite

- Testes dos dois arquivos novos: 44 passed (31 + 13), mínimo exigido 15.
- `'torch' in sys.modules` após importar os dois módulos: `False`.
- `grep -c carregar_split` na leitura: 3; `grep -c ler_registros`: 0; `grep -c "from treinamento.geometria|import treinamento.geometria"` em `posicao_lesao.py`: 0.
- Branch: `feature/fase-07-analises-exploratorias`; remoto da branch inexistente, `HEAD...origin/master` sem commits atrás antes de cada commit.
- Suíte completa (`uv run pytest -q`, uma vez ao final, depois do `dd4e267`): exit 0, 1040 passed, 14 skipped (base real ausente ou GPU), 0 failed, 1054 coletados.

## Decisions Made

- Comparação da faixa em inteiros. `x = d2 / (2 * colunas_validas)` com `d2` inteiro dá a mesma regra de R1 e R2 sem arredondamento de ponto flutuante. Um oráculo independente com `Fraction` nos testes confirma a equivalência, e um teste aleatório (semente 42) confere `categoria_de_posicao` contra as coordenadas normalizadas.
- `LADO_ALVO` redeclarado em `posicao_lesao.py`, pelo motivo do plano: importar `treinamento.geometria` traz torch e um import circular num processo novo.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Teste de LADO_ALVO falhava isolado por import circular**
- **Found during:** Task 3, primeira execução dos testes
- **Issue:** `from treinamento import geometria` como primeiro import do processo dá `ImportError` (HU_MAXIMO), a mesma armadilha que o plano descreve para `analises/`. Na suíte completa passaria por ordem de importação, o que esconderia a fragilidade.
- **Fix:** o teste importa `treinamento.configuracao` antes de `geometria`, com comentário dizendo por quê.
- **Files modified:** `04-experimentos/testes/test_analises_posicao.py`
- **Commit:** `764d0eb` (corrigido antes de commitar)

**2. [Rule 3 - Acceptance] Nome `ler_registros` na docstring do módulo de leitura**
- **Found during:** verificação dos acceptance_criteria, depois do commit `c2732b4`
- **Issue:** o critério exige `grep -c "ler_registros"` igual a 0 e a docstring citava o nome em prosa.
- **Fix:** docstring reescrita sem o nome ("leitura genérica do mesmo módulo"). Sem mudança de comportamento.
- **Files modified:** `04-experimentos/analises/leitura_treino_validacao.py`
- **Commit:** `dd4e267`

### Observação sobre o teste de borda

O plano pede um caso "pixel exatamente na borda `|x| = 0,10` (central)". Com a faixa de 20%, um centro de pixel nunca cai exatamente em `|x| = 0,10`: `d2` tem a paridade de `1 - colunas_validas`, e `|d2| = 0,2 * colunas_validas` exigiria a paridade oposta (a prova está na docstring do módulo). O teste cobre a borda pelo último pixel dentro (central) e o primeiro fora (vira o lado), em quatro larguras (512, 300, 301, 256) e nos dois lados. A regra `<=` do pré-registro não muda.

Fora isso, o plano foi executado como escrito. A guarda comportamental ainda cobre três casos além do pedido: lista de splits vazia, mistura de split permitido com proibido e imagem sem pseudo-paciente (falha fechada).

## Auth gates

Nenhum.

## Known Stubs

Nenhum. Os módulos são funções puras sem dado simulado.

## Threat Flags

Nenhum. Nada novo em fronteira de confiança: os módulos não têm rede, não leem o teste e não escrevem arquivos. Mitigações T-07-01 a T-07-04 aplicadas: pré-registro anterior ao código (aceite por `merge-base --is-ancestor`), teste das constantes contra o bloco de parâmetros, guarda D-97 e `analises/` sem torch.

## Next Phase Readiness

O 07-02 pode usar `carregar_treino_validacao` e as funções de posição. Lembrete para as próximas ondas: `analises/` não pode importar `registro_leituras`, `avaliar*` nem `treinamento.geometria`; a leitura do teste v2 (07-04, 07-05) fica em `avaliacao/` e só depois do 06.1-16.

## Self-Check: PASSED

Arquivos criados presentes, quatro commits encontrados no git log e sha256 do pré-registro igual ao registrado.
