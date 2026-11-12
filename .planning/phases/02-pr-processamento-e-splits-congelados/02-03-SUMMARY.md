---
phase: 02-pr-processamento-e-splits-congelados
plan: 03
subsystem: preprocessing
tags: [skimage, resize, spacing, mascara, overlay, dice, numpy, pillow]

requires:
  - phase: 02-02
    provides: "HU_MINIMO e a conversão DICOM→HU em treinamento/imagem.py"
  - phase: 02-01
    provides: "fixtures par_overlay_png_sintetico, raiz_base e o marcador `base`"
provides:
  - "treinamento/geometria.py — escala isotrópica para 512 + pad centralizado (D-27)"
  - "spacing efetivo por eixo e região válida (linhas_validas/colunas_validas) para a Phase 5"
  - "treinamento/mascaras.py — derivação OVERLAY−PNG (D-25) e medidas de área (px, mm², fração)"
  - "prova de Dice 1,0 contra as MASKS dos autores em 63 pares anotados"
affects: [02-04, 02-05, 02-06, phase-04-treinamento, phase-05-avaliacao]

tech-stack:
  added: []
  patterns:
    - "Assinatura conjunta imagem+máscara: shape e fator calculados uma única vez"
    - "Constante explícita como guarda de regressão (LIMIAR_DIFERENCA) em vez de `!= 0`"
    - "Caminho dedicado para o grupo sem OVERLAY, em vez de try/except"

key-files:
  created:
    - 04-experimentos/treinamento/geometria.py
    - 04-experimentos/treinamento/mascaras.py
    - 04-experimentos/testes/test_geometria.py
    - 04-experimentos/testes/test_mascaras.py
  modified:
    - 04-experimentos/testes/test_base_real.py

key-decisions:
  - "spacing efetivo entregue nas duas formas (função pura `spacing_efetivo` e dois campos de `ResultadoGeometria`), com uma única implementação — a dataclass chama a função"
  - "`redimensionar_par` recebe `spacing_linha`/`spacing_coluna` como parâmetros opcionais (padrão 1.0): sem eles os campos de spacing efetivo da dataclass seriam incalculáveis; a assinatura posicional fixada pelo plano foi preservada"
  - "Imagem já em 512×512 (96,3% da base) passa sem nenhuma chamada a `resize` — reamostrar por simetria introduziria erro numérico desnecessário"
  - "O teste de Dice também verifica as 137 MASKS vazias: a derivação não pode inventar lesão onde os autores não anotaram"

patterns-established:
  - "Não existe função pública que redimensione a máscara isoladamente, e isso é afirmado na docstring como proibição"
  - "Falha fechada com ValueError citando os valores recebidos (D-18), inclusive na conferência Rows/Columns contra o shape do pixel data"

requirements-completed: [PREP-04]

duration: 38min
completed: 2026-11-12
---

# Phase 02 Plano 03: Geometria e derivação de máscaras — Summary

**Reamostragem isotrópica para 512×512 com a extensão física em milímetros preservada por construção, e máscara derivada de OVERLAY−PNG provada contra a referência independente dos autores com Dice 1,0 em 63 pares.**

## Performance

- **Duration:** ~38 min
- **Tasks:** 3/3
- **Files modified:** 5 (4 criados, 1 estendido)
- **Suíte:** 126 testes passando (eram 91) — 122 fora do marcador `base`, 4 com a base real

## Accomplishments

### Task 1 — `geometria.py` (commit `11c820d`)

- `calcular_shape_alvo` põe o **maior lado exatamente em 512** (não pelo arredondamento do produto, que erraria 1 px em alguns tamanhos) e devolve o fator junto.
- `redimensionar_par` reamostra imagem e máscara com **o mesmo shape e o mesmo fator, calculados uma vez só**. Imagem: `order=1`, `anti_aliasing=True`, `preserve_range=True`, `cval=HU_MINIMO`. Máscara: `order=0`, `anti_aliasing=False`, binarizada com `> 0`.
- Pad centralizado em `HU_MINIMO` (imagem) e `0` (máscara).
- `ResultadoGeometria` carrega `fator`, `linhas_validas`, `colunas_validas`, `spacing_efetivo_linha`, `spacing_efetivo_coluna`.
- Shapes não-quadrados efetivamente exercitados nos testes: **(574, 512), (512, 759), (512, 565), (788, 512)**, mais o caso (512, 512). A identidade `spacing_efetivo × 512 == spacing_original × max(linhas, colunas)` é verificada em `rel=1e-6` nos cinco.

### Task 2 — `mascaras.py` (commit `1539bbf`)

- `derivar_mascara`: diferença por canal em `int16`, alfa descartado, limiar 32 como guarda de regressão. Invariância do limiar provada em 1, 16, 32 e 63.
- `mascara_vazia(linhas, colunas)` é o caminho explícito do grupo `Normal` (export além dos três listados no plano, necessário para cumprir "nunca depender de try/except").
- Shapes divergentes levantam `ValueError` citando os dois shapes completos; comparação por `.shape`, nunca por `Image.size`.
- Overlay idêntico ao PNG devolve máscara vazia sem exceção — é o insumo de D-26 para o plano 02-04.
- `medir_area` devolve `(px, mm², fração)` sobre a máscara nativa.

### Task 3 — prova contra referência externa (commit `0fb6bbe`)

- `test_dice_referencia_da_mascara_derivada_contra_as_masks`, marcado `base`, percorre as **200 MASKS da External_Test**: **63 anotadas** com Dice **exatamente 1,0** e **137 vazias** onde a derivação também não encontra nada.
- Assevera o mínimo de 63 pares comparados, para o teste não poder passar sobre zero imagens.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Bloqueio] `redimensionar_par` precisava do spacing para preencher a própria dataclass**

- **Found during:** Task 1
- **Issue:** a assinatura fixada pelo plano (`hu, mascara, linhas, colunas`) não recebe `PixelSpacing`, mas `ResultadoGeometria` exige `spacing_efetivo_linha`/`spacing_efetivo_coluna`.
- **Fix:** acrescentados `spacing_linha: float = 1.0` e `spacing_coluna: float = 1.0` como parâmetros opcionais **depois** dos posicionais. A assinatura fixada continua válida; quem não passa spacing recebe o fator puro (`1/fator`), que é a própria razão de escala.
- **Files modified:** `04-experimentos/treinamento/geometria.py`
- **Commit:** `11c820d`

**2. [Rule 1 - Bug] O nome do teste não era alcançável por `-k dice_referencia`**

- **Found during:** Task 3
- **Issue:** o plano exige busca por `-k dice_referencia`; o nome inicial (`test_dice_da_mascara_derivada_contra_a_referencia`) não contém essa substring, e `-m base -k dice_referencia` desselecionava os 126 testes. O teste teria ficado verde vazio no comando de verificação.
- **Fix:** renomeado para `test_dice_referencia_da_mascara_derivada_contra_as_masks`.
- **Commit:** `0fb6bbe`

### Adições além do especificado

- `mascara_vazia` em `mascaras.py` (export extra, exigido pela regra do grupo `Normal`).
- Em `geometria.py`, conferência cruzada `hu.shape == (Rows, Columns)` com `ValueError` — metadado e pixel data discordando não pode seguir em silêncio para o cache (Rule 2).

## Verification

- `uv run pytest -m "not base"` → **122 passed, 4 deselected**
- `uv run pytest -m base -k dice_referencia` → **1 passed** (Dice 1,0 em 63 pares)
- `uv run pytest` → **126 passed**
- `grep -c "def redimensionar_mascara" geometria.py` → **0**
- Nenhum `try:` em `mascaras.py`.

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova fora do `<threat_model>` do plano. T-02-10 a T-02-14 estão todas cobertas por teste.

## Self-Check: PASSED

- `04-experimentos/treinamento/geometria.py` — FOUND
- `04-experimentos/treinamento/mascaras.py` — FOUND
- `04-experimentos/testes/test_geometria.py` — FOUND
- `04-experimentos/testes/test_mascaras.py` — FOUND
- Commits `11c820d`, `1539bbf`, `0fb6bbe` — FOUND

## Para o próximo plano (02-04)

- A travessia da base que materializa o índice deve usar `mascara_vazia` no grupo `Normal` e `derivar_mascara` nos demais, e gravar `area_px`, `area_mm2` e `area_fracao` **nativas**, mais `linhas_validas`, `colunas_validas`, `spacing_efetivo_linha` e `spacing_efetivo_coluna`.
- `derivar_mascara` devolvendo máscara vazia num grupo com rótulo positivo é o sinal de D-26 — vai para `exclusoes.csv` com motivo, não para uma exceção.
