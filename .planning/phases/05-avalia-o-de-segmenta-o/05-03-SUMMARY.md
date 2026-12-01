---
phase: 05-avalia-o-de-segmenta-o
plan: 03
subsystem: avaliacao-metricas-relatorio
tags: [avaliacao, aval-01, aval-02, aval-05, teste-congelado, bootstrap, d-65, d-66, d-68, d-69, d-70, tdd]
requires:
  - "05-01: 994 + 994 máscaras do teste congelado em predicoes/teste/ dos dois modelos, pareadas por (grupo, id)"
  - "05-02: avaliacao/distancias.py (HD95/ASSD, agregar_distancias com N) e avaliacao/bootstrap.py (ic_percentil, ic_percentil_pareado, ic_de_razao, ic_de_metrica)"
  - "treinamento/metricas.py: dice_binario, dice_agregado, taxa_falso_positivo, erro_de_area_mm2 (consumidas, não reescritas)"
  - "avaliacao/dados_avaliacao.py: carregar_split_de_avaliacao, único caminho ao split congelado (D-22)"
provides:
  - "avaliacao/avaliar.py: CLI que lê só máscaras já congeladas dos dois modelos e grava resultados.json/resultados.csv (AVAL-01, AVAL-02, com AVAL-03/04 aplicadas)"
  - "treinamento/metricas.componentes_do_dice: fonte única do par 2|P∩R| e |P|+|R|"
  - "04-experimentos/avaliacao/resultados/resultados.json e resultados.csv: números do teste congelado, versionados"
  - "04-experimentos/avaliacao/resultados/RELATORIO-SEGMENTACAO.md: relatório consolidado com as três declarações obrigatórias (AVAL-05)"
affects:
  - "Phase 6 (06-04 reutiliza bootstrap.ic_de_metrica e o formato de relatório)"
  - "Phase 7 / artigo de resultados: todos os números de segmentação saem de resultados.json"
tech-stack:
  added: []
  patterns:
    - "avaliação separada da inferência: não toca pixel de imagem, só máscaras congeladas, reexecutável à vontade"
    - "pareamento por (grupo, id) com asserção de igualdade de conjuntos, nunca por ordem de diretório"
    - "N efetivo acompanha toda métrica de distância, no JSON, no CSV e no texto"
    - "IC pareado de razão de somas por ic_de_metrica sobre índices de imagem, mesmo sorteio para os dois modelos"
key-files:
  created:
    - 04-experimentos/avaliacao/avaliar.py
    - 04-experimentos/testes/test_avaliar.py
    - 04-experimentos/avaliacao/resultados/resultados.json
    - 04-experimentos/avaliacao/resultados/resultados.csv
    - 04-experimentos/avaliacao/resultados/RELATORIO-SEGMENTACAO.md
  modified:
    - 04-experimentos/treinamento/metricas.py
    - 04-experimentos/testes/test_metricas.py
decisions:
  - "Avaliação do teste congelado executada uma vez, em CPU, 19 s, semente 42, 2000 reamostragens, com git status --porcelain vazio antes (resultados.json: arvore_suja false)"
  - "metricas.componentes_do_dice é a fonte única de 2|P∩R| e |P|+|R|; dice_binario e dice_agregado passam a usá-la, com os mesmos inteiros e a mesma divisão, sem mudar nenhum número medido"
  - "IC pareado do Dice agregado por bootstrap.ic_de_metrica sobre os índices das imagens (mesmo sorteio para os dois modelos), porque ic_percentil_pareado só serve a diferença de médias"
  - "Erro de área reportado com sinal e em valor absoluto; a única diferença pareada com IC que exclui zero é o erro de área com sinal, −25,63 mm² [−38,20; −11,71]"
  - "Conferência humana AVAL-05 aprovada pela pesquisadora em 2026-12-01: N efetivo junto de toda distância, 'não é evidência de superioridade', bootstrap por imagem subestima a largura do IC sem PatientID"
metrics:
  duration: "Tasks 1-2 em 2026-12-01 (avaliação em 19 s de CPU); Task 3 conferida no mesmo dia"
  completed: 2026-12-01
  tasks: 3
  files: 7
---

# Phase 5 Plan 03: Avaliação dos dois modelos no teste congelado e relatório consolidado Summary

U-Net de referência e nnU-Net 2D avaliados sobre as 994 imagens do teste congelado por
`avaliacao/avaliar.py`, que só lê máscaras já gravadas no 05-01 e consome as métricas existentes de
`treinamento/metricas.py` e os módulos do 05-02. Os resultados estão versionados em
`resultados.json`/`resultados.csv`, e o `RELATORIO-SEGMENTACAO.md` compara os dois modelos com ICs
por bootstrap, N efetivo em toda distância e a declaração da ausência de PatientID (AVAL-05,
aprovada pela pesquisadora).

## Tarefas

| Tarefa | Nome | Commits | Arquivos |
|--------|------|---------|----------|
| 1 | `avaliacao/avaliar.py`: pareamento, métricas e ICs (TDD) | `1a5a22f` (RED), `c60ef76` (`componentes_do_dice`), `00a9f37` (GREEN) | `avaliar.py`, `test_avaliar.py`, `metricas.py`, `test_metricas.py` |
| 2 | Avaliação executada e relatório consolidado | `1ae18b4` | `resultados.json`, `resultados.csv`, `RELATORIO-SEGMENTACAO.md` |
| 3 | Checkpoint: conferência humana AVAL-05 | — (aprovado em 2026-12-01) | — |

## Execução da Task 2

- Uma execução, em CPU, **19 s**, semente 42, 2000 reamostragens, IC percentil de 95%, unidade de
  reamostragem = imagem. `git status --porcelain` vazio imediatamente antes; `resultados.json`
  grava `arvore_suja: false`.
- Fontes:
  - U-Net: `C:\dev\uvv\tcc-runs\unet-base-20261115-202130\predicoes\teste\`
  - nnU-Net: `C:\dev\uvv\tcc-runs\nnunet\execucao-referencia\predicoes\teste\`
- Composição: 162 `Bleeding` (positivas), 664 `Normal` (negativas, denominador da AVAL-02),
  168 `Ischemia` (linha descritiva, D-68).

### Números principais (origem: `resultados.json`)

| Métrica | U-Net | nnU-Net |
|---------|-------|---------|
| Dice médio por imagem (162 `Bleeding`) | 0,8313 [0,8029; 0,8569] | 0,8303 [0,7997; 0,8587] |
| Taxa de FP (664 `Normal`) | 0,0286 | 0,0196 |
| HD95 (mm) | 7,92 (N 159/162) | 8,14 (N 158/162) |
| ASSD (mm) | 1,73 | 1,64 |
| FP descritivo em `Ischemia` (D-68) | 20,8% | 8,9% |

- N comum do pareado das distâncias: **158** (D-69, três N declarados).
- A única diferença pareada cujo IC exclui zero é a do **erro de área com sinal**:
  −25,63 mm² [−38,20; −11,71]. O relatório diz explicitamente que isso não é evidência de
  superioridade de um modelo.
- D-70: 41 imagens com região válida < 512 (5 `Bleeding`, 30 `Normal`, 6 `Ischemia`), declaradas,
  sem máscara aplicada em nenhuma métrica.

### Sanidade ("está na faixa?")

- Dice de teste dentro da faixa da validação: U-Net 0,8487 na validação, nnU-Net 0,836 nas
  `Bleeding` da validação.
- Taxa de FP da U-Net: 0,0286 no teste contra 0,0331 na validação.

## Task 3: conferência da pesquisadora (AVAL-05)

Aprovado em 2026-12-01. Conferidos:

- (a) N efetivo ao lado de toda métrica de distância, em tabela e em texto;
- (b) a frase "não é evidência de superioridade" na comparação entre modelos;
- (c) a declaração de que, sem PatientID, o bootstrap por imagem subestima a largura do IC;
- a convenção de HD95/ASSD declarada e os números do relatório contra `resultados.json`. O
  orquestrador conferiu de forma independente FP 0,0286 [0,0166; 0,0422] com N 664 e HD95 7,92
  [5,87; 10,21] com N 159.

## Deviations from Plan

### Auto-fixed Issues

**1. [Regra 2 - Crítico] `metricas.componentes_do_dice` como fonte única do par do Dice**
- **Encontrado na:** Task 1
- **Problema:** o pareado do Dice agregado precisa de 2|P∩R| e |P|+|R| por imagem; calculá-los em
  `avaliar.py` seria uma segunda implementação da métrica, o que o plano proíbe.
- **Correção:** `componentes_do_dice` em `treinamento/metricas.py`; `dice_binario` e `dice_agregado`
  refatorados sobre ela, com os mesmos inteiros e a mesma divisão. Nenhum número medido mudou.
- **Commit:** `c60ef76`

**2. [Regra 3 - Bloqueio] IC pareado do Dice agregado por `bootstrap.ic_de_metrica`**
- **Encontrado na:** Task 1
- **Problema:** `ic_percentil_pareado` serve só a diferenças de médias; o Dice agregado é razão de
  somas.
- **Correção:** `ic_de_metrica` sobre os índices das imagens, com o mesmo sorteio de índices para os
  dois modelos (0 réplicas descartadas).
- **Commit:** `00a9f37`

**3. [Regra 2 - Crítico] Acréscimos de robustez**
- Erro de área absoluto ao lado do com sinal (o com sinal sozinho deixa erros opostos se anularem).
- Guardas: `split != teste`, área do índice diferente da soma da máscara, chave `(grupo, id)`
  duplicada, classe divergente entre modelos e rótulos de modelo iguais. Todas com teste.
- **Commit:** `00a9f37`

**Total:** 3 desvios automáticos. Nenhum muda o protocolo nem os números do relatório.

## Suíte

`uv run pytest -q` com `source 01-ambiente/guarda_nnunet.sh`: **507 passed, 1 skipped**, 0 falhas
(+21 contra os 486/1 do 05-01).

## Notas

- A `master` local está 1 commit à frente de `origin/master` (`bad39b8`, docx), sem push. Decisão
  da usuária.
- A verificação da Phase 05 (revisão de código e verificador) ainda não rodou; a fase não está
  marcada como concluída.

## Self-Check: PASSED

- FOUND: `04-experimentos/avaliacao/avaliar.py` (819 linhas), `04-experimentos/testes/test_avaliar.py`,
  `04-experimentos/avaliacao/resultados/resultados.json`, `resultados.csv`, `RELATORIO-SEGMENTACAO.md`
- FOUND: commits `1a5a22f`, `c60ef76`, `00a9f37`, `1ae18b4`
