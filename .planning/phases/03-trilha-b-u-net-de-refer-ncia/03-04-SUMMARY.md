---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 04
subsystem: arquitetura-e-metricas
tags: [unet, metricas, calibracao, d-31, d-33, d-34, d-42, d-43, d-44]
requires: ["03-01", "03-02"]
provides:
  - "`UNet`, `construir_modelo`, `descrever_arquitetura`, `CANAIS_POR_NIVEL`, `N_NIVEIS`"
  - "`dice_binario`, `dice_medio_por_imagem`, `dice_agregado`, `taxa_falso_positivo`"
  - "`calibrar_limiar` + `ResultadoCalibracao`, `GRADE_LIMIARES_PADRAO`"
  - "os dois testes de espelho declarativo que o 03-02 deixou em dívida"
affects: [03-05, 03-06, 03-07, "Phase 5"]
tech-stack:
  added: []
  patterns:
    - "arquitetura serializada em tipos primitivos para recarregar com weights_only=True"
    - "métrica de parada e métrica reportada são a mesma chamada de função"
key-files:
  created:
    - 04-experimentos/treinamento/modelo.py
    - 04-experimentos/treinamento/metricas.py
    - 04-experimentos/testes/test_modelo.py
    - 04-experimentos/testes/test_metricas.py
  modified:
    - 04-experimentos/testes/test_configuracao.py
decisions:
  - "A `ConvTranspose2d` do decoder leva aos canais do ATALHO, não aos da entrada: é o que reproduz os 20,61 M parâmetros medidos e mantém a concatenação em 2× o atalho"
  - "O divisor do lado é `2 ** len(canais_por_nivel)`, derivado da arquitetura, não o 32 fixo: a rede rasa do smoke test exercita o mesmo caminho de código"
  - "As negativas entram na calibração como diagnóstico, nunca no critério: se pesassem, o ótimo migraria para o extremo da grade (não predizer nada tem FP zero)"
  - "`erro_de_area_mm2` devolve erro COM sinal: superestimar e subestimar a lesão não são o mesmo erro clínico"
metrics:
  duration: ~30min
  completed: 2026-11-13
---

# Phase 03 Plan 04: U-Net de referência e métricas puras — Summary

As duas peças puras da fase: a U-Net de 20,61 M parâmetros reconstruível só a partir de um dict
primitivo, e o módulo de métricas que faz da métrica de parada e da métrica do artigo **a mesma
chamada de função**.

## O que foi feito

| Tarefa | O quê | Commits |
|---|---|---|
| 1 | `modelo.py` — U-Net de referência (D-31/D-33/D-34) | `f491980` (RED) → `29ca749` (GREEN) |
| 2 | `metricas.py` + os dois espelhos herdados do 03-02 | `ee72ac7` (RED) → `42e800f` (GREEN) |
| 3 | Guarda da política fp32 do autocast (marcador `gpu`) | `2f39c83` |

## Dívida herdada do 03-02: **quitada**

Os dois testes de espelho declarativo foram entregues, em `test_configuracao.py`:

- `test_config_espelha_os_canais_por_nivel_do_modelo` — `modelo.canais_por_nivel` (YAML) contra
  `modelo.CANAIS_POR_NIVEL`, mais a conferência de que o comprimento bate com `N_NIVEIS`.
- `test_config_espelha_a_grade_de_limiares_das_metricas` — `treino.grade_limiares`
  (inicio/fim/passo) contra `metricas.GRADE_LIMIARES_PADRAO`: as duas pontas, o passo e o nº de
  pontos derivado dos três. Comparar só as pontas deixaria um passo divergente passar.

Nenhuma chave declarativa do YAML continua sem espelho validado.

## A arquitetura: como os 20,61 M foram reproduzidos

A contagem medida na pesquisa (§8, junto do pico de 1,92 GiB com batch 4 e AMP) é um número
**exato** — ela identifica a arquitetura. O desenho ingênuo (`ConvTranspose2d(c, c, 2, 2)` literal
em todos os níveis) dá 22,08 M; a rede medida é a que leva a transposta até os canais do **atalho**
(`ConvTranspose2d(c_entrada, c_atalho, 2, 2)`, concatenação em `2 × c_atalho`, bloco duplo de volta
a `c_atalho`), que fecha em **20.612.450** parâmetros. O teste exige essa contagem com tolerância
declarada de 0,5% — folga para um detalhe de parâmetro afim, nenhuma folga para uma mudança de
profundidade ou de canais, que move milhões.

Encoder de 5 estágios (32, 64, 128, 256, 512) com **5** max-pools e bottleneck no teto de 512: com
512×512 na entrada, o bottleneck fica em 16×16, que é o que a D-34 pede. A variante de 4 pools
(7,76 M) foi medida pela pesquisa e rejeitada por campo receptivo.

O divisor do lado é `2 ** len(canais_por_nivel)`, derivado da arquitetura em vez de fixado em 32 —
mesmo idioma que o 03-03 adotou ao injetar `multiplo_de_lado`. É o que faz uma rede rasa
(`canais_por_nivel=(8, 16)`) aceitar 8×8 e atravessar o mesmo `forward`, sem ramificação de código
para o smoke test.

## `metricas.py`: o que ficou escrito porque muda o número

- **Sem epsilon.** `perdas.EPSILON_DICE` é da perda diferenciável; aqui o Dice perfeito vale
  exatamente 1,0. O caso 0/0 (predita e referência vazias) é resolvido por um valor **declarado**
  (`vazio_vazio=1.0`), não por aritmética — `test_dice_nao_usa_o_epsilon_da_perda` é literalmente
  `assert dice == 1.0`, sem `approx`.
- **FP = ≥ 1 px predito.** `test_falso_positivo_nao_aplica_limiar_de_tamanho` usa uma máscara de
  1 pixel: qualquer "≥ k px" futuro quebra ali. `componentes_conexos` conta e não filtra.
- **Médio por imagem ≠ agregado**, e o teste prova com um par construído à mão (0,5 contra
  160/164). A divergência entre os dois é a razão de a calibração existir, e os dois são
  registrados lado a lado na curva.
- **Desempate pelo maior limiar**, e pelo **valor**, não pela posição no array: uma grade fora de
  ordem não pode mudar a escolha. Sem a regra, `argmax` pegaria o primeiro máximo e o limiar
  calibrado passaria a depender da ordem em que a grade foi escrita.
- **`ResultadoCalibracao` devolve a curva inteira** e serializa em JSON puro — o teste faz
  `json.dumps` **sem** `default=`, de modo que qualquer `np.float32` sobrevivente quebra o teste em
  vez de virar erro na Phase 5.

## Tarefa 3: um teste que trava uma medição

`test_dice_amp_igual_a_fp32_para_lesao_minima` (marcador `gpu`) afirma duas coisas dentro de
`autocast("cuda")`: que `F.softmax(...).dtype` continua `float32` e que a `PerdaCombinada` sob AMP
fica a menos de 1e-5 da mesma perda em fp32, para uma lesão de 56 px (a menor da base). Ele existe
para registrar **por que não há código defensivo**: não há `autocast(enabled=False)` em volta da
perda porque a política do autocast já põe `softmax`/`cross_entropy` em fp32. Se uma versão futura
do torch mudar isso, quebra aqui.

Passou na RTX 2060 e pula limpo sem CUDA.

## Verificação

- `uv run pytest -k modelo`: 16 passam.
- `uv run pytest -k "metricas or espelha"`: 20 passam.
- `uv run pytest -m gpu -k test_dice_amp_igual_a_fp32_para_lesao_minima`: 1 passa (RTX 2060).
- `uv run pytest -m "not gpu and not cache"`: **260 passam**.
- `uv run pytest` (suíte completa, com GPU): **261 passam**, 0 falhas (eram 231 após o 03-03).

## Desvios do plano

**1. [Rule 1 — contrato do plano] A `ConvTranspose2d` não é `(c, c)` em todos os níveis**

- **Encontrado em:** Tarefa 1, no GREEN.
- **Questão:** o plano escreve `ConvTranspose2d(c, c, 2, stride=2)`. Implementado ao pé da letra,
  o modelo fecha em 22,08 M parâmetros — 7% acima dos 20,61 M **medidos**, e a contagem medida é
  que identifica a arquitetura que coube nos 6 GiB.
- **Resolução:** a transposta leva de `canais_entrada` a `canais_atalho`. No primeiro nível de
  subida os dois valem 512, que é o caso que a notação do plano descreve; nos demais, a redução é
  o que espelha o encoder. Fecha em 20.612.450. A docstring de `Subida` diz isso em voz alta.
- **Arquivo:** `04-experimentos/treinamento/modelo.py` — commit `29ca749`.

**2. [Rule 2 — contrato faltando] `n_imagens_negativas` e `area_media_predita_px`**

- O `<interfaces>` do plano declara `ResultadoCalibracao` com `n_imagens_positivas`, mas a curva
  registra duas séries sobre as negativas. Sem o denominador, `taxa_fp_negativas` não é
  interpretável a posteriori no JSON da execução. Acrescentado `n_imagens_negativas`, e
  `area_media_predita_px` virou função pública (era necessária para montar a série).

Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`): `scipy` já era direta e
pinada.

## Requisitos

`requirements.mark-complete` **não** foi executado para SEG-01/SEG-02, conforme instrução do
orquestrador: as IDs aparecem no frontmatter de todos os planos da fase, mas só são satisfeitas no
fecho dela, e quem as marca é o orquestrador.

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova. T-03-07 mitigada (uma função só para o Dice, com teste de valores
conhecidos); T-03-08 mitigada (o teste AST herdado varre `treinamento/*.py` e já inclui
`metricas.py` e `modelo.py` — nenhum import de `avaliacao`); T-03-09 mitigada pelo teste `gpu` da
Tarefa 3.

## TDD Gate Compliance

Ciclo respeitado nas três tarefas, com RED observado em cada uma:
`ModuleNotFoundError: treinamento.modelo` (T1), `ModuleNotFoundError: treinamento.metricas` nos
**dois** arquivos de teste (T2 — a falha de coleta de `test_configuracao.py` é a prova de que os
espelhos herdados não estavam passando por acidente). T3 nasceu verde de propósito: ele trava uma
medição já feita, não corrige um defeito. Sem fase REFACTOR.

## Self-Check: PASSED

- `04-experimentos/treinamento/modelo.py` — FOUND (`CANAIS_POR_NIVEL`, `UNet`, `construir_modelo`)
- `04-experimentos/treinamento/metricas.py` — FOUND (`GRADE_LIMIARES_PADRAO`, `calibrar_limiar`)
- `04-experimentos/testes/test_modelo.py` — FOUND (16 testes)
- `04-experimentos/testes/test_metricas.py` — FOUND (15 testes, 1 marcado `gpu`)
- `04-experimentos/testes/test_configuracao.py` — FOUND (os dois espelhos herdados)
- Commits `f491980`, `29ca749`, `ee72ac7`, `42e800f`, `2f39c83` — FOUND
