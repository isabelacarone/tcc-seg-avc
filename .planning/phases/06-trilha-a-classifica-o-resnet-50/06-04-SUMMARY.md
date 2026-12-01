---
phase: 06-trilha-a-classifica-o-resnet-50
plan: 04
subsystem: avaliacao (Trilha A)
tags: [resnet50, classificacao, teste-congelado, bootstrap, externo, vazamento]
requires: [06-03, 05-02]
provides:
  - "CLI avaliacao/avaliar_classificacao.py: leitura única do teste e do externo, logits gravados, IC por ic_de_metrica"
  - "quatro tabelas v1 (split por imagem) em 04-experimentos/avaliacao/resultados/classificacao/"
  - "diagnóstico de vazamento entre pacientes que motivou a Phase 06.1"
affects: [06.1, 07]
key-files:
  created:
    - 04-experimentos/avaliacao/avaliar_classificacao.py
    - 04-experimentos/testes/test_avaliar_classificacao.py
    - 04-experimentos/avaliacao/resultados/classificacao/
  modified:
    - 04-experimentos/testes/test_bootstrap.py
    - 04-experimentos/testes/test_dados.py
decisions:
  - "Tabelas v1 numericamente aprovadas pela auditoria independente; enquadramento enviado a reanálise por vazamento entre pacientes"
  - "Caminho B (2026-12-01): split v2 agrupado por pseudo-paciente e retreino com os mesmos YAMLs, na Phase 06.1; os números v1 passam a análise secundária"
requirements: [CLS-04, CLS-01]
metrics:
  started: 2026-12-01
  completed: 2026-12-01
  tasks: 3
---

# Phase 6 Plan 04: avaliação da Trilha A no teste congelado e no externo

A CLI `avaliar_classificacao.py` leu o teste congelado **uma única vez por modelo**, com árvore
limpa (commit `d03cfd5`), na precisão da calibração (cuda com AMP), entre 14:10 e 14:17 de
01/12/2026. A binária também foi avaliada nas 200 imagens externas. Os ICs vêm do bootstrap do
05-02 com os parâmetros da D-67. Uma auditoria independente recalculou tudo a partir dos logits e
confirmou os números, mas achou **vazamento entre pacientes**: o checkpoint humano fechou com
pedido de reanálise, encaminhada à Phase 06.1.

## Tarefas

| Tarefa | Commits | Resultado |
|---|---|---|
| T1 bootstrap sob classificação e split externo | e3de2a3 (test) | `ic_de_metrica` provado com AUC/sens/esp, D-67 asserida, externo com 200 imagens |
| T2 CLI de avaliação | a238c0f (test), d03cfd5 (feat), 91fefb9 (docs) | Quatro tabelas gravadas, hashes no `LEIA-ME.md` |
| T3 checkpoint humano | — | Números aprovados; enquadramento em reanálise (vazamento) → Phase 06.1 |

## Tabelas v1 (split por imagem)

IC de 95% por bootstrap percentil, 2.000 reamostragens, unidade = imagem, estratificado, semente 42.

| Tarefa | N | Sensibilidade | Especificidade | AUC |
|---|---|---|---|---|
| binária, teste (limiar 0,14) | 994 | 0,9606 [0,9364; 0,9788] | 0,9804 [0,9699; 0,9895] | 0,9945 [0,9888; 0,9984] |
| ternária, teste, macro OvR (argmax) | 994 | 0,9682 [0,9534; 0,9819] | 0,9843 [0,9772; 0,9907] | 0,9952 [0,9892; 0,9991] |
| ternária, linha Ischemia | 168 pos. | 0,9583 [0,9286; 0,9821] | 0,9879 [0,9806; 0,9952] | 0,9967 [0,9921; 0,9994] |
| subtipo, teste (limiar 0,70) | 330 | 0,9444 [0,9074; 0,9753] | 0,9940 [0,9821; 1,0000] | 0,9992 [0,9979; 0,9999] |
| binária, externo (limiar 0,14) | 200 | 0,9000 [0,8286; 0,9571] | 0,9385 [0,8923; 0,9769] | 0,9811 [0,9629; 0,9936] |

Matrizes de confusão: binária [[651,13],[13,317]]; ternária [[653,9,2],[5,161,2],[5,1,156]];
subtipo [[167,1],[9,153]]; externo [[122,8],[7,63]].

## Auditoria independente (2026-12-01, só leitura, nenhum modelo rodado)

- **Números:** recalculados por fora (sklearn/numpy) a partir dos `predicoes.csv`; batem na 4ª
  casa nas quatro tabelas. N e conjuntos (grupo, id) iguais aos splits. ICs reproduzidos bit a bit
  (exceto AUC macro da ternária, igual na 4ª casa).
- **Leitura única:** confirmada. Nenhuma outra pasta de predição de teste/externo da Trilha A; os
  sha256 dos três `melhor.pth` são os gravados no `predicoes.json`, com mtime de 19/11.
- **Precisão:** risco do T-06-16 não se materializou: só 1 imagem da binária a < 0,005 do limiar e
  nenhuma do subtipo a < 0,01.
- **Vazamento entre pacientes (diagnóstico registrado):** critério fixado antes de calcular
  (HU na janela WL 40/WW 80, 64×64, Pearson; "gêmeo" = r ≥ 0,95 com alguma imagem do treino).
  - 193/994 imagens do teste têm gêmeo no treino (Normal 8%, Ischemia 45%, Bleeding 40%), com
    **0 erros** nelas, contra 26/801 nas demais na binária (Fisher p = 0,005).
  - Pares com r ≥ 0,98 inspecionados visualmente: mesmo paciente, fatia adjacente.
  - Externo: 33/200 com gêmeo no treino; 3 pares do mesmo paciente confirmados
    (`External_Test/14343` × `Bleeding/14340`, `12639` × `Bleeding/16769`, `14438` × `Ischemia/16981`).
    A contaminação vai além da duplicata exata da D-23.
  - 1-NN sobre pixels, sem aprendizado: 93,3% na binária do teste, 86% no externo.
  - Sem os gêmeos (calculado depois de ver o teste, só análise de sensibilidade): sensibilidade
    binária 0,9606 → 0,9316; Ischemia na ternária 0,9583 → 0,9247; subtipo 0,9444 → 0,9072;
    externo 0,9000 → 0,8679.

## Frases de limitação para o artigo

- **D-60:** "O subtipo é isquemia contra hemorragia, com `Bleeding = 1`; a base não tem rótulo de
  subtipo de hemorragia, e o subtipo foi avaliado só em imagens com AVC verdadeiro (desempenho
  condicional, não cascata com a binária)."
- **D-61:** "A validação externa cobre só a tarefa binária: o `labels.csv` da External_Test traz
  apenas `Stroke` (130 negativas, 70 positivas). O conjunto externo não é independente do treino
  em nível de paciente: além da duplicata exata excluída (D-23), há fatias do mesmo paciente no
  treino interno, confirmadas por inspeção visual."
- **Limiar (texto corrigido):** "O limiar da binária (0,14) está num platô de Youden na validação
  (J entre 0,943 e 0,944 para limiares de 0,10 a 0,19). No subtipo, seis limiares (0,70 a 0,75)
  empatam no máximo, e o desempate pelo menor pôs a decisão na borda do platô. Os dois vêm da
  mesma validação que selecionou o checkpoint (D-44)."
- **Split por imagem (v1):** "Os números v1 vêm de divisão por imagem; fatias do mesmo paciente
  aparecem no treino e no teste, então as métricas v1 são otimistas e os ICs estreitos demais."
- **Regras diferentes:** limiar calibrado na binária e no subtipo, argmax na ternária; as métricas
  não são diretamente comparáveis entre tarefas.
- **IC com 0 ou 1 erro:** o percentil é otimista (especificidade do subtipo, 1 erro em 168).

## Pendências

- `LEIA-ME.md` diz que os hashes de `predicoes.*` estão no `resultados.json`; estão só no LEIA-ME.
  Corrigir por `/gsd-quick`.
- A trava de leitura única vale por `--destino`; declarar ou tornar global antes do teste v2.
- `avaliar_classificacao.py` copia quatro funções em vez de importá-las; nenhum teste compara as
  cópias com os originais.
- Não verificado: o "0,17 em FP32/CPU" (logits FP32 da validação não gravados) e o sha256 dos
  checkpoints contra o 06-03 (que não os registrou).

## Desvios do plano

O checkpoint humano não fechou como "aprovado": as tabelas são corretas, mas o desenho do split
por imagem as torna otimistas. A pesquisadora decidiu pelo caminho B (split agrupado por
pseudo-paciente e retreino), inserido como Phase 06.1. O teste v1 não deve ser relido.
