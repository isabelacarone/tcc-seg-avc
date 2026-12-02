---
created: 2026-11-30T18:46:36.587Z
title: Avaliação no teste congelado exige árvore limpa e a precisão da calibração
area: avaliacao
origem: conferência independente da rodada da Trilha A de 18-19/11 (problemas 1, 3 e 4)
resolves_phase: 6
files:
  - .planning/phases/06-trilha-a-classifica-o-resnet-50/06-04-PLAN.md:165-235
  - .planning/phases/05-avalia-o-de-segmenta-o/05-01-PLAN.md:22
  - 04-experimentos/treinamento/registro.py:160-165
---

## Problem

O teste congelado é lido **uma vez por modelo** (06-04 sem `--forcar`; 05-01 com execução única
garantida por artefato). Um defeito de rastreabilidade nessa leitura não tem conserto: não dá para
reavaliar. A conferência da rodada de treino da Trilha A mostrou três riscos que o 06-04 ainda não
cobre:

1. **Árvore suja.** As três execuções de treino de 18-19/11 rodaram com a árvore suja (só o
   `.docx` do artigo em `03-escrita/`), e o aviso da D-13 ficou gravado para sempre nos artefatos.
   O `rodada_trilha_a.sh` não passava `--exigir-arvore-limpa`. Nem o 06-04 nem o 05-01 exigem
   árvore limpa na avaliação; o 05-01 grava o commit, mas não recusa árvore suja.
2. **Precisão diferente da calibração.** O limiar da binária (0,14) foi calibrado com AMP na GPU e
   está num platô de Youden (J 0,943–0,946 entre 0,12 e 0,19); em FP32/CPU o ótimo vira 0,17 por
   duas imagens a ~0,001 da grade. O subtipo tem seis limiares empatados. Avaliar o teste com outra
   precisão muda a decisão de imagens na fronteira sem ninguém notar.
3. **Acurácia sem nome.** A acurácia do `metricas.csv` é por argmax (limiar 0,5), não a do limiar
   calibrado. O 06-04 reporta sens/esp/AUC; qualquer acurácia que apareça precisa dizer a regra.

## Solution

Revisar o **06-04-PLAN** antes de executá-lo (ele já espera pelo 05-02, então não há bloqueio):
- `avaliar_classificacao` recusa árvore suja (via `criar_execucao(..., exigir_arvore_limpa=True)`
  ou guarda equivalente), sem opção de contornar, com teste que prove a recusa.
- A inferência no teste usa a **mesma precisão da calibração**: lê `treino.usar_amp` e
  `treino.device` da configuração gravada no checkpoint (os de 18-19/11 têm `usar_amp: true`,
  `device: cuda`) ou os campos novos da pendência irmã
  (`2026-11-30-calibra-o-da-trilha-a-declara-split-precis-o-e-acur-cias.md`); diverge → `ValueError`.
  Gravar a precisão usada no artefato de predição.
- Toda acurácia reportada nomeia a regra de decisão (limiar calibrado X ou argmax).
- Task 3 (plausibilidade) / limitações do artigo: declarar o platô de Youden da binária e os
  empates do subtipo.

No **05-01** (Trilha B, Core Value): acrescentar a mesma recusa de árvore suja à inferência no
teste. Só essa exigência; o resto do 05-01 não muda.

Caminho GSD: revisar os dois PLANs pelo `/gsd-plan-phase` da fase correspondente quando forem
executar, ou antes se a Phase 5 começar primeiro. Antes de qualquer leitura do teste: o `.docx`
do artigo commitado ou fora da árvore.

## Resolução

Resolvida em 2026-11-30 por edição direta dos dois PLANs, sem replanejar as fases:

- 06-04: `c5eab80`, na `feature/fase-06-trilha-a-classifica-o-resnet-50` (árvore limpa, precisão da calibração, acurácia com a regra nomeada, limitação do limiar no checkpoint humano, T-06-15 e T-06-16).
- 05-01: `bc8d8cf`, na `feature/plano-05-01-arvore-limpa`, saída da `origin/master` para chegar à Phase 5 independentemente da fase 6 (só a árvore limpa, na CLI da U-Net e na autorização da leitura única).
