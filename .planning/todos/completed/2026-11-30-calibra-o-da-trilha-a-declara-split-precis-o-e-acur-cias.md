---
created: 2026-11-30T18:46:36.587Z
title: Calibração da Trilha A declara split, precisão e acurácias
area: treinamento
origem: conferência independente da rodada da Trilha A de 18-19/11 (problemas 3, 4 e 5)
resolves_phase: 6
files:
  - 04-experimentos/treinamento/laco_classificacao.py:494-536
  - 04-experimentos/treinamento/laco_classificacao.py:209-244
  - 04-experimentos/testes/test_smoke_cpu_classificacao.py:95-105
---

## Problem

A conferência da rodada de 18-19/11 (binária, ternária e subtipo) bateu todos os números, mas
achou três lacunas no artefato de calibração que `calibrar_e_gravar` grava em
`calibracao_limiar.json` e no `melhor.pth`:

1. **Split implícito.** O JSON traz `n_validacao`, mas não diz o split por nome. Hoje a prova de
   que o limiar veio da validação depende de ler o código (`calibrar_e_gravar` recebe o
   `carregador_val`; `carregar_split` recusa `"teste"`).
2. **Precisão não registrada.** O limiar foi calibrado com AMP na GPU. Reinferindo o mesmo
   `melhor.pth` da binária em FP32/CPU, o ótimo de Youden passa de 0,14 para 0,17: a curva é um
   platô (J entre 0,943 e 0,946 de 0,12 a 0,19), e duas imagens a ~0,001 de um ponto da grade
   trocam de lado (uma positiva com p=0,1702 e uma negativa com p=0,1522). O subtipo tem seis
   limiares empatados no máximo. A avaliação no teste (06-04) precisa saber com que precisão o
   limiar foi calibrado para reproduzir a decisão imagem a imagem.
3. **Acurácia ambígua.** `metricas.csv` só traz a acurácia por argmax (equivale ao limiar 0,5).
   No limiar calibrado ela é outra: binária 0,9739 (argmax) contra 0,9749 (limiar 0,14); subtipo
   0,9790 contra 0,9820 (limiar 0,70). Sem as duas lado a lado, o número errado vai para o artigo.

## Solution

Em `calibrar_e_gravar` (e no checkpoint, por `salvar_checkpoint`), gravar também:
- `"split": "validacao"`;
- `"amp"` (bool efetivo, `amp_ligada`) e `"device"` usados na calibração;
- nas tarefas de 2 classes: acurácia no limiar calibrado e acurácia por argmax, nomeadas.

TDD: estender `test_smoke_cpu_classificacao.py` antes do código (o smoke já monta a execução
binária e lê o JSON). Um commit `test(...)`, outro `feat(...)`.

Restrições:
- **Não reescrever** os artefatos das execuções já feitas: `tcc-runs` é registro somente leitura.
  As três execuções de 18-19/11 ficam como estão; o 06-03-SUMMARY documenta a ausência dos campos
  e aponta a conferência como prova do split.
- Executar por `/gsd-quick`, em branch saída de `feature/fase-06-trilha-a-classifica-o-resnet-50`
  e mergeada de volta nela (o código da Trilha A ainda não está na `master`).
- Roda em paralelo com a Phase 5: arquivos disjuntos de `avaliacao/`.
- Se a decisão for retreinar a Trilha A, esta tarefa vem **antes** da nova rodada, para que os
  artefatos novos já nasçam com os campos.

## Resolução

Resolvida em 2026-11-30 na `feature/fase-06-trilha-a-classifica-o-resnet-50`: `c45809f` (testes) e `6876dc6` (implementação). O `calibracao_limiar.json` grava `split`, `amp`, `device`, `acuracia_argmax` e, nas tarefas de 2 classes, `acuracia_no_limiar`; o `melhor.pth` grava `split_calibracao`, `amp_calibracao` e `device_calibracao`. Os artefatos de 18-19/11 não foram reescritos.
