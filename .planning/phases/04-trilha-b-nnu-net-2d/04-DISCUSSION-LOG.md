# Phase 4: Trilha B — nnU-Net 2D - Discussion Log

**Date:** 2026-11-15
**Mode:** discuss (default)

> Registro humano da discussão. **Não é lido por agentes downstream** — o contrato é o
> `04-CONTEXT.md`.

## Áreas apresentadas

Quatro áreas-cinzentas, todas do mesmo eixo: pontos em que o nnU-Net decide sozinho algo que
a Phase 3 fixou à mão. A usuária selecionou **as quatro**.

## Área 1 — O que alimenta o nnU-Net

**Opções:**
1. HU do cache da Phase 2 (1 canal), normalização planejada pelo nnU-Net — *recomendada*
2. Os 2 canais já janelados do protocolo, com `noNorm`
3. DICOM cru, com o nnU-Net reamostrando também

**Escolha:** opção 1 → **D-49**

**Nota:** a recomendação não foi "deixe o nnU-Net fazer tudo" nem "controle tudo", mas uma
divisão num ponto específico: geometria compartilhada (porque sem ela o Dice das duas
arquiteturas não é comparável), intensidade entregue ao método (porque a normalização *é* o
nnU-Net). A opção 2 foi recusada por produzir "uma U-Net com a arquitetura do nnU-Net"; a 3,
por quebrar a grade comum e empurrar o problema para a Phase 5.

## Área 2 — Quem entra no treino

**Opções:**
1. 750 `Bleeding` + 750 `Normal` **fixas**, semente 42 — *recomendada*
2. Todas as 3.098 `Normal`
3. Só as 750 positivas

**Escolha:** opção 1 → **D-51**

**Nota:** a opção 2 daria ao nnU-Net 2.348 imagens que a U-Net nunca viu — uma vitória dele
não distinguiria arquitetura de volume de dados. A opção 3 iria mal na AVAL-02, que é métrica
do protocolo. Fica registrada a divergência contra a D-37: a U-Net resorteia as negativas a
cada época e o nnU-Net não sabe fazer isso, então vê menos negativas distintas. Declarável em
uma linha, não corrigível sem abandonar o framework oficial.

## Área 3 — Splits e os 5 folds

**Opções:**
1. `splits_final.json` com um único fold, imposto — *recomendada*
2. CV de 5 folds com ensemble

**Escolha:** opção 1 → **D-52**

**Nota:** o argumento decisivo não foi o custo de GPU (5×) nem a assimetria ensemble-vs-modelo
único, mas a contaminação: nos folds 2 a 5, a **nossa** validação entraria no treino — e é a
validação que seleciona o checkpoint da U-Net. O ensemble teria treinado sobre o conjunto que
define o adversário.

## Área 4 — Orçamento de treino

**Opções:**
1. `nnUNetTrainer_250epochs` (~10h) — *recomendada*
2. O padrão de 1000 épocas (~40h)
3. `nnUNetTrainer_500epochs` (~20h)

**Escolha:** opção 1 → **D-53**

**Nota:** a recomendação se apoia numa conta que precisa ir para o artigo — 250 × 250 = 62.500
atualizações contra as ~24.000 da U-Net em 65 épocas. O nnU-Net recebe 2,6× mais atualizações
que o baseline, então não cabe alegar subtreino *na comparação que esta fase faz*.

## Todo cruzado

`grade-declarativa-preprocessamento.md` (score 0,6) — **não dobrado**. É código da Phase 2 e
não toca no nnU-Net.

## Decisões tomadas por Claude (discretion)

- **Pós-processamento desligado.** Não é decisão nova: a D-45 já recusou pós-processamento
  morfológico para a Trilha B. Mas o `find_best_configuration` do nnU-Net liga a retenção do
  maior componente conectado por padrão, então precisa ser explicitamente desativado — aplicar
  a um lado só seria dar vantagem a uma arquitetura.
- **D-50** (versionar `plans.json` e `dataset_fingerprint.json`) não foi perguntada: decorre
  direto do CLAIM 25 já adotado pelo projeto. Sem esses arquivos o modelo treinado não é
  descritível no artigo.
- Layout de diretórios, formato intermediário da conversão e numeração do Dataset nnU-Net.

## Scope creep

Nenhum. A discussão ficou dentro da SEG-03.
