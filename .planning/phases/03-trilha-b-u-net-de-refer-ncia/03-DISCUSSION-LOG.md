# Phase 3: Trilha B — U-Net de Referência - Discussion Log

**Date:** 2026-11-12
**Phase:** 3-Trilha B — U-Net de Referência
**Areas discussed:** Arquitetura da U-Net, Composição dos lotes, Augmentação e seleção do modelo, Determinismo da inferência

---

## Arquitetura da U-Net

### De onde vem a U-Net de referência?

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Escrita no repositório | ~150 linhas no estilo de `perdas.py`, sem pré-treino; citável linha a linha; comparação limpa com o nnU-Net da Phase 4 | ✓ |
| `segmentation_models_pytorch` | Encoder ResNet pré-treinado em ImageNet; converge mais rápido; dependência nova e pesos externos a declarar no CLAIM | |
| MONAI UNet | UNet paramétrica sem pré-treino; dependência grande para usar uma classe | |

**Escolha:** Escrita no repositório → **D-30**
**Notas:** O argumento decisivo foi a comparação com a Phase 4 — duas arquiteturas, nenhuma com vantagem de transfer learning.

### `canais_entrada: 1` no YAML vs. as 2 janelas da D-28

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Corrigir para 2 | Um canal por janela, como a D-28 decidiu e `montar_canais` já produz | ✓ |
| Corrigir para 3 | Duas janelas + terceiro canal, alinhando com o ResNet-50 da Trilha A | |
| Deixar 1 canal | Só a janela de parênquima; reverteria a D-28 | |

**Escolha:** Corrigir para 2 → **D-31**
**Notas:** O campo nunca foi lido por código algum — a Phase 3 é a primeira consumidora —, então a correção não invalida nenhum número existente.

### Normalização interna (com `batch_size: 4`)

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| InstanceNorm | Independente do tamanho do lote; padrão do nnU-Net | ✓ |
| BatchNorm | Padrão da U-Net original; degrada com lote 4 em imagem médica | |
| GroupNorm | Também independente do lote, com um hiperparâmetro a mais | |

**Escolha:** InstanceNorm → **D-32**

### Profundidade e largura (restrição: 6 GB de VRAM)

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| 5 níveis, base 32 | Campo receptivo cobrindo 512×512; cabe em 6 GB com lote 4 e AMP | ✓ |
| 5 níveis, base 64 | U-Net clássica, ~31M parâmetros; provavelmente não cabe em 6 GB | |
| 4 níveis, base 32 | Mais leve, campo receptivo menor | |
| Você decide | Deixar para a pesquisa técnica medir o consumo real de VRAM | |

**Escolha:** 5 níveis, base 32 → **D-33**

---

## Composição dos lotes

### O que a U-Net vê no treino?

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Só Bleeding | 750 imagens; literalmente o que a SEG-01 pede e o que a `PerdaCombinada` modela | ✓ |
| Bleeding + Ischemia como "lesão" | 1.541 imagens; junta hipodenso e hiperdenso num rótulo só | |
| Multiclasse (3 classes) | Usa as 1.541; mudaria a `PerdaCombinada` e expandiria o escopo | |

**Escolha:** Só Bleeding → **D-34**
**Notas:** Levantado na discussão que `alvo_trilha_b` marca `true` para Ischemia também — é "tem alvo de segmentação", não "é alvo desta fase". Contagem medida no split congelado durante a discussão: treino 750 Bleeding / 791 Ischemia / 3.098 Normal.

### E as imagens Normal (3.098 no treino)?

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Proporção fixa 1:1 | 750 negativas por época, sorteadas com a semente do protocolo; proporção vira hiperparâmetro do YAML | ✓ |
| Todas, sem balanceamento | 4 negativas por positiva; 80% das épocas em imagens sem alvo | |
| Nenhuma Normal | Treino rápido e focado; número de FP da AVAL-02 sairia ruim | |
| Você decide | Deixar a proporção para a pesquisa técnica | |

**Escolha:** Proporção fixa 1:1 → **D-35**
**Notas:** Decisão tomada com a AVAL-02 explicitamente em mente — treinar para o que vai ser medido.

### Composição da validação

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Dice nas positivas + FP nas negativas | Dice nas 162 Bleeding para a parada; FP nas 664 Normais registrado ao lado | ✓ |
| Só Dice nas 162 positivas | Mais simples; problema de FP só apareceria na avaliação final | |
| Mesma proporção do treino | Métrica de parada passaria a depender de sorteio | |

**Escolha:** Dice nas positivas + FP nas negativas → **D-37**

### Sorteio das Normais

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Resorteio por época | Ao longo de ~100 épocas o modelo vê boa parte das 3.098; determinístico pela semente | ✓ |
| Subconjunto fixo | Mais fácil de auditar; joga fora 2.348 negativas | |

**Escolha:** Resorteio por época → **D-36**

---

## Augmentação e seleção do modelo

### Augmentação de dados

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Geométrica conservadora | Flip horizontal, rotação ±10°, escala ±10%, no par imagem+máscara | ✓ |
| Nenhuma | Linha de base mais limpa; com 750 positivas, provável overfitting | |
| Geométrica + intensidade | Acrescenta ruído e brilho/contraste; mexeria nos valores HU calibrados | |
| Flip horizontal apenas | Única transformação incontroversa em TC de crânio; ganho menor | |

**Escolha:** Geométrica conservadora → **D-38**
**Notas:** Nenhuma decisão sobre augmentação existia no protocolo, no YAML ou nas fases 1–2. Esta é a primeira e precisa constar do artigo (CLAIM 25).

### Qual checkpoint é "o modelo"?

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Melhor Dice de validação | Coerente com `paciencia_parada: 15` já versionada; seleção por validação, nunca por teste | ✓ |
| Última época | Sem seleção; desperdiça a validação | |
| Média dos N melhores | Ganho pequeno; mais um procedimento a defender | |

**Escolha:** Melhor Dice de validação → **D-39**

### O que fica salvo em disco

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Melhor + último | `melhor.pth` (o modelo) e `ultimo.pth` (retomar treino); ~100 MB | ✓ |
| Só o melhor | Um arquivo; treino interrompido recomeça do zero | |
| Todos os checkpoints | Qualquer análise retrospectiva; vários GB por execução | |

**Escolha:** Melhor + último → **D-40**

---

## Determinismo da inferência

### Força do determinismo

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Bit-a-bit na inferência | `use_deterministic_algorithms(True)` + teste que roda duas vezes e compara byte a byte | ✓ |
| Bit-a-bit no treino também | Garantia máxima; kernels mais lentos e operações sem versão determinística | |
| Semente + eval, sem flags | Reprodutível "na prática"; critério 3 ficaria indemonstrável | |

**Escolha:** Bit-a-bit na inferência → **D-41**

### Binarização

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Argmax, sem pós-processamento | Saída crua; nenhum parâmetro a calibrar | |
| Limiar calibrado na validação | Maximiza Dice na validação; mais um hiperparâmetro a declarar | ✓ |
| Argmax + remoção de componentes pequenos | Ajudaria a AVAL-02; limiar de tamanho arbitrário | |

**Escolha:** Limiar calibrado na validação → **D-42**, **D-44**
**Notas:** Escolha fora da recomendação, com a contrapartida aceita. Gerou a pergunta de acompanhamento sobre como o limiar é fixado e transportado (D-43), e a D-44 registra que pós-processamento morfológico segue recusado.

### Onde vive o limiar

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| Gravado no artefato da execução | Limiar escolhido + curva inteira junto do checkpoint; teste nunca participa | ✓ |
| Fixado no YAML versionado | Mais simples de citar; deixaria de ser calibrado | |

**Escolha:** Gravado no artefato da execução → **D-43**

### Escopo do smoke test de CPU

| Opção | Descrição | Escolhida |
|--------|-------------|----------|
| pytest marcado, subset minúsculo | ~8 imagens, 2 épocas, CPU; entra na suíte e pega regressão | ✓ |
| Script à parte | Não polui a suíte; só prova algo quando alguém lembra de rodar | |
| Ambos | Teste rápido na suíte + script completo para máquina nova | |

**Escolha:** pytest marcado → **D-45**

---

## Claude's Discretion

Nenhuma decisão foi delegada — houve escolha explícita em todas as perguntas. A opção
"Você decide" foi oferecida em duas (profundidade da U-Net e proporção de negativas) e
recusada nas duas.

Seguem a critério do planner/researcher, por serem implementação e não escolha de
protocolo: agendamento da taxa de aprendizado, inicialização de pesos, upsampling por
transposed conv vs. interpolação+conv, `n_workers` no Windows, e a grade exata de limiares
varrida na calibração da D-43.

## Deferred Ideas

- Encoder pré-treinado (ImageNet) como variante adicional — cabe junto da Phase 4, nunca
  substituindo a referência.
- Saída multiclasse (fundo/isquemia/hemorragia) — fase própria, se o protocolo for revisto.
- Um experimento por janela — já deferido na D-28 para a Phase 7.
- Lacuna 2 canais (Trilha B) vs. 3 canais (Trilha A) — deferida para a Phase 6.
- Pós-processamento morfológico — possível análise de sensibilidade na Phase 5, à parte.
- Determinismo bit-a-bit no treino — mudança de escopo, se um revisor exigir.
