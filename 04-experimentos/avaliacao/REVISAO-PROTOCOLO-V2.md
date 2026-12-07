# Revisão do protocolo experimental: split v2 agrupado por pseudo-paciente

Texto-base da seção de revisão do protocolo para o artigo de resultados (previsto para 2027/1). Cada número tem a fonte
indicada abaixo da tabela ou da frase, e foi conferido por script contra `resultados-v2/resultados.json` e
`resultados/classificacao-v2/*/resultados.json` antes da aprovação.

O resultado principal do artigo é o do protocolo v2 (D-78). O protocolo v1, com split por imagem, entra na seção 6 como análise
secundária. Os dois não descrevem a mesma partição: o teste, o pool de treino e o número de imagens mudam, e por isso este
documento não calcula diferenças entre v1 e v2.

## 1. Motivação

O protocolo v1 dividiu a base por imagem (70/15/15, semente 42). A base não tem identificador de paciente, e uma auditoria
independente feita em 2026-12-01 sobre os resultados da Trilha A (plano 06-04) mostrou que fatias vizinhas do mesmo paciente
caíam em lados diferentes do split. Pelo critério fixado antes do cálculo (imagem na janela de 40/80 HU reduzida a 64 × 64,
correlação de Pearson r ≥ 0,95 com alguma imagem do treino), 193 das 994 imagens do teste v1 tinham um gêmeo no treino, e 33 das
200 imagens da External_Test também. Nas imagens do teste com gêmeo, a binária não errou nenhuma. Pares com r ≥ 0,98 foram
inspecionados visualmente e eram o mesmo paciente em fatias adjacentes, e três pares externos–internos foram confirmados do
mesmo paciente (`External_Test/14343` × `Bleeding/14340`, `12639` × `Bleeding/16769`, `14438` × `Ischemia/16981`).

**A revisão do protocolo foi motivada por essa auditoria de vazamento, e não pelo desempenho dos modelos (D-78).** Nenhum
critério de desempenho disparou a mudança, e nenhum hiperparâmetro, arquitetura, perda, janela, regra de limiar ou
critério de parada foi alterado por causa dos resultados. A pesquisadora decidiu em 2026-12-01 refazer o split e retreinar os
cinco modelos com a mesma configuração (caminho B), o que deu origem à Fase 06.1.

Fontes: `.planning/phases/06-trilha-a-classifica-o-resnet-50/06-04-SUMMARY.md` e `06.1-CONTEXT.md` (D-72 a D-92).

## 2. Método: pseudo-pacientes, auditoria às cegas e τ

### 2.1 Assinatura de aquisição e grafo (D-84)

A assinatura de aquisição é a tupla (`Rows`, `Columns`, `PixelSpacing`, `SliceThickness`, `RescaleIntercept`), lida dos DICOM. As
6.830 imagens do cache (6.630 internas e 200 externas) têm 328 assinaturas distintas. A representação de cada imagem é o cache HU v1, na janela de 40/80 HU
recortada em [0, 1], com média em blocos de 8 × 8 (64 × 64), e a similaridade é a correlação de Pearson r. Há uma aresta entre
duas imagens quando elas têm a mesma assinatura e r ≥ τ. Cada componente conexo do grafo é um pseudo-paciente. Duplicatas
exatas (mesmo hash de `PixelData`) já estavam resolvidas pelas regras D-23 e D-24 e não entram no grafo. Com o piso de
0,90, o grafo tem 3.852 arestas.

Fonte: `06.1-01-SUMMARY.md` e `02-dados/splits/v2/assinaturas.csv`, `arestas.csv`.

### 2.2 Auditoria visual às cegas e regras pré-registradas (D-82, D-71, D-83, D-89)

Antes de qualquer julgamento, as regras foram fixadas e commitadas (pré-registro `91b5b8b`). A amostra foi de 60 pares, 12 por
faixa de r ([0,90; 0,93), [0,93; 0,95), [0,95; 0,97), [0,97; 0,98) e ≥ 0,98), sorteados com semente 42 apenas entre imagens de
treino e validação do v1 (nunca do teste v1 nem do externo), com ordem embaralhada e r oculto. Cada par foi julgado como "mesmo
paciente: sim, não ou não sei". As regras pré-registradas foram:

- Gate (D-71): (a) na faixa r ≥ 0,98, pelo menos 90% dos julgamentos válidos são "mesmo paciente"; (b) existe uma faixa abaixo
  de 0,95 com menos de 50% de "mesmo paciente"; (c) "não sei" fica em no máximo 25% dos pares; e o maior pseudo-paciente não
  passa de 1% do pool interno. Falha em qualquer item leva ao caminho A (manter o split v1 e reportar sensibilidade).
- Denominador (D-89): nas condições (a) e (b), conta-se sim + não. "Não sei" fica fora e tem limite próprio na (c).
- τ (D-83): é o limite inferior da faixa mais baixa em que pelo menos 50% dos julgamentos são "mesmo paciente". Se o τ resultante
  violar o limite de componente, sobe-se uma faixa, uma única vez.

A pesquisadora julgou os 60 pares em 2026-12-03, como avaliadora única (sem orientador, portanto sem coeficiente kappa). A chave
foi revelada depois das respostas, com o sha256 igual ao pré-registrado. O resultado, aplicado por código, está abaixo
(denominador sim + não).

| Faixa de r | Pares | sim | não | não sei | Fração de sim (sim / (sim + não)) |
|---|---|---|---|---|---|
| [0,90; 0,93) | 12 | 8 | 2 | 2 | 0,800 |
| [0,93; 0,95) | 12 | 5 | 6 | 1 | 0,455 |
| [0,95; 0,97) | 12 | 9 | 3 | 0 | 0,750 |
| [0,97; 0,98) | 12 | 8 | 3 | 1 | 0,727 |
| ≥ 0,98 | 12 | 10 | 1 | 1 | 0,909 |

As quatro condições passaram: (a) 0,909 (10 de 11) (limite 0,90); (b) a faixa [0,93; 0,95) ficou com 0,455 (limite 0,5); (c) 5 de 60 (0,083)
(limite 0,25); e o maior componente em τ = 0,90 tem 44 imagens, contra o limite de 66,3. O gate passou com
**τ = 0,90**, sem subir faixa, e a aprovação foi registrada em 2026-12-03. A pesquisadora registrou duas ressalvas, que valem
para o artigo:

1. A condição (a) passou no limite: 10 "sim" em 11 respostas válidas. Um único "não" a mais na faixa mais alta teria reprovado o
   gate.
2. A fração de "sim" não é monotônica em r: a faixa [0,93; 0,95) (0,455) ficou abaixo das duas vizinhas (0,800 e 0,750).

Há um terceiro ponto, que decorre do desenho. A faixa mais baixa auditada começa em 0,90, e nela a fração de "sim" já era
0,800. Pela regra D-83, isso fixa τ no piso da região auditada, e a auditoria não diz nada sobre pares com r < 0,90.

Fontes: `02-dados/splits/v2/calibracao_tau.json` e `06.1-06-SUMMARY.md`.

## 3. O split v2

### 3.1 Montagem (D-72, D-73, D-74)

O pseudo-paciente vai inteiro para um lado do split, mesmo quando mistura classes (D-72). Cada grupo recebe a classe mais grave
que contém (`Bleeding` > `Ischemia` > `Normal`) e o tercil da mediana de área das suas lesões, com as fronteiras de tercil
calculadas como no v1 (D-74). O sorteio é guloso sobre grupos, em ordem de tamanho decrescente, com critério qui-quadrado
em direção aos 70/15/15 em imagens e por classe (D-73), e a semente 42 só desempata grupos do mesmo tamanho. O arquivo
`02-dados/splits/v2/estratos.json` guarda os alvos, os observados e os desvios.

O pool interno do v2 tem 6.313 imagens em 4.293 pseudo-pacientes, depois das exclusões. O maior pseudo-paciente tem
36 imagens. As proporções ficaram assim (entre parênteses, o desvio em imagens em relação ao alvo):

| Classe da imagem | Total no pool | Treino | Validação | Teste |
|---|---|---|---|---|
| Bleeding | 948 | 664 (+0,40) | 142 (−0,20) | 142 (−0,20) |
| Ischemia | 1.091 | 761 (−2,70) | 165 (+1,35) | 165 (+1,35) |
| Normal | 4.274 | 2.993 (+1,20) | 640 (−1,10) | 641 (−0,10) |
| Todas as classes | 6.313 | 4.418 | 947 | 948 |

O maior desvio por classe é o da `Ischemia` no treino, de −2,70 imagens (761 contra 763,7 esperadas). A meta do plano era de
no máximo uma imagem, e o desvio foi relatado e aceito pela pesquisadora, sem reprovar o split (D-73). Por estrato do grupo, o
maior desvio é de 0,80 imagem (`Normal_t0`, treino). A fração de imagens em grupos com mais de uma imagem é de 43,62%
no treino, 43,61% na validação e 43,25% no teste.

O teste v2 tem 948 imagens (142 `Bleeding`, 165 `Ischemia`, 641 `Normal`), contra 994 no v1.

### 3.2 Aceite antes de qualquer retreino (D-75)

O validador independente `validar_splits_v2.py` fez oito verificações, todas sem falha: teste disjunto de treino e validação;
`sha256_pixeldata` único na união dos dois CSVs; cada pseudo-paciente com um único split (4.293 grupos, 0 divididos);
`pseudo_pacientes.csv` consistente; External_Test fora do pool interno; exclusões totais ausentes; **zero gêmeo com r ≥ τ entre
treino e validação ou teste** (3.265 pares com r ≥ 0,90 no pool, 0 cruzando os lados); zero par interno–externo com r ≥ τ; e
arquivos do v1 intactos (sha256, 5 de 5). Pelo D-75, a fração de imagens de validação ou teste com r ≥ 0,90 em relação ao treino
é só relatada: 0 de 947 na validação e 0 de 948 no teste. Esses zeros valem por construção, já que o corte do relato
é o mesmo τ da verificação, e por isso não medem o vazamento residual abaixo de 0,90.

O split foi congelado no commit `dea9620`. **A partir desse commit o teste v2 está congelado: regerar o split invalidaria
qualquer resultado v2.** O sha256 do `split_interno.csv` é `910d80973a29…`, e o do `pseudo_pacientes.csv`, `01931270feae…`.

Fontes: `02-dados/splits/v2/validacao_v2.txt`, `estratos.json` e `06.1-11-SUMMARY.md`.

### 3.3 Custo da exclusão por paciente externo (D-85)

O precedente D-23 foi generalizado: todo pseudo-paciente interno com alguma imagem de r ≥ τ e mesma assinatura com uma imagem
externa sai do pool interno, com escopo total (nenhum split o usa). A External_Test continua com as 200 imagens. Foram
excluídos 84 pseudo-pacientes internos, ligados a 68 das 200 imagens externas. O custo, por classe:

| Classe | Imagens excluídas | Imagens da classe no pool | Fração da classe |
|---|---|---|---|
| Normal | 152 | 4.426 | 3,43% |
| Ischemia | 39 | 1.130 | 3,45% |
| Bleeding | 126 | 1.074 | 11,73% |
| Todas | 317 | 6.630 | 4,78% |
| Só imagens com lesão | 165 | 2.204 | 7,49% |

O custo total foi de 7,49% das imagens com lesão do pool, abaixo do limite de 10% que faria a decisão voltar à
pesquisadora, e por isso a exclusão foi aplicada sem escalada (`decisao_escalada = nao-aplicavel`). A regra de escalada usa só
o total, e a classe `Bleeding` perdeu 11,73% da própria classe. Esse custo precisa constar nas limitações da Trilha B.

Como motivação, o relatório a r fixo mostra, para o v1, 36 imagens externas com vizinho interno a r ≥ 0,95 e 12 a
r ≥ 0,98 (por lado do split v1, sem tocar métricas). Depois da exclusão, nenhuma aresta interno–externo com r ≥ τ resta.
Cada imagem externa é seu próprio pseudo-paciente (200 grupos externos), porque o grafo não achou nenhum par externo–externo
com r ≥ 0,90 e mesma assinatura.

Fontes: `02-dados/splits/v2/contaminacao_externa.json`, `06.1-08-SUMMARY.md` e `06.1-01-SUMMARY.md`.

## 4. Retreino e leitura do teste

### 4.1 Mesma configuração (D-77, D-81, D-87)

Os cinco modelos foram retreinados com os mesmos hiperparâmetros do v1. Os YAMLs `*-v2.yaml` diferem dos originais em
exatamente três chaves (`caminho_split_interno`, `caminho_exclusoes` e `nome_experimento`), e um teste prova isso (D-87).
Limiares (Youden na binária e no subtipo; limiar da U-Net), época escolhida e parada antecipada saem da validação v2, pelas
mesmas regras do v1. O nnU-Net manteve o plano `nnUNetPlans_6GB` e as 250 épocas. A conferência independente dos
retreinos, feita em 2026-12-06 sem ler nenhum dado de teste, está em `06.1-RETREINO-V2.md`:

| Modelo | Rodada | Épocas (escolhida) | Métrica de validação v2 | Limiar |
|---|---|---|---|---|
| U-Net | `unet-base-v2-20261203-232414` | 41 (26) | Dice por imagem 0,8151 (0,8194 no limiar calibrado) | 0,87 |
| ResNet binária | `resnet50-binaria-v2-20261204-200331` | 44 (32) | AUC 0,9942 | 0,10 (Youden) |
| ResNet ternária | `resnet50-ternaria-v2-20261204-221324` | 37 (25) | AUC 0,9905 | argmax |
| ResNet subtipo | `resnet50-subtipo-v2-20261205-002409` | 38 (26) | AUC 0,9938 | 0,30 (Youden) |
| nnU-Net 502 | `Dataset502_AVCTC2D`, `fold_0` | 250 (final) | Dice por imagem 0,8219 nas 142 hemorragias | argmax |

Duas diferenças de limiar em relação ao v1 merecem registro: o da U-Net subiu de 0,45 para 0,87, e o do subtipo caiu de 0,70
para 0,30. Nenhuma é defeito de treino, porque o limiar é escolhido na validação e a validação mudou.

### 4.2 A escolha da rodada da U-Net

O limiar de 0,87 pareceu alto à pesquisadora, e a U-Net foi retreinada em 2026-12-06 com a mesma configuração e a mesma semente.
A réplica (`unet-base-v2-20261206-221907`) escolheu a época 20, com Dice de validação de 0,8124 por imagem, e limiar 0,80. A
curva de calibração é plana nas duas rodadas: na rodada usada, o Dice por imagem vai de 0,8143 (limiar 0,45) a 0,8194 (limiar
0,87), e na réplica, de 0,8120 a 0,8139 (limiar 0,80). O limiar alto é a consequência da regra aplicada a uma curva plana
(maior Dice, empate para o maior limiar), e retreinar não o muda. O Dice de validação é estável entre as duas execuções. A
taxa de falso positivo nas negativas da validação não é: 3,1% na rodada usada e 6,1% na réplica, apesar de a configuração ser a
mesma (o treino não é reprodutível bit a bit, pela D-15).

Em 2026-12-07, antes de qualquer leitura do teste, a pesquisadora decidiu manter a rodada de 2026-12-03 (limiar 0,87), que era igual ou
melhor na validação, e registrar a de 2026-12-06 como réplica, sem leitura do teste. É uma seleção feita sobre a validação, e
está declarada aqui para que o limiar não pareça escolha posterior ao teste. Mudar a regra de calibração (por exemplo, para o
menor limiar a menos de 0,005 do máximo) foi considerado e não adotado: alteraria o protocolo e teria de ser pré-registrado
como desvio.

Fontes: `06.1-RETREINO-V2.md`, `06.1-RODADA-UNET-V2-20261204.md` e `06.1-RODADA-UNET-V2-20261206.md`.

### 4.3 Leitura única

O registro global de leituras (D-80, D-91) guarda a chave (versão do split, split, sha256 do checkpoint, etapa) e recusa uma segunda
leitura. Uma guarda adicional recusa checkpoint treinado em outro split (D-92). Cada checkpoint foi lido uma única vez em cada
split, em 2026-12-07, com a árvore limpa e sob autorização da pesquisadora. A inferência das ResNets usou a precisão da
calibração do limiar (`cuda`, AMP). O diário de comandos, horários e hashes está em
`04-experimentos/avaliacao/resultados-v2/LEITURAS-TESTE-V2.md`. As predições ficam gravadas fora do git e podem ser reanalisadas
sem reler o teste (`--so-metricas`).

## 5. Resultados v2 das duas trilhas

Todas as tabelas trazem os dois ICs de 95%, por bootstrap percentil com 2.000 réplicas e semente 42. O **IC por imagem** é o
principal (D-67). O **IC por pseudo-paciente** é análise de sensibilidade (D-79): reamostra os pseudo-pacientes,
estratificados pela classe do grupo, e a estimativa pontual é a mesma. Nas tabelas da Trilha B, o N é o das imagens de cada
população, e a coluna de grupos traz o número de pseudo-pacientes reamostrados.

### 5.1 Trilha B: segmentação de hemorragia (teste v2, 948 imagens)

O relatório completo, com todas as métricas, a comparação pareada e a leitura dos resultados, está em
`04-experimentos/avaliacao/resultados-v2/RELATORIO-SEGMENTACAO.md`. A tabela abaixo traz as métricas principais.
Positivas: 142 `Bleeding`. Negativas: 641 `Normal`.

| Métrica | Modelo | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) | N |
|---|---|---|---|---|
| Dice médio por imagem positiva | U-Net | 0,7846 [0,7452; 0,8216] | 0,7846 [0,7291; 0,8383] | 142 |
| Dice médio por imagem positiva | nnU-Net | 0,7948 [0,7560; 0,8306] | 0,7948 [0,7394; 0,8467] | 142 |
| Dice agregado (razão de somas) | U-Net | 0,8549 [0,8236; 0,8801] | 0,8549 [0,8008; 0,8940] | 142 |
| Dice agregado (razão de somas) | nnU-Net | 0,8625 [0,8302; 0,8889] | 0,8625 [0,8076; 0,9032] | 142 |
| Taxa de FP nas negativas | U-Net | 0,0250 [0,0140; 0,0374] | 0,0250 [0,0137; 0,0380] | 641 |
| Taxa de FP nas negativas | nnU-Net | 0,0125 [0,0047; 0,0218] | 0,0125 [0,0047; 0,0221] | 641 |
| HD95 (mm) | U-Net | 7,48 [5,70; 9,43] | 7,48 [5,25; 9,84] | 136 de 142 (6 excluídos) |
| HD95 (mm) | nnU-Net | 8,40 [6,11; 11,05] | 8,40 [5,10; 12,70] | 135 de 142 (7 excluídos) |
| ASSD (mm) | U-Net | 1,67 [1,30; 2,15] | 1,67 [1,22; 2,18] | 136 de 142 (6 excluídos) |
| ASSD (mm) | nnU-Net | 1,84 [1,40; 2,37] | 1,84 [1,24; 2,56] | 135 de 142 (7 excluídos) |

Fonte: `04-experimentos/avaliacao/resultados-v2/resultados.json`. A diferença pareada nnU-Net − U-Net em Dice médio por imagem
é 0,0102 [−0,0093; 0,0303] (IC por imagem), e esse IC contém zero. A única diferença pareada com IC que exclui zero é a da taxa de FP,
−0,0125 [−0,0250; −0,0016] (IC por imagem), com a ressalva de que o FP da U-Net varia entre execuções (seção 4.2). Pelo D-66, isso não é
evidência de superioridade de arquitetura.

### 5.2 Trilha A: classificação com ResNet-50 (teste v2)

Fonte: `04-experimentos/avaliacao/resultados/classificacao-v2/<tarefa>-<split>/resultados.json`. A classe positiva é `AVC = 1`
na binária e `Bleeding = 1` no subtipo (D-60). As matrizes de confusão têm o real nas linhas e o previsto nas colunas.

**Binária (AVC × normal), teste v2, 948 imagens (641 `Normal`, 307 `AVC`), limiar 0,10 (Youden na validação).** Matriz de
confusão: [[620, 21], [25, 282]].

| Linha | Métrica | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) |
|---|---|---|---|
| global | sensibilidade | 0,9186 [0,8860; 0,9479] | 0,9186 [0,8713; 0,9567] |
| global | especificidade | 0,9672 [0,9532; 0,9813] | 0,9672 [0,9513; 0,9809] |
| global | AUC | 0,9846 [0,9756; 0,9919] | 0,9846 [0,9707; 0,9944] |
| global | `acuracia_no_limiar_0.10` | 0,9515 [0,9378; 0,9652] | 0,9515 [0,9334; 0,9668] |

Pseudo-pacientes reamostrados no IC de sensibilidade: 647.

**Ternária (normal, isquêmico, hemorrágico), teste v2, 948 imagens (641 `Normal`, 165 `Ischemia`, 142 `Bleeding`), argmax.** A
sensibilidade e a especificidade são um-contra-todos por classe, com macro-média simples, e o número principal é a AUC OvR
macro. Matriz de confusão (ordem Normal, Ischemia, Bleeding): [[630, 8, 3], [29, 136, 0], [11, 13, 118]].

| Linha | Métrica | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) |
|---|---|---|---|
| Normal | sensibilidade | 0,9828 [0,9719; 0,9922] | 0,9828 [0,9712; 0,9925] |
| Normal | especificidade | 0,8697 [0,8306; 0,9055] | 0,8697 [0,8063; 0,9226] |
| Normal | AUC | 0,9847 [0,9769; 0,9912] | 0,9847 [0,9729; 0,9934] |
| Ischemia | sensibilidade | 0,8242 [0,7697; 0,8848] | 0,8242 [0,7164; 0,9157] |
| Ischemia | especificidade | 0,9732 [0,9617; 0,9847] | 0,9732 [0,9578; 0,9856] |
| Ischemia | AUC | 0,9724 [0,9598; 0,9833] | 0,9724 [0,9495; 0,9879] |
| Bleeding | sensibilidade | 0,8310 [0,7676; 0,8873] | 0,8310 [0,7515; 0,9034] |
| Bleeding | especificidade | 0,9963 [0,9913; 1,0000] | 0,9963 [0,9914; 1,0000] |
| Bleeding | AUC | 0,9868 [0,9755; 0,9950] | 0,9868 [0,9757; 0,9948] |
| macro (OvR) | sensibilidade | 0,8794 [0,8503; 0,9077] | 0,8794 [0,8341; 0,9192] |
| macro (OvR) | especificidade | 0,9464 [0,9332; 0,9596] | 0,9464 [0,9245; 0,9653] |
| macro (OvR) | AUC | 0,9813 [0,9729; 0,9881] | 0,9813 [0,9692; 0,9903] |
| global | `acuracia_argmax` | 0,9325 [0,9167; 0,9483] | 0,9325 [0,9093; 0,9541] |

Pseudo-pacientes reamostrados no IC de sensibilidade: 647.

**Subtipo (isquemia × hemorragia, entre as positivas), teste v2, 307 imagens (165 `Ischemia`, 142 `Bleeding`), limiar 0,30.**
Matriz de confusão (ordem Ischemia, Bleeding): [[161, 4], [16, 126]].

| Linha | Métrica | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) |
|---|---|---|---|
| global | sensibilidade | 0,8873 [0,8310; 0,9366] | 0,8873 [0,8082; 0,9575] |
| global | especificidade | 0,9758 [0,9515; 0,9939] | 0,9758 [0,9458; 0,9947] |
| global | AUC | 0,9720 [0,9510; 0,9888] | 0,9720 [0,9342; 0,9960] |
| global | `acuracia_no_limiar_0.30` | 0,9349 [0,9088; 0,9609] | 0,9349 [0,8898; 0,9714] |

Pseudo-pacientes reamostrados no IC de sensibilidade: 128.

**Binária na External_Test v2, 200 imagens (130 `Normal`, 70 `AVC`), limiar 0,10.** O externo só tem a tarefa binária
(D-61). Matriz de confusão: [[115, 15], [5, 65]]. Como cada imagem externa é seu próprio pseudo-paciente, os dois ICs coincidem.

| Linha | Métrica | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) |
|---|---|---|---|
| global | sensibilidade | 0,9286 [0,8714; 0,9857] | 0,9286 [0,8714; 0,9857] |
| global | especificidade | 0,8846 [0,8308; 0,9385] | 0,8846 [0,8308; 0,9385] |
| global | AUC | 0,9651 [0,9359; 0,9870] | 0,9651 [0,9359; 0,9870] |
| global | `acuracia_no_limiar_0.10` | 0,9000 [0,8550; 0,9400] | 0,9000 [0,8550; 0,9400] |

Pseudo-pacientes reamostrados no IC de sensibilidade: 200.

**Plausibilidade.** Os números de teste ficam perto dos de validação v2, sem quebra de pipeline. Na binária, a AUC de validação
foi 0,9942 e a de teste, 0,9846; na ternária, 0,9905 e 0,9813; no subtipo, 0,9938 e 0,9720. Na binária, a sensibilidade de
validação (0,9837) é maior que a de teste (0,9186), e a especificidade (0,9391) é menor que a de teste (0,9672): com o limiar de
Youden da validação, o equilíbrio entre os dois tipos de erro se deslocou no teste, e a AUC, que não depende do limiar,
mudou pouco. No subtipo, a sensibilidade para hemorragia caiu de 0,9577 na validação para 0,8873 no teste, com 16 hemorragias
lidas como isquemia. Essas comparações são sanidade, não resultado, e não selecionam nada.

Fontes da validação: `06.1-RODADA-RESNETS-V2-20261204.md`.

## 6. Seção secundária: o protocolo v1

Esta seção reúne o que foi feito com o split por imagem. Tem papel de contexto e não de resultado principal (D-78).
Os resultados abaixo são do v1: o teste v1 (994 imagens) foi lido uma única vez por modelo em 2026-12-01, e a decisão de
revisar o protocolo veio depois dessa leitura. Por isso, **a sensibilidade sem gêmeos do 06-04 e o diagnóstico D-86 foram calculados
depois de ver o teste**, e nada do v2 (limiar, época, τ, critério de aceite) foi escolhido com base neles. Os ICs do v1 são só
por imagem, e a base não tem `PatientID`: o v1 reamostra fatias vizinhas como se fossem independentes, e seus ICs são
estreitos demais.

### 6.1 Tabelas v1 da Trilha B (05-03)

Teste v1, 994 imagens: 162 `Bleeding`, 168 `Ischemia` e 664 `Normal`. IC por imagem, 95%. Fonte:
`04-experimentos/avaliacao/resultados/resultados.json`.

| Métrica | População | U-Net v1 | nnU-Net v1 |
|---|---|---|---|
| Dice médio por imagem positiva | Bleeding | 0,8313 [0,8029; 0,8569], N 162 | 0,8303 [0,7997; 0,8587], N 162 |
| Dice agregado (razão de somas) | Bleeding | 0,8840 [0,8604; 0,9032], N 162 | 0,8861 [0,8605; 0,9063], N 162 |
| Taxa de FP nas negativas | Normal | 0,0286 [0,0166; 0,0422], N 664 | 0,0196 [0,0105; 0,0316], N 664 |
| Área média predita nas negativas (px) | Normal | 2,87 [1,30; 4,62], N 664 | 6,47 [1,72; 13,00], N 664 |
| Erro de área médio, com sinal (mm²) | Bleeding | −1,00 [−27,80; 20,68], N 162 | −26,63 [−56,54; −2,86], N 162 |
| Erro absoluto de área médio (mm²) | Bleeding | 82,41 [65,17; 104,15], N 162 | 84,51 [64,33; 110,35], N 162 |
| HD95 (mm) | Bleeding | 7,92 [5,87; 10,21], N efetivo 159 de 162 | 8,14 [5,96; 10,67], N efetivo 158 de 162 |
| ASSD (mm) | Bleeding | 1,73 [1,35; 2,16], N efetivo 159 de 162 | 1,64 [1,30; 2,03], N efetivo 158 de 162 |

Neste teste, a U-Net usou limiar 0,45 e o nnU-Net, argmax. As distâncias vêm de 159 positivas (U-Net) e 158 (nnU-Net).

### 6.2 Tabelas v1 da Trilha A (06-04)

Teste v1, IC por imagem, 95%. Fontes: `04-experimentos/avaliacao/resultados/classificacao/*/resultados.json` e `06-04-SUMMARY.md`.

| Tarefa (v1) | N | Sensibilidade | Especificidade | AUC |
|---|---|---|---|---|
| Binária, teste (limiar 0,14) | 994 | 0,9606 [0,9364; 0,9788] | 0,9804 [0,9699; 0,9895] | 0,9945 [0,9888; 0,9984] |
| Ternária, teste, macro OvR (argmax) | 994 | 0,9682 [0,9534; 0,9819] | 0,9843 [0,9772; 0,9907] | 0,9952 [0,9892; 0,9991] |
| Ternária, linha Ischemia | 994 (168 Ischemia) | 0,9583 [0,9286; 0,9821] | 0,9879 [0,9806; 0,9952] | 0,9967 [0,9921; 0,9994] |
| Subtipo, teste (limiar 0,70) | 330 | 0,9444 [0,9074; 0,9753] | 0,9940 [0,9821; 1,0000] | 0,9992 [0,9979; 0,9999] |
| Binária, externo (limiar 0,14) | 200 | 0,9000 [0,8286; 0,9571] | 0,9385 [0,8923; 0,9769] | 0,9811 [0,9629; 0,9936] |

Matrizes de confusão do v1: binária [[651, 13], [13, 317]]; ternária [[653, 9, 2], [5, 161, 2], [5, 1, 156]]; subtipo
[[167, 1], [9, 153]]; externo [[122, 8], [7, 63]].

### 6.3 Sensibilidade sem gêmeos (06-04), calculada depois de ver o teste

Excluídas do teste v1 as imagens com gêmeo (r ≥ 0,95) no treino, os números da Trilha A caem. O critério de gêmeo do 06-04
não exigia a mesma assinatura de aquisição, por isso o resultado não é intercambiável com o diagnóstico D-86 abaixo.

| Tarefa (v1) | Com todas as imagens | Sem as imagens com gêmeo |
|---|---|---|
| Binária, sensibilidade | 0,9606 | 0,9316 |
| Ternária, sensibilidade da classe Ischemia | 0,9583 | 0,9247 |
| Subtipo, sensibilidade | 0,9444 | 0,9072 |
| Binária no externo, sensibilidade | 0,9000 | 0,8679 |

Fonte: `06-04-SUMMARY.md`. Foi uma análise de sensibilidade, feita depois de ver o teste e sem IC próprio.

### 6.4 Diagnóstico do vazamento na Trilha B v1 (D-86), calculado depois de ver o teste

Dice por imagem das 162 positivas do teste v1, separado em com gêmeo e sem gêmeo no treino v1, a partir das máscaras de teste já
gravadas, sem rodar modelo e sem passar pelo registro D-80. Gêmeo é imagem do teste v1 com aresta do grafo (mesma assinatura
e r ≥ limiar) para alguma imagem do treino v1. No teste inteiro há 193 gêmeos a r ≥ 0,95 e 72 a r ≥ 0,98.
IC por imagem, 95%.

| Modelo | r ≥ | n com gêmeo | Dice com gêmeo | n sem gêmeo | Dice sem gêmeo | Diferença (com − sem) |
|---|---|---|---|---|---|---|
| U-Net | 0,95 | 65 | 0,8684 [0,8290; 0,8992] | 97 | 0,8065 [0,7636; 0,8461] | +0,0619 |
| U-Net | 0,98 | 28 | 0,8705 [0,7924; 0,9233] | 134 | 0,8231 [0,7907; 0,8526] | +0,0474 |
| nnU-Net | 0,95 | 65 | 0,8718 [0,8336; 0,9023] | 97 | 0,8025 [0,7570; 0,8448] | +0,0693 |
| nnU-Net | 0,98 | 28 | 0,8647 [0,7852; 0,9217] | 134 | 0,8232 [0,7903; 0,8547] | +0,0416 |

Nos dois modelos e nos dois limiares, as positivas com gêmeo têm Dice médio mais alto. A diferença tem a direção esperada de um
vazamento, mas não é a medida isolada do efeito: as imagens com gêmeo não são uma amostra aleatória do teste, e a diferença não
tem IC nem teste de hipótese. Os ICs dos dois lados se sobrepõem em parte, em especial a r ≥ 0,98, com só 28 imagens com gêmeo.

Fonte: `04-experimentos/avaliacao/resultados/diagnostico-vazamento-v1/diagnostico.json` e `RELATORIO.md`.

## 7. Frases de limitação para o artigo

As frases abaixo estão prontas para o texto. Cada uma traz a fonte do número.

1. **Sem identificador de paciente.** "A base não traz identificador de paciente. As imagens foram agrupadas em pseudo-pacientes
   por uma regra de pixels, com a mesma assinatura de aquisição DICOM e correlação de Pearson r ≥ 0,90 sobre a imagem reduzida a
   64 × 64 na janela de 40/80 HU, e cada grupo foi alocado inteiro a um único lado do split. Um pseudo-paciente não é um paciente:
   a regra pode reunir pacientes diferentes e pode deixar fatias do mesmo paciente em grupos separados."

2. **Vazamento residual abaixo de τ.** "Nenhuma imagem de validação ou de teste tem par com r ≥ 0,90 no treino (0 de 947 e 0
   de 948), o que vale por construção. A auditoria visual que fixou τ não amostrou pares com r < 0,90, e na faixa [0,90; 0,93)
   8 dos 10 julgamentos válidos foram 'mesmo paciente'. Pode, portanto, restar vazamento abaixo de τ, de tamanho desconhecido.
   O split agrupado reduz o vazamento do protocolo por imagem, mas não o elimina." (`validacao_v2.txt`, `calibracao_tau.json`)

3. **Calibração de τ.** "O τ foi calibrado por auditoria visual às cegas de 60 pares, julgados por uma única avaliadora, sem
   medida de concordância entre avaliadores. A condição de confiabilidade na faixa mais alta passou por margem mínima (10 de 11
   julgamentos válidos, contra o limite de 90%), e a fração de pares do mesmo paciente não cresce de forma monotônica com r."
   (`calibracao_tau.json`)

4. **Tamanho do teste.** "O teste v2 tem 948 imagens (142 com hemorragia, 165 com isquemia e 641 normais), contra 994 no protocolo
   por imagem. As larguras dos intervalos de confiança não são comparáveis de forma direta entre os dois protocolos."
   (`resultados-v2/resultados.json`)

5. **Custo da exclusão por paciente externo (D-85).** "Para tornar a validação externa independente do pool interno ao nível de
   τ, 84 pseudo-pacientes internos, com 317 imagens, foram excluídos de todos os splits. O custo foi de 7,49% das imagens com
   lesão do pool, e de 11,73% das imagens de hemorragia." (`contaminacao_externa.json`)

6. **Validação externa.** "A validação externa cobre só a tarefa binária (AVC × normal): a External_Test não tem rótulo de
   subtipo. Cada imagem externa é seu próprio pseudo-paciente, e a independência em relação ao treino vale ao nível de τ, com
   a ressalva do item 2." (`06.1-RETREINO-V2.md`, `classificacao-v2/binaria-externo`)

7. **Subtipo.** "O subtipo é isquemia contra hemorragia, com `Bleeding = 1`; a base não tem rótulo de subtipo de hemorragia, e o
   subtipo foi avaliado só em imagens com AVC verdadeiro (desempenho condicional, não cascata com a binária)." (D-60)

8. **Unidade do IC.** "Os intervalos de confiança principais reamostram imagens. Como fatias do mesmo pseudo-paciente são
   correlacionadas, esses intervalos tendem a ser estreitos demais. O intervalo que reamostra pseudo-pacientes é reportado como
   análise de sensibilidade e foi igual ou mais largo em 47 das 53 comparações, mas não em todas: no ASSD pareado da
   Trilha B, por exemplo, ficou mais estreito." (`resultados-v2/resultados.json`, `classificacao-v2/*/resultados.json`)

9. **Uma execução por modelo e seleção na validação.** "Cada modelo tem uma única execução de treino lida no teste. Para a U-Net,
   houve uma réplica com a mesma configuração, descartada na validação antes de qualquer leitura do teste. O limiar escolhido
   (0,87) vem de uma curva de Dice quase plana, e a taxa de falso positivo nas negativas variou entre as duas execuções (3,1% e
   6,1% na validação), de modo que a diferença de taxa de falso positivo entre U-Net e nnU-Net não deve ser atribuída à
   arquitetura." (`06.1-RODADA-UNET-V2-20261206.md`)

10. **Comparação entre arquiteturas.** "O intervalo pareado da diferença entre o nnU-Net e a U-Net diz se a diferença é consistente
    sob reamostragem deste teste, com estas duas execuções, num único split. Um intervalo que exclui zero não é evidência de
    superioridade geral de uma arquitetura, e um intervalo que contém zero não prova equivalência." (D-66)

11. **Desvios do 70/15/15.** "As proporções 70/15/15 são aproximadas, porque o sorteio é de grupos inteiros. O maior desvio por
    classe é o da isquemia no treino, de −2,70 imagens em relação ao alvo." (`estratos.json`, D-73)

12. **Protocolo v1.** "Os resultados do protocolo por imagem foram lidos no teste v1 uma única vez e são reportados como análise
    secundária. A revisão do protocolo foi motivada pela auditoria de vazamento entre pacientes, e não pelo desempenho. A
    sensibilidade sem gêmeos e o diagnóstico do vazamento na segmentação foram calculados depois de ver o teste v1 e não
    selecionaram nenhuma escolha do protocolo v2." (D-78, D-86)
