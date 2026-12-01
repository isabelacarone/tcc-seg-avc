# Relatório de avaliação de segmentação: teste congelado, Trilha B

**Fase 5, plano 05-03. Requisitos AVAL-01 a AVAL-05.** Gerado em 2026-12-01.

Todos os números deste relatório foram lidos de `resultados.json`, na mesma pasta. Nenhum foi
digitado de memória. O `resultados.json` e o `resultados.csv` saem de uma única execução de
`04-experimentos/avaliacao/avaliar.py`, com semente 42, no commit `00a9f37` e com a árvore limpa
(`proveniencia.commit_git`, `proveniencia.arvore_suja = false`). Os ICs são de 95%, por bootstrap
percentil com 2.000 réplicas, e aparecem como `estimativa [inferior; superior]`.

## 1. Procedimento

**Teste congelado.** São as 994 imagens com `split == "teste"` em
`02-dados/splits/split_interno.csv`, congelado no commit `6c8aa4b` (sha256 do CSV em
`proveniencia.sha256_split`): 162 `Bleeding`, 168 `Ischemia` e 664 `Normal` (`composicao`). Cada
modelo leu o teste **uma única vez**, em 2026-12-01, pelo pacote `avaliacao/` e com a árvore git
limpa (ver `05-01-SUMMARY.md`). Esta avaliação não toca pixel de imagem. Ela compara as máscaras
já congeladas em disco com a referência do cache `preproc/v1`.

**Pareamento.** Os dois modelos são pareados pela chave `(grupo, id)`, com asserção de que os
conjuntos de chaves dos dois `predicoes.csv` e do split são iguais. A ordem de diretório nunca
entra no pareamento. A área de cada máscara lida também é conferida contra a coluna
`area_predita_px` do índice.

**Populações.** Separadas pela coluna `classe`:

- **Positivas (AVAL-01): as 162 `Bleeding`.** A coluna `alvo_trilha_b` não é usada, porque ela
  também é `true` nas 168 `Ischemia` anotadas (armadilha da D-35).
- **Negativas (AVAL-02): as 664 `Normal`.**
- **Linha descritiva (D-68): as 168 `Ischemia`.** Fica fora do denominador da AVAL-02.

**Modelos e proveniência** (`modelos.<rótulo>.predicoes`):

| Campo | U-Net de referência | nnU-Net 2D |
|---|---|---|
| Predições | `tcc-runs\unet-base-20261115-202130\predicoes\teste\` | `tcc-runs\nnunet\execucao-referencia\predicoes\teste\` |
| Checkpoint | `unet-base-20261115-202130\melhor.pth` | `nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d\fold_0\checkpoint_final.pth` |
| Época | 64 | 250 |
| Decisão | limiar 0,45, calibrado na validação | `argmax` (`limiar: null`, `limiar_calibrado: false`) |
| Inferência | determinística (cuDNN determinístico) | `cudnn_benchmark: true`, TTA por espelhamento, sem pós-processamento |
| sha256 do `predicoes.csv` | `e7cabe40a505…` | `cb8329715a87…` |
| sha256 do `predicoes.json` | `0da3095ef00f…` | `7624ec5c766c…` |

Os hashes completos e o conteúdo integral de cada `predicoes.json` estão em `resultados.json`.
`C:\dev\uvv\tcc-runs` é uma junção para `D:\tcc-runs`, então caminhos em `D:` apontam para os
mesmos arquivos.

**Região de pad (D-70).** Nenhuma métrica mascara a faixa de pad. Uma predição fora da região
válida conta como erro do modelo, como já acontecia na validação, na escolha do `melhor.pth` e na
calibração do limiar. **41 imagens do teste** têm região válida menor que a matriz de 512 × 512
(`regiao_valida.n_menor_que_a_matriz`): 5 `Bleeding`, 30 `Normal` e 6 `Ischemia`.

## 2. Convenções que mudam o número

Sem estas convenções, os números não podem ser reproduzidos por terceiros. As mesmas frases
estão gravadas em `resultados.json` (`convencoes`).

- **Dice.** Calculado sobre máscaras binárias já limiarizadas, nunca sobre probabilidades, e
  **sem epsilon de suavização**: Dice = 2|P∩R| / (|P| + |R|). O caso 0/0 recebe um valor
  declarado (`vazio_vazio = 1,0`), mas nunca acontece nas positivas, que sempre têm lesão
  anotada. O **Dice médio por imagem** é a métrica da AVAL-01. O **Dice agregado** é a razão de
  somas, soma(2|P∩R|) / soma(|P| + |R|), e não a média dos Dices. O IC do agregado recalcula a
  razão em cada réplica.
- **Falso positivo.** Uma imagem é falso positivo quando tem **≥ 1 pixel** predito como
  hemorragia. Não há limiar de tamanho nem de componente conexo.
- **Erro de área.** (|P| − |R|) × espaçamento de linha × espaçamento de coluna, em mm², **com
  sinal**: negativo quando o modelo subestima a lesão. O erro absoluto é a média de |erro|.
- **HD95.** Percentil 95, com interpolação linear, do vetor **concatenado** d(P→R) ∪ d(R→P). É a
  convenção do medpy e do nnU-Net. Não se usa o máximo dos dois percentis.
- **ASSD.** É a **média das duas médias**, (média de d(P→R) + média de d(R→P)) / 2, como no
  medpy. Não se usa a média agrupada dos dois vetores.
- **Bordas e distâncias.** A borda é interna, obtida por erosão com conectividade 1 (uma
  iteração, `border_value = 0`). As distâncias são euclidianas e saem em **mm** porque o
  espaçamento entra no `sampling` da transformada de distância, e não como fator aplicado depois.
  O espaçamento vem das colunas `spacing_efetivo_linha` e `spacing_efetivo_coluna` do CSV de
  split, sem recálculo.
- **Casos de distância (D-65).** HD95 e ASSD só são calculados quando predição e referência
  existem as duas. Uma positiva que o modelo deixou vazia sai da média de distância e é contada
  como excluída. No Dice médio, ela entra com Dice 0.
- **Bootstrap (D-67).** 2.000 réplicas, método percentil, IC de 95%, unidade de reamostragem =
  imagem, semente 42, com um gerador próprio por chamada.
- **Comparação (D-66).** IC pareado da diferença **nnU-Net − U-Net**: em cada réplica, o mesmo
  vetor de índices de imagem é aplicado aos dois modelos.

## 3. Resultados por modelo (AVAL-01, AVAL-02, AVAL-03)

Origem: `resultados.json` → `modelos.<rótulo>.metricas`. Cada célula traz o N sobre o qual a
métrica foi calculada. Nas distâncias, a célula traz o N efetivo e o número de excluídos.

| Métrica | População | U-Net | nnU-Net |
|---|---|---|---|
| Dice médio por imagem positiva | Bleeding | 0,8313 [0,8029; 0,8569], N 162 | 0,8303 [0,7997; 0,8587], N 162 |
| Dice agregado (razão de somas) | Bleeding | 0,8840 [0,8604; 0,9032], N 162 | 0,8861 [0,8605; 0,9063], N 162 |
| Taxa de FP nas negativas | Normal | 0,0286 [0,0166; 0,0422], N 664 | 0,0196 [0,0105; 0,0316], N 664 |
| Área média predita nas negativas (px) | Normal | 2,87 [1,30; 4,62], N 664 | 6,47 [1,72; 13,00], N 664 |
| Erro de área médio, com sinal (mm²) | Bleeding | −1,00 [−27,80; 20,68], N 162 | −26,63 [−56,54; −2,86], N 162 |
| Erro absoluto de área médio (mm²) | Bleeding | 82,41 [65,17; 104,15], N 162 | 84,51 [64,33; 110,35], N 162 |
| HD95 (mm) | Bleeding | 7,92 [5,87; 10,21], N efetivo 159 de 162 (3 excluídos) | 8,14 [5,96; 10,67], N efetivo 158 de 162 (4 excluídos) |
| ASSD (mm) | Bleeding | 1,73 [1,35; 2,16], N efetivo 159 de 162 (3 excluídos) | 1,64 [1,30; 2,03], N efetivo 158 de 162 (4 excluídos) |

**Linha descritiva das `Ischemia` (D-68).** Não é a taxa de FP da AVAL-02: mostra a fração das
168 isquemias em que o modelo predisse ≥ 1 pixel de hemorragia, um erro clinicamente diferente
do FP numa imagem normal (`modelos.<rótulo>.descritivas_isquemia`).

| Linha descritiva (D-68) | População | U-Net | nnU-Net |
|---|---|---|---|
| Fração com ≥ 1 px predito | Ischemia | 0,2083 [0,1488; 0,2738], N 168 | 0,0893 [0,0476; 0,1310], N 168 |
| Área média predita (px) | Ischemia | 77,24 [24,55; 157,66], N 168 | 25,70 [9,36; 47,28], N 168 |

Os ICs individuais de HD95 e ASSD usam o subconjunto avaliável **de cada modelo** (D-69): 159
casos para a U-Net e 158 para o nnU-Net.

## 4. Comparação pareada (D-66)

Origem: `resultados.json` → `comparacao.metricas`. A diferença é **nnU-Net − U-Net**
(`comparacao.sentido`). Diferença negativa em Dice significa nnU-Net menor. Diferença negativa em
FP, área ou distância significa nnU-Net menor.

| Métrica | Diferença [IC 95% pareado] | N |
|---|---|---|
| Dice médio por imagem positiva | −0,0010 [−0,0128; 0,0108] | N 162 |
| Dice agregado (razão de somas) | 0,0021 [−0,0025; 0,0070] | N 162 |
| Taxa de FP nas negativas | −0,0090 [−0,0211; 0,0030] | N 664 |
| Área média predita nas negativas (px) | 3,60 [−0,84; 9,52] | N 664 |
| Erro de área médio, com sinal (mm²) | −25,63 [−38,20; −11,71] | N 162 |
| Erro absoluto de área médio (mm²) | 2,10 [−7,53; 11,71] | N 162 |
| HD95 (mm) | 0,45 [−0,96; 2,01] | N efetivo pareado 158 de 162 (4 excluídos; individuais: U-Net 159, nnU-Net 158) |
| ASSD (mm) | 0,04 [−0,19; 0,29] | N efetivo pareado 158 de 162 (4 excluídos; individuais: U-Net 159, nnU-Net 158) |

**Por que há três N diferentes nas distâncias (D-69).** O IC individual de cada modelo usa todos
os casos em que *aquele* modelo produziu contorno: 159 para a U-Net e 158 para o nnU-Net. O IC
pareado só pode usar os casos em que **ambos** produziram contorno na mesma imagem, porque compara
a mesma imagem nos dois modelos. Por isso o N pareado (158) nunca passa do menor dos dois
individuais. Aqui ele coincide com o do nnU-Net porque as 3 positivas que a U-Net deixou vazias
estão entre as 4 que o nnU-Net deixou vazias. Não é erro de contagem.

Nota de implementação: para o Dice agregado, que é razão de somas e não média, o IC pareado da
diferença sai de `bootstrap.ic_de_metrica` sobre os índices das imagens. É o mesmo sorteio de
índices da forma pareada, aplicado aos dois modelos, com as duas razões recalculadas em cada
réplica. Nenhuma réplica foi descartada (`n_descartes = 0`).

## 5. Limitações: as três declarações obrigatórias (AVAL-05)

**(a) O N efetivo acompanha toda métrica de distância (D-65).** HD95 e ASSD medem distância entre
contornos e só existem quando predição e referência são ambas não vazias. Uma positiva que o
modelo deixou vazia é excluída da média de distância. Isso favorece, em distância, um modelo que
prediz vazio com frequência, porque os casos difíceis que ele omite somem justamente da métrica
que mediria o erro deles. Por isso o N efetivo vem ao lado de cada número. No HD95 e no ASSD
da U-Net, o N efetivo é 159 de 162 positivas (3 excluídas). No HD95 e no ASSD do nnU-Net, o N
efetivo é 158 de 162 (4 excluídas). Nos ICs pareados de HD95 e ASSD, o N efetivo é 158, a
interseção dos dois subconjuntos. As positivas omitidas não somem da avaliação: entram com
Dice 0 no Dice médio por imagem.

**(b) O IC da diferença não é evidência de superioridade de arquitetura (D-66).** O IC pareado
diz se a diferença entre os dois modelos é consistente sob reamostragem **deste** teste, com
**estas** duas execuções de treino. A comparação tem um único split, uma única semente de treino
por modelo e nenhum ID de paciente. Uma diferença cujo IC exclui zero
**não é evidência de superioridade** geral de uma arquitetura sobre a outra. E um IC que contém
zero não prova equivalência. O caso mais claro nesta tabela é o erro de área com sinal: o nnU-Net subestima mais
a lesão (−25,63 mm² [−38,20; −11,71]). Isso descreve estes dois modelos neste teste, não as
arquiteturas U-Net e nnU-Net em geral.

**(c) A base não tem `PatientID`, e o bootstrap por imagem subestima a largura do IC (D-67).** O
Brain Stroke CT Dataset v3 é anonimizado sem identificador de paciente. Por isso a unidade de
reamostragem do bootstrap é a imagem: é a única que os metadados permitem, não uma escolha
estatística. Fatias do mesmo paciente são correlacionadas, podem cair juntas na mesma
reamostragem e entram como se fossem independentes. Assim a variabilidade entre pacientes fica
sub-representada, e o bootstrap **subestima a largura do IC**: os intervalos reais são mais
largos que os reportados. O mesmo motivo faz o split ser por imagem, então fatias de um paciente
do teste podem ter vizinhas no treino. Isso não é corrigível com estes metadados. Fica declarado.

## 6. Limitações herdadas (registradas no STATE.md)

- **Contaminação da base pública.** `Bleeding/12002` é idêntico, byte a byte no `PixelData`, a
  `External_Test/15325`. O conjunto externo da base não é totalmente independente do pool de
  treino. A cópia de `Bleeding` saiu do pool inteiro (D-23, `exclusoes.csv`, escopo `total`) e não
  está neste teste. A contaminação é propriedade da base e precisa constar nas limitações do
  artigo.
- **Teto empírico do Dice.** Nas 5 imagens duplicadas que foram anotadas duas vezes, o Dice entre
  as duas anotações vai de 0,8365 a 0,9749. Diferenças de Dice muito menores que essa
  variabilidade inter-anotação não têm leitura clínica.
- **As 7 exclusões por máscara vazia.** São 7 imagens com `Stroke = 1` e sem anotação, todas da
  `External_Test`, fora da Trilha B (D-26 remedido em 02-04). Nenhuma está em `Bleeding` nem
  neste teste, mas a regra precisa constar no tratamento de dados.

## 7. Leitura do resultado

A pergunta do protocolo é **"está na faixa?", não "qual ganhou?"** (P5, `04-VALIDATION.md`).

- **Sanidade, nunca resultado.** O Dice médio por imagem de teste ficou em 0,8313 para a U-Net e
  0,8303 para o nnU-Net. O Dice de validação da U-Net de referência
  (`unet-base-20261115-202130`, época 64) foi 0,8487. O das `Bleeding` na validação do nnU-Net,
  registrado como sanidade no 04-09, foi 0,836. Os dois números de teste estão na faixa dos de
  validação, um pouco abaixo, como se espera de dados que não participaram da seleção do
  checkpoint nem da calibração do limiar. A taxa de FP de teste da U-Net (0,0286) também está na
  faixa da de validação (0,0331). Nada indica vazamento nem quebra de pipeline.
- **Os dois modelos estão na mesma faixa.** As diferenças pareadas de Dice médio, Dice agregado,
  taxa de FP, erro absoluto de área, HD95 e ASSD têm IC que contém zero. A única diferença com IC
  que exclui zero é o erro de área com sinal: o nnU-Net subestima mais a área. Pela declaração
  (b), isso descreve estas duas execuções neste teste.
- **Na linha descritiva das `Ischemia`**, a U-Net prediz algum pixel de hemorragia em 20,8% das
  isquemias, contra 8,9% do nnU-Net. É informação adicional da D-68 para a discussão, não uma
  segunda taxa de FP.
