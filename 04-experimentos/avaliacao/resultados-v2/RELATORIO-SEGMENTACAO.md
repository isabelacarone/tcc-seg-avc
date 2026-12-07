# Relatório de avaliação de segmentação: teste v2 congelado, Trilha B

**Fase 06.1, plano 06.1-17. Requisitos AVAL-01 a AVAL-05, protocolo v2.** Leitura do teste em 2026-12-07.

Este é o resultado principal da Trilha B (D-78). O relatório da Fase 5, com o split por imagem (v1), continua em
`../resultados/RELATORIO-SEGMENTACAO.md` e entra no artigo como análise secundária, explicada em
`../REVISAO-PROTOCOLO-V2.md`. Os dois relatórios não descrevem a mesma partição e não devem ser comparados número a número.

Todos os números deste relatório foram lidos de `resultados.json`, na mesma pasta, e conferidos por script contra esse
arquivo antes da aprovação. O `resultados.json` e o `resultados.csv` saem de uma única execução de
`04-experimentos/avaliacao/avaliar.py`, com semente 42, no commit `d3d9280` e com a árvore limpa
(`proveniencia.commit_git`, `proveniencia.arvore_suja = false`). Os ICs são de 95%, por bootstrap percentil com 2.000
réplicas, e aparecem como `estimativa [inferior; superior]`. Cada resultado traz dois ICs: o **IC por imagem**, que é o
principal (D-67), e o **IC por pseudo-paciente**, que é análise de sensibilidade (D-79).

## 1. Procedimento

**Teste congelado.** São as 948 imagens com `split == "teste"` em `02-dados/splits/v2/split_interno.csv`, congelado no
commit `dea9620` (sha256 do CSV em `proveniencia.sha256_split`): 142 `Bleeding`, 165 `Ischemia` e 641 `Normal`
(`composicao`). O teste v1 tinha 994 imagens. A diferença vem do pool interno, que encolheu com a exclusão de 317 imagens
pela D-85 (ver a seção 5), e do sorteio 70/15/15 refeito sobre ele. Cada modelo leu o teste **uma única vez**, em 2026-12-07,
pelo pacote `avaliacao/`, com a árvore git limpa e sob o registro global de leituras (D-80). As reservas gravadas estão em
`proveniencia.reservas_leitura`, e o diário das leituras, em `LEITURAS-TESTE-V2.md`. Esta avaliação não toca pixel de
imagem: compara as máscaras já gravadas em disco com a referência do cache `preproc/v1`.

**Pareamento.** Os dois modelos são pareados pela chave `(grupo, id)`, com asserção de que os conjuntos de chaves dos dois
`predicoes.csv` e do split são iguais. A ordem de diretório nunca entra no pareamento. A área de cada máscara lida também é
conferida contra a coluna `area_predita_px` do índice.

**Populações.** Separadas pela coluna `classe`:

- **Positivas (AVAL-01): as 142 `Bleeding`.** A coluna `alvo_trilha_b` não é usada, porque ela também é `true` nas
  `Ischemia` anotadas (armadilha da D-35).
- **Negativas (AVAL-02): as 641 `Normal`.**
- **Linha descritiva (D-68): as 165 `Ischemia`.** Fica fora do denominador da AVAL-02.

**Pseudo-pacientes (D-79).** A coluna `pseudo_paciente` vem de `02-dados/splits/v2/pseudo_pacientes.csv` (sha256 em
`proveniencia.pseudo_pacientes.sha256`). No teste, as positivas pertencem a 66 pseudo-pacientes e as negativas, a
520. O IC por pseudo-paciente reamostra grupos, estratificados pela classe do grupo, com as mesmas 2.000 réplicas e a
mesma semente. A estimativa pontual é a mesma do IC por imagem.

**Modelos e proveniência** (`modelos.<rótulo>.predicoes`):

| Campo | U-Net de referência | nnU-Net 2D |
|---|---|---|
| Predições | `tcc-runs\unet-base-v2-20261203-232414\predicoes\teste\` | `tcc-runs\nnunet\execucao-referencia-v2\predicoes\teste\` |
| Checkpoint | `unet-base-v2-20261203-232414\melhor.pth` | `nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d\fold_0\checkpoint_final.pth` (Dataset502) |
| Época | 26 | 250 |
| Decisão | limiar 0,87, calibrado na validação v2 | `argmax` (`limiar: null`, `limiar_calibrado: false`) |
| Inferência | determinística (cuDNN determinístico) | `cudnn_benchmark: true`, TTA por espelhamento, sem pós-processamento |
| sha256 do checkpoint | `65e7d9b903f6…` | `a4550408ed72…` |
| sha256 do `predicoes.csv` | `826f1c907f95…` | `81f6a6d1901d…` |
| sha256 do `predicoes.json` | `2562a19845a2…` | `8a7dc7591cf1…` |

Os hashes completos e o conteúdo integral de cada `predicoes.json` estão em `resultados.json` (os do checkpoint, no
diário das leituras). `C:\dev\uvv\tcc-runs` é uma junção para `D:\tcc-runs`, então caminhos em `D:` apontam para os
mesmos arquivos.

A U-Net desta tabela é a rodada de treino de 2026-12-03. Uma segunda rodada, de 2026-12-06, com a mesma configuração e a
mesma semente, calibrou limiar 0,80 e não foi ao teste. A escolha entre as duas foi da pesquisadora, em 2026-12-07,
antes da leitura, olhando só a validação. Está detalhada em `../REVISAO-PROTOCOLO-V2.md`.

**Região de pad (D-70).** Nenhuma métrica mascara a faixa de pad. Uma predição fora da região válida conta como erro do
modelo, como na validação, na escolha do `melhor.pth` e na calibração do limiar. **44 imagens do teste** têm região
válida menor que a matriz de 512 × 512 (`regiao_valida.n_menor_que_a_matriz`): 1 `Bleeding`, 35 `Normal` e
8 `Ischemia`.

## 2. Convenções que mudam o número

Sem estas convenções, os números não podem ser reproduzidos por terceiros. São as do relatório v1, sem alteração, e as
mesmas frases estão gravadas em `resultados.json` (`convencoes`).

- **Dice.** Calculado sobre máscaras binárias já limiarizadas, nunca sobre probabilidades, e **sem epsilon de
  suavização**: Dice = 2|P∩R| / (|P| + |R|). O caso 0/0 recebe um valor declarado (`vazio_vazio = 1,0`), mas nunca acontece
  nas positivas, que sempre têm lesão anotada. O **Dice médio por imagem** é a métrica da AVAL-01. O **Dice agregado** é a
  razão de somas, soma(2|P∩R|) / soma(|P| + |R|), e não a média dos Dices. O IC do agregado recalcula a razão em cada
  réplica.
- **Falso positivo.** Uma imagem é falso positivo quando tem **≥ 1 pixel** predito como hemorragia. Não há limiar de
  tamanho nem de componente conexo.
- **Erro de área.** (|P| − |R|) × espaçamento de linha × espaçamento de coluna, em mm², **com sinal**: negativo quando o
  modelo subestima a lesão. O erro absoluto é a média de |erro|.
- **HD95.** Percentil 95, com interpolação linear, do vetor **concatenado** d(P→R) ∪ d(R→P), como no medpy e no nnU-Net.
  Não se usa o máximo dos dois percentis.
- **ASSD.** É a **média das duas médias**, (média de d(P→R) + média de d(R→P)) / 2, como no medpy.
- **Bordas e distâncias.** A borda é interna, obtida por erosão com conectividade 1 (uma iteração, `border_value = 0`).
  As distâncias são euclidianas e saem em **mm**, porque o espaçamento entra no `sampling` da transformada de distância.
  O espaçamento vem das colunas `spacing_efetivo_linha` e `spacing_efetivo_coluna` do CSV de split, sem recálculo.
- **Casos de distância (D-65).** HD95 e ASSD só são calculados quando predição e referência existem as duas. Uma positiva
  que o modelo deixou vazia sai da média de distância e é contada como excluída. No Dice médio, ela entra com Dice 0.
- **Bootstrap (D-67, D-79).** 2.000 réplicas, método percentil, IC de 95%, semente 42, com um gerador próprio por
  chamada. A unidade de reamostragem do IC principal é a **imagem**. No IC de sensibilidade é o **pseudo-paciente**,
  estratificado pela classe do grupo.
- **Comparação (D-66).** IC pareado da diferença **nnU-Net − U-Net**: em cada réplica, o mesmo vetor de índices é aplicado
  aos dois modelos.

## 3. Resultados por modelo (AVAL-01, AVAL-02, AVAL-03)

Origem: `resultados.json` → `modelos.<rótulo>.metricas` (IC por imagem) e
`modelos.<rótulo>.sensibilidade_por_pseudo_paciente.metricas` (IC por pseudo-paciente). Cada linha traz o N sobre o qual a
métrica foi calculada e o número de pseudo-pacientes reamostrados. Nas distâncias, o N é o efetivo, com o número de
excluídos.

### U-Net

| Métrica | População | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade, D-79) | N | Grupos |
|---|---|---|---|---|---|
| Dice médio por imagem positiva | Bleeding | 0,7846 [0,7452; 0,8216] | 0,7846 [0,7291; 0,8383] | 142 | 66 |
| Dice agregado (razão de somas) | Bleeding | 0,8549 [0,8236; 0,8801] | 0,8549 [0,8008; 0,8940] | 142 | 66 |
| Taxa de FP nas negativas | Normal | 0,0250 [0,0140; 0,0374] | 0,0250 [0,0137; 0,0380] | 641 | 520 |
| Área média predita nas negativas (px) | Normal | 4,42 [1,74; 8,12] | 4,42 [1,77; 8,09] | 641 | 520 |
| Erro de área médio, com sinal (mm²) | Bleeding | −36,49 [−63,64; −13,59] | −36,49 [−76,18; −9,25] | 142 | 66 |
| Erro absoluto de área médio (mm²) | Bleeding | 82,55 [62,95; 105,31] | 82,55 [58,77; 117,08] | 142 | 66 |
| HD95 (mm) | Bleeding | 7,48 [5,70; 9,43] | 7,48 [5,25; 9,84] | 136 de 142 (6 excluídos) | 62 |
| ASSD (mm) | Bleeding | 1,67 [1,30; 2,15] | 1,67 [1,22; 2,18] | 136 de 142 (6 excluídos) | 62 |

### nnU-Net

| Métrica | População | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade, D-79) | N | Grupos |
|---|---|---|---|---|---|
| Dice médio por imagem positiva | Bleeding | 0,7948 [0,7560; 0,8306] | 0,7948 [0,7394; 0,8467] | 142 | 66 |
| Dice agregado (razão de somas) | Bleeding | 0,8625 [0,8302; 0,8889] | 0,8625 [0,8076; 0,9032] | 142 | 66 |
| Taxa de FP nas negativas | Normal | 0,0125 [0,0047; 0,0218] | 0,0125 [0,0047; 0,0221] | 641 | 520 |
| Área média predita nas negativas (px) | Normal | 2,93 [0,85; 5,88] | 2,93 [0,70; 5,83] | 641 | 520 |
| Erro de área médio, com sinal (mm²) | Bleeding | −41,69 [−71,47; −16,81] | −41,69 [−88,68; −6,99] | 142 | 66 |
| Erro absoluto de área médio (mm²) | Bleeding | 88,99 [67,31; 116,11] | 88,99 [60,79; 128,74] | 142 | 66 |
| HD95 (mm) | Bleeding | 8,40 [6,11; 11,05] | 8,40 [5,10; 12,70] | 135 de 142 (7 excluídos) | 62 |
| ASSD (mm) | Bleeding | 1,84 [1,40; 2,37] | 1,84 [1,24; 2,56] | 135 de 142 (7 excluídos) | 62 |

**Linha descritiva das `Ischemia` (D-68).** Não é a taxa de FP da AVAL-02: mostra a fração das 165 isquemias em que o
modelo predisse ≥ 1 pixel de hemorragia, um erro clinicamente diferente do FP numa imagem normal
(`modelos.<rótulo>.descritivas_isquemia`).

| Linha descritiva (D-68) | População | Modelo | IC por imagem (principal) | IC por pseudo-paciente (sensibilidade) | N | Grupos |
|---|---|---|---|---|---|---|
| Fração com ≥ 1 px predito | Ischemia | U-Net | 0,0909 [0,0485; 0,1394] | 0,0909 [0,0273; 0,1812] | 165 | 62 |
| Fração com ≥ 1 px predito | Ischemia | nnU-Net | 0,0606 [0,0303; 0,0970] | 0,0606 [0,0216; 0,1014] | 165 | 62 |
| Área média predita (px) | Ischemia | U-Net | 45,99 [10,02; 94,33] | 45,99 [3,02; 130,08] | 165 | 62 |
| Área média predita (px) | Ischemia | nnU-Net | 9,47 [2,97; 19,00] | 9,47 [2,11; 16,51] | 165 | 62 |

Os ICs individuais de HD95 e ASSD usam o subconjunto avaliável **de cada modelo** (D-69): 136 casos para a U-Net e
135 para o nnU-Net.

## 4. Comparação pareada (D-66)

Origem: `resultados.json` → `comparacao.metricas` e `comparacao.sensibilidade_por_pseudo_paciente.metricas`. A diferença é
**nnU-Net − U-Net** (`comparacao.sentido`). Diferença negativa em Dice significa nnU-Net menor. Diferença negativa em FP,
área ou distância significa nnU-Net menor.

| Métrica | Diferença, IC por imagem (principal) | Diferença, IC por pseudo-paciente (sensibilidade) | N | Grupos |
|---|---|---|---|---|
| Dice médio por imagem positiva | 0,0102 [−0,0093; 0,0303] | 0,0102 [−0,0092; 0,0313] | 142 | 66 |
| Dice agregado (razão de somas) | 0,0076 [−0,0017; 0,0176] | 0,0076 [−0,0035; 0,0181] | 142 | 66 |
| Taxa de FP nas negativas | −0,0125 [−0,0250; −0,0016] | −0,0125 [−0,0246; −0,0016] | 641 | 520 |
| Área média predita nas negativas (px) | −1,49 [−3,91; 0,64] | −1,49 [−3,87; 0,81] | 641 | 520 |
| Erro de área médio, com sinal (mm²) | −5,20 [−17,45; 6,92] | −5,20 [−24,55; 10,47] | 142 | 66 |
| Erro absoluto de área médio (mm²) | 6,44 [−4,51; 16,92] | 6,44 [−5,49; 18,69] | 142 | 66 |
| HD95 (mm) | 1,10 [−0,92; 3,17] | 1,10 [−0,89; 3,74] | N efetivo pareado 134 de 142 (8 excluídos; individuais: U-Net 136, nnU-Net 135) | 61 |
| ASSD (mm) | 0,21 [−0,11; 0,60] | 0,21 [−0,04; 0,50] | N efetivo pareado 134 de 142 (8 excluídos; individuais: U-Net 136, nnU-Net 135) | 61 |

**Por que há três N diferentes nas distâncias (D-69).** O IC individual de cada modelo usa todos os casos em que *aquele*
modelo produziu contorno: 136 para a U-Net e 135 para o nnU-Net. O IC pareado só pode usar os casos em que
**ambos** produziram contorno na mesma imagem: 134 (`n_pareado`). Por isso o N pareado nunca passa do menor dos dois
individuais. A diferença entre o menor individual (135) e o pareado (134) é a de uma positiva que o nnU-Net
contornou e a U-Net deixou vazia. Não é erro de contagem.

Nota de implementação: para o Dice agregado, que é razão de somas e não média, o IC pareado da diferença sai de
`bootstrap.ic_de_metrica` sobre os índices das imagens, com as duas razões recalculadas em cada réplica. Nenhuma réplica
foi descartada (`n_descartes = 0`).

## 5. Limitações: as declarações obrigatórias (AVAL-05)

**(a) O N efetivo acompanha toda métrica de distância (D-65).** HD95 e ASSD medem distância entre contornos e só existem
quando predição e referência são ambas não vazias. Uma positiva que o modelo deixou vazia é excluída da média de
distância, o que favorece, em distância, um modelo que prediz vazio com frequência: os casos difíceis que ele omite somem
justamente da métrica que mediria o erro deles. Por isso o N efetivo vem ao lado de cada número. No HD95 e no ASSD da
U-Net, o N efetivo é 136 de 142 positivas (6 excluídas). No HD95 e no ASSD do nnU-Net, é 135 de 142
(7 excluídas). Nos ICs pareados, é 134 de 142 (8 excluídas), a interseção dos dois subconjuntos. As positivas omitidas não somem da avaliação: entram com Dice 0 no Dice médio
por imagem.

**(b) O IC da diferença não é evidência de superioridade de arquitetura (D-66).** O IC pareado diz se a diferença entre os
dois modelos é consistente sob reamostragem **deste** teste, com **estas** duas execuções de treino. A comparação tem um
único split, uma única execução de treino escolhida por modelo (a réplica da U-Net foi descartada na validação) e nenhum ID de
paciente. Uma diferença cujo IC exclui zero não é
evidência de superioridade geral de uma arquitetura sobre a outra, e um IC que contém zero não prova equivalência. Aqui
a única diferença com IC que exclui zero, nos dois ICs, é a taxa de FP nas negativas (−0,0125 [−0,0250; −0,0016] por imagem e −0,0125 [−0,0246; −0,0016] por pseudo-paciente, nnU-Net menor). Ela
precisa de uma ressalva adicional: o limiar da U-Net foi escolhido numa curva de Dice quase plana, e a réplica de
2026-12-06 marcou algum pixel em 6,1% das normais da validação, contra 3,1% da rodada que foi ao teste. A taxa de FP da
U-Net, portanto, varia entre execuções por uma margem que o IC deste teste não mede.

**(c) A base não tem `PatientID` (D-67, D-79).** O Brain Stroke CT Dataset v3 é anonimizado sem identificador de paciente.
O protocolo v2 contorna isso agrupando as imagens em **pseudo-pacientes**: duas imagens entram no mesmo grupo quando têm a
mesma assinatura de aquisição DICOM (`Rows`, `Columns`, `PixelSpacing`, `SliceThickness`, `RescaleIntercept`) e correlação
de Pearson r ≥ τ, com τ = 0,90, sobre a imagem na janela de 40/80 HU reduzida a 64 × 64 (D-84). Cada grupo vai inteiro para
um lado do split (D-72). Um pseudo-paciente não é um paciente: a regra pode reunir pacientes diferentes e pode deixar
fatias do mesmo paciente em grupos separados.

**(d) O vazamento residual abaixo de τ não foi medido.** O validador do split v2 confirma que nenhuma imagem de validação
ou de teste tem par com r ≥ 0,90 no treino (0 de 947 na validação e 0 de 948 no teste). Isso vale por construção,
porque τ é 0,90, e não informa nada sobre pares abaixo de 0,90 (D-75). A auditoria visual que fixou τ não amostrou pares
nessa região, e na faixa de menor correlação auditada, [0,90; 0,93), 8 dos 10 julgamentos válidos foram
"mesmo paciente". Pode restar, portanto, vazamento abaixo de τ, de tamanho desconhecido. O split v2 reduz o vazamento do v1, mas
não o elimina.

**(e) O IC por imagem tende a ser estreito demais, e o IC por pseudo-paciente é só sensibilidade (D-79).** Fatias do mesmo
pseudo-paciente são correlacionadas e entram como independentes no IC por imagem. Nas tabelas acima, o IC por pseudo-paciente
é, na maior parte das linhas, mais largo que o IC por imagem, como se espera. Há exceções: no ASSD pareado, por exemplo, o IC
por pseudo-paciente (0,21 [−0,04; 0,50]) é mais estreito que o IC por imagem (0,21 [−0,11; 0,60]). Os dois ICs são estimativas por
bootstrap, e o do pseudo-paciente, com poucos grupos nas positivas (66), também varia com a amostra. A largura maior
do IC por grupo é a tendência esperada, não uma garantia linha a linha.

**(f) O custo da exclusão por paciente externo (D-85).** Para que o conjunto externo ficasse independente do pool interno
ao nível de τ, 84 pseudo-pacientes internos, com 317 imagens, saíram de todos os splits. O custo foi de 7,49% das lesões do
pool (abaixo do limite de 10% da D-85, então a decisão não voltou à pesquisadora), mas a classe `Bleeding`, eixo principal
desta trilha, perdeu 11,73% das suas imagens (126 de 1.074). A exclusão reduz o número de hemorragias disponíveis para
treino, validação e teste.

**(g) Desvios do 70/15/15 (D-73).** O sorteio de grupos aproxima as proporções, e os desvios por classe são relatados em
`02-dados/splits/v2/estratos.json`. O maior é o da classe `Ischemia` no treino, com −2,70 imagens em relação ao alvo. Na
Trilha B, as `Bleeding` ficaram em 664, 142 e 142 imagens no treino, na validação e no teste, exatamente o alvo.

## 6. Limitações herdadas

- **Contaminação da base pública.** `Bleeding/12002` é idêntico, byte a byte no `PixelData`, a `External_Test/15325`. A cópia
  de `Bleeding` saiu do pool inteiro (D-23, `exclusoes.csv`). No v2, a exclusão foi generalizada para o pseudo-paciente
  inteiro (D-85), e o validador confirma que nenhum par interno–externo com r ≥ 0,90 sobrou. Abaixo de τ, vale o que
  está em 5(d).
- **Teto empírico do Dice.** Nas 5 imagens duplicadas que foram anotadas duas vezes, o Dice entre as duas anotações vai de
  0,8365 a 0,9749. Diferenças de Dice muito menores que essa variabilidade inter-anotação não têm leitura clínica.
- **As 7 exclusões por máscara vazia.** São 7 imagens com `Stroke = 1` e sem anotação, todas da `External_Test`, fora da
  Trilha B (D-26 remedido em 02-04). Nenhuma está em `Bleeding` nem neste teste.

## 7. Leitura do resultado

A pergunta do protocolo é **"está na faixa?", não "qual ganhou?"** (P5, `04-VALIDATION.md`).

- **Sanidade, nunca resultado.** O Dice médio por imagem de teste ficou em 0,7846 para a U-Net e 0,7948 para o
  nnU-Net. Na validação v2, a U-Net no limiar calibrado teve 0,8194 (`06.1-RODADA-UNET-V2-20261204.md`) e o nnU-Net,
  0,8219 nas 142 hemorragias (`06.1-RODADA-NNUNET-502-20261205.md`). Os números de teste ficam um pouco abaixo dos de
  validação, como se espera de dados que não participaram da seleção do checkpoint nem da calibração do limiar. A taxa
  de FP de teste da U-Net (0,0250) está na faixa da de validação (0,031). Nada indica quebra de pipeline.
- **Estabilidade entre execuções.** A réplica da U-Net de 2026-12-06 teve Dice de validação de 0,8139, contra 0,8194 da
  rodada usada, e limiar 0,80 contra 0,87. A curva de calibração é plana nas duas (o Dice varia menos de 0,002 entre 0,45 e
  0,90 na réplica), e por isso o limiar alto se repete: é consequência da regra de calibração (maior Dice, desempate pelo
  maior limiar), não de um defeito de treino. O Dice é estável entre execuções, e a taxa de FP nas negativas é o que mais varia.
- **Os dois modelos estão na mesma faixa.** As diferenças pareadas de Dice médio, Dice agregado, erro de área (com sinal e
  absoluto), área nas negativas, HD95 e ASSD têm IC que contém zero, nos dois ICs. A diferença de taxa de FP exclui zero,
  com a ressalva de 5(b).
- **Na linha descritiva das `Ischemia`**, a U-Net prediz algum pixel de hemorragia em 9,09% das isquemias, contra
  6,06% do nnU-Net. É informação adicional da D-68 para a discussão, não uma segunda taxa de FP.
