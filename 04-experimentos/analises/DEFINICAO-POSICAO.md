# Pré-registro das análises exploratórias da Fase 7 (EXPLORATÓRIO)

Data: 2026-12-08

Este arquivo fixa, antes de qualquer cálculo sobre dados reais, a definição operacional de posição
da lesão e as tabelas que a Fase 7 vai produzir. Ele é commitado sozinho, depois da aprovação da
pesquisadora, e todo código e todo resultado da fase vêm depois desse commit. Mudar uma regra
depois de ver números transformaria a análise em escolha pós-hoc (protocolo, seção 9.3).

## 1. Situação e limites

Tudo o que a Fase 7 produz é **EXPLORATÓRIO**: descreve os dados e o comportamento dos modelos já
treinados, sem hipótese confirmatória e sem alegação clínica. As máscaras de isquemia são derivadas
(OVERLAY − PNG) e não foram revisadas por especialista.

**Orientação anatômica.** A orientação não é confirmável. Uma verificação em modo de só leitura,
feita em 2026-12-06, mostrou que nenhum dos 6.850 DICOM da base traz `ImageOrientationPatient` nem
`PatientPosition` (D-95). Por isso a análise fala apenas em "metade esquerda da imagem" e "metade
direita da imagem", em que esquerda são os menores índices de coluna, como a imagem é exibida. Em
nenhum lugar se fala em lado do paciente ou em hemisfério (protocolo, seção 10).

**Fora do escopo.** Ficam adiados, e não descartados, a segmentação isquêmica exploratória com a
U-Net (protocolo, seção 8.2; D-93) e o Grad-CAM das ResNets para isquemia (D-98). Os dois são
declarados como trabalho futuro e não são executados nesta fase.

**Imagens com as duas lesões.** São apenas contadas, se a contagem for possível (D-99). A máscara
derivada não é tipada, então não há como separar a hemorragia da isquemia numa mesma imagem, e a
fase não propõe método de separação. Se nem a contagem for viável, isso é declarado como limitação.

## 2. Bloco de parâmetros

- `FRACAO_FAIXA_CENTRAL`: 0.20
- `RESOLUCAO_MAPA`: 64
- `SEMENTE`: 42
- `N_REAMOSTRAGENS`: 2000
- `CATEGORIAS_POSICAO`: esquerda, direita, bilateral, central

## 3. Regras operacionais (D-96)

**R1. Coordenadas normalizadas.** O centro de referência é o da área válida da imagem, não o da
matriz 512 × 512 com padding. Com `LADO_ALVO = 512` e o pad centralizado do pré-processamento:

- `c0 = (LADO_ALVO - colunas_validas) // 2` e `centro_coluna = c0 + colunas_validas / 2`;
- o pixel da coluna `j` tem `x = (j + 0,5 - centro_coluna) / colunas_validas`;
- nas linhas vale o mesmo, com `r0 = (LADO_ALVO - linhas_validas) // 2`,
  `centro_linha = r0 + linhas_validas / 2` e `y = (i + 0,5 - centro_linha) / linhas_validas`.

Assim, `x` e `y` ficam em `[-0,5; 0,5)` dentro da área válida, também quando o pad é assimétrico
(número ímpar de linhas ou colunas a preencher).

**R2. Faixa central.** Um pixel está na faixa central quando `|x| <= FRACAO_FAIXA_CENTRAL / 2`, isto
é, `|x| <= 0,10`. A faixa é vertical e ocupa 20% da largura válida.

**R3. Categoria.** A categoria é calculada sobre a união de todos os pixels de lesão da máscara,
com todas as componentes conexas juntas:

- **central**: todo pixel de lesão está na faixa central;
- **esquerda**: existe pixel com `x < -0,10` e nenhum com `x > +0,10`;
- **direita**: existe pixel com `x > +0,10` e nenhum com `x < -0,10`;
- **bilateral**: existem pixels com `x < -0,10` e pixels com `x > +0,10`.

A lesão que cruza a faixa central, mas só sai dela para um lado, recebe esse lado. Duas
componentes em lados opostos tornam a imagem bilateral. Não há tolerância em pixels: um único
pixel além da faixa já conta.

**R4. Máscara vazia.** Imagem com rótulo positivo e máscara vazia (D-26) não recebe categoria. Ela é
contada à parte, como "sem máscara".

**R5. Pixel fora da área válida.** Pixel de lesão na faixa de pad é erro e interrompe a análise
(falha fechada). Ele não é reclassificado nem descartado em silêncio.

**R6. Centroide.** Calculado com `scipy.ndimage.center_of_mass` e expresso nas coordenadas `(x, y)`
de R1. É descrito, por classe, pela mediana e pelo intervalo interquartil.

**R7. Mapa de frequência.** Grade de `RESOLUCAO_MAPA` × `RESOLUCAO_MAPA` células sobre `[-0,5; 0,5)`
em `x` e em `y`. Cada imagem marca as células tocadas por pelo menos um pixel de lesão. A frequência
de uma célula é o número de imagens que a tocam dividido pelo número de imagens da classe. Há uma
figura por classe, todas na mesma escala de cor e com a legenda "metade esquerda/direita da imagem".
O mapa é visual e descritivo; ele complementa a categoria de R3 e não a substitui.

**R8. Populações.** A parte descritiva usa as imagens `Bleeding` e `Ischemia` de treino e validação
do split v2 (`02-dados/splits/v2/split_interno.csv`), relatadas por split e somadas (D-97). Nenhuma
linha de teste ou do externo entra nela. O pool v2 perdeu 11,73% das hemorragias na exclusão por
contaminação do externo, o que impede comparar essas distribuições diretamente com as do v1.

## 4. Estatística (D-100)

- **IC principal por pseudo-paciente**, com `avaliacao.bootstrap.ic_de_metrica`,
  `grupos=pseudo_paciente` e `estratificar_por=classe_do_grupo`. As unidades reamostradas são os
  índices da população inteira; a métrica filtra a célula (categoria de posição ou tercil) dentro
  dos índices sorteados. Uma réplica em que a célula fica vazia é descartada e contada em
  `n_descartes`.
- **IC por imagem** como análise de sensibilidade (`ic_de_metrica` sem `grupos`).
- **Célula indefinida.** Na proporção de uma categoria, o denominador é a população da classe; uma
  categoria com 0 imagens tem proporção 0, que é definida. Só a população vazia, ou a falha do
  bootstrap na amostra inteira, torna a célula indefinida. Nesse caso ela aparece com IC nulo e o
  motivo, e nunca é omitida.
- Posição e tercil são atributos da imagem e por isso nunca vão em `estratificar_por`, que exige
  estrato constante dentro do grupo.
- Toda célula traz `n` (imagens) e `n_grupos` (pseudo-pacientes).
- Não há p-valor nem escolha de "melhor posição". Toda célula pré-registrada abaixo é relatada,
  favorável ou não (protocolo, seção 9.3).

## 5. Tabelas pré-registradas

### Descritivas (sem modelo; treino e validação v2)

- **TD1.** Contagem e proporção por categoria de posição × classe (`Bleeding`, `Ischemia`), com o IC
  por pseudo-paciente e o IC por imagem.
- **TD2.** Centroide por classe: mediana e intervalo interquartil de `x` e de `y`.
- **TD3.** Categoria de posição × tercil de área, por classe (contagens).
- **TD4.** Perfil da isquemia: N; área em pixels, em mm² e como fração da área válida (mediana e
  intervalo interquartil); distribuição por tercil e por estrato; tudo por split.
- **TD5.** Contagem de imagens com as duas lesões, ou a declaração de que a contagem não é viável
  (D-99).
- **Figuras** do mapa de frequência de R7, uma por classe.

### Desempenho no teste v2 (só depois do 06.1-16)

Usam apenas as predições que a leitura única do 06.1-16 gravou, sob o registro global de leituras
(D-94, D-97). A regra de decisão de cada modelo é a do `predicoes.json` gravado naquela leitura
(limiar ou argmax), sem nova calibração.

- **TB1. Trilha B** (U-Net e nnU-Net), nas imagens `Bleeding` do teste v2: Dice médio por imagem e
  fração de lesões perdidas (Dice = 0), por categoria de posição (4 células) e por tercil de área
  (3 células).
- **TA1. Trilha A** (ternária e subtipo), nas imagens `Ischemia` do teste v2: sensibilidade da classe
  Ischemia por categoria de posição e por tercil de área; na ternária, também a fração de imagens
  Ischemia preditas como Normal e como Bleeding.
