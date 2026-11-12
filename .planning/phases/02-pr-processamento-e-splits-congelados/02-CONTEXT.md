# Phase 2: Pré-processamento e Splits Congelados - Context

**Gathered:** 2026-11-11
**Status:** Ready for planning

<domain>
## Phase Boundary

Transformar a base bruta em entradas de treino reprodutíveis e materializar os splits:
conversão DICOM→HU, janelas operacionais do protocolo, deduplicação por hash de PixelData,
derivação das máscaras de treino a partir de OVERLAY−PNG, e CSVs de split 70/15/15
estratificado com semente 42.

**É o ponto de não retorno do protocolo.** Depois que os CSVs de split forem commitados, o
teste está congelado e não pode ser regerado — qualquer número do artigo produzido depois
disso pressupõe essa partição exata.

Requisitos: PREP-01, PREP-02, PREP-03, PREP-04, PREP-05, PREP-06.

</domain>

<decisions>
## Implementation Decisions

### Conjunto de teste e partição

- **D-19:** **Teste duplo, com papéis distintos.** Os 15% do split interno são o **teste
  primário congelado** (~334 imagens com lesão, o que sustenta ICs por bootstrap). A pasta
  `External_Test` (200 imagens, com MASKS fornecidas pelos autores e `labels.csv`) é
  **validação externa independente**, reportada em tabela separada. Nenhuma das duas entra
  em treino ou em seleção de modelo. Alternativas recusadas: usar só o split interno
  (perderia a única evidência de desempenho fora da distribuição de origem) e usar só a
  External_Test (63 imagens com lesão produziriam ICs largos demais para conclusão
  defensável).
- **D-20:** **Um único split estratificado, compartilhado pelas duas trilhas.** A Trilha B
  treina apenas nas imagens com lesão, mas avalia falsos positivos nas `Normal` do mesmo
  teste, como o protocolo exige. Razão de recusar splits por trilha: abriria a porta para
  uma imagem ser treino na Trilha A e teste na Trilha B — defeito difícil de detectar
  depois e indefensável num artigo.
- **D-21:** **Estratificação por classe + tercil de área da lesão.** As 3 classes
  (Normal/Ischemia/Bleeding) e, dentro das classes com lesão, o tercil de área. Medida na
  base: área mediana de 1,5% em Ischemia e 0,7% em Bleeding — lesões pequenas dominam e são
  o caso difícil. Sem estratificar por tamanho, um teste que calhe de concentrar lesões
  minúsculas produz um número pessimista por azar de sorteio.
- **D-22:** **O teste congelado é protegido pelo carregador de treino, por construção.** A
  função que monta dados de treino aceita apenas os rótulos `treino` e `validacao` e levanta
  erro ao receber `teste`; não existe parâmetro que permita o contrário. O teste só é legível
  pelo script de avaliação final, que é um ponto de entrada separado.

### Deduplicação (PREP-03)

Medido na base (hash SHA-256 do `PixelData`, 2026-11-11): **20 grupos de duplicatas exatas,
40 imagens**. 18 pares internos ao `Bleeding`, 1 par interno ao `Normal`, e 1 par
atravessando pastas.

- **D-23:** **`Bleeding/12002.dcm` ≡ `External_Test/15325.dcm` — a cópia sai do pool de
  treino, não da External_Test.** A External_Test permanece com 200 imagens, 100% não
  vistas. Custo: 1 imagem de treino entre 2.223 com lesão. Razão: a independência da
  validação externa é o único motivo de ela existir, e contaminação de 1/200 descoberta por
  um revisor derruba a afirmação de generalização do artigo inteiro, não só um número.
- **D-24:** **Nos 19 pares internos sobrevive a cópia de menor ID**, deterministicamente.
  Critério arbitrário mas reproduzível: qualquer pessoa que rode o script chega à mesma
  lista de exclusão versionada que PREP-03 exige. Como as cópias são idênticas no PixelData,
  nenhuma é "melhor".

### Máscaras de treino (PREP-04)

Validação já existente: nas 63 imagens com lesão da External_Test, a máscara derivada de
OVERLAY−PNG deu **Dice 1,0 contra as MASKS fornecidas** pelos autores. O método de derivação
está provado contra referência independente.

- **D-25:** **Máscara = qualquer pixel onde OVERLAY difere de PNG, sem casar cor.** Resolve
  sem regra especial o overlay `RB` de Ischemia (1) e os `outro` de Bleeding (5), e é
  exatamente o procedimento que produziu Dice 1,0. Alternativa recusada: casar o canal
  vermelho com lista de exceções versionada — cria lista a manter, que falha em silêncio se
  a base for atualizada.
- **D-26:** **Rótulo positivo com máscara vazia: fora da Trilha B, dentro da Trilha A.**
  **MEDIDO na execução do plano 02-04 (2026-11-12): são 7 imagens, todas da External_Test —
  não 12.** A estimativa original de 12 vinha da auditoria antiga, que supunha 5 imagens de
  `Bleeding` com "área ≈ 0". Sob a derivação de D-25 (diferença sem casar cor) essas 5 têm
  anotação real — 151, 56, 90, 69 e 59 px — e **nenhuma** das 1.093 imagens de `Bleeding` tem
  máscara vazia. As 5 nunca foram anotação faltante: eram anotação em cor fora do padrão,
  invisível ao método que casava o canal vermelho. **D-25 recuperou as cinco**, que é
  precisamente o motivo pelo qual ela foi adotada. **O número que vai para as limitações do
  artigo é 7**, e as 5 permanecem na Trilha B com alvo válido. (A menor lesão anotada de toda
  a base é `Bleeding/12817`, com 56 px — útil como referência da fronteira do critério.)
  Excluídas da segmentação — não há o que aprender nem o que medir
  sem alvo — e mantidas na classificação, onde o rótulo é a verdade e segue válido. As
  exclusões vão para lista versionada **com o motivo**, e o número entra na declaração de
  limitações do artigo. Alternativa recusada: tratar como negativo, que contradiz o rótulo da
  base e, se a anotação simplesmente faltou, ensina o modelo que uma hemorragia é normal.

### Geometria e janelamento (PREP-01, PREP-02)

Medido na base: **13 valores distintos de `Rows`**, 3 de `Columns`, e **114 valores distintos
de `PixelSpacing`**. Imagens não-512 são ~3–4% e muitas são não-quadradas (574×512, 512×759,
512×565).

- **D-27:** **Não-512: escala isotrópica do maior lado para 512 + preenchimento com fundo.**
  A máscara passa pela mesma transformação com interpolação por **vizinho mais próximo**, para
  não inventar rótulo. O espaçamento permanece isotrópico e calculável (spacing × fator de
  escala), então **HD95 e ASSD em milímetros seguem exatos** — foi esse o critério decisivo,
  já que são métricas físicas e a base tem 114 espaçamentos diferentes. Alternativas
  recusadas: esticar para 512×512 (torna o espaçamento anisotrópico de forma específica de
  cada arquivo, e as distâncias em mm passam a depender de uma deformação por imagem) e
  excluir as não-512 (perde 3–4% da base com exclusão que o revisor vai querer justificada).
- **D-28:** **As duas janelas do protocolo entram como canais do mesmo tensor** — parênquima
  (WL 40 / WW 80) e ampla (WL 80 / WW 200). O modelo vê as duas simultaneamente; encaixa no
  ResNet-50 da Trilha A, que espera 3 canais, e dá à U-Net contraste de parênquima e de
  sangue agudo na mesma passada, sem dobrar o custo de treino — restrição relevante com a
  RTX 2060 de 6 GB. Alternativa recusada: um experimento por janela (dobraria o número de
  treinos).

### Decisões acrescentadas após a pesquisa técnica (2026-11-11)

- **D-29:** **Adicionar os plugins de decodificação do pydicom.** A base é 100% comprimida —
  6.835 DICOMs em `JPEG 2000 Lossless` e **15 em `JPEG Lossless, Non-Hierarchical,
  First-Order Prediction (Process 14 SV1)`** (14 em Ischemia, 1 em External_Test). Os 15
  levantam `RuntimeError` em `ds.pixel_array` no ambiente da Phase 1 — confirmado de forma
  independente pelo orquestrador, não só pela pesquisa. Decisão: `uv add` de `pylibjpeg`,
  `pylibjpeg-libjpeg` e `pylibjpeg-openjpeg`, pinados no lock, com `requirements.txt`
  reexportado (senão REPRO-01 passa a mentir). Isso recupera as 15 imagens **e** remove a
  dependência implícita e não declarada de o Pillow estar servindo de decodificador J2K.
  Alternativa recusada: excluir os 15 arquivos — seria exclusão por limitação de ferramenta,
  não por problema do dado, e custaria 1 imagem da External_Test. **Esta é a primeira tarefa
  da fase**: nada mais roda até o fim sem ela.
- **D-30:** **D-24 mantido, com o número de variabilidade de anotação registrado.** A pesquisa
  mediu as máscaras dos 19 pares duplicados: 14 são idênticas, e **5 têm anotações
  materialmente diferentes para a mesma imagem** — Dice entre as duas anotações de 0,8365,
  0,8692, 0,8770, 0,9127 e 0,9749. O critério de menor ID (D-24) continua, por ser
  reprodutível e porque desempatar 5 imagens entre 2.220 por "anotação mais completa"
  introduziria critério arbitrário. O valor do achado é outro: é uma **estimativa de
  variabilidade inter-anotação medida na própria base**, que funciona como **teto empírico do
  Dice alcançável** — um modelo em 0,90 estaria dentro do ruído da verdade de referência.
  Gravar `dice_entre_anotacoes` na lista de exclusões e levar o número para a discussão do
  artigo, junto da contaminação de D-23.

### Claude's Discretion

- **Conversão para Unidades Hounsfield (PREP-01) — RESPONDIDA pela pesquisa em 2026-11-11.
  Ver `02-RESEARCH.md` §"Conversão HU: o veredito".** Veredito medido em 319 imagens: a
  fórmula simples `pixel × RescaleSlope + RescaleIntercept` **basta**, inclusive para as 393
  imagens de intercept −8192 (que dão ar em −1001 HU e parênquima em 38 HU — os melhores
  números da base). Nenhuma exclusão. `RescaleType` (`US`/`HU`/`H`) é só rotulagem e **não
  deve ramificar código**. O problema real é outro: sentinelas de fora-do-campo-de-visão
  variando por arquivo (−3024, −2048, −2000 HU) em até 40% dos pixels de uma imagem →
  **clamp em [−1024, 3071] dentro da função de conversão**, e **não usar `PixelPaddingValue`**,
  que esta base codifica errado. O registro original da dúvida segue abaixo como histórico.
  A auditoria encontrou 4 valores de `RescaleIntercept`
  (−1024 em 2.770, 0 em 1.231, **−8192 em 393**, −1200 em 33, só no grupo Normal) e
  `RescaleType` misturando `US` (2.356), `HU` (2.038) e `H` (33); além disso `BitsStored`
  varia entre 16/12/13 e `PixelRepresentation` entre 0 e 1. O intercept −8192 é incomum e
  sugere codificação diferente. **A pesquisa deve determinar o tratamento correto conforme o
  padrão DICOM e propor validação da conversão** (ar ≈ −1000 HU, água ≈ 0 HU) como teste
  pytest — é o item desta fase mais próximo de "erro silencioso que corrompe resultado"
  (D-17), porque conversão HU errada contamina janelamento, treino e métricas sem quebrar
  nada.
- Formato e nome dos arquivos intermediários (se o pré-processamento é materializado em disco
  ou feito em tempo de carga) — não discutido, decisão de planejamento.
- Estrutura interna dos CSVs de split (colunas além de caminho/grupo/split) — decisão de
  planejamento, desde que atenda D-20, D-21 e D-22.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Protocolo e requisitos
- `.planning/REQUIREMENTS.md` — PREP-01..PREP-06, o texto normativo desta fase
- `.planning/ROADMAP.md` §"Phase 2" — objetivo, critérios de sucesso e os 3 planos previstos
- `.planning/phases/01-funda-o-e-reprodutibilidade/01-CONTEXT.md` — D-01..D-18, que seguem
  valendo; em especial D-15 (semente 42), D-11 (YAML versionado), D-16 (pacote em
  `04-experimentos/treinamento/`), D-17 (pytest onde erro silencioso corrompe) e D-18 (estilo)

### Evidência sobre a base (ler antes de decidir qualquer tratamento de dados)
- `04-experimentos/auditoria-base/resultado_auditoria.txt` — a auditoria completa: contagens
  de tags DICOM por grupo, duplicatas, comparação overlay/PNG e saída de `validar_mascaras.py`
- `04-experimentos/auditoria-base/auditar_base.py` — como a auditoria foi feita
- `04-experimentos/auditoria-base/validar_mascaras.py` — a validação OVERLAY−PNG que produziu
  o Dice 1,0 contra as MASKS de referência
- `02-dados/manifesto_integridade.csv` — fonte de verdade da integridade da base (D-08)

### Infraestrutura da Phase 1 a reusar
- `01-ambiente/AMBIENTE.md` — ambiente pinado, raízes de escrita, diretório de execução
- `04-experimentos/treinamento/configuracao.py` — `ConfiguracaoExperimento`, YAML + overrides
- `04-experimentos/treinamento/sementes.py` — `SEMENTE_PROTOCOLO = 42`, fonte única
- `04-experimentos/treinamento/registro.py` — `criar_execucao` e os quatro artefatos da D-13
- `04-experimentos/treinamento/perdas.py` — o estilo de código a seguir (D-18)
- `04-experimentos/integridade/gerar_manifesto.py` — travessia determinística da base, que
  já pula symlink/junction e lixo de sistema

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets

- **`gerar_manifesto.py`** já tem travessia determinística da base com `os.scandir`,
  exclusão de lixo de sistema e recusa de symlink/junction — a deduplicação precisa percorrer
  a base do mesmo jeito e deve reusar esse padrão, não reinventá-lo.
- **`configuracao.py`** já resolve raiz de saída com precedência `--set` > YAML >
  `TCC_RAIZ_SAIDA` > erro, e já rejeita caminho em pasta sincronizada. Artefatos de
  pré-processamento devem usar essa resolução, não um caminho novo.
- **`registro.py`/`criar_execucao`** grava os quatro artefatos de proveniência por execução.
  A geração dos splits é exatamente o tipo de execução que precisa desse registro — ela
  acontece **uma única vez** e define tudo depois.
- **`validar_mascaras.py` e `auditar_base.py`** são ferramentas descartáveis (estilo compacto
  deliberado, D-18 manda não imitá-las), mas seus **resultados** são a evidência que
  fundamenta D-23..D-27. Reusar as conclusões, não o código.

### Established Patterns

- Pacote `04-experimentos/treinamento/` com módulos em snake_case português, type hints,
  docstrings citando a seção do protocolo, e validação de pré-condição com exceção que cita o
  valor recebido (D-16, D-18).
- Todo comando `uv` roda como `source 01-ambiente/guarda_ambiente.sh && uv ...` na **mesma**
  invocação de shell — estado de shell não persiste entre chamadas.
- pytest em `04-experimentos/testes/`, com `conftest.py` provendo fixtures de base mínima e
  repositório git. 58 testes passando ao fim da Phase 1.

### Integration Points

- **Contrato novo da Phase 1 a respeitar:** `criar_execucao` **exige** que
  `fixar_sementes(config.semente)` tenha sido chamada antes, e levanta `RuntimeError` caso
  contrário (correção CR-04). Qualquer script desta fase que registre execução precisa
  respeitar essa ordem.
- O schema YAML de `unet-base.yaml` já prevê `batch_size` e `usar_amp`; os parâmetros de
  pré-processamento (janelas, tamanho alvo) devem entrar no mesmo schema versionado, não em
  constantes espalhadas.
- A guarda de D-22 vive no carregador de dados, que é o ponto de contato desta fase com as
  Phases 3, 4 e 6.

</code_context>

<specifics>
## Specific Ideas

- A lista de exclusão (duplicatas + máscaras vazias) deve registrar **o motivo** de cada
  exclusão, não só o caminho — é o que permite responder a um revisor e o que alimenta a
  seção de limitações do artigo.
- Os resultados da External_Test vão em **tabela separada** da do teste interno, nunca
  somados nem substituindo o teste primário.
- A contaminação `Bleeding/12002` ≡ `External_Test/15325` foi descoberta nesta discussão e
  **precisa constar na seção de limitações/tratamento de dados do artigo** — é uma propriedade
  da base pública, não um detalhe de implementação, e provavelmente afeta outros trabalhos que
  usaram o mesmo dataset.

</specifics>

<deferred>
## Deferred Ideas

- **Hash dos CSVs de split verificado a cada execução.** Oferecido como reforço da guarda de
  D-22 e recusado em favor da guarda por construção. Detectaria o caso em que o arquivo de
  split foi alterado **depois** de congelado, que a guarda de leitura não pega. A
  infraestrutura de proveniência da Phase 1 já grava artefatos por execução, então o custo
  seria baixo — vale reconsiderar na Phase 5, quando os números finais forem produzidos.
- **Um experimento por janela** (comparar WL40/WW80 contra WL80/WW200 isoladamente).
  Cientificamente mais rico, recusado por dobrar o número de treinos numa RTX 2060 de 6 GB.
  Candidato a análise exploratória na Phase 7 se houver tempo.
- **Critério de sobrevivência de duplicata por anotação mais completa** (manter a cópia com
  OVERLAY de lesão maior, em vez do menor ID). Recusado por complexidade; a pesquisa pode
  verificar de passagem se as máscaras das cópias duplicadas de fato diferem — se diferirem
  materialmente, vale revisitar D-24.

</deferred>

---

*Phase: 02-pr-processamento-e-splits-congelados*
*Context gathered: 2026-11-11*
