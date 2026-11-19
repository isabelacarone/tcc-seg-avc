# Phase 5: Avaliação de Segmentação - Context

**Gathered:** 2026-11-16
**Status:** Ready for planning

<domain>
## Phase Boundary

Calcular as métricas do protocolo sobre o **teste congelado**, para a U-Net de referência
(Phase 3) e para o nnU-Net 2D (Phase 4), com intervalos de confiança por bootstrap, e produzir
o relatório consolidado que compara os dois modelos e declara as limitações.

Requisitos: **SEG-04b**, AVAL-01, AVAL-02, AVAL-03, AVAL-04, AVAL-05.

**Correção de escopo feita em 16/11, depois da pesquisa:** este contexto listava só os AVAL-*.
O `REQUIREMENTS.md` (linhas 23 e 91) atribui o **SEG-04b à Phase 5** desde 2026-11-14 — as
máscaras preditas do **teste congelado não existem em disco para nenhum dos dois modelos**,
só as de validação. Gerá-las é trabalho desta fase, e não podia ser da Phase 3 sem furar o
congelamento da partição. Consequência direta: a ROADMAP prevê 2 planos, mas o trabalho são
provavelmente **3** — inferência no teste, módulo de métricas, e avaliação + relatório.

**Fora do escopo desta fase** (cada um tem fase própria): treinar qualquer modelo (Phases 3, 4
e 6); classificação da Trilha A (Phase 6); exploratórias de isquemia e posição (Phase 7).

**Esta é a fase que lê o teste congelado — e o lê uma única vez por modelo.** Tudo antes dela
rodou em treino e validação. A leitura acontece exclusivamente pelo pacote
`04-experimentos/avaliacao/`, e a direção de import é fixa: `avaliacao` **importa**
`treinamento.metricas`, nunca o contrário (D-22, com teste AST que varre `treinamento/*.py`).

</domain>

<decisions>
## Implementation Decisions

### Casos degenerados de HD95 e ASSD

- **D-65:** **HD95 e ASSD são calculados apenas nos casos em que predição e referência são
  ambas não vazias, e o número de casos excluídos é reportado ao lado da métrica.** HD95 e ASSD
  são distâncias entre contornos: sem contorno de um dos lados, a distância não existe —
  qualquer número ali seria inventado. É a convenção das challenges de segmentação médica.
  **O viés que isso cria está declarado, não escondido:** um modelo que prediz vazio com
  frequência é avaliado em menos casos e tende a parecer melhor em distância. Por isso o N
  efetivo acompanha obrigatoriamente toda métrica de distância, em tabela e em texto — métrica
  de distância sem N ao lado é número incompleto nesta fase.
  Alternativas recusadas: penalizar o caso vazio com a diagonal da imagem (~724 px em 512×512 —
  valor arbitrário que domina a média e passa a medir mais a taxa de omissão do que a qualidade
  do contorno) e excluir sem reportar o N (esconde exatamente o viés que a opção escolhida expõe).
  **Coerente com o que já existe:** `treinamento/metricas.py` já resolve o degenerado do Dice
  por um valor **declarado** (`vazio_vazio`), não por aritmética. A D-65 é a mesma filosofia
  aplicada às distâncias.

### Comparação entre os dois modelos

- **D-66:** **Bootstrap pareado sobre a diferença.** A cada reamostragem, o mesmo conjunto de
  imagens é usado para os dois modelos, e o IC é construído sobre a **diferença** de métrica,
  não sobre dois ICs independentes. Razão decisiva: as imagens do teste variam muito em
  dificuldade (a área de lesão vai de 56 px a vários por cento da imagem), e o pareamento
  elimina essa variabilidade do erro — é o mesmo motivo pelo qual se usa teste pareado em vez de
  dois independentes. Alternativa recusada: ICs separados sem teste de diferença (mais
  conservador, mas desperdiça o pareamento que a fase já tem de graça, já que os dois modelos
  predizem sobre as **mesmas** imagens).
  **Limite de interpretação, que vale para o artigo:** o IC da diferença diz se ela é
  consistente sob reamostragem **deste** teste — não é evidência de superioridade geral de uma
  arquitetura, com um único split e sem IDs de paciente. O relatório precisa dizer isso.

### Bootstrap

- **D-67:** **2.000 reamostragens, método percentil, unidade = imagem.** A unidade é imagem
  porque **a base não tem PatientID** — é literalmente a limitação que a AVAL-05 manda declarar.
  Isso tem consequência estatística real e precisa estar no relatório: fatias do mesmo paciente
  podem cair juntas na mesma reamostragem, o que **subestima a largura do IC**. Não é corrigível
  com estes metadados; é declarável. 2.000 reamostragens estabilizam um IC de 95% e rodam em
  segundos sobre 994 imagens. Alternativas recusadas: 10.000 (ganho na terceira casa decimal,
  sem efeito em nenhuma conclusão — reconsiderar apenas se algum IC ficar na fronteira de uma
  afirmação) e BCa (mais defensável para o Dice, que é assimétrico perto de 1, mas acrescenta
  código e explicação sem mudar o que o artigo vai afirmar).

### Decisões fechadas no checkpoint do 05-01 (usuária, 17/11/2026)

- **D-68: as 168 imagens `Ischemia` do teste entram na tabela de falsos positivos como terceira
  linha DESCRITIVA.** Um falso positivo de hemorragia sobre uma isquemia é erro clinicamente
  diferente de um sobre imagem normal, e um revisor pode pedir essa distinção. **Isto não muda o
  denominador da AVAL-02:** a taxa de falso positivo do protocolo continua sobre as **664
  `Normal`**, como na Phase 3 — a linha de `Ischemia` é informação adicional, rotulada como tal,
  nunca uma segunda definição da mesma métrica. Calculável sem reinferir: as máscaras cobrem as
  994 imagens.

- **D-69: os ICs individuais de HD95/ASSD usam o subconjunto próprio de cada modelo.** Cada IC
  individual usa toda a informação disponível daquele modelo, em vez de ser truncado pelo que o
  outro modelo conseguiu segmentar. Alternativa recusada: o subconjunto comum, que daria três
  números sobre o mesmo N ao custo de descartar casos avaliáveis.
  **Obrigação de declaração que esta escolha cria**, somada às três da AVAL-05: o relatório
  mostra **três N diferentes** (U-Net, nnU-Net, pareado) e tem de dizer, em texto, que o N do IC
  pareado é menor porque exige que **ambos** os modelos tenham produzido contorno no mesmo caso.
  Sem essa frase, três N distintos na mesma tabela parecem erro de contagem.

### Claude's Discretion

- Organização dos módulos de `avaliacao/`, nomes de funções e formato exato dos arquivos de
  saída, respeitando as convenções do repositório.
- Como garantir estruturalmente a execução única por modelo (a success criterion 3 pede
  "uma única vez por modelo, via script dedicado"): a forma da guarda é de implementação, mas
  **tem de ser estrutural**, não uma instrução no README.
- Formato do relatório consolidado (Markdown versionado é o padrão do repositório).
- Quais casos sintéticos provam o módulo de métricas — com a exigência de que HD95/ASSD e o
  bootstrap pareado tenham caso de teste com resultado conhecido analiticamente.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Protocolo e requisitos
- `.planning/REQUIREMENTS.md` — AVAL-01 a AVAL-05 (linhas 47-51); ver também a nota sobre
  SEG-04a/SEG-04b (linhas 29-31), que define quem é dono das máscaras do teste
- `.planning/ROADMAP.md` §"Phase 5" — goal, 4 success criteria e os 2 planos previstos

### O contrato que esta fase tem de honrar
- `04-experimentos/treinamento/metricas.py` — **leitura obrigatória antes de qualquer código
  novo de métrica.** O docstring tem a seção "O CONTRATO COM A PHASE 5" e as definições que
  mudam o número: Dice sobre máscaras binárias (nunca probabilidades), **nenhum epsilon de
  suavização**, falso positivo = "≥ 1 pixel predito", Dice médio por imagem como métrica da
  AVAL-01, degenerado resolvido por valor declarado. **Não reimplementar nada que exista aqui**
  — "há duas formas de obter o valor, nunca duas contas"
- `04-experimentos/avaliacao/dados_avaliacao.py` — o pacote já existe e é o único caminho
  legítimo para o teste congelado
- `04-experimentos/treinamento/geometria.py` — `spacing_efetivo`. HD95 e ASSD são distâncias
  **físicas**: precisam do espaçamento, e esta é a única fonte dele

### Decisões anteriores que amarram esta fase
- `.planning/phases/02-pr-processamento-e-splits-congelados/02-CONTEXT.md` — D-22 (teste
  congelado por construção e a direção de import)
- `.planning/phases/03-trilha-b-u-net-de-refer-ncia/03-CONTEXT.md` — D-38 (Dice médio por
  imagem como métrica), D-43 e D-44 (calibração de limiar)
- `.planning/phases/04-trilha-b-nnu-net-2d/04-VALIDATION.md` — o critério de sanidade que liga
  o nnU-Net à U-Net, e a regra P5: **os números do artigo saem todos desta fase**
- `.planning/phases/04-trilha-b-nnu-net-2d/04-03-PLAN.md` — define por artefato o formato das
  997 predições do nnU-Net e o pareamento `(grupo, id)` que esta fase consome
- `.planning/STATE.md` — a ausência de PatientID (base da AVAL-05 e da D-67) e o histórico de
  decisões do protocolo

### Insumos de dados
- `02-dados/splits/split_interno.csv` — `split == "teste"` (994 imagens) é o teste congelado
- `02-dados/splits/split_externo.csv` — **não é desta fase**: o externo é binário e entra na
  Phase 6 pela D-61

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `treinamento/metricas.py` — **já tem** `dice_binario`, `dice_medio_por_imagem`,
  `dice_agregado`, `taxa_falso_positivo`, `area_predita_px`, `area_media_predita_px`,
  `erro_de_area_mm2`, `componentes_conexos`, `calibrar_limiar`. Logo **AVAL-01 e AVAL-02 estão
  essencialmente cobertas** por código já testado: esta fase as consome, não as reescreve.
- `treinamento/geometria.py` — `spacing_efetivo`, necessário para HD95/ASSD em mm.
- `treinamento/registro.py` + `proveniencia.py` — os quatro artefatos da D-13. Uma avaliação é
  uma execução: precisa do mesmo registro de proveniência que um treino, ou o número do artigo
  não é rastreável.
- `avaliacao/dados_avaliacao.py` — ponto de entrada já existente para o teste.

### O que falta de verdade
- **HD95 e ASSD** (AVAL-03) — não existem em `metricas.py`. É o trabalho novo real do 05-01.
- **Bootstrap** (AVAL-04), incluindo a variante **pareada** da D-66.
- **Relatório consolidado** (AVAL-05).

### Established Patterns
- **Módulo de métricas é puro:** numpy/scipy, sem I/O, sem configuração. HD95, ASSD e bootstrap
  seguem a mesma regra — o que também os torna testáveis contra casos com resultado analítico.
- **Falha fechada (D-18)**, hiperparâmetro em YAML versionado (D-11), docstring citando a seção
  do protocolo.
- **Direção de import é verificada por teste AST**, não por convenção. Qualquer módulo novo em
  `treinamento/` continua proibido de importar `avaliacao`.

### Integration Points
- Entradas: as 997 predições de **validação** existem para os dois modelos. As **994 do teste
  não existem para nenhum** — verificado em disco em 16/11. Gerá-las é o SEG-04b e é o primeiro
  trabalho desta fase, pelo ponto de entrada `avaliacao/`, nunca por `inferencia.py` (que não
  consegue, por construção: a guarda da D-22 está no carregador).
- **Pré-condição real, não bloqueio:** a rodada de 250 épocas do nnU-Net estava em execução
  quando esta fase foi planejada, e o `checkpoint_final.pth` só nasce quando ela termina. A
  avaliação do nnU-Net depende dele; a do U-Net não depende de nada pendente.
- Saída: arquivos de resultado versionados + relatório consolidado, que alimentam o artigo.

</code_context>

<specifics>
## Specific Ideas

- Três obrigações de declaração saíram desta discussão e **não são opcionais** no relatório: o
  N efetivo ao lado de toda métrica de distância (D-65); o limite de interpretação do IC da
  diferença (D-66); e o fato de que o bootstrap por imagem subestima a largura do IC quando há
  fatias do mesmo paciente (D-67, que é a própria AVAL-05).
- O protocolo diz que a pergunta é "está na faixa?", não "qual ganhou?" (P5 do 04-VALIDATION).
  A D-66 dá potência estatística à comparação sem autorizar a leitura de disputa.

</specifics>

<deferred>
## Deferred Ideas

- **BCa para o IC do Dice:** estatisticamente mais defensável perto de 1. Reconsiderar apenas
  se algum IC percentil cair na fronteira de uma afirmação do artigo.
- **10.000 reamostragens:** mesma condição — só se a terceira casa decimal passar a importar.
- **Avaliação externa de segmentação:** a External_Test é binária e sem máscara de subtipo;
  não há o que segmentar e avaliar ali. A Phase 6 a usa para classificação (D-61).
- **Correção de IC por agrupamento de paciente:** impossível sem PatientID. Fica como limitação
  declarada, não como trabalho.

</deferred>

---

*Phase: 5-Avaliação de Segmentação*
*Context gathered: 2026-11-16*
