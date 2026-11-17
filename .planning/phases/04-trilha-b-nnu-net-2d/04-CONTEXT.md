# Phase 4: Trilha B — nnU-Net 2D - Context

**Gathered:** 2026-11-15
**Status:** Ready for planning

<domain>
## Phase Boundary

Converter a base para o formato nnU-Net, **impor** sobre ele os splits congelados na Phase 2
(sem re-split interno), treinar o `nnunetv2` 2D na GPU local e exportar predições de validação
no mesmo formato que a Phase 5 vai consumir.

Requisito: SEG-03.

**Fora do escopo desta fase:** cálculo de Dice/HD95/ASSD e ICs por bootstrap (Phase 5,
AVAL-*); predições sobre o **teste congelado** (Phase 5, por `avaliacao/`, D-22); ResNet-50
da Trilha A (Phase 6); exploratórias (Phase 7).

**A guarda de D-22 continua valendo.** Nenhum código desta fase lê o split `teste`, e a
conversão da base para o formato nnU-Net **não pode materializar imagens de teste em disco** —
um diretório `imagesTs` preenchido é exatamente o artefato que torna fácil, meses depois,
rodar o nnU-Net no teste "só para ver". O teste entra na Phase 5, uma vez.

**A fase tem um eixo que não é técnico: comparabilidade.** O nnU-Net foi projetado para decidir
sozinho quase tudo que a Phase 3 decidiu à mão. Cada ponto em que ele decide é um ponto em que
a comparação entre as duas arquiteturas deixa de ser controlada — e cada ponto em que o
impedimos de decidir é um ponto em que deixa de ser o nnU-Net. As decisões abaixo são a linha
traçada entre os dois erros, e cada uma precisa aparecer no artigo.

</domain>

<decisions>
## Implementation Decisions

### Entrada e pré-processamento

- **D-49:** **O nnU-Net recebe os HU do cache da Phase 2 como 1 canal, e planeja a
  normalização de intensidade sozinho.** Ou seja: a **geometria é compartilhada** com a U-Net
  (os `.npy` já reamostrados isotropicamente por D-27), e a **intensidade é entregue ao
  método** (z-score global sobre o foreground com clipe nos percentis 0,5/99,5, o padrão do
  nnU-Net para CT).

  O porquê da divisão exatamente aí: a geometria **precisa** ser compartilhada, senão as
  máscaras preditas das duas arquiteturas vivem em grades diferentes e o Dice de uma não é
  comparável com o da outra — a Phase 5 teria de reamostrar predições, introduzindo erro na
  própria métrica. Já a normalização de intensidade **é** o nnU-Net: substituí-la pelas nossas
  janelas produziria "uma U-Net com a arquitetura do nnU-Net", e um revisor diria, com razão,
  que o nnU-Net não foi realmente avaliado.

  Alternativas recusadas: entregar os 2 canais já janelados com `noNorm` (entrada idêntica à
  da U-Net, comparação mais controlada — mas desliga metade do método); converter do DICOM
  cru e deixar o nnU-Net reamostrar também (100% nativo, mas quebra a grade comum e joga o
  problema para a Phase 5).

  **Consequência assimétrica a declarar no artigo:** a U-Net vê duas janelas do protocolo e o
  nnU-Net vê um canal normalizado por ele. Isso não é descuido — é o que significa comparar
  dois **métodos** em vez de duas arquiteturas com o mesmo pré-processamento.

- **D-50:** **O planejamento do nnU-Net (`nnUNetv2_plan_and_preprocess`) roda e seu resultado
  é versionado no repositório como artefato citável.** O `plans.json` e o
  `dataset_fingerprint.json` dizem qual patch size, batch size, profundidade e normalização o
  nnU-Net escolheu — são a descrição do modelo treinado, e sem eles o treino não é reproduzível
  nem descritível no artigo (CLAIM 25). São arquivos de texto pequenos; entram no git. Os dados
  pré-processados que o nnU-Net gera (vários GB) **não** entram, como todo o resto da base.

### Composição do dataset

- **D-51:** **Mesmas 750 `Bleeding` do treino + um subconjunto FIXO de 750 `Normal`, sorteado
  com a semente 42.** A comparação com a U-Net fica sobre os mesmos dados, e a AVAL-02 (falso
  positivo em negativas) continua significativa porque o modelo viu imagens normais. O
  oversampling nativo do nnU-Net (33% dos patches centrados em foreground) **permanece ligado**
  — é parte do método e não conflita com a proporção do dataset.

  **Divergência declarada em relação à D-37:** a U-Net resorteia as 750 `Normal` a cada época,
  vendo ao longo do treino boa parte das 3.098 disponíveis; o nnU-Net não sabe fazer isso,
  porque seu dataset é fixo em disco. O nnU-Net portanto vê **menos** negativas distintas que a
  U-Net. É uma linha no artigo, não um defeito a corrigir: corrigir significaria ou desligar o
  resorteio da U-Net (perdendo 2.348 negativas) ou reescrever o dataloader do nnU-Net (deixando
  de usar o framework oficial, que é o que a SEG-03 pede).

  Alternativas recusadas: dar ao nnU-Net todas as 3.098 `Normal` (mais nativo e mais dados —
  mas 2.348 imagens que a U-Net nunca viu, e aí uma vitória do nnU-Net não distingue
  arquitetura de volume de dados); treinar só nas 750 positivas (iria mal exatamente na
  AVAL-02).

### Splits

- **D-52:** **`splits_final.json` escrito à mão com uma ÚNICA entrada**, cujo `train` e `val`
  são exatamente os IDs de treino e validação de `02-dados/splits/split_interno.csv`. Satisfaz
  o critério 2 do ROADMAP (correspondência 1:1, sem re-split interno), custa 1/5 do tempo de
  GPU e mantém a comparação honesta — um nnU-Net contra uma U-Net.

  Recusada a CV de 5 folds com ensemble, que é como o nnU-Net costuma ser publicado e rende o
  melhor número, por **dois** motivos, e o segundo é decisivo: (a) um ensemble de 5 modelos
  contra uma U-Net única não é comparação de arquitetura; (b) nos folds 2 a 5, as imagens da
  **nossa** validação entrariam no treino — e a validação é o que seleciona o checkpoint da
  U-Net. O ensemble teria treinado sobre o conjunto que define o adversário.

  **A ser verificado por teste, não por inspeção:** que os IDs do `splits_final.json` são os
  mesmos do CSV congelado, e que o nnU-Net não gerou folds próprios por cima.

### Orçamento de treino

- **D-53:** **`nnUNetTrainer_250epochs`**, variante oficial do próprio nnU-Net —
  aproximadamente 10h na RTX 2060, uma noite, contra as ~40h do padrão de 1000 épocas.

  O argumento que torna isso defensável no artigo, e que precisa estar escrito lá: 250 épocas
  × 250 iterações = **62.500 atualizações**, contra as ~24.000 que a U-Net recebeu (65 épocas ×
  ~375 lotes). O nnU-Net recebe **2,6× mais** atualizações que o baseline. Não há como alegar
  que foi subtreinado *em relação ao modelo com que está sendo comparado* — que é a única
  comparação que esta fase faz.

  Recusados: 1000 épocas (o número publicado, mas um fim de semana de máquina intocável e sem
  rede se cair na hora 30) e 500 épocas (~20h, meio-termo sem ganho de argumento).

### Claude's Discretion

- **Pós-processamento: DESLIGADO.** O nnU-Net roda `find_best_configuration`, que pode ativar
  automaticamente a retenção do maior componente conectado. A **D-45 já recusou
  pós-processamento morfológico** para a Trilha B; aplicar ao nnU-Net e não à U-Net seria dar
  vantagem a um lado. Isto não é decisão nova — é a D-45 valendo para a fase inteira —, mas
  precisa ser **explicitamente desligado**, porque o padrão do framework é ligá-lo.
- Layout de diretórios (`nnUNet_raw` / `nnUNet_preprocessed` / `nnUNet_results`), que ficam sob
  `TCC_RAIZ_SAIDA` em `tcc-runs/`, fora do git, como todo artefato pesado (D-12).
- Formato intermediário da conversão (o nnU-Net lê NIfTI; os IDs e o mapeamento de volta para
  os `id` do CSV precisam ser reversíveis e auditáveis — o "como" é do planejador).
- Nome e número do Dataset nnU-Net (`DatasetXXX_...`).

### Adendo pós-pesquisa (2026-11-15)

> As cinco decisões acima foram tomadas **antes** de ler o fonte do `nnunetv2` 2.8.1. A
> pesquisa (`04-RESEARCH.md`) não derrubou nenhuma, mas expôs quatro pontos que a discussão
> não tinha como prever. Três foram decididos pela usuária; dois são registros de fato.

- **D-54 — spacing uniforme (1,0; 1,0) nos NIfTI.** O cache da Phase 2 tem spacing efetivo
  **diferente por imagem** (`geometria.spacing_efetivo = original / fator`). Com spacing real
  no cabeçalho, o nnU-Net reamostraria tudo para a mediana e treinaria numa grade que **não é
  a da U-Net** — exatamente o que a D-49 existe para impedir. Escrever spacing artificial
  idêntico torna a reamostragem um no-op e preserva a grade compartilhada. As métricas em
  milímetros da Phase 5 vêm das colunas `spacing_efetivo_*` do CSV congelado, que é a fonte
  correta de qualquer forma — o cabeçalho do NIfTI aqui é veículo de array, não de física.
  **A ser declarado no artigo**, porque um leitor que abra os NIfTI verá spacing fictício.

- **D-55 — o TTA por espelhamento do nnU-Net fica LIGADO.** A validação do nnU-Net usa
  `use_mirroring=True` por padrão; a U-Net não faz TTA nenhum. É a **quarta assimetria
  deliberada**, pela mesma lógica da D-49: desligar seria avaliar um nnU-Net mutilado. Entra
  no artigo ao lado dos canais de entrada (D-49), das negativas fixas (D-51) e do orçamento
  de iterações (D-53).

- **D-56 — o modelo do nnU-Net é o `checkpoint_final`, não o `checkpoint_best`.** O
  `checkpoint_best` **não** é o equivalente da D-40: ele seleciona por média móvel do
  pseudo-Dice sobre 50 lotes aleatórios, com deep supervision — não pelo Dice da validação
  inteira, que é o que escolhe o `melhor.pth` da U-Net. Usá-lo pareceria simétrico no texto
  sem ser simétrico no método, que é pior que a assimetria declarada. O `checkpoint_final` é
  o default publicado e, com o agendador poly indo a zero em 250 épocas, está por construção
  perto do melhor.

- **D-57 — não há determinismo bit a bit no treino do nnU-Net, e isso é limitação declarada,
  não tarefa.** O `nnunetv2` 2.8.1 **não fixa semente nenhuma** no caminho de treino (zero
  `manual_seed`/`np.random.seed`) e liga `cudnn.benchmark=True` / `deterministic=False`
  explicitamente em `run_training.py`. **A D-42 não tem equivalente possível nesta fase.** O
  plano **não deve** tentar escrever o teste de identidade byte a byte da Phase 3 — ele
  falharia por motivo que não é defeito nosso. A proveniência aqui é documental (`plans.json`,
  `dataset_fingerprint.json`, log de treino), não reprodutiva.

- **D-58 — a normalização do nnU-Net deriva só dos pixels com label 1, e o número tem de
  ser lido e citado.** O extrator de fingerprint usa `foreground_mask = segmentation[0] > 0`.
  Após a correção do CR-01, os pixels com label 1 são exclusivamente pixels de hemorragia
  anotada das imagens `Bleeding` do treino **e** da validação (a validação vive em
  `imagesTr`); as `Normal` e as `Ischemia` contribuem com **zero** pixels para a estatística
  de intensidade. A janela HU resultante do clipe p0,5/p99,5, lida do
  `dataset_fingerprint.json` versionado (canal 0, `percentile_00_5` 15,0 e
  `percentile_99_5` 89,0; `mean` 51,4657, `std` 18,6759), é **[15, 89] HU** — mais estreita
  que a de parênquima do protocolo, com osso e ar saturados. Isso é compatível com a D-49 (é
  o nnU-Net sendo nnU-Net), mas é a resposta à pergunta "que janela o nnU-Net usou?" — tem
  de ser lida do `dataset_fingerprint.json` e citada **em HU** no artigo, não deixada
  implícita.
  Correção (2026-11-17, CR-01): a redação anterior afirmava o mesmo, mas a conversão do
  04-02 rotulava 171 Ischemia da validação como hemorragia; a janela [9, 88] HU daquela
  conversão é inválida.

- **Correção de contagem na D-51.** O dataset nnU-Net terá **2.497** casos em `imagesTr`, não
  1.500: no nnU-Net a validação vive dentro de `imagesTr` e é separada pelo
  `splits_final.json`. Consequência inevitável do framework: o fingerprint de intensidade é
  calculado sobre os 2.497, **incluindo a validação** — vazamento de estatística de
  intensidade que é padrão do método e não removível sem deixar de usá-lo. Linha nas
  limitações.

- **O critério 2 do ROADMAP não é verificável por inspeção do arquivo.** Há três modos em que
  o nnU-Net treina noutra partição com o `splits_final.json` intacto no disco: arquivo ausente
  no momento do treino (gera 5 folds próprios), `fold >= len(splits)` (faz um 80:20 aleatório
  e **não é erro**) e `fold="all"` (val = train). A verificação tem de ser em camadas,
  incluindo conferência do log pós-treino.

- **Pós-processamento: não há o que desligar.** Não é default de `train` nem de `predict` —
  só existe se `nnUNetv2_find_best_configuration` e `nnUNetv2_apply_postprocessing` forem
  rodados. "Desligado" significa "não rodar", e a garantia vira teste de **não-existência** de
  artefato.

### Reviewed Todos

Ver `<deferred>` — o todo da guarda declarativa foi revisto e **não** foi dobrado nesta fase.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Partição congelada e guarda do teste
- `02-dados/splits/split_interno.csv` — a partição congelada em `6c8aa4b`; treino 4.639 /
  validação 997 / teste 994. É a fonte dos IDs do `splits_final.json` (D-52).
- `02-dados/splits/exclusoes.csv` — 27 exclusões (20 duplicatas + 7 de Trilha B).
- `04-experimentos/treinamento/dados.py` — carregador que **recusa** o split `teste` (D-22); o
  código novo desta fase deve usá-lo, não reimplementar a leitura do CSV.
- `04-experimentos/avaliacao/dados_avaliacao.py` — único ponto de entrada do teste, da Phase 5.
  **Nenhum código desta fase pode importá-lo** (há teste de AST contra o import).

### Decisões anteriores que restringem esta fase
- `.planning/phases/03-trilha-b-u-net-de-refer-ncia/03-CONTEXT.md` — D-31 a D-48. Em especial
  D-35/36/37 (composição dos lotes da U-Net, que a D-51 espelha), D-40 (seleção por Dice de
  validação), D-45 (sem pós-processamento) e D-42 (determinismo na inferência).
- `.planning/phases/02-pr-processamento-e-splits-congelados/02-CONTEXT.md` — D-25 (derivação de
  máscara) e D-27 (reamostragem isotrópica), que definem a geometria do cache que a D-49
  entrega ao nnU-Net.
- `.planning/REQUIREMENTS.md` — SEG-03 (esta fase); SEG-04b e AVAL-* (Phase 5, não aqui).

### Artefatos da Phase 3 com que o nnU-Net será comparado
- `C:/dev/uvv/tcc-runs/unet-base-20261115-202130/` — execução de referência da U-Net: melhor
  Dice de validação 0,8487 (época 64 de 79), limiar calibrado 0,45, taxa de FP 0,0331.
  (Substitui a execução de 14/11, perdida; ver `04-RECUPERACAO.md`.)
  `predicoes/validacao/` já tem as 997 máscaras e os mapas de probabilidade.
- `04-experimentos/configuracoes/unet-base.yaml` — a configuração citável da U-Net; o
  equivalente do nnU-Net é o `plans.json` que a D-50 manda versionar.

### Ambiente
- `pyproject.toml` — `nnunetv2==2.8.1` já pinado no grupo isolado `nnunet` (D-05). Instalação:
  `uv sync --group nnunet`. **O grupo é isolado de propósito**: o nnU-Net arrasta dependências
  que não devem contaminar o ambiente do pipeline próprio.
- `01-ambiente/guarda_ambiente.sh` — toda invocação passa por ele, numa única chamada de shell
  (define `UV_PROJECT_ENVIRONMENT` e `TCC_RAIZ_SAIDA`).

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `treinamento/dados.py` — leitura do CSV com a guarda de D-22 embutida. Usar na conversão.
- `treinamento/sementes.py` — `fixar_sementes(42)`; é com este gerador que as 750 `Normal`
  fixas da D-51 devem ser sorteadas, para que o sorteio seja reproduzível.
- `treinamento/registro.py` — proveniência git, configuração efetiva e escrita **atômica**
  (`.tmp` + `replace`). O registro de proveniência desta fase deve usá-lo, não reinventar.
- `treinamento/proveniencia.py` — captura commit, estado da árvore e versões.
- `04-experimentos/testes/conftest.py` — marcadores `smoke`/`gpu`/`cache` sob
  `--strict-markers`, fixture `cache_sintetico` e `flags_torch_restaurados`. Os testes desta
  fase devem rodar sem GPU e sem a base real, como os da Phase 3.

### Established Patterns
- **Espelho validado**: chaves declarativas do YAML conferidas por teste contra as constantes
  dos módulos. Se esta fase tiver YAML próprio, segue o mesmo padrão.
- **Idempotência byte a byte**: a materialização da Phase 2 (`exclusoes.csv`, cache) é regerável
  de forma idêntica. A conversão para NIfTI desta fase deve ser igualmente idempotente — é o
  que permite auditar o critério 1 do ROADMAP.
- **Teste prova, documento declara**: o critério 2 (splits 1:1) tem de ter teste.

### Integration Points
- Saída desta fase → Phase 5: as predições de validação do nnU-Net precisam sair no **mesmo
  formato** das da U-Net (`predicoes/<split>/mascara/<grupo>/<id>.npy`, `uint8`, mais
  `predicoes.csv` e `predicoes.json` de proveniência). A Phase 5 não deve saber de qual
  arquitetura veio uma máscara — só ler o índice.
- O mapeamento ID do CSV ↔ nome de arquivo NIfTI é a costura crítica: se ele se perder, as
  predições do nnU-Net não casam com as da U-Net na avaliação pareada.

</code_context>

<specifics>
## Specific Ideas

- O artigo precisa de uma linha explícita sobre **cada** assimetria deliberada entre as duas
  arquiteturas: canais de entrada (D-49), negativas fixas vs. resorteadas (D-51) e orçamento de
  iterações (D-53). Um revisor que encontre uma dessas sem explicação assume descuido.
- A estimativa de ~10h da D-53 é estimativa, não medição — a da Phase 3 errou por mais de 30%
  (previu ~4h30, levou 3h01). Vale medir uma época real antes de lançar a noite inteira, como
  se fez com a VRAM na Phase 3.

</specifics>

<deferred>
## Deferred Ideas

### Reviewed Todos (not folded)
- **Guarda declarativa do pré-processamento**
  (`.planning/todos/pending/grade-declarativa-preprocessamento.md`) — aplicar o padrão de
  espelho validado a `preprocessamento.limiar_diferenca`, `hu_minimo` e `hu_maximo`. Decisão da
  usuária em 2026-11-15: **deixar pendente**. É código da Phase 2 e não toca no nnU-Net; dobrar
  aqui misturaria dívida do pré-processamento com a conversão da base.

### Para fases futuras
- **Ensemble de 5 folds do nnU-Net** — recusado aqui pela D-52 por contaminar a validação. Se
  algum dia o protocolo quiser o melhor número absoluto do nnU-Net (e não a comparação
  controlada), seria um experimento próprio, com partição própria.
- **Pós-processamento por componente conectado** — desligado por D-45. Se vier a ser desejado,
  tem de ser aplicado às **duas** arquiteturas e redecidido no protocolo.

</deferred>

---

*Phase: 4-Trilha B — nnU-Net 2D*
*Context gathered: 2026-11-15*
