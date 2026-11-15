# Phase 3: Trilha B — U-Net de Referência - Context

**Gathered:** 2026-11-12
**Status:** Ready for planning

<domain>
## Phase Boundary

Treinar a U-Net de referência da Trilha B sobre os splits congelados na Phase 2, em GPU
local, com a `PerdaCombinada` já implementada; registrar curvas e checkpoints fora do
repositório; e produzir máscaras preditas **determinísticas** para um split dado.

Requisitos: SEG-01, SEG-02, SEG-04.

**Fora do escopo desta fase** (e cada um tem fase própria): nnU-Net 2D (Phase 4, SEG-03);
cálculo de Dice/HD95/ASSD e ICs por bootstrap sobre o teste congelado (Phase 5, AVAL-*);
ResNet-50 da Trilha A (Phase 6); exploratórias de isquemia e posição (Phase 7).

**A inferência desta fase roda sobre validação.** O teste congelado só é lido na Phase 5,
pelo ponto de entrada separado `avaliacao/` — a guarda de D-22 continua valendo e nenhum
código novo desta fase pode importar `avaliacao`.

</domain>

<decisions>
## Implementation Decisions

### Arquitetura da U-Net

- **D-31:** **U-Net escrita no repositório**, encoder/decoder clássico (Ronneberger), sem
  pesos pré-treinados. Razão decisiva: é literalmente "a U-Net de referência" que o artigo
  descreve, citável linha a linha, e mantém limpa a comparação com o nnU-Net da Phase 4 —
  duas arquiteturas, nenhuma com vantagem de transfer learning. Alternativas recusadas:
  `segmentation_models_pytorch` com encoder ResNet pré-treinado em ImageNet (dependência
  nova, pesos externos a declarar no CLAIM, e a "referência" passaria a carregar transfer
  learning que o protocolo não previu) e `MONAI UNet` (dependência grande para usar uma
  classe).
- **D-32:** **`modelo.canais_entrada` corrigido de 1 para 2**, um canal por janela do
  protocolo (parênquima WL 40/WW 80 e ampla WL 80/WW 200), como a D-28 decidiu e como
  `imagem.montar_canais` já produz. O `1` no YAML é anterior à D-28 e **nunca foi lido por
  nenhum código** — a Phase 3 é a primeira consumidora do campo —, então corrigi-lo agora
  não invalida nenhum número já produzido. Recusado um terceiro canal para espelhar o
  ResNet-50 de 3 canais da Trilha A: seria inventado agora, sem respaldo no protocolo (a
  lacuna 2 vs. 3 canais entre trilhas segue deliberadamente deferida para a Phase 6).
- **D-33:** **InstanceNorm**, não BatchNorm. Com `batch_size: 4` — teto da RTX 2060 em
  512×512 — a estatística de lote do BatchNorm é ruidosa e desestabiliza o treino entre
  épocas; a InstanceNorm normaliza por imagem e independe do tamanho do lote. Ganho
  secundário: é o padrão do nnU-Net, o que torna a comparação da Phase 4 mais justa.
  Recusada a GroupNorm por acrescentar um hiperparâmetro (número de grupos) a justificar
  no CLAIM 25 sem ganho correspondente.
- **D-34:** **5 níveis de downsampling, base 32 canais** (32→64→128→256→512). Os 5 níveis
  dão campo receptivo cobrindo os 512×512; a base 32, em vez dos 64 clássicos, é o que cabe
  em 6 GB de VRAM com `batch_size: 4` e AMP. Os 5 níveis importam mais que a largura aqui:
  a área mediana de lesão em Bleeding é 0,7% da imagem, e são os skip connections que
  preservam a resolução fina de que lesões pequenas dependem.

### Composição dos lotes

- **D-35:** **A U-Net treina apenas em `Bleeding`** — 750 imagens no split de treino. É o
  que a SEG-01 pede ("segmentação de hemorragia") e o que a `PerdaCombinada` já modela
  (binária, fundo vs. hemorragia). **Atenção ao planejar:** a coluna `alvo_trilha_b` do CSV
  marca `true` também para `Ischemia` (791 no treino) — ela identifica "tem alvo de
  segmentação", não "é alvo desta fase". Filtrar por `classe == "Bleeding"`, não por
  `alvo_trilha_b`. Alternativas recusadas: juntar Ischemia e Bleeding numa classe "lesão"
  (isquemia é hipodensa e hemorragia hiperdensa — unir as duas ensina uma fronteira que
  nenhum radiologista reconhece) e saída multiclasse (defensável, mas mudaria a
  `PerdaCombinada` e expandiria o escopo para além da SEG-01).
- **D-36:** **As imagens `Normal` entram no treino numa proporção fixa de 1:1 com as
  positivas** — 750 negativas por época, sorteadas pelo gerador semeado com 42. Razão: a
  AVAL-02 vai medir falso positivo em imagem negativa, e um modelo que nunca viu uma Normal
  tende a ir mal exatamente nisso. A proporção 1:1 evita afogar 750 positivas nas 3.098
  negativas disponíveis. **A proporção é hiperparâmetro do YAML versionado** (CLAIM 25),
  não constante escondida no código.
- **D-37:** **As Normais são resorteadas a cada época**, não um subconjunto fixo. Ao longo
  de ~100 épocas o modelo acaba vendo boa parte das 3.098 sem nunca ter uma época
  desbalanceada. Determinismo preservado desde que o gerador do sampler seja derivado da
  semente do protocolo — o mesmo treino reproduz a mesma sequência de épocas. Recusado o
  subconjunto fixo porque jogaria fora 2.348 negativas que nunca seriam vistas.
- **D-38:** **Validação com papel duplo, espelhando o que a Phase 5 vai reportar.** O
  **Dice médio nas 162 `Bleeding` da validação** é a métrica de parada e de seleção de
  checkpoint; a **taxa de falso positivo nas 664 `Normal` da validação** é registrada na
  curva ao lado, sem entrar no critério de parada. Assim o que se otimiza é o que se mede
  (AVAL-01 e AVAL-02), e um problema de falso positivo aparece durante o treino em vez de
  só na avaliação final. A validação **não** é amostrada como o treino: a métrica de parada
  não pode depender de sorteio, senão deixa de ser comparável com o número do teste.

### Augmentação e seleção do modelo

- **D-39:** **Augmentação geométrica conservadora**: flip horizontal, rotação de ±10° e
  escala de ±10%, aplicados **ao par imagem+máscara pela mesma transformação**, com a
  máscara por vizinho mais próximo (mesma regra da D-27 — não inventar rótulo). Com apenas
  750 imagens positivas, treinar sem augmentação quase garante overfitting. Cada
  transformação e sua probabilidade vão para o YAML citável (CLAIM 25). **Recusada
  augmentação de intensidade** (ruído, brilho/contraste): alteraria valores HU, que são
  fisicamente calibrados, e é exatamente o tipo de augmentação que um revisor de imagem
  médica questiona. Nenhuma decisão do protocolo existia sobre augmentação — esta é a
  primeira, e precisa constar do artigo.
  **Correcao de biblioteca (2026-11-13):** a pesquisa afirmou que `geometria.py` usa
  `scipy.ndimage` e recomendou `affine_transform` por consistencia. **Usa `skimage.transform.resize`**,
  e a docstring do modulo **rejeita explicitamente** `scipy.ndimage.zoom` (o shape de saida pode
  divergir em 1 px). `scipy` e `scikit-image` sao ambas dependencias pinadas, entao as duas rotas
  sao viaveis; a escolha deixa de ser "consistencia com o vizinho" e vira decisao com justificativa
  propria. `affine_transform` continua defensavel porque recebe o shape de saida explicitamente — o
  defeito que motivou a rejeicao de `zoom` nao se aplica. Qualquer que seja a escolha, a docstring
  precisa dizer por que nao contradiz o modulo vizinho.
- **D-40:** **O modelo final é o checkpoint de melhor Dice de validação.** Coerente com
  `paciencia_parada: 15` já versionada no YAML (15 épocas sem ganho de Dice na validação).
  A seleção usa validação e **nunca** o teste — é o ponto inteiro do congelamento.
  Recusadas a última época (desperdiça a validação, que existe para isso) e a média dos N
  melhores (ganho pequeno, mais um procedimento a defender no artigo).
- **D-41:** **Dois checkpoints por execução: `melhor.pth` e `ultimo.pth`.** O primeiro é o
  modelo; o segundo existe só para retomar um treino interrompido na época 80 sem começar
  do zero. Gravados em `<raiz_saida>/<execucao>/`, fora do repositório, já cobertos pelo
  `.gitignore` (`*.pth`). Recusado guardar todos os checkpoints (vários GB por execução).

### Determinismo da inferência

- **D-42:** **Determinismo bit-a-bit na inferência**, via `torch.use_deterministic_algorithms(True)`
  e cuDNN determinístico no script de inferência, **provado por um teste que roda a
  inferência duas vezes e compara os arrays byte a byte**. Na inferência o custo de
  desempenho é irrelevante (uma passada), e é a única forma de o critério 3 do ROADMAP ser
  verificável em vez de declarado. **Não** se exige determinismo bit-a-bit no treino:
  kernels determinísticos são mais lentos, algumas operações não têm versão determinística e
  levantam erro, e num treino de 100 épocas isso pesa — o treino fica com semente fixa e
  `fixar_sementes`, como já estabelecido na Phase 1.
- **D-43:** **Binarização por limiar de probabilidade calibrado na validação**, não por
  `argmax` puro. **A calibração vê exclusivamente as 162 `Bleeding` da validação** — o teste
  congelado jamais participa da escolha do limiar.
- **D-44:** **O limiar é artefato da execução, não do YAML.** Ao fim do treino, varre-se a
  grade de limiares na validação, e grava-se junto do checkpoint **o limiar escolhido e a
  curva inteira** que o produziu; a inferência apenas lê esse valor. Duas consequências
  pretendidas: a Phase 5 recebe o limiar junto do modelo, sem recalibrar nada, e um revisor
  consegue ver a curva e conferir que não houve garimpo. Recusado fixar o limiar no YAML:
  deixaria de ser calibrado e viraria um valor escolhido à mão.
- **D-45:** **Nenhum pós-processamento morfológico** nas máscaras preditas — nada de remover
  componentes conexos pequenos. Removê-los ajudaria o número de falso positivo da AVAL-02,
  mas o limiar de tamanho seria arbitrário e apagaria justamente as lesões minúsculas que
  são o caso difícil (a menor anotada da base, `Bleeding/12817`, tem 56 px).
- **D-46:** **Smoke test de CPU como teste de pytest com marcador próprio**, nos moldes do
  marcador `base` já existente: ~8 imagens, 2 épocas, `device="cpu"`, percorrendo treino →
  checkpoint → inferência → máscara. Entra na suíte e roda em segundos, então pega regressão
  de verdade; um `smoke.py` avulso só prova algo quando alguém lembra de rodá-lo.

### Correções de artefato descobertas na pesquisa (2026-11-13)

- **D-47:** **`dados.split_treino` e `dados.split_validacao` do YAML apontam para arquivos
  inexistentes** (`02-dados/splits/treino.csv` e `validacao.csv`). A partição congelada é **um
  arquivo com coluna `split`** (`split_interno.csv`), que e como `carregar_split(caminho_csv,
  split)` foi escrita. Mesmo defeito da D-32 e pela mesma causa: campo escrito antes da decisao
  correspondente e nunca lido, porque a Phase 3 e a primeira consumidora da secao `dados:`.
  **Restricoes que a correcao tem de respeitar** (confirmadas no codigo, 2026-11-13):
  (a) **Nao criar segunda fonte de verdade.** `ConfiguracaoPreprocessamento.caminho_split_interno`
  JA existe e ja aponta para `02-dados/splits/split_interno.csv`. Acrescentar a mesma rota em
  `dados:` duplicaria o caminho em dois lugares do mesmo YAML.
  (b) **A garantia estrutural muda de lugar, e isso precisa ser dito.** A docstring de
  `ConfiguracaoDados` registra que a ausencia de `split_teste` e deliberada ("Sem `split_teste`,
  por regra") — hoje o teste e inatingivel porque nenhuma chave o nomeia. Com arquivo unico, a
  garantia passa a ser a guarda de `carregar_split` (D-22), que e verificada por teste. A
  garantia fica mais forte, nao mais fraca, mas a troca tem de ser explicita na docstring, nao
  silenciosa.
  **Checkpoint humano:** os nomes finais das chaves sao artefato citavel do artigo (CLAIM 2024,
  item 25). O plano propoe, a usuaria confirma antes de gravar.
- **D-48:** **Nenhuma contagem de imagens vira constante de codigo.** Os numeros das D-35/D-36/
  D-38 (750 positivas de treino, 162 `Bleeding` e 664 `Normal` na validacao) estao agora
  **medidos** no CSV congelado, mas devem ser sempre lidos dele. Um numero embutido vira mentira
  silenciosa se o CSV mudar, e o CSV e o artefato que o artigo cita.

### Claude's Discretion

Nenhuma decisão foi delegada — a usuária escolheu explicitamente em todas as perguntas.
Ficam a critério do planner/researcher, por serem implementação e não escolha de protocolo:
agendamento da taxa de aprendizado, inicialização de pesos, upsampling por transposed conv
vs. interpolação+conv, granularidade do `n_workers` no Windows, e a grade exata de limiares
varrida na calibração da D-44.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Decisões herdadas (leitura obrigatória antes de planejar)
- `.planning/phases/02-pr-processamento-e-splits-congelados/02-CONTEXT.md` — D-19 a D-29.
  Críticas para esta fase: **D-22** (o carregador de treino recusa o teste por construção),
  **D-27** (geometria: escala isotrópica + pad, máscara por vizinho mais próximo),
  **D-28** (as duas janelas como canais — origem da D-32).
- `.planning/phases/01-funda-o-e-reprodutibilidade/01-CONTEXT.md` — D-11 a D-18. Críticas:
  **D-12** (raiz de saída fora de pasta sincronizada), **D-13** (os quatro artefatos de
  proveniência por execução), **D-15** (semente do protocolo), **D-18** (falha fechada).
- `.planning/REQUIREMENTS.md` — SEG-01, SEG-02, SEG-04 e a tabela de rastreabilidade a
  atualizar ao fim da fase.
- `.planning/ROADMAP.md` §"Phase 3" — os 4 critérios de sucesso que a verificação vai cobrar.

### Contratos de código que esta fase consome (não reescrever)
- `04-experimentos/treinamento/perdas.py` — `PerdaCombinada(peso_hemorragia=None)`;
  `forward(logits, alvo, detalhar=False)` exige logits `(N, 2, H, W)` e alvo `(N, H, W)`.
  O `detalhar=True` existe para as curvas separadas de CE e Dice exigidas pelo CLAIM.
- `04-experimentos/treinamento/dados.py` — `carregar_split(caminho_csv, split)` aceita
  apenas `treino`/`validacao`; `RegistroSplit` traz `classe`, `caminho_hu`,
  `caminho_mascara`, `alvo_trilha_b`, `spacing_efetivo_*`.
- `04-experimentos/treinamento/imagem.py` — `montar_canais(hu, janelas)` é o que produz os
  2 canais da D-32. `HU_MINIMO`/`HU_MAXIMO` são o clamp de 12 bits.
- `04-experimentos/treinamento/geometria.py` — `redimensionar_par(...)` com `spacing_*`
  obrigatórios por palavra-chave. O cache já está em 512×512; a augmentação da D-39 opera
  depois disso.
- `04-experimentos/treinamento/registro.py` — `criar_execucao(config, ...)` e
  `registrar_metricas_da_epoca(...)`. `COLUNAS_METRICAS` é hoje
  `("epoca", "perda_treino", "perda_validacao", "dice_validacao")` e **precisa crescer**
  para acomodar a taxa de falso positivo da D-38 e os termos separados de CE/Dice.
- `04-experimentos/treinamento/sementes.py` — `fixar_sementes(semente)`, `SEMENTE_PROTOCOLO`.
  **Pré-condição dura:** `criar_execucao` levanta `RuntimeError` se `fixar_sementes` não
  tiver sido chamada antes; o laço de treino tem de respeitar essa ordem.
- `04-experimentos/treinamento/execucao.py` — CLI existente com `--set` tipado (D-11); é
  onde o ponto de entrada de treino se encaixa.
- `04-experimentos/configuracoes/unet-base.yaml` — hiperparâmetros citáveis. `modelo`,
  `treino` e `saida` são lidos pela primeira vez nesta fase. **A D-32 altera
  `canais_entrada`; as D-36 e D-39 acrescentam chaves novas.**

### Dados congelados (somente leitura)
- `02-dados/splits/split_interno.csv` e `02-dados/splits/split_externo.csv` — partição
  congelada no commit `6c8aa4b`. **Não regerar, não reordenar, não acrescentar coluna.**
- `02-dados/splits/exclusoes.csv` — 27 exclusões com motivo (PREP-03, D-26).
- `04-experimentos/preprocessamento/materializar.py` §docstring — o que o cache contém
  (HU `int16` + máscara `uint8`, **não** canais janelados) e por quê.

### Convenções de processo
- `.planning/codebase/CONVENTIONS.md` §"Branches" — gitflow simplificado; esta fase vive em
  `feature/fase-03-*` e entra na `master` por PR.
- `CLAUDE.md` §"Code Style" — estilo de código de pipeline (docstrings citando a seção do
  protocolo, type hints, `ValueError` explicativo), **não** o estilo compacto dos scripts de
  auditoria.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `PerdaCombinada`: pronta e testada; a fase a consome sem alterar. `detalhar=True` já
  devolve os termos separados que as curvas da SEG-02 pedem.
- `criar_execucao` + `registrar_metricas_da_epoca`: toda a infraestrutura de proveniência
  da D-13 (configuração efetiva, proveniência git, ambiente, CSV/JSONL de métricas) já
  existe. O laço de treino só precisa chamá-las na ordem certa.
- Cache materializado (`hu/<grupo>/<id>.npy` + `mascara/<grupo>/<id>.npy`): `np.load` é ~95×
  mais rápido que decodificar JPEG 2000. O `Dataset` desta fase lê o cache, nunca o DICOM.
- Marcador `base` do pytest: modelo pronto para o marcador do smoke test da D-46.

### Established Patterns
- **Falha fechada (D-18)**: nenhum `try/except` largo no código de pipeline; pré-condição
  violada levanta exceção específica com o valor recebido.
- **Separação de pacotes**: `treinamento/` **não pode importar** `avaliacao/` — há um teste
  AST que varre todos os módulos e falha se isso acontecer. Código novo desta fase herda a
  restrição.
- **Configuração tipada**: tudo que é hiperparâmetro vai para o YAML e é sobrescritível por
  `--set`; constantes de invariante do protocolo ficam como constante de módulo e são
  espelhadas no YAML apenas declarativamente, com teste de igualdade entre os dois lados.

### Integration Points
- `execucao.py` é o ponto de entrada existente — o treino se encaixa ali, não num script
  novo solto.
- `COLUNAS_METRICAS` em `registro.py` precisa de colunas novas (FP de validação, termos de
  CE/Dice) — é a única alteração prevista em código já entregue, além do YAML.
- As máscaras preditas da SEG-04 são o contrato de entrada da Phase 5. O formato escolhido
  aqui (e o limiar da D-44 gravado junto) define o que a avaliação vai conseguir ler.

</code_context>

<specifics>
## Specific Ideas

- A proporção 1:1 de negativas (D-36) foi escolhida com a AVAL-02 explicitamente em mente —
  a decisão é "treinar para o que vai ser medido", não um ajuste genérico de balanceamento.
- A escolha de limiar calibrado (D-43) sobre `argmax` veio com a contrapartida aceita de
  haver um hiperparâmetro a mais a declarar; a D-44 existe para tornar essa declaração
  auditável (a curva inteira fica gravada, não só o valor escolhido).
- A preferência por InstanceNorm teve como argumento decisivo a comparabilidade com o
  nnU-Net da Phase 4, não só a estabilidade com lote pequeno.

</specifics>

<deferred>
## Deferred Ideas

- **Encoder pré-treinado (ImageNet) como variante da U-Net** — recusado para a referência
  (D-31). Se fizer sentido como experimento adicional, é comparação de arquitetura e cabe
  junto da Phase 4, nunca substituindo a referência.
- **Saída multiclasse (fundo/isquemia/hemorragia)** — fora da SEG-01 (D-35). Se o protocolo
  for revisto para pedir segmentação de isquemia, vira fase própria.
- **Um experimento por janela em vez de duas janelas como canais** — já deferido na D-28
  para a Phase 7.
- **Lacuna de 2 canais (Trilha B) vs. 3 canais (ResNet-50 da Trilha A)** — deliberadamente
  deferida para a Phase 6, quando a Trilha A for implementada.
- **Pós-processamento morfológico das máscaras** — recusado como padrão (D-45). Se a AVAL-02
  revelar falso positivo disperso em excesso, pode virar análise de sensibilidade na Phase 5,
  reportada à parte e nunca como o número principal.
- **Determinismo bit-a-bit no treino** — recusado pelo custo (D-42). Se um revisor exigir
  reprodutibilidade exata dos pesos, é mudança de escopo com custo de tempo de treino.

</deferred>

---

*Phase: 3-Trilha B — U-Net de Referência*
*Context gathered: 2026-11-12*
