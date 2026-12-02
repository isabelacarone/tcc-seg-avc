# Phase 6: Trilha A — Classificação ResNet-50 - Context

**Gathered:** 2026-11-16
**Status:** Ready for planning

<domain>
## Phase Boundary

Ajustar uma ResNet-50 pré-treinada para as tarefas de classificação da Trilha A sobre os
splits congelados da Phase 2, reusando a infraestrutura de treino da Phase 3, e avaliá-las
com sensibilidade, especificidade e AUC com ICs por bootstrap no teste congelado.

Requisitos: CLS-01, CLS-02, CLS-03, CLS-04.

**Três tarefas, nesta ordem:** binária (AVC vs. normal), ternária (normal / isquemia /
hemorragia) e subtipo (isquemia vs. hemorragia, só entre as positivas — ver D-60).

**Fora do escopo desta fase** (cada um tem fase própria): qualquer coisa de segmentação
(Phases 3, 4 e 5); exploratórias de isquemia e posição da lesão (Phase 7).

**O teste congelado continua congelado.** `treinamento.dados.carregar_split` aceita apenas
`"treino"` e `"validacao"` — a guarda da D-22 é estrutural e **nenhum código novo desta fase
pode contorná-la**. A leitura do teste acontece exclusivamente pelo ponto de entrada
`04-experimentos/avaliacao/`, uma única vez por modelo, como na Phase 5.

</domain>

<decisions>
## Implementation Decisions

### Definição das tarefas

- **D-60:** **CLS-03 passa a ser "isquemia vs. hemorragia entre as positivas"** — 2 classes,
  2.204 imagens, sem `Normal`. Motivo decisivo: **a base não tem rótulo de subtipo.** O
  `split_interno.csv` tem exatamente três classes (`Bleeding` 1.074, `Ischemia` 1.130,
  `Normal` 4.426) e nenhuma coluna de subtipo de hemorragia (epidural, subdural,
  intraparenquimatosa, subaracnóidea, intraventricular). Como tarefa de 2 classes entre as
  positivas, a CLS-03 é **genuinamente distinta da ternária** (que inclui `Normal` e por isso
  mede também detecção) e usa rótulos que existem em disco. Alternativas recusadas: subtipos
  de hemorragia de verdade (exigiria anotação nova ou outra base — fora do cronograma) e
  remover a CLS-03 do escopo (perderia um requisito do protocolo sem necessidade, já que há
  uma tarefa defensável disponível).
  **Consequência obrigatória para o artigo:** o texto da CLS-03 precisa dizer *qual* subtipo,
  e as limitações precisam declarar que a base não permite subtipos de hemorragia. Escrever
  "classificação de subtipos" sem qualificar seria afirmar mais do que os dados sustentam.
- **D-61:** **O teste externo de 200 imagens entra, só na tarefa binária**, reportado à parte
  como validação externa. O `labels.csv` da External_Test é `image_id,Stroke`, binário (130
  negativas, 70 positivas) — não há como quebrar por isquemia/hemorragia, o que já está
  registrado no STATE desde a Phase 2. Validação externa fortalece muito o artigo e o custo é
  uma inferência de 200 imagens. **Nenhuma tabela de resultado externo pode ser quebrada por
  classe**, e a ausência de subtipo no externo vai nas limitações.

### Entrada do modelo

- **D-62:** **3 canais, cada um uma janela do protocolo** — fecha a pendência que a D-32 e o
  docstring de `imagem.montar_canais` deixaram explicitamente para esta fase. Os pesos do
  ImageNet esperam 3 canais; preencher o terceiro com uma janela clínica dá significado
  radiológico a cada canal, em vez de duplicar informação ou mexer nos pesos de `conv1`.
  Alternativas recusadas: replicar a janela de parênquima no 3º canal (canal redundante, e a
  rede gastaria capacidade aprendendo que dois canais são iguais) e manter 2 canais somando os
  pesos de `conv1` do ImageNet (fiel à Trilha B, mas adultera os pesos pré-treinados, que são
  justamente o ativo que a CLS-01 quer aproveitar).
- **D-63:** **A terceira janela é parâmetro do YAML, nunca constante no código** — igual às
  duas atuais. `ConfiguracaoJanelas` hoje tem exatamente dois campos nomeados (`parenquima`,
  `ampla`) e `montar_canais` empilha os dois numa ordem que é contrato; estender para três é
  mudança de código **e** de configuração, e tem de passar pelo YAML versionado (D-11,
  CLAIM 25).
  **Custo verificado em disco:** o cache da Phase 2 guarda **HU**, não os canais janelados —
  `materializar.py` registra que congelar janelas em disco "amarraria o cache". Logo a terceira
  janela **não exige reconstruir o cache**, só recalcular o janelamento na leitura. Isso foi
  conferido antes de decidir; se o cache guardasse canais, a D-62 teria outro custo.
- **D-65A (fecha a PENDENTE-06A, decidida pela usuária em 17/11/2026):** a terceira janela é a
  ***stroke window*, WL 32 / WW 8**, com os valores da fonte primária: **Lev MH, Farkas J,
  Gemmete JJ, et al. Acute stroke: improved nonenhanced CT detection — benefits of soft-copy
  interpretation by using variable window width and center level settings.** *Radiology*
  1999;213(1):150-155. Razão da escolha: a Trilha A tem **Ischemia** como classe, e esta é a
  única das duas opções que acrescenta sinal sobre isquemia precoce — a janela óssea ajudaria a
  hemorragia, que o canal 1 (WL 80 / WW 200, a janela de sangue) já cobre.
  **Risco aceito e que vai declarado no artigo:** uma janela de largura 8 HU é frágil à
  calibração de HU entre aparelhos. Se o canal 2 se mostrar ruído na prática, isso é achado a
  reportar, não defeito a esconder.
  O valor entra no YAML versionado (D-11), nunca no código.
  **Variante "treinar com A e com B e comparar a AUC de validação": recusada pela usuária em
  18/11/2026** (resposta literal: "Recuso"). O plano 06-03 treina só com a *stroke window*.

- **PENDENTE-06A (FECHADA por D-65A):** o registro de como a decisão foi estreitada — é
  mudança de protocolo, não detalhe de implementação. A pesquisa de 16/11 estreitou o espaço e
  corrigiu uma citação que este contexto tinha errado:
  - **Achado que corta metade das opções:** a janela **ampla do protocolo (WL 80 / WW 200) já é
    a janela subdural/sangue** da literatura. Propor uma "janela de sangue" como terceira seria
    duplicar o canal 1.
  - **Opção A — *stroke window*.** Fonte primária: Lev et al., *Radiology* 1999;213(1):150-155,
    que reporta **WL 32 / WW 8** (sensibilidade de 57% para 71%). **Os valores "WL 35 / WW 30"
    escritos aqui antes vinham de material didático e têm citação fraca** — se a opção A for
    escolhida, usar os valores do artigo. Ajuda a isquemia; o risco é que uma janela de largura
    8-30 HU é frágil à calibração de HU entre aparelhos.
  - **Opção B — janela óssea**, WL 600 / WW 2000 ou 2800. Completa o trio canônico da RSNA,
    ajuda a hemorragia, e não acrescenta nada para a isquemia.
  - A escolha muda o que o canal 2 mede e entra no YAML versionado. **O planner não decide isto**
    — deve deixá-la como checkpoint bloqueante.

### Correções que a pesquisa trouxe ao que este contexto afirmava

- **`carregar_split_de_avaliacao` já aceita `"externo"`.** A preocupação registrada em
  Integration Points não se confirmou: não há trabalho a fazer ali para a D-61.
- **Bug latente que a D-63 teria encontrado na execução:** `configuracao._construir` (linha 577)
  só recursa quando `isinstance(tipo, type) and is_dataclass(tipo)`. Para um campo opcional como
  `Janela | None` o tipo é um `UnionType`, não um `type`, então **não há recursão e o dicionário
  do YAML passa cru** — a terceira janela viraria um `dict` em vez de uma `Janela`, em silêncio.
  Verificado no código em 16/11. Corrigir isso, com teste, é pré-requisito da terceira janela.

### Treinamento

- **D-64:** **Descongelamento progressivo**: treina a cabeça primeiro, depois libera os blocos
  finais do backbone. Com 6 GB de VRAM e 4.639 imagens de treino, o fine-tuning completo desde
  a época 1 tende a destruir as features do ImageNet enquanto a cabeça ainda está aleatória, e
  gradiente grande em backbone inteiro é o pior caso de memória. Alternativas recusadas:
  fine-tuning completo com LR baixo (mais simples de descrever, mais sensível a instabilidade,
  e o orçamento de VRAM é o mesmo problema da Trilha B) e só a cabeça, com backbone congelado
  (barato e reprodutível, mas imagem médica é longe do domínio do ImageNet e o desempenho
  costuma ficar na mesa).
  **O cronograma de descongelamento é hiperparâmetro do YAML versionado**, não constante no
  código — mesma regra da D-36 para a proporção de negativas.

### Claude's Discretion

- Estrutura interna dos módulos novos, nomes de funções e organização dos testes, seguindo as
  convenções já estabelecidas (português, snake_case, docstrings citando a seção do protocolo).
- Como as três tarefas compartilham a infra: uma única execução parametrizada por tarefa, ou
  três pontos de entrada. O critério é o da ROADMAP ("variantes reutilizando a mesma infra"),
  a forma é de implementação.
- Composição dos lotes para a tarefa ternária e de subtipo (a D-36 fixou 1:1 para a Trilha B,
  mas lá o problema era segmentação binária com 0,7% de área positiva; aqui o desbalanceamento
  é outro e o planner deve decidir com a evidência da base).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Protocolo e requisitos
- `.planning/REQUIREMENTS.md` — CLS-01 a CLS-04 (linhas 35-38) e o mapa de cobertura
- `.planning/ROADMAP.md` §"Phase 6" — goal, success criteria e os 3 planos previstos
- `.planning/PROJECT.md` — restrições de hardware, protocolo científico e timeline

### Decisões anteriores que amarram esta fase
- `.planning/phases/03-trilha-b-u-net-de-refer-ncia/03-CONTEXT.md` — D-31 a D-38. Ler em
  especial a **D-32** (origem da pendência de 2 vs. 3 canais, fechada aqui pela D-62) e a
  **D-36** (hiperparâmetro no YAML, não no código)
- `.planning/phases/02-pr-processamento-e-splits-congelados/02-CONTEXT.md` — D-22 (teste
  congelado por construção) e D-28 (as duas janelas do protocolo)
- `.planning/STATE.md` linha 184 — **a External_Test não tem subtipo**, verificado em disco em
  2026-11-12. É a base factual da D-61

### Código que esta fase reusa ou estende
- `04-experimentos/treinamento/imagem.py` — `montar_canais` e `ConfiguracaoJanelas`. O
  docstring de `montar_canais` **declara esta pendência nominalmente para a Phase 6**; ler
  antes de tocar em canais
- `04-experimentos/preprocessamento/materializar.py` — prova que o cache guarda HU, não canais
  janelados (base do custo verificado na D-63)
- `04-experimentos/treinamento/dados.py` — `carregar_split`, a guarda estrutural da D-22
- `04-experimentos/configuracoes/unet-base.yaml` — o formato de YAML de experimento a espelhar
- `.planning/codebase/CONVENTIONS.md` e `.planning/codebase/TESTING.md` — convenções e padrão
  de testes do repositório

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `treinamento/configuracao.py` (22 defs/classes): carga e validação de YAML com override
  tipado por `--set`. A configuração da Trilha A deve ser outro YAML versionado, não um
  formato novo.
- `treinamento/sementes.py`: fixação da semente 42 em `random`, `numpy` e `torch`. Usar como
  está — a semente é do protocolo.
- `treinamento/registro.py` + `treinamento/proveniencia.py`: os quatro artefatos da D-13 por
  execução (commit git, estado da árvore, versões, Python/CUDA/GPU). **Reusar integralmente**:
  é o que torna um número do artigo rastreável, e vale igual para a Trilha A.
- `treinamento/execucao.py`: ponto de entrada que monta configuração, fixa sementes, prepara o
  diretório da execução e chama o laço. O molde do ponto de entrada da Trilha A.
- `treinamento/laco.py`: época, AMP, parada antecipada e checkpoints. A Trilha A precisa de
  AMP pelo mesmo motivo (6 GB) e de parada antecipada por outra métrica (AUC, não Dice).
- `treinamento/imagem.py`: conversão HU e janelamento. Estender para a terceira janela.
- `treinamento/conjunto_dados.py`: `Dataset` sobre o cache da Phase 2, com guarda de versão de
  cache. A Trilha A lê o mesmo cache, com alvo escalar em vez de máscara.

### Established Patterns
- **Falha fechada (D-18):** sem `try/except` largo em código de pipeline; pré-condições
  validadas com exceção específica e mensagem com o valor recebido.
- **Hiperparâmetro vive no YAML versionado**, nunca como constante no código (D-11, CLAIM 25).
- **Módulo de métricas é puro** — `treinamento/metricas.py` não faz I/O nem lê YAML. As
  métricas da Trilha A (sensibilidade, especificidade, AUC, bootstrap) devem seguir a mesma
  regra, o que também as torna testáveis contra casos sintéticos.
- **Docstring cita a seção do protocolo** que o código implementa. Manter a rastreabilidade.

### Integration Points
- O cache de HU da Phase 2 e o `split_interno.csv` são a entrada; a coluna `rotulo` (0/1) serve
  à binária e a coluna `classe`/`grupo` à ternária e ao subtipo.
- O ponto de entrada `04-experimentos/avaliacao/` é o único caminho para o teste congelado, e
  é compartilhado com a Phase 5. A avaliação da Trilha A entra por ali, não por código novo.
- O `split_externo.csv` (200 imagens, `split == "externo"`) é a entrada da validação externa da
  D-61. **Confirmar que `carregar_split` trata `"externo"`** — hoje a guarda da D-22 cita
  apenas `"treino"` e `"validacao"`, então pode haver trabalho aí.

</code_context>

<specifics>
## Specific Ideas

- A comparabilidade entre trilhas é um valor explícito do projeto, e foi o que decidiu a D-62
  contra mexer nos pesos de `conv1`: as duas trilhas passam a divergir em **número de janelas**
  (um parâmetro declarado no YAML), não em adulteração de pesos pré-treinados.
- A D-60 nasceu de uma verificação em disco, não de preferência. O planner deve tratar "a base
  não tem subtipo" como fato verificado (`split_interno.csv`, 3 classes) e não revisitar.

</specifics>

<deferred>
## Deferred Ideas

- **Subtipos de hemorragia de verdade** (EDH/SDH/IPH/SAH/IVH): exigiria anotação nova ou outra
  base. Não é fase deste milestone; se um dia entrar, entra com base própria e protocolo próprio.
- **Validação externa das tarefas ternária e de subtipo:** impossível com a External_Test atual,
  que é binária. Fica para quando houver base externa rotulada por classe.
- **Comparação formal Trilha A vs. Trilha B** (classificação vs. segmentação como detector):
  é análise de resultados, não de treino. Pertence à Phase 7 ou ao artigo.

</deferred>

---

*Phase: 6-Trilha A — Classificação ResNet-50*
*Context gathered: 2026-11-16*
