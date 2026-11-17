# Phase 5: Avaliação de Segmentação - Research

**Researched:** 2026-11-16
**Domain:** métricas de distância de superfície (HD95/ASSD), bootstrap pareado, congelamento estrutural do teste
**Confidence:** HIGH no que importa (HD95/ASSD e bootstrap foram verificados executando código nesta sessão); MEDIUM nos pontos de convenção que dependem de escolha declarada.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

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

- **D-67:** **2.000 reamostragens, método percentil, unidade = imagem.** A unidade é imagem
  porque **a base não tem PatientID** — é literalmente a limitação que a AVAL-05 manda declarar.
  Isso tem consequência estatística real e precisa estar no relatório: fatias do mesmo paciente
  podem cair juntas na mesma reamostragem, o que **subestima a largura do IC**. Não é corrigível
  com estes metadados; é declarável. 2.000 reamostragens estabilizam um IC de 95% e rodam em
  segundos sobre 994 imagens. Alternativas recusadas: 10.000 (ganho na terceira casa decimal,
  sem efeito em nenhuma conclusão — reconsiderar apenas se algum IC ficar na fronteira de uma
  afirmação) e BCa (mais defensável para o Dice, que é assimétrico perto de 1, mas acrescenta
  código e explicação sem mudar o que o artigo vai afirmar).

### Claude's Discretion

- Organização dos módulos de `avaliacao/`, nomes de funções e formato exato dos arquivos de
  saída, respeitando as convenções do repositório.
- Como garantir estruturalmente a execução única por modelo (a success criterion 3 pede
  "uma única vez por modelo, via script dedicado"): a forma da guarda é de implementação, mas
  **tem de ser estrutural**, não uma instrução no README.
- Formato do relatório consolidado (Markdown versionado é o padrão do repositório).
- Quais casos sintéticos provam o módulo de métricas — com a exigência de que HD95/ASSD e o
  bootstrap pareado tenham caso de teste com resultado conhecido analiticamente.

### Deferred Ideas (OUT OF SCOPE)

- **BCa para o IC do Dice:** estatisticamente mais defensável perto de 1. Reconsiderar apenas
  se algum IC percentil cair na fronteira de uma afirmação do artigo.
- **10.000 reamostragens:** mesma condição — só se a terceira casa decimal passar a importar.
- **Avaliação externa de segmentação:** a External_Test é binária e sem máscara de subtipo;
  não há o que segmentar e avaliar ali. A Phase 6 a usa para classificação (D-61).
- **Correção de IC por agrupamento de paciente:** impossível sem PatientID. Fica como limitação
  declarada, não como trabalho.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Descrição (REQUIREMENTS.md) | Suporte desta pesquisa |
|----|------------------------------|------------------------|
| AVAL-01 | Dice médio por imagem positiva calculado para cada modelo | **Já existe**: `metricas.dice_medio_por_imagem` (+ `dice_agregado` ao lado). Trabalho desta fase = consumir, não reescrever. Ver §"Quem é 'positiva'" — N = 162 `Bleeding` no teste [VERIFIED: contagem do split_interno.csv nesta sessão] |
| AVAL-02 | Falsos positivos em negativas e erro de área | **Já existe**: `metricas.taxa_falso_positivo`, `area_media_predita_px`, `erro_de_area_mm2`. Negativas = 664 `Normal` no teste. O `spacing_efetivo_linha/coluna` por imagem vem do CSV de split |
| AVAL-03 | HD95 e ASSD sobre as máscaras preditas | §"HD95 e ASSD": receita scipy-only verificada executando, convenção de borda fixada, duas convenções concorrentes de agregação documentadas com recomendação |
| AVAL-04 | ICs por bootstrap para todas as métricas principais | §"Bootstrap percentil e bootstrap pareado": algoritmo + 5 casos de teste com resultado analítico, todos verificados executando |
| AVAL-05 | Relatório declara a ausência de PatientID | §"As três declarações obrigatórias" + §"Relatório" |
| SEG-04b | Máscaras preditas do teste congelado, pelo ponto de entrada `avaliacao/` | **BLOQUEADOR / trabalho desta fase.** §"As predições de teste NÃO existem em disco" |
</phase_requirements>

## Summary

O trabalho novo real desta fase é menor do que parece em código e maior do que parece em
pré-requisitos. Em código: **HD95/ASSD** e **bootstrap** (incluindo a variante pareada da D-66)
são as únicas métricas que não existem; AVAL-01 e AVAL-02 estão cobertas por `metricas.py`, já
testado, e a fase as **consome**. Tudo isso cabe em `numpy` + `scipy`, que já estão no
`pyproject.toml` nas versões 2.5.4 e 1.18.1 — **nenhuma dependência nova é necessária**, o que é
a resposta certa para um projeto que declara dependências para o CLAIM 2024.

Em pré-requisitos, a descoberta que muda o plano: **as predições do teste congelado não existem
em disco para nenhum dos dois modelos.** O que há em `tcc-runs` é `predicoes/validacao/` para a
U-Net (`unet-base-20261115-202130`) e para o nnU-Net (`ensaio-exportador-1epoca`, que além de ser
só validação é um ensaio de 1 época). Gerar as máscaras do teste é SEG-04b, requisito que
REQUIREMENTS.md atribuiu explicitamente a esta fase, e `inferencia.py` está arquitetado para não
poder fazê-lo (a CLI dele passa por `treinamento.dados.carregar_split`, que recusa `"teste"`).
Portanto a fase precisa de um ponto de entrada de inferência **novo**, dentro de `avaliacao/` —
e isso não é um detalhe de execução, é um plano.

O terceiro achado é que a "execução única por modelo" não precisa de invenção: `inferencia.py`
já tem a guarda estrutural certa em `exigir_predicoes_ausentes` (o índice existir em disco é a
trava; `--forcar` apaga o diretório inteiro em vez de mesclar rodadas). A fase deve **reusar essa
função**, não escrever outra.

**Primary recommendation:** três planos, não dois — (05-00) inferência do teste para os dois
modelos por `avaliacao/`, reusando `exigir_predicoes_ausentes` como trava de execução única;
(05-01) `avaliacao/distancias.py` + `avaliacao/bootstrap.py`, puros, scipy-only, provados contra
casos analíticos; (05-02) avaliação + relatório. Em HD95/ASSD, adotar a convenção do
**medpy/nnU-Net** (borda por erosão com conectividade 1, EDT com `sampling`, HD95 por percentil
do vetor **concatenado** dos dois sentidos, ASSD por média **das duas médias**) e escrevê-la na
docstring — porque existem duas convenções correntes para cada uma das duas métricas e a
diferença muda o número publicado.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Dice, FP, erro de área | `treinamento/metricas.py` (puro) | — | Já existe. "Há duas formas de obter o valor, nunca duas contas" — reimplementar na `avaliacao/` seria a segunda conta |
| HD95, ASSD | `avaliacao/` (módulo puro novo) | — | Ver §"Onde mora o código novo". O treino nunca usa distância; pôr em `treinamento/` seria código morto do lado protegido da fronteira |
| Bootstrap (simples e pareado) | `avaliacao/` (módulo puro novo) | — | Estatística de **avaliação final**; não tem consumidor no treino |
| Espaçamento físico (mm) | `treinamento/geometria.spacing_efetivo` + colunas do CSV de split | — | Única fonte. A `avaliacao/` lê `spacing_efetivo_linha/coluna` de `RegistroSplit`, já calculadas e congeladas no split |
| Leitura do teste congelado | `avaliacao/dados_avaliacao.py` | — | Único caminho autorizado (D-22) |
| Inferência no teste (SEG-04b) | `avaliacao/` (CLI nova) | reusa `treinamento.modelo`, `treinamento.conjunto_dados`, `treinamento.inferencia` (constantes e guarda) | A direção de import permite: `avaliacao` → `treinamento` |
| Proveniência da execução de avaliação | `treinamento/proveniencia.py` + `registro.py` | — | Uma avaliação é uma execução; os 4 artefatos da D-13 valem aqui |
| Relatório consolidado | Markdown versionado em `.planning`/`03-escrita` ou `04-experimentos/avaliacao/resultados/` | — | Decisão de formato é discricionária; o conteúdo obrigatório está em §"As três declarações" |

## Standard Stack

### Core (tudo já instalado — nenhuma instalação nesta fase)

| Library | Version (pinada) | Purpose | Why Standard |
|---------|------------------|---------|--------------|
| `numpy` | 2.5.4 | arrays, `percentile`, `default_rng` para o bootstrap | já no `pyproject.toml` [VERIFIED: pyproject.toml lido nesta sessão] |
| `scipy` | 1.18.1 | `ndimage.distance_transform_edt`, `ndimage.binary_erosion`, `ndimage.generate_binary_structure` | é com estas três funções que medpy, nnU-Net e evalutils implementam distância de superfície [CITED: loli.github.io/medpy/_modules/medpy/metric/binary.html] |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| scipy puro | `medpy` (`medpy.metric.binary.hd95/assd`) | É a referência de fato da área, mas acrescenta dependência cujo núcleo são **exatamente** as três chamadas scipy acima. Custo real: mais uma linha no `uv.lock` a declarar no CLAIM 2024, e uma lib que no caso degenerado levanta `RuntimeError` — comportamento que a D-65 já resolve antes de chamar. **Recusar.** |
| scipy puro | `surface-distance` (DeepMind) | Pensado para 3D, usa tabela de área de superfície por configuração de vizinhança (mais correto para volume, irrelevante para fatia 2D isolada) e não está no PyPI com versão estável pinável. **Recusar.** |
| scipy puro | `SimpleITK` 2.5.7 (já instalado!) — `HausdorffDistanceImageFilter` | Tentador por já estar no lock. Recusar ainda assim: o filtro do SimpleITK dá HD e *average* HD, **não** o percentil 95, e não expõe o vetor de distâncias — que é justamente o que o bootstrap e o N efetivo da D-65 precisam. Para HD95 seria necessário reimplementar em cima dele de todo modo. |
| scipy puro | `evalutils.stats` | Mesmo conteúdo, dependência extra. Recusar. |

**Installation:** nenhuma. `scipy==1.18.1` e `numpy==2.5.4` já estão em `[project].dependencies`.
**Atenção de versão:** `scipy.ndimage.morphology` (o caminho de import que a fonte antiga do medpy
usa) **foi removido** nas séries recentes do scipy. Importar sempre de `scipy.ndimage`
diretamente. [VERIFIED: código executado nesta sessão com scipy 1.18.1 importando de `scipy.ndimage`]

## Package Legitimacy Audit

Não aplicável: **esta fase não instala nenhum pacote externo.** Todas as dependências necessárias
(`numpy`, `scipy`) já estão pinadas em `pyproject.toml` e presentes em `uv.lock`. Nenhuma linha
nova de dependência é recomendada por esta pesquisa — e a recomendação explícita é **não**
acrescentar `medpy` nem `surface-distance`.

**Packages removed due to slopcheck [SLOP] verdict:** none
**Packages flagged as suspicious [SUS]:** none

## BLOQUEADOR: as predições de teste NÃO existem em disco

[VERIFIED: `find` e `ls -R` sobre `C:\dev\uvv\tcc-runs` nesta sessão]

```
tcc-runs/
├── unet-base-20261115-202130/           # U-Net de referência, run real (79 épocas,
│   ├── melhor.pth  (época 64)           #   dice_validacao 0,8465; limiar calibrado 0,45)
│   ├── calibracao_limiar.json           #   limiar=0.45, 162 positivas / 664 negativas
│   └── predicoes/validacao/             # <-- SÓ validação
├── nnunet/
│   ├── results/.../nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/
│   │   ├── checkpoint_best.pth          # existe
│   │   ├── checkpoint_latest.pth        # <-- `latest`, não `final`: ver nota abaixo
│   │   └── training_log_2026_11_16_*.txt  (4 logs, o último 23:14)
│   └── ensaio-exportador-1epoca/predicoes/validacao/   # <-- ensaio de 1 ÉPOCA, e só validação
└── preproc/                             # cache materializado da Phase 2
```

**Consequências para o plano:**

1. **Nenhum diretório `predicoes/teste/` existe para nenhum dos dois modelos.** Gerá-los é
   SEG-04b, que REQUIREMENTS.md (linhas 23 e a nota de 2026-11-14) atribui explicitamente a esta
   fase: *"a Phase 3 não poderia produzi-las sem furar o congelamento da partição de `6c8aa4b`"*.
   O planner **não pode** assumir as predições como insumo pronto.
2. **`treinamento/inferencia.py` não pode gerá-las, por construção.** A docstring do módulo diz
   em voz alta: *"Nesta fase a inferência roda só sobre `treino` e `validacao` — o teste
   congelado é da Phase 5, por `avaliacao/` (D-22)"*; e a CLI resolve o split por
   `treinamento.dados.carregar_split`, que aceita apenas `treino`/`validacao`. Logo a fase precisa
   de uma **CLI nova em `avaliacao/`** que use `dados_avaliacao.carregar_split_de_avaliacao`.
3. **A assimetria da probabilidade é regra, não detalhe.** `inferencia.py` grava o mapa `float32`
   **apenas** na validação, atrás de `deve_gravar_probabilidade`, e a justificativa escrita é
   que "o que protege o teste é o arquivo **não existir**". A inferência de teste desta fase
   **tem de gravar máscara binária e nada mais**, e esse é um teste a escrever.
4. **O limiar vem do checkpoint e só dele** (D-44). `melhor.pth` da U-Net tem `limiar=0.45`
   calibrado na validação; `limiar is None` é erro, nunca 0,5 implícito. Para o nnU-Net,
   `predicoes.json` grava `limiar: null` deliberadamente (o framework decide por `argmax`) — e o
   plano 04-03 já previu a chave que diz à Phase 5 como tratar o nulo.
5. **Dependência de fase aberta, a confirmar com a usuária:** o diretório de 250 épocas tem
   `checkpoint_latest.pth` mas **não** `checkpoint_final.pth` (o de 1 época tem os dois), e o
   STATE.md registra o 04-03 como "próximo", não concluído. Isso é sinal de rodada ainda em
   andamento ou interrompida. **A Phase 5 não pode ler o teste duas vezes** — então inferir o
   teste com um nnU-Net cujo treino não está declarado concluído gastaria a única leitura
   autorizada. **Isto é um gate de planejamento: o 04-03 tem de estar fechado antes do plano de
   inferência de teste rodar.** [VERIFIED: listagem de diretório + STATE.md lidos nesta sessão]
6. **O exportador do nnU-Net já existe** (`04-experimentos/nnunet_trilha_b/exportar_predicoes.py`,
   entregue no 04-03 Task 1) e põe as predições no layout da U-Net. Mas sua assinatura é
   `exportar(raiz_validacao, destino, ...)` — o planner deve verificar se ela generaliza para
   `teste` ou se o insumo correto é `nnUNetv2_predict` rodado sobre um diretório de teste
   convertido. **Não reescrever o exportador**; adaptá-lo se necessário.

## Quem é "positiva" e quem é "negativa" no teste — D-35, e uma pergunta aberta

Composição do teste congelado [VERIFIED: contagem direta sobre `02-dados/splits/split_interno.csv`
nesta sessão]:

| classe | n | `alvo_trilha_b` | tem máscara (`area_px > 0`) |
|--------|---|------------------|------------------------------|
| `Bleeding` | **162** | true | sim |
| `Ischemia` | **168** | true | sim |
| `Normal` | **664** | false | não |
| **total** | **994** | | 330 com lesão anotada |

Área de lesão nas 330: **mín. 59 px, máx. 27.093 px** (o CONTEXT fala de 56 px — é a menor da base
inteira, não a do teste; o planner deve usar 59 px se citar o teste).

**A armadilha da D-35, já codificada em teste:** `alvo_trilha_b` significa "tem máscara", **não**
"é alvo da Trilha B". Ele é `true` em toda `Ischemia` com lesão. Filtrar as positivas de
hemorragia por `alvo_trilha_b` em vez de por `classe == "Bleeding"` é o defeito que
`test_conjunto_dados.py::test_indices_por_classe_ignora_alvo_trilha_b` existe para pegar, e que
`conversao.py` documenta na linha 29. **AVAL-01 sobre 162, não sobre 330.**

**Precedente estabelecido para as negativas:** o `calibracao_limiar.json` da U-Net registra
`n_imagens_positivas: 162` e `n_imagens_negativas: 664` na validação — ou seja, a Phase 3 usou
`Bleeding` como positivas e **só `Normal`** como negativas, deixando as `Ischemia` fora dos dois
conjuntos. Seguir esse precedente mantém treino e artigo medindo a mesma coisa.

**Pergunta aberta (para o planner levar ao checkpoint humano, não resolver sozinho):** as 168
`Ischemia` do teste são imagens sem hemorragia; um FP de hemorragia sobre uma isquemia é um erro
clinicamente diferente de um FP sobre uma imagem normal. Reportá-las como **terceira linha
descritiva** da tabela de FP (sem entrar na AVAL-02, que seguiria com as 664) custa quase nada e
é informação que um revisor pode pedir. Mas acrescentar uma métrica não prevista ao teste
congelado é decisão de protocolo, não de implementação. **Decidir antes de gerar as predições**,
porque depois a única leitura já foi gasta. [ASSUMED: que o revisor pediria — é julgamento, não
fato verificado]

## HD95 e ASSD: definição citável e implementação

### 1. O que são, exatamente

Ambas são **distâncias entre superfícies (contornos)**, não entre conjuntos de pixels do interior.
O objeto medido é o conjunto de pixels de **borda** de cada máscara, e a medida base é, para cada
pixel de borda de A, a distância euclidiana ao pixel de borda **mais próximo** de B:

```
d(A→B) = { min_{b ∈ S(B)} ||a − b||  :  a ∈ S(A) }     (vetor, um valor por pixel de borda de A)
```

onde `S(·)` é o conjunto de borda. As duas métricas são estatísticas desse par de vetores
`d(A→B)` e `d(B→A)`. Como `d(A→B)` e `d(B→A)` em geral diferem (A pode estar inteiro dentro de B),
**toda** definição útil é simetrizada — e é **como** se simetriza que gera as duas convenções
concorrentes abaixo.

### 2. As duas convenções concorrentes — e isto muda o número publicado

[CITED: https://loli.github.io/medpy/_modules/medpy/metric/binary.html — fonte do `medpy.metric.binary`, lida nesta sessão]

**HD95:**

| Convenção | Fórmula | Quem usa |
|-----------|---------|----------|
| **(a) percentil do vetor concatenado** | `np.percentile(np.hstack([d(A→B), d(B→A)]), 95)` | **medpy `hd95`**, e por consequência nnU-Net, MSD/BraTS e a maior parte da literatura de segmentação médica |
| (b) máximo dos percentis por sentido | `max(p95(d(A→B)), p95(d(B→A)))` | leitura literal de "HD95 = versão robusta do HD", já que `hd` é `max(max, max)` |

A (b) é a leitura mais natural a partir de `hd`, e é por isso que se escreve HD95 pensando nela
sem perceber que a biblioteca de referência faz (a). Note que o próprio medpy é **inconsistente
entre suas duas funções**: `hd` toma o máximo por sentido e depois o maior dos dois; `hd95`
concatena antes da estatística. A (a) é mais branda quando as duas bordas têm tamanhos muito
diferentes (a borda maior domina o vetor concatenado e dilui a cauda da menor) — e no teste desta
base, com lesões de 59 a 27.093 px, isso é regime real, não teórico.

**→ Recomendação: (a), a do medpy/nnU-Net**, pelo único critério que importa aqui —
comparabilidade do número do artigo com a literatura que o leitor conhece. **E escrever a fórmula
na docstring**, porque a discrepância entre (a) e (b) é exatamente o tipo de detalhe que torna um
resultado irreprodutível quando fica implícito.

**ASSD** (o nome completo é *average symmetric surface distance*):

| Convenção | Fórmula | Quem usa |
|-----------|---------|----------|
| **(a) média das duas médias** | `(mean(d(A→B)) + mean(d(B→A))) / 2` | **medpy `assd`** (`np.mean([asd(A,B), asd(B,A)])`) |
| (b) média agrupada | `(Σ d(A→B) + Σ d(B→A)) / (|S(A)| + |S(B)|)` | várias challenges; é a média sobre todos os pixels de borda dos dois lados |

As duas coincidem quando `|S(A)| == |S(B)|` e divergem quando não — a (b) dá mais peso à borda
maior, a (a) dá peso igual aos dois sentidos. **→ Recomendação: (a), a do medpy**, pela mesma
razão de comparabilidade, declarada em docstring. (Verificado nesta sessão num caso em que as
bordas têm o mesmo tamanho: ambas devolvem 0,5 — por isso o caso de teste **tem de** incluir
bordas de tamanhos diferentes, senão não distingue as convenções.)

### 3. Extração da borda: a convenção que muda o número silenciosamente

A borda é o objeto XOR sua própria erosão por um elemento estruturante:

```python
from scipy.ndimage import binary_erosion, generate_binary_structure

def borda(mascara):
    m = np.asarray(mascara, dtype=bool)
    elemento = generate_binary_structure(m.ndim, 1)          # conectividade 1 = cruz
    return m ^ binary_erosion(m, structure=elemento, iterations=1, border_value=0)
```

Quatro escolhas embutidas aqui, todas com consequência numérica:

1. **`connectivity=1` (cruz 4-vizinhos), não 2 (quadrado 8-vizinhos).** É o default do medpy e é
   coerente com `metricas.componentes_conexos`, que já usa conectividade 4 neste repositório.
   Conectividade 2 **engrossa** a borda nos cantos e muda as duas métricas. [VERIFIED: medido
   nesta sessão — `borda()` de um quadrado 5×5 cheio tem 16 pixels com conectividade 1]
2. **Borda interna** (pixels **do** objeto), não externa. Com `border_value=0`, um objeto que
   toque a margem do array ainda perde aquela linha na erosão, logo ela conta como borda — o
   comportamento certo (a margem da imagem não é continuação da lesão).
3. **Máscara 3×3 ou menor é inteiramente borda.** Verificado: `borda(ones((3,3)))` = 8 pixels
   (todos menos o centro). Nenhuma lesão da base é tão pequena (mín. 59 px), mas os casos de teste
   sintético serão, e o número ali tem de ser o esperado.
4. **Lesão com buraco tem borda interna também** — correto e desejado: o contorno do buraco é
   contorno.

### 4. O espaçamento físico: `sampling`, e por que não dá para pós-multiplicar

`scipy.ndimage.distance_transform_edt` aceita `sampling=(spacing_linha, spacing_coluna)` e devolve
a distância **já em milímetros**:

```python
from scipy.ndimage import distance_transform_edt

def distancias_de_superficie(predita, referencia, *, spacing_linha, spacing_coluna):
    """Vetores d(P→R) e d(R→P) em mm. Exige as duas máscaras não vazias (D-65)."""
    sp = (float(spacing_linha), float(spacing_coluna))
    bp, br = borda(predita), borda(referencia)
    if not bp.any() or not br.any():
        raise ValueError("...")                       # D-18: falha fechada
    # EDT mede distância ao ZERO mais próximo → inverter a borda de destino
    mapa_para_r = distance_transform_edt(~br, sampling=sp)
    mapa_para_p = distance_transform_edt(~bp, sampling=sp)
    return mapa_para_r[bp], mapa_para_p[br]
```

Dois pontos que o planner precisa saber:

- **`~br`, não `br`.** A EDT mede a distância de cada elemento **não nulo** ao **zero** mais
  próximo. Para obter "distância até a borda de R", a entrada é o complemento da borda de R.
  Esquecer a inversão produz números plausíveis e errados — é o bug clássico desta métrica.
- **Com espaçamento anisotrópico, `sampling` é obrigatório; multiplicar depois não funciona.**
  Verificado nesta sessão com `sampling=(0.5, 2.0)`: as distâncias saem no conjunto {0; 0,5; 2,0},
  ou seja, **o pixel vizinho mais próximo muda** quando os eixos têm escalas diferentes. Nenhum
  fator escalar aplicado a um mapa isotrópico reproduz isso.
  Na prática desta base o efeito é ínfimo — `geometria.spacing_efetivo` documenta que as 242
  imagens com linha ≠ coluna têm razões 0,999–1,001, arredondamento de string DICOM e não
  anisotropia física —, mas usar `sampling` com as duas colunas **custa zero** e preserva esse
  0,1%. **Usar.**
- **A fonte do espaçamento é o CSV de split, não um recálculo.** `RegistroSplit` já tem
  `spacing_efetivo_linha` e `spacing_efetivo_coluna`, gravados em `6c8aa4b` por
  `geometria.spacing_efetivo` (ex.: `0.565000`). Chamar `spacing_efetivo` de novo na `avaliacao/`
  seria a "segunda conta" que `geometria.py` proíbe na própria docstring. **Ler a coluna.**

### 5. A região válida pré-pad — avaliar, decidir, declarar

`ResultadoGeometria.linhas_validas/colunas_validas` existem, pela docstring, *"para reconstruir a
região válida para mascarar HD95/ASSD"*, e as duas colunas estão no CSV de split. No teste, **todas
as 994 imagens têm `linhas_validas == colunas_validas == 512`** nas amostras inspecionadas — ou
seja, sem pad, e a questão é provavelmente vazia. **Ainda assim o planner deve medir** (uma
contagem no CSV) e, se houver qualquer imagem com região válida < 512, decidir explicitamente se
a borda da região válida entra na superfície. É barato agora e irrecuperável depois.
[ASSUMED: que todas as 994 são 512×512 — inspecionei amostras, não a coluna inteira]

### 6. Casos de teste com resultado analítico (todos conferidos executando)

| Caso | Entrada | Esperado | Status |
|------|---------|----------|--------|
| Idênticas | A = A, 3×3 em 9×9 | todas as distâncias 0 → HD95 = 0, ASSD = 0 | [VERIFIED] `d.max() == 0.0` nos dois sentidos |
| Deslocamento de 1 px | quadrados 3×3 em colunas 2:5 e 3:6, `sampling=(1,1)` | vetores `[0,0,0,0,1,1,1,1]` nos dois sentidos → HD95 = 1,0; HD = 1,0; ASSD = 0,5 (as duas convenções coincidem aqui) | [VERIFIED] exatamente esses números |
| Anisotropia | o mesmo par, `sampling=(0.5, 2.0)` | distâncias no conjunto {0; 0,5; 2,0} — prova que `sampling` não é fator escalar | [VERIFIED] |
| Borda de bloco cheio | `ones((3,3))` e `ones((5,5))` | 8 e 16 pixels de borda | [VERIFIED] — fixa a convenção de conectividade 1 |
| **Bordas de tamanhos diferentes** | lesão pequena contida numa grande | **as duas convenções de ASSD divergem; as duas de HD95 divergem** | a escrever — é o único caso que prova que a convenção escolhida é a implementada |
| Degenerado | predita vazia, referência não | `ValueError` (D-65 + D-18), nunca um número | a escrever |

O caso de bordas assimétricas é o mais importante da lista: sem ele, um teste verde não distingue
a convenção (a) da (b), e a declaração na docstring fica sem prova.

## Bootstrap percentil e bootstrap pareado

### Algoritmo (D-67: B = 2000, percentil, unidade = imagem)

```python
rng = np.random.default_rng(semente)
indices = rng.integers(0, n, size=(B, n))        # n índices com reposição, B vezes
replicas = valores_por_imagem[indices].mean(axis=1)
inferior, superior = np.percentile(replicas, [2.5, 97.5])
```

Três detalhes que são do protocolo, não de implementação:

- **A unidade da reamostragem é a imagem** → o insumo do bootstrap é o **vetor de métrica por
  imagem**, não a métrica agregada. Isso tem uma consequência de design em `metricas.py`:
  `dice_medio_por_imagem` devolve só a média. O bootstrap precisa dos 162 valores individuais.
  **Não duplicar o cálculo do Dice**: a forma certa é a `avaliacao/` montar o vetor com
  `[metricas.dice_binario(p, r, vazio_vazio=...) for ...]` — a mesma função que
  `dice_medio_por_imagem` chama internamente —, e só então agregar. "Duas formas de obter o
  valor, nunca duas contas" continua respeitado.
- **`dice_agregado` e `taxa_falso_positivo` não são médias de valores por imagem.** O Dice agregado
  é uma razão de somas: a réplica correta reamostra as imagens e **recalcula a razão** sobre as
  somas reamostradas (acumular interseção e soma por imagem num par de vetores e dividir as somas
  reamostradas). A taxa de FP é a média de um indicador 0/1 por imagem — essa sim é média, e o
  bootstrap padrão vale. Tratar o Dice agregado como média de Dices por imagem é um erro silencioso.
- **`np.random.default_rng(semente)`, não `np.random.seed`.** `sementes.py` fixa o estado global
  para treino; o bootstrap deve ter gerador próprio e semente registrada no artefato de saída,
  senão o IC do artigo não é reproduzível. Semente do protocolo: 42.

### A variante pareada (D-66)

```python
indices = rng.integers(0, n, size=(B, n))        # UM sorteio
diferencas = (valores_b - valores_a)[indices].mean(axis=1)   # aplicado aos DOIS modelos
```

A chave é que o sorteio de índices acontece **uma vez** e vale para os dois modelos. Equivalente e
mais claro: calcular o vetor de diferenças por imagem primeiro e fazer bootstrap simples sobre ele
— mas o planner deve exigir que o **vetor de índices** seja o objeto compartilhado, porque é essa
a forma que generaliza para as métricas que não são médias (Dice agregado).

**Pré-requisito que o pareamento impõe:** os dois vetores têm de estar **alinhados pela mesma
chave de imagem**, na mesma ordem. A chave é o par `(grupo, id)` — o 04-03 já fixou isso e o
`predicoes.csv` dos dois modelos tem as colunas `id`/`grupo`. **O alinhamento deve ser por junção
explícita sobre `(grupo, id)` e com asserção de igualdade de conjunto, nunca por ordem de
`rglob`** — a ordem de listagem de diretório não é contrato.

**Sutileza da D-65 ⊗ D-66, que precisa de decisão no plano:** o bootstrap pareado de HD95/ASSD só
pode usar imagens avaliáveis para **os dois** modelos (ambas as predições não vazias). Esse
subconjunto é **menor** que cada subconjunto individual e **diferente** dele. Consequência: os ICs
individuais de HD95 de cada modelo e o IC da diferença têm **N diferentes**, e o relatório precisa
mostrar três números de N, não um. A alternativa (restringir também os ICs individuais ao
subconjunto comum) é defensável e mais simples de explicar. **Decisão de protocolo para o
checkpoint humano.**

### Casos de teste com resultado analítico (todos conferidos executando)

| Caso | Entrada | Esperado | Status |
|------|---------|----------|--------|
| **Diferença constante** | `b = a + 0,05` para toda imagem | toda réplica tem média 0,05 → IC = **[0,05; 0,05]**, largura exatamente zero | [VERIFIED] `(0.05, 0.05, 0.05)` a menos de erro de ponto flutuante |
| n = 1 | a=[0,4], b=[0,9] | IC = [0,5; 0,5] | [VERIFIED] |
| Determinismo | mesma semente, duas chamadas | ICs idênticos bit a bit | [VERIFIED] |
| Antissimetria | IC(a→b) vs IC(b→a) | `inferior(a,b) == −superior(b,a)` e vice-versa | [VERIFIED] exato |
| **Pareado vs. independente** | `a` muito variável (0,1 a 0,9), `b = a + 0,05` | IC pareado = [0,05; 0,05]; ICs independentes = **[0,286; 0,694]** e **[0,336; 0,744]**, sobrepostos em quase toda a extensão | [VERIFIED] — este é o caso que **prova a D-66** e merece estar no teste e, em uma linha, no relatório |
| Vetores desalinhados | tamanhos diferentes | `ValueError` | a escrever |

O caso da diferença constante é o melhor teste possível para um bootstrap: a resposta é analítica,
exata, e qualquer bug de reamostragem (sortear índices separados por modelo, reamostrar por
réplica em vez de por imagem) a quebra imediatamente.

## Execução única por modelo: garantia estrutural, sem código novo

A success criterion 3 pede "uma única vez por modelo, via script dedicado", e a D-65/D-67 não
dizem como. **O mecanismo já existe neste repositório e deve ser reusado:**

`treinamento.inferencia.exigir_predicoes_ausentes(raiz_split, forcar)` — a trava é o **índice
`predicoes.csv` existir em disco**; se existe e não há `--forcar`, levanta `ValueError`. E
`--forcar` apaga o **diretório inteiro**, não só o índice, com a justificativa escrita na docstring:
meia rodada de uma versão e meia de outra, com o índice descrevendo só a última, é pior que o erro.
Sem `ignore_errors=True`.

Camadas recomendadas para o plano, em ordem de força:

1. **A trava de artefato acima**, reusada tal e qual (não reimplementada) para `predicoes/teste/`
   e para o diretório de resultados da avaliação.
2. **Dois pontos de entrada separados**, um por etapa: inferir o teste (grava máscaras) e avaliar
   (lê máscaras, grava métricas). Separados, a avaliação pode ser reexecutada à vontade — ela não
   toca a imagem, só as máscaras já congeladas — enquanto a **leitura dos pixels do teste**
   acontece uma vez só por modelo. Essa separação é, sozinha, a maior parte da garantia pedida.
3. **O `--forcar` da inferência de teste deve ser mais caro que o da validação.** Opções para o
   planner: não oferecer `--forcar` nesta CLI (reexecutar exige apagar à mão, ato deliberado e
   visível no shell), ou exigir uma flag de nome inequívoco. A D-22 protege o teste pela
   arquitetura; uma flag de uma letra que reinfere o teste em silêncio é o furo na arquitetura.
4. **Proveniência obrigatória** (D-13): `predicoes.json` do teste com commit, versão do torch,
   checkpoint, época, limiar e semente. É o que torna o número rastreável — e, se alguém
   reexecutar, é o que denuncia.
5. **Teste AST já existente, estendido:** `test_dados.py` varre `treinamento/*.py` proibindo
   `import avaliacao`. Qualquer módulo novo em `treinamento/` entra na varredura automaticamente.
   O planner deve verificar se o inverso também merece asserção: que a CLI de inferência de teste
   obtém o split **somente** por `dados_avaliacao.carregar_split_de_avaliacao` e nunca por
   `carregar_split`.

## Onde mora o código novo

| Módulo proposto | Conteúdo | Por que ali |
|-----------------|----------|-------------|
| `avaliacao/distancias.py` | `borda`, `distancias_de_superficie`, `hd95`, `assd`; puro, numpy+scipy | Nenhum consumidor no treino. Pôr em `treinamento/metricas.py` acrescentaria scipy-morfologia ao lado protegido da fronteira sem ninguém para usá-la |
| `avaliacao/bootstrap.py` | `ic_percentil`, `ic_percentil_pareado`; puro | Estatística de avaliação final |
| `avaliacao/inferir_teste.py` (CLI) | SEG-04b para a U-Net; reusa `treinamento.modelo`, `conjunto_dados`, constantes e `exigir_predicoes_ausentes` de `inferencia.py`; split por `dados_avaliacao` | Único caminho autorizado ao teste |
| `avaliacao/avaliar.py` (CLI) | lê `predicoes/teste/` dos dois modelos, chama `metricas` + `distancias` + `bootstrap`, grava resultados | Separação que dá a garantia de leitura única |
| `04-experimentos/testes/test_distancias.py`, `test_bootstrap.py`, `test_inferir_teste.py` | os casos analíticos acima | Convenção do repositório (todos os testes em `04-experimentos/testes/`) |

**Alternativa a considerar, se o planner preferir:** `distancias.py` e `bootstrap.py` em
`treinamento/`, pelo argumento de que são puros como `metricas.py` e que a D-22 proíbe
`treinamento → avaliacao`, não a recíproca. É defensável; a recomendação aqui é `avaliacao/`
porque ninguém no treino os chama, e código não chamado do lado protegido da fronteira convida a
alguém a chamá-lo um dia.

**Regra que vale nos dois casos: nada de reimplementar.** `dice_binario`, `dice_medio_por_imagem`,
`dice_agregado`, `taxa_falso_positivo`, `area_predita_px`, `area_media_predita_px`,
`erro_de_area_mm2`, `componentes_conexos`, `calibrar_limiar` **existem e estão testados**. A fase
os importa.

## Don't Hand-Roll

| Problema | Não construir | Usar | Por quê |
|----------|---------------|------|---------|
| Distância ao contorno mais próximo | varredura de pares de pixels, ou dilatação iterativa contando passos | `scipy.ndimage.distance_transform_edt(~borda, sampling=...)` | EDT exata em tempo linear; a versão ingênua é O(|A|·|B|) e a por dilatação dá distância de chanfro (aproximação), não euclidiana |
| Extração de contorno | laço sobre vizinhos | `m ^ binary_erosion(m, generate_binary_structure(2,1))` | é a definição que medpy/nnU-Net usam; replicar a mão é replicar com outra conectividade sem perceber |
| Espaçamento efetivo em mm | recalcular `spacing / fator` | coluna `spacing_efetivo_*` do CSV de split (congelada) | `geometria.py`: "há duas formas de obter o valor, nunca duas contas" |
| Dice, FP, erro de área | qualquer coisa | `treinamento.metricas` | o Dice do artigo tem de ser **a mesma chamada de função** do Dice do treino |
| Percentil | interpolação própria | `np.percentile` (interpolação linear, default) | é o que o medpy usa; qualquer outro método move a terceira casa do HD95 |
| Guarda de execução única | flag em arquivo, variável de ambiente, nota no README | `inferencia.exigir_predicoes_ausentes` | já resolve a mistura de rodadas, com a justificativa escrita |
| RNG | `np.random.seed` global | `np.random.default_rng(42)` | estado global compartilhado com `sementes.py` torna o IC dependente da ordem de execução |

**Key insight:** quase tudo nesta fase já está escrito — em `metricas.py`, em `geometria.py`, em
`inferencia.py`, em `dados_avaliacao.py`. O trabalho novo genuíno são duas funções de distância,
duas de bootstrap, e uma CLI de inferência que o resto da arquitetura foi desenhado para que
existisse aqui e não antes.

## Common Pitfalls

### 1. Esquecer a inversão antes da EDT
**O que acontece:** `distance_transform_edt(borda_r)` mede a distância da borda ao fundo, não à
outra borda. Os números saem pequenos e plausíveis.
**Como evitar:** o caso de teste "idênticas → 0" pega. O caso "deslocamento de 1 px → 1,0" também.
**Sinal:** HD95 absurdamente baixo em predições visivelmente ruins.

### 2. Convenção de agregação implícita
**O que acontece:** a docstring diz "HD95" e o código faz (b) enquanto o revisor lê (a) — ou
vice-versa. Diferença de dezenas de por cento em bordas assimétricas.
**Como evitar:** fórmula escrita na docstring **e** um caso de teste com bordas de tamanhos
diferentes, que é o único que distingue as duas.

### 3. Tratar Dice agregado e taxa de FP como médias por imagem no bootstrap
**O que acontece:** o IC do Dice agregado sai errado, porque ele é razão de somas e não média.
**Como evitar:** reamostrar índices e **recalcular** a razão por réplica.

### 4. Alinhar os dois modelos por ordem de diretório
**O que acontece:** o bootstrap pareado compara a imagem *i* de um modelo com a *j* do outro. O IC
fica largo e a conclusão vira "nenhuma diferença", silenciosamente.
**Como evitar:** junção explícita por `(grupo, id)` e asserção de igualdade de conjuntos.

### 5. Reportar distância sem N (viola a D-65 literalmente)
**Como evitar:** o tipo de retorno das funções de distância deve **carregar** o N avaliável e o N
excluído junto do valor — um `dataclass(frozen=True)`, no molde de `ResultadoCalibracao`. Assim é
impossível imprimir a média sem ter o N na mão. Essa é a forma estrutural de obedecer a D-65; uma
instrução no relatório não é.

### 6. Gravar a probabilidade do teste
**O que acontece:** fica em disco o artefato que permite garimpar outro limiar meses depois — o
que a D-22 e `deve_gravar_probabilidade` existem para impedir.
**Como evitar:** teste que afirma que `predicoes/teste/probabilidade/` **não existe** e que
`probabilidade_gravada` é `false` no `predicoes.json` do teste.

### 7. Inferir o teste antes de o 04-03 fechar
**O que acontece:** a única leitura autorizada é gasta num nnU-Net cujo treino não está declarado
concluído.
**Como evitar:** gate explícito no plano. Ver item 5 do bloqueador.

## As três declarações obrigatórias do relatório (AVAL-05 + D-65 + D-66 + D-67)

Não são opcionais, e cada uma tem um dono técnico nesta pesquisa:

1. **N efetivo ao lado de toda métrica de distância** (D-65), em tabela **e** em texto. Com a
   sutileza de que o IC pareado de HD95/ASSD tem N próprio, menor que os individuais.
2. **Limite de interpretação do IC da diferença** (D-66): consistência sob reamostragem **deste**
   teste, com um único split e sem IDs de paciente — não superioridade de arquitetura. O protocolo
   (P5 do 04-VALIDATION) pergunta "está na faixa?", não "qual ganhou?".
3. **Bootstrap por imagem subestima a largura do IC** (D-67 = AVAL-05): fatias do mesmo paciente
   podem cair juntas na mesma reamostragem; a base não tem `PatientID`, logo não é corrigível com
   estes metadados.

Ao lado delas, o relatório deve trazer a **convenção de HD95/ASSD escolhida, por extenso** — não é
uma das três declarações exigidas, mas é o item sem o qual o número não é reproduzível por
terceiros.

## Environment Availability

| Dependência | Requerida por | Disponível | Versão | Fallback |
|-------------|---------------|-----------|--------|----------|
| `numpy` | tudo | ✓ | 2.5.4 (pinada) | — |
| `scipy.ndimage` | HD95/ASSD | ✓ | 1.18.1 (pinada); import de `scipy.ndimage`, **não** de `scipy.ndimage.morphology` | — |
| `pandas` | tabelas do relatório | ✓ | 3.1.1 | `csv` da stdlib |
| U-Net treinada + limiar calibrado | inferência de teste | ✓ | `unet-base-20261115-202130/melhor.pth`, época 64, limiar 0,45, dice val. 0,8465 | — |
| nnU-Net 250 épocas | inferência de teste | **⚠ parcial** | `checkpoint_best.pth` existe, `checkpoint_final.pth` **não**; 04-03 não fechado | **nenhum** — é gate de fase |
| `predicoes/teste/` de qualquer modelo | toda a AVAL-01..04 | **✗** | — | **nenhum** — é trabalho desta fase (SEG-04b) |
| GPU (RTX 2060, 6 GB) | inferência de teste | ✓ | usada na validação com determinismo | CPU (mais lento; `inferencia.py` prova identidade byte a byte entre CPU e CUDA) |

**Faltando sem fallback:** as predições do teste congelado (SEG-04b) e o fechamento do 04-03.

## Validation Architecture

### Test Framework

| Propriedade | Valor |
|-------------|-------|
| Framework | pytest 9.2.0 (`[dependency-groups].dev`), `--strict-markers` |
| Diretório | `04-experimentos/testes/` (26 arquivos `test_*.py`; suíte em 308 testes, 0 falhas) |
| Fixtures | `conftest.py` — `cache_sintetico` (8 pares 64×64 no layout real), `flags_torch_restaurados`; marcadores declarados |
| Quick run | `uv run pytest 04-experimentos/testes/test_distancias.py 04-experimentos/testes/test_bootstrap.py -x -q` |
| Full suite | `uv run pytest` (obrigatória e verde antes de qualquer merge — CLAUDE.md) |

### Phase Requirements → Test Map

| Req | Comportamento | Tipo | Comando | Arquivo |
|-----|---------------|------|---------|---------|
| AVAL-01/02 | Dice/FP/área vêm de `metricas.py`, sem reimplementação | unit | `uv run pytest 04-experimentos/testes/test_metricas.py -q` | ✅ existe |
| AVAL-03 | HD95/ASSD nos 6 casos analíticos; convenção provada por bordas assimétricas | unit | `uv run pytest 04-experimentos/testes/test_distancias.py -q` | ❌ Wave 0 |
| AVAL-03 | Degenerado levanta `ValueError` (D-65 + D-18) | unit | idem | ❌ Wave 0 |
| AVAL-04 | Bootstrap: diferença constante → IC de largura 0; n=1; determinismo; antissimetria; pareado ≠ independente | unit | `uv run pytest 04-experimentos/testes/test_bootstrap.py -q` | ❌ Wave 0 |
| SEG-04b | Teste lido só por `dados_avaliacao`; `predicoes/teste/probabilidade/` **não** existe; `exigir_predicoes_ausentes` barra a 2ª execução | unit + AST | `uv run pytest 04-experimentos/testes/test_inferir_teste.py 04-experimentos/testes/test_dados.py -q` | ❌ Wave 0 (o AST existe) |
| AVAL-04 | Alinhamento por `(grupo, id)`, não por ordem de diretório | unit | `test_avaliar.py` | ❌ Wave 0 |
| AVAL-05 | As três declarações estão no relatório | manual | revisão humana | — |

### Sampling Rate

- **Por commit de tarefa:** o arquivo de teste da tarefa, `-x -q`.
- **Por merge de onda:** `uv run pytest` completo (CLAUDE.md: nunca mergear código não testado).
- **Gate da fase:** suíte verde antes de `/gsd:verify-work`; e a suíte deve ter **crescido** —
  nenhuma métrica nova sem teste analítico.

### Wave 0 Gaps

- [ ] `04-experimentos/testes/test_distancias.py` — AVAL-03
- [ ] `04-experimentos/testes/test_bootstrap.py` — AVAL-04
- [ ] `04-experimentos/testes/test_inferir_teste.py` — SEG-04b + garantia de execução única
- [ ] `04-experimentos/testes/test_avaliar.py` — alinhamento e serialização dos resultados
- [ ] Fixture: par de máscaras sintéticas com **bordas de tamanhos diferentes** (o único caso que
      distingue as convenções de HD95/ASSD) — provavelmente em `conftest.py`
- Instalação de framework: nenhuma.

## Project Constraints (from CLAUDE.md)

- **Português em tudo** — código, comentários, docstrings, commits, docs.
- `snake_case` em português; constantes em `UPPER_SNAKE_CASE`; `NN-nome-em-kebab` para pastas.
- Código de pipeline (que é o desta fase): `from __future__ import annotations`, type hints,
  validação de forma de tensor/array com `ValueError` explicativo citando o valor recebido,
  docstrings em português citando a seção do protocolo. **O estilo compacto de
  `auditoria-base/` é explicitamente para não imitar.**
- Imports: stdlib → terceiros → locais, linha em branco entre grupos.
- **Falha fechada (D-18): sem `try/except` largo** em código de pipeline.
- 4 espaços, aspas duplas. Sem formatter/linter configurado.
- **Um commit, uma preocupação**; Conventional Commits em português com escopo; mensagem diz o
  **porquê**. `Co-Authored-By` quando aplicável.
- **Branch:** todo desenvolvimento em `feature/fase-05-*`; `master` só recebe merge. `git fetch` +
  `git rev-list --left-right --count` antes de criar branch, commitar e **de novo** antes de
  mergear. Suíte completa local antes do merge. Nunca `push --force` na `master`.
- `04-experimentos` começa com dígito e **nunca** pode ser pacote → scripts executáveis precisam
  do `sys.path.insert` do diretório pai, no molde de `inferencia.py` (D-16).
- Hiperparâmetro em YAML versionado (D-11); artefato de execução fora do git, em `tcc-runs`.

## Assumptions Log

| # | Claim | Seção | Risco se errado |
|---|-------|-------|-----------------|
| A1 | O `nnUNetTrainer_250epochs` não concluiu (ausência de `checkpoint_final.pth` + STATE) | Bloqueador | Gate desnecessário no plano; ou pior, inferir o teste com modelo incompleto e gastar a leitura única. **Confirmar com a usuária** |
| A2 | Todas as 994 imagens de teste têm região válida 512×512 (inspecionei amostras, não a coluna inteira) | HD95 §5 | Se houver pad, HD95/ASSD podem incluir a borda da região inválida. Mitigação: uma contagem no CSV, barata |
| A3 | Reportar FP nas 168 `Ischemia` seria pedido por um revisor | Quem é positiva | Métrica a mais, inofensiva — mas só se decidida **antes** de gerar as predições |
| A4 | O `exportar_predicoes.py` do nnU-Net generaliza de `validacao` para `teste` | Bloqueador §6 | Pode exigir adaptação; o planner deve ler o arquivo |
| A5 | `metricas.py` não expõe hoje o vetor de Dice por imagem (só a média) | Bootstrap | Se expuser, o bootstrap consome direto. Verificação trivial |
| A6 | 2.000 réplicas × 994 imagens rodam em segundos com `rng.integers(size=(B,n))` vetorizado | D-67 | Se lento, é problema de implementação, não de protocolo |

## Open Questions

1. **O 04-03 está concluído?** O `checkpoint_final.pth` não existe no diretório de 250 épocas e o
   STATE.md lista o 04-03 como "próximo". Recomendação: **gate explícito** — o plano de inferência
   de teste não roda antes do fechamento documentado da Phase 4.
2. **As 168 `Ischemia` do teste entram em alguma tabela?** Precedente da Phase 3: não (negativas =
   664 `Normal`). Recomendação: manter a AVAL-02 sobre as 664 e decidir no checkpoint humano se
   entra uma terceira linha **descritiva** — antes de gerar as predições.
3. **O IC individual de HD95/ASSD usa o subconjunto próprio de cada modelo ou o comum aos dois?**
   Recomendação: reportar os dois N e, se for preciso escolher um, o comum (comparabilidade direta
   com o IC da diferença), declarando a escolha.
4. **`distancias.py` e `bootstrap.py` em `avaliacao/` ou em `treinamento/`?** Recomendação:
   `avaliacao/` — ver §"Onde mora o código novo". Discricionário.
5. **O limiar `null` do nnU-Net.** O 04-03 gravou a chave que diz à Phase 5 como tratar o nulo; o
   planner deve ler essa chave no `predicoes.json` real antes de escrever o consumidor, em vez de
   supor `argmax`.

## Sources

### Primary (HIGH confidence)
- **Código executado nesta sessão** com o ambiente real do projeto (`uv run python -I`, scipy
  1.18.1, numpy 2.5.4): extração de borda, EDT com `sampling` isotrópico e anisotrópico, HD95 e
  ASSD nas duas convenções, bootstrap percentil simples e pareado com os 5 casos analíticos.
  Todos os números marcados `[VERIFIED]` vêm daqui.
- **Leitura direta do repositório:** `treinamento/metricas.py`, `geometria.py`, `inferencia.py`,
  `dados.py`, `avaliacao/dados_avaliacao.py`, `pyproject.toml`, `02-dados/splits/split_interno.csv`,
  `.planning/REQUIREMENTS.md`, `.planning/STATE.md`, `.planning/phases/04-*/04-03-PLAN.md`,
  `05-CONTEXT.md`.
- **Listagem de `C:\dev\uvv\tcc-runs`** (`ls -R`, `find`) e leitura de
  `unet-base-20261115-202130/{metricas.csv, calibracao_limiar.json, predicoes/validacao/predicoes.json}`.

### Secondary (MEDIUM confidence)
- [Source code for `medpy.metric.binary`](https://loli.github.io/medpy/_modules/medpy/metric/binary.html)
  — origem das definições de `__surface_distances`, `hd`, `hd95`, `asd`, `assd`, incluindo a
  descoberta de que `hd95` **concatena** os dois sentidos antes do percentil enquanto `assd`
  **faz a média das duas médias**. Obtido por fetch da página oficial; os corpos das funções foram
  descritos, não transcritos integralmente — a convenção foi conferida contra o comportamento
  numérico reproduzido em scipy nesta sessão.
- [evalutils.stats](https://comic.github.io/evalutils/_modules/evalutils/stats.html) e
  [InnerEye surface_distance_utils](https://innereye-deeplearning.readthedocs.io/_modules/InnerEye/ML/utils/surface_distance_utils.html)
  — confirmam o mesmo padrão (erosão → XOR → EDT do complemento) em implementações independentes.

### Tertiary (LOW confidence)
- [surface distance function](https://mlnotebook.github.io/post/surface-distance-function) —
  descrição didática do mesmo padrão; e um relato secundário de que o `assd` do medpy teve
  correções até a 0.5.2. Irrelevante para a recomendação (não usamos medpy), citado só por
  completude.

## Metadata

**Confidence breakdown:**
- Standard stack (scipy-only, sem dependência nova): **HIGH** — executado no ambiente real.
- HD95/ASSD (receita, borda, `sampling`, casos analíticos): **HIGH** — todos os números verificados
  executando. A escolha **entre** as duas convenções é MEDIUM por ser julgamento, não fato.
- Bootstrap pareado (algoritmo e casos analíticos): **HIGH** — 5 casos verificados, incluindo o
  IC de largura exatamente zero.
- Ausência das predições de teste: **HIGH** — listagem de disco.
- Estado do 04-03: **MEDIUM** — inferido de ausência de arquivo + STATE; precisa de confirmação.
- Composição do teste (162/168/664, 59–27.093 px): **HIGH** — contagem direta no CSV congelado.

**Research date:** 2026-11-16
**Valid until:** indefinido — nada aqui depende de ecossistema em movimento; as versões estão
pinadas e a convenção do medpy é estável desde 2015. Reabrir só se alguma dependência subir.
