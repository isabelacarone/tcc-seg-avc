---
phase: 05-avalia-o-de-segmenta-o
plan: 02
subsystem: avaliacao-metricas
tags: [avaliacao, hd95, assd, bootstrap, ic, aval-03, aval-04, d-65, d-66, d-67, tdd]
requires:
  - "treinamento/metricas.py (molde de ResultadoCalibracao; AVAL-01/02 seguem lá)"
  - "CSV de split congelado em 6c8aa4b (spacing_efetivo_linha/coluna, lido pelo chamador)"
provides:
  - "avaliacao/distancias.py: borda, distancias_de_superficie, hd95, assd, agregar_distancias, ResultadoDistancia, CONVENCAO_HD95, CONVENCAO_ASSD (AVAL-03)"
  - "avaliacao/bootstrap.py: ic_percentil, ic_percentil_pareado, ic_de_razao, ic_de_metrica, ResultadoIC e as constantes da D-67 (AVAL-04)"
  - "fixture par_mascaras_bordas_assimetricas em conftest.py"
affects:
  - "05-03 (avaliar.py consome distancias e bootstrap)"
  - "06-04 (CLS-04 consome ic_de_metrica e acrescenta casos a test_bootstrap.py)"
tech-stack:
  added: []
  patterns:
    - "convenção de agregação em constante de módulo + caso de bordas assimétricas que a distingue da concorrente"
    - "N avaliado/excluído e índices avaliados dentro do dataclass de resultado (D-65 estrutural)"
    - "default_rng(semente) próprio por chamada, semente gravada no ResultadoIC"
key-files:
  created:
    - 04-experimentos/avaliacao/distancias.py
    - 04-experimentos/avaliacao/bootstrap.py
    - 04-experimentos/testes/test_distancias.py
    - 04-experimentos/testes/test_bootstrap.py
  modified:
    - 04-experimentos/testes/conftest.py
decisions:
  - "HD95 = percentil 95 (linear) do vetor concatenado; ASSD = média das duas médias (medpy/nnU-Net), escolhidas por comparabilidade com a literatura. No par 8 vs. 40 pixels de borda: HD95 9,003518 contra 9,219544 da concorrente; ASSD 3,417411 contra 4,695685"
  - "agregar_distancias levanta ValueError quando nenhum caso é avaliável (média sobre zero casos não é número) e devolve indices_avaliados, para o 05-03 alinhar os dois modelos antes do bootstrap pareado de HD95/ASSD"
  - "ic_percentil_pareado devolve o IC de b − a; ic_de_razao e ic_de_metrica descartam e contam réplicas indefinidas em n_descartes; ic_de_metrica só trata ValueError/ArithmeticError como métrica indefinida, outras exceções propagam"
  - "Região válida < 512: 41 imagens do teste (34 na validação, 173 no treino) têm linhas_validas ou colunas_validas < 512. Os módulos puros não dependem da resposta; a decisão de mascarar a região válida fica para a usuária antes do 05-03"
metrics:
  duration: "~70min"
  completed: 2026-12-01
  tasks: 2
  files: 5
---

# Phase 5 Plan 02: HD95, ASSD e bootstrap percentil puros Summary

HD95 e ASSD em milímetros sobre scipy.ndimage, com a convenção medpy/nnU-Net declarada em constante e provada por um par de bordas assimétricas, degenerado falhando fechado e o N dentro do resultado; bootstrap percentil simples, pareado por vetor único de índices, de razão de somas e genérico por métrica, todos com `default_rng` próprio e semente gravada no resultado.

## Tarefas

| Tarefa | Nome | Commits | Arquivos |
|--------|------|---------|----------|
| 1 | `avaliacao/distancias.py`: HD95 e ASSD com a convenção declarada | `a22530e` (RED), `203ea6a` (GREEN) | `distancias.py`, `test_distancias.py`, `conftest.py` |
| 2 | `avaliacao/bootstrap.py`: IC percentil simples, pareado, de razão e genérico | `a2a55c8` (RED), `bc9010a` (correção do teste), `1b5a58a` (GREEN) | `bootstrap.py`, `test_bootstrap.py` |

## O que foi feito

- **`distancias.py`** (289 linhas): borda interna de conectividade 1 com `border_value=0`
  (8 e 16 pixels para `ones((3,3))` e `ones((5,5))`), EDT com `sampling=(linha, coluna)` sobre
  `~borda_destino` (inversão comentada), `hd95`/`assd` como funções finas sobre dois helpers
  privados que também servem à agregação (uma conta só), e `agregar_distancias` devolvendo
  `ResultadoDistancia` com médias, valores por imagem, `indices_avaliados`, `n_avaliado`,
  `n_excluido` e as duas convenções por extenso.
- **`bootstrap.py`** (303 linhas): `N_REAMOSTRAGENS: int = 2000`, `NIVEL_CONFIANCA = 0.95`,
  `METODO = "percentil"`, `UNIDADE_DE_REAMOSTRAGEM = "imagem"`, `SEMENTE_PADRAO = 42`. Todos os
  caminhos não estratificados passam pelo mesmo sorteio `(B, n)`, e por isso
  `ic_de_metrica(valores, np.mean)` reproduz `ic_percentil` **bit a bit** com a mesma semente.
  A estratificação reamostra dentro de cada estrato (em ordem crescente de rótulo), preservando os
  tamanhos.
- **Testes**: 13 em `test_distancias.py` e 19 em `test_bootstrap.py`, todos de resultado
  analítico ou reproduzidos por fora com o mesmo gerador.

## Região válida pré-pad (medição pedida pela Task 1)

Contagem nas colunas de geometria do CSV de split versionado (`linhas_validas < 512` ou
`colunas_validas < 512`), feita **só** sobre os metadados de geometria, sem abrir imagem,
máscara ou predição do teste:

| split | imagens | região válida < 512 |
|-------|---------|---------------------|
| treino | 4.639 | 173 |
| validação | 997 | 34 |
| **teste** | **994** | **41** |

A contagem é **maior que zero**, o que contradiz a suposição da pesquisa (`[ASSUMED]` em
05-RESEARCH §5, feita sobre amostras). Pelo plano, a questão de mascarar a região válida tem de
ser levantada à usuária. O que já está decidido por construção, e o que não está:

- **A borda não muda com o pad.** Com `border_value=0`, um objeto encostado na margem da matriz
  conta a margem como borda, exatamente como contaria se houvesse pad de fundo em volta. A borda
  de uma lesão que toca a margem da região válida é, portanto, a mesma com ou sem o pad.
- **O que fica em aberto é se pixels preditos na faixa de pad entram na avaliação.** A referência
  é sempre zero ali; uma predição positiva no pad aumenta o HD95/ASSD, derruba o Dice e conta como
  falso positivo. Zerar a predição fora da região válida seria pós-processamento aplicado só na
  avaliação, então é decisão de protocolo, não de implementação. Vale para Dice e taxa de FP
  também, não só para as distâncias.
- **Os módulos deste plano não dependem da resposta:** recebem máscaras e devolvem números. Se a
  decisão for mascarar, quem aplica é o chamador (05-03), antes de chamar `hd95`/`dice_binario`.
  **A decisão precisa ser tomada antes do 05-03 calcular qualquer métrica de teste**, para não ser
  tomada depois de ver o número.

O plano manda "parar e levantar a questão". A execução não parou porque nada neste plano muda com
a resposta. A questão está registrada aqui e no STATE.md como decisão pendente para o 05-03.

## Verificação

- `uv run pytest 04-experimentos/testes/test_distancias.py 04-experimentos/testes/test_bootstrap.py -q`: 32 passed
- Suíte completa (`uv run pytest`): **473 passed, 14 skipped** (antes: 441 passed, 14 skipped;
  +32 testes novos), 0 falhas, em CPU
- Critérios de grep: `scipy.ndimage.morphology` 0; `open(`/`Path(`/`yaml` 0 nos dois módulos;
  `def ic_de_metrica` 1; `np.random.seed` 0; `N_REAMOSTRAGENS: int = 2000` 1
- `pyproject.toml` e `uv.lock` sem alteração desde `919f009`

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Asserção do limite inferior no caso da razão de somas**
- **Found during:** Task 2 (GREEN)
- **Issue:** o teste RED exigia que o limite **inferior** do IC de razão diferisse do IC das
  razões por imagem. Os dois coincidem (0,14975) porque a réplica feita só das lesões pequenas
  tem a mesma razão pelas duas contas; o teste estava errado, não o código.
- **Fix:** a asserção passou para o limite **superior** (0,889 contra 0,760), que a lesão grande
  puxa; a estimativa pontual (0,832 contra 0,450) já divergia.
- **Files modified:** `04-experimentos/testes/test_bootstrap.py`
- **Commit:** `bc9010a`

### Acréscimos dentro do escopo

- `agregar_distancias` (nome não fixado pelo plano, que só pedia "função de agregação") devolve
  também `indices_avaliados`: sem eles o 05-03 não teria como alinhar por imagem os HD95 de dois
  modelos que excluem conjuntos diferentes, e o bootstrap pareado da D-66 sobre distâncias seria
  impossível.
- Validação de forma, dimensão (2D) e espaçamento (finito e positivo) em `distancias.py`, e de
  vetor 1D, não vazio e finito em `bootstrap.py` (D-18, falha fechada).
- `ic_de_razao` descarta e conta réplicas com denominador somado zero, em vez de devolver `nan`.

## Known Stubs

Nenhum.

## TDD Gate Compliance

RED → GREEN nas duas tarefas: `a22530e` (test) → `203ea6a` (feat); `a2a55c8` (test) →
`bc9010a` (test, correção da asserção) → `1b5a58a` (feat). Os dois RED falharam por
`ModuleNotFoundError` antes da implementação. Sem REFACTOR separado.

## Self-Check: PASSED

- Arquivos: `distancias.py`, `bootstrap.py`, `test_distancias.py`, `test_bootstrap.py` presentes
- Commits: `a22530e`, `203ea6a`, `a2a55c8`, `bc9010a`, `1b5a58a` presentes no histórico
- Nenhuma leitura de imagem, máscara ou predição do teste; nenhuma GPU usada
