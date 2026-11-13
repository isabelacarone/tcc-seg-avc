---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 03
subsystem: camada-de-dados-do-treino
tags: [dataset, sampler, augmentacao, d-35, d-36, d-37, d-39]
requires: ["03-01", "03-02"]
provides:
  - "`aumentar_par` — flip/rotação/escala no par por uma única matriz afim"
  - "`ConjuntoSegmentacao` — Dataset sobre o cache materializado"
  - "`AmostradorBalanceado` — 1:1 com resorteio por época"
  - "`indices_por_classe` — positivas por `classe == \"Bleeding\"` (D-35)"
affects: [03-05, 03-06, 03-07]
tech-stack:
  added: []
  patterns:
    - "transformação do par por uma matriz só, nunca função pública para a máscara sozinha"
    - "semente derivada da época em vez de gerador com estado"
    - "divisor da arquitetura injetado, não importado entre planos paralelos"
key-files:
  created:
    - 04-experimentos/treinamento/conjunto_dados.py
    - 04-experimentos/testes/test_conjunto_dados.py
  modified: []
decisions:
  - "O teste do pad varre 12 sementes em vez de fixar uma: qual semente sorteia fator < 1 é detalhe do gerador, o contrato é sobre o valor do preenchimento"
  - "O RNG da augmentação é `default_rng([torch.initial_seed() % 2**32, indice])` — a variação entre épocas vem do generator do DataLoader; com `num_workers=0` ela não ocorre, e isso está documentado em voz alta"
  - "`indices_por_classe` deixa de fora as classes que não são nem Bleeding nem Normal: uma isquêmica com lesão não é positiva (não é hemorragia) nem negativa (não é sadia)"
metrics:
  duration: ~35min
  completed: 2026-11-13
---

# Phase 03 Plan 03: Camada de dados do treino — Summary

`ConjuntoSegmentacao`, `AmostradorBalanceado` e `aumentar_par` entregues em
`conjunto_dados.py`, com as armadilhas silenciosas da D-35, D-37 e D-39 cada uma amarrada a um
teste nomeado que pode falhar.

## O que foi feito

| Tarefa | O quê | Commits |
|---|---|---|
| 1 | `aumentar_par`: par transformado por uma única matriz afim, pad em ar | `23c726d` (RED) → `ea6bdb9` (GREEN) |
| 2 | `ConjuntoSegmentacao` + `indices_por_classe` sobre o cache | `2a32526` |
| 3 | `AmostradorBalanceado` com resorteio por época | `481ca97` |

### As três armadilhas, e como cada uma ficou coberta

**D-39/D-27 — desalinhamento do par.** Rotação e escala são sorteadas por probabilidades
independentes (contrato herdado do checkpoint do 03-02) e compostas numa **única** matriz 2×2,
aplicada por `scipy.ndimage.affine_transform` com `order=1, cval=HU_MINIMO` na imagem e
`order=0, cval=0` na máscara — duas chamadas, uma matriz. A componente não sorteada entra como
0° / fator 1,0. `test_augmentacao_aplica_a_mesma_transformacao_ao_par` compara o centroide da
máscara transformada com o da região de alta HU transformada (±1 px) em 8 sementes;
`test_augmentacao_rotacao_sem_escala_preserva_area` usa um disco para provar que as duas
probabilidades são de fato independentes (com escala, a área mudaria).

A docstring do módulo justifica por que `affine_transform` aqui **não** contradiz `geometria.py`,
que rejeitou `scipy.ndimage.zoom`: o defeito daquela rejeição é o shape de saída calculado por
arredondamento interno, e aqui o shape é passado explicitamente.

**D-35 — `alvo_trilha_b` vs. `classe == "Bleeding"`.** `indices_por_classe` filtra pela classe, e
`test_sampler_usa_apenas_classe_bleeding_como_positiva` usa a `Ischemia` com `alvo_trilha_b=true`
que o 03-01 colocou na fixture exatamente para isto — o teste assegura que ela é de fato
`alvo_trilha_b` e mesmo assim não aparece nem entre positivas nem entre negativas.

**D-37 — negativas congeladas.** A semente de cada época é `semente_base + epoca`, não o estado de
um gerador que avança: a D-41 prevê retomar na época 80, e um gerador persistente não reproduziria
aquele sorteio. `test_sampler_resorteia_entre_epocas_e_repete_a_mesma_epoca` cobre os dois lados.
A exigência de chamar `definir_epoca` antes de iterar o DataLoader ficou registrada em caixa alta
no padrão `RESTRIÇÃO QUE O CÓDIGO NÃO MOSTRA:` — é o 03-05 que tem de honrá-la.

### Decisões de implementação que valem registro

- **Augmentação antes do janelamento, sobre HU.** Argumento físico na docstring: depois de
  `aplicar_janela`, 1.200 HU e 90 HU são **ambos** 1,0 na janela de parênquima, e o `cval` deixaria
  de ter significado físico.
- **`multiplo_de_lado` injetado.** Nenhum import de `modelo` (teste AST próprio no arquivo, além
  do teste herdado que varre o pacote), nem redeclaração do 32. A validação de divisibilidade usa
  o parâmetro recebido, e não 512 fixo — é isso que faz o smoke de 64×64 do 03-07 exercitar o
  mesmo caminho de código do treino real.
- **`indices_por_classe` devolve duas listas que não particionam os registros.** Classes que não
  são `Bleeding` nem `Normal` ficam de fora das duas: uma isquêmica com lesão não é positiva nem
  negativa. É deliberado, e o `len` do amostrador é derivado só das duas listas.
- **O RNG da augmentação** vem de `torch.initial_seed()` (o valor que `sementes.semear_worker`
  propaga) combinado com o índice, para que duas amostras do mesmo lote não recebam a mesma
  transformação. A limitação de `num_workers=0` (sem variação entre épocas) está documentada.

## Verificação

- `uv run pytest -k augmentacao`: passa (6 testes).
- `uv run pytest -k conjunto_dados`: passa.
- `uv run pytest -k "sampler or amostrador"`: passa (4 testes).
- `uv run pytest -m "not gpu and not cache"`: **231 passam**.
- `uv run pytest` (suíte completa): **231 passam**, 0 falhas (eram 207 após o 03-02).

## Desvios do plano

**1. [Rule 1 — teste errado] `test_augmentacao_preenche_com_hu_minimo` dependia de uma semente**

- **Encontrado em:** Tarefa 1, no GREEN.
- **Questão:** a versão RED fixava `default_rng(3)` esperando que ela sorteasse um fator < 1 (o
  único caso que gera pad). Ela sorteou um fator > 1, e o teste falhava por motivo que não é o
  contrato.
- **Resolução:** o teste varre 12 sementes, exige que **ao menos uma** tenha encolhido (senão
  passaria vazio) e, em todas as que encolheram, que o pad valha exatamente `HU_MINIMO` na imagem
  e 0 na máscara. É um teste mais forte: qual semente encolhe é detalhe do gerador, o contrato é
  sobre o valor do preenchimento.
- **Arquivo:** `04-experimentos/testes/test_conjunto_dados.py` — commit `ea6bdb9`.

**2. [Rule 1 — teste errado] Canais distintos medidos no pixel errado**

- **Encontrado em:** Tarefa 2.
- **Questão:** o plano pede "valores distintos para um pixel de ~200 HU". Nas janelas do protocolo
  200 HU satura **as duas** ([0, 80] e [-20, 180]), então os dois canais valem 1,0 ali — o pixel
  escolhido não distingue nada.
- **Resolução:** a asserção passou a medir num pixel de parênquima (não saturado em nenhuma das
  duas janelas), onde os valores divergem de fato. A intenção do plano (provar que há duas janelas
  diferentes, D-28) ficou preservada e, agora, verificável.
- **Arquivo:** `04-experimentos/testes/test_conjunto_dados.py` — commit `2a32526`.

Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`): `scipy` já era direta e
pinada, e já é usada em `imagem.py`.

## Requisitos

`requirements.mark-complete` **não** foi executado para SEG-01: a ID aparece no frontmatter de
todos os planos da fase, mas o requisito só é satisfeito no fecho dela, e quem o marca é o
orquestrador.

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova. T-03-04 mitigada (validação de shape no `__getitem__` citando o valor
recebido); T-03-05 mitigada (nenhum `csv`/`read_csv` no módulo — os registros chegam de
`carregar_split`); T-03-06 mitigada (RNG local semeado por `semente_base + epoca`, com teste de
repetição).

## TDD Gate Compliance

Ciclo respeitado nas três tarefas, com RED observado em cada uma:
`ModuleNotFoundError: treinamento.conjunto_dados` (T1), `ImportError: ConjuntoSegmentacao` (T2),
`ImportError: AmostradorBalanceado` (T3). Sem fase REFACTOR: não houve limpeza pendente após o
GREEN. Os commits das tarefas 2 e 3 são `feat` únicos (teste + implementação na mesma unidade),
porque o teste nasceu e ficou verde dentro da mesma tarefa.

## Self-Check: PASSED

- `04-experimentos/treinamento/conjunto_dados.py` — FOUND (403 linhas; `aumentar_par`,
  `indices_por_classe`, `ConjuntoSegmentacao`, `AmostradorBalanceado`)
- `04-experimentos/testes/test_conjunto_dados.py` — FOUND (24 testes)
- Commits `23c726d`, `ea6bdb9`, `2a32526`, `481ca97` — FOUND
