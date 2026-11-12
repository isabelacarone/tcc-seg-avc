---
phase: 02-pr-processamento-e-splits-congelados
plan: 06
subsystem: splits
tags: [split, estratificacao, tercil, semente-42, teste-congelado, d-19, d-20, d-21, d-22]

requires:
  - phase: 02-04
    provides: "exclusoes.csv com motivo e escopo"
  - phase: 02-05
    provides: "indice_cache.csv com area_mm2 nativa, rotulo e sha256_pixeldata; afericao_hu.csv completa"
provides:
  - "gerar_splits.py — exclusoes -> tercis -> sorteio numa unica execucao, com default_rng(42) isolado"
  - "validar_splits.py — as 7 verificacoes do criterio 4 do ROADMAP sobre os CSVs reais"
  - "split_interno.csv (6.630), split_externo.csv (200) e estratos.json — PENDENTES de aprovacao da usuaria"
  - "treinamento/dados.py — carregar_split incapaz de ler o teste"
  - "avaliacao/dados_avaliacao.py — unico ponto de entrada ao teste congelado"
affects: [phase-03, phase-04-treinamento, phase-05-avaliacao, artigo-metodos, artigo-limitacoes]

tech-stack:
  added: []
  patterns:
    - "Ordem imposta por execucao unica quando o artefato e irreversivel, com teste cuja fixture detecta a inversao"
    - "Gerador de aleatoriedade isolado em artefato irreversivel, mesmo com semente unica do protocolo"
    - "Guarda por separacao de pacote + teste de AST, em vez de guarda por convencao"
    - "Verificacao de duplicata por conteudo (sha256_pixeldata), nunca por chave que so existe nas ja excluidas"

key-files:
  created:
    - 04-experimentos/preprocessamento/gerar_splits.py
    - 04-experimentos/preprocessamento/validar_splits.py
    - 04-experimentos/treinamento/dados.py
    - 04-experimentos/avaliacao/__init__.py
    - 04-experimentos/avaliacao/dados_avaliacao.py
    - 04-experimentos/testes/test_splits.py
    - 04-experimentos/testes/test_dados.py
  modified:
    - 04-experimentos/testes/test_base_real.py
    - .gitattributes
  congelados:
    - 02-dados/splits/split_interno.csv
    - 02-dados/splits/split_externo.csv
    - 02-dados/splits/estratos.json

key-decisions:
  - "Fronteiras de tercil por classe (quantis 1/3 e 2/3 de area_mm2), apenas com area_mm2 > 0, gravadas arredondadas em estratos.json com as mesmas 6 casas do CSV — a fronteira gravada e a aplicada nao podem divergir no ultimo bit"
  - "A External_Test recebe tercil DESCRITIVO calculado sobre a distribuicao das duas classes com lesao juntas: ela nao tem subtipo, entao usar as fronteiras de uma classe especifica afirmaria o que o labels.csv nao diz"
  - "estratos.json nao tem carimbo de tempo: um campo que muda a cada execucao tornaria impossivel verificar a regeneracao byte a byte"
  - "*.json passa a ter eol=lf no .gitattributes — com core.autocrlf=true o checkout devolveria estratos.json em CRLF e a verificacao falharia em outra maquina"
  - "avaliacao/ e pacote novo; treinamento/dados.py expoe ler_registros para reuso, e a dependencia corre so nessa direcao"

requirements-completed: [PREP-05, PREP-06]

duration: ~70min
completed: 2026-11-12
---

# Phase 02 Plano 06: Splits congelados — Summary

**A partição 70/15/15 foi gerada sobre as 6.830 imagens do pool — 6.630 internas em 7 estratos e 200 externas intocadas — com semente 42 em gerador isolado, regeneração byte a byte verificada na base real, e as 7 verificações de `validar_splits.py` passando. A usuária conferiu os 7 itens e aprovou: o commit `6c8aa4b`, de 2026-11-12, congelou a partição.**

## Performance

- **Duration:** ~55 min
- **Tasks:** 3/3 automáticas + checkpoint aprovado pela usuária
- **Files:** 7 criados, 2 modificados, 3 artefatos de dados congelados
- **Suíte:** **184 testes passando** (eram 166) — nenhuma regressão

## Accomplishments

### Task 1 — `gerar_splits.py` (commits `2f1bc57`, `7bb6ce3`)

- **Ordem exclusões → tercis → sorteio, numa única execução.** `test_exclusoes_aplicadas_antes_dos_tercis` usa uma fixture em que as quatro maiores áreas de `Bleeding` estão excluídas com `escopo=total`: na inversão, a fronteira subiria e o teste falharia. É a única forma de a inversão ser percebida antes do congelamento — depois, ninguém perceberia nunca.
- **`default_rng(SEMENTE_PROTOCOLO)` isolado.** `test_semente_isolada_do_estado_global` chama `fixar_sementes(99)` entre duas gerações e exige bytes idênticos. A palavra `fixar_sementes` nem aparece no módulo, por gate do plano.
- **População do tercil só com `area_mm2 > 0`.** Área zero não é lesão pequena; incluí-la puxaria as fronteiras para baixo. Máscara vazia recebe `tercil = -1`; `Normal` recebe `tercil = 0`. Os dois códigos são distintos de propósito — "não aplicável" e "classe sem lesão" não são a mesma coisa num estrato que a Phase 5 vai reportar.
- **Duas colunas, não uma.** `alvo_trilha_b` (tem máscara, serve de alvo de treino) e `avaliacao_trilha_b` (entra na avaliação, verdadeiro também para `Normal`, porque o protocolo mede falso positivo nas negativas). Uma coluna só seria reinterpretada depois do congelamento.
- **Maior-resto** com desempate determinístico treino → validação → teste; erro máximo de 1 imagem por estrato, verificado em todos os totais de 0 a 119.
- **Byte a byte entre máquinas:** `lineterminator="\n"`, UTF-8 e `f"{v:.6f}"` em toda coluna não inteira. `test_terminador_de_linha_e_lf` rejeita qualquer `\r\n` nos três artefatos.

### Task 2 — guarda do teste em pacotes separados (commits `d94d9d4`, `88d47c6`)

- `treinamento/dados.py::carregar_split` aceita **apenas** `treino` e `validacao`, e o `ValueError` cita o valor recebido. Nenhum parâmetro tem default, e `test_nao_existe_parametro_que_libere_o_teste` trava a assinatura em `(caminho_csv, split)`.
- `avaliacao/dados_avaliacao.py::carregar_split_de_avaliacao` é o **único** ponto de entrada ao `teste` e ao `externo`, e recusa `treino`/`validacao` — medir desempenho final sobre dados de ajuste fica igualmente visível.
- `test_nenhum_modulo_de_treinamento_importa_avaliacao` percorre os `.py` de `treinamento/` com `ast` e falha se algum importar `avaliacao`. É a guarda que não depende de ninguém ler a docstring: o `ValueError` pode ser removido num refactor sem quebrar mais nada, e o vazamento só apareceria no número final do artigo.
- `RegistroSplit` é dataclass frozen com os campos convertidos (`rotulo` int, `alvo_trilha_b` bool): rótulo em texto seria verdadeiro em qualquer teste booleano, inclusive `"0"`.

### Task 3 — CSVs reais gerados e validados, **antes de qualquer commit** (commits `d356338`, `fb67921`)

- `validar_splits.py` cruza por **`sha256_pixeldata`**. A coluna `chave` de `exclusoes.csv` só existe nas 20 cópias já excluídas, então cruzar por ela passaria por construção — garantia falsa é pior que nenhuma. `sha256_origem` também não serve: é hash do arquivo inteiro e cópias de pixels idênticos têm cabeçalho DICOM diferente.
- `test_validar_splits_na_base_real` e `test_regeneracao_dos_splits_reais_e_byte_identica` (marcador `base`) leem o arquivo que vai para o repositório. Fixture verde com CSV real errado seria o pior resultado possível num artefato irreversível.

## Resultados medidos

### Pool e exclusões

| | imagens |
|---|---|
| base | 6.850 |
| − `escopo=total` (20 `duplicata_exata`) | −20 |
| **pool** | **6.830** |
| − `External_Test` (validação externa, D-19) | −200 |
| **split interno** | **6.630** |

`exclusoes.csv`: 27 linhas — 20 `duplicata_exata` (`escopo=total`), 7 `mascara_vazia` (`escopo=trilha_b`, todas da External_Test), **0 `hu_implausivel`**.

### Por split e por classe

| classe | n | treino | validação | teste |
|---|---|---|---|---|
| Normal | 4.426 | 3.098 (0,7000) | 664 (0,1500) | 664 (0,1500) |
| Ischemia | 1.130 | 791 (0,7000) | 171 (0,1513) | 168 (0,1487) |
| Bleeding | 1.074 | 750 (0,6983) | 162 (0,1508) | 162 (0,1508) |
| **total** | **6.630** | **4.639 (0,6997)** | **997 (0,1504)** | **994 (0,1499)** |

**Teste interno com lesão anotada: 330 imagens** — confirma o dimensionamento de D-19 (~334 previstas), que é o que sustenta IC por bootstrap na Trilha B.

### Estratos e fronteiras dos tercis

| estrato | n | treino | validação | teste |
|---|---|---|---|---|
| Normal_t0 | 4.426 | 3.098 | 664 | 664 |
| Ischemia_t1 | 377 | 264 | 57 | 56 |
| Ischemia_t2 | 376 | 263 | 57 | 56 |
| Ischemia_t3 | 377 | 264 | 57 | 56 |
| Bleeding_t1 | 358 | 250 | 54 | 54 |
| Bleeding_t2 | 358 | 250 | 54 | 54 |
| Bleeding_t3 | 358 | 250 | 54 | 54 |

**Maior desvio: 0,60 imagem** (`Ischemia_t2/validacao`, 57 de 376) — dentro da tolerância de 1.

Fronteiras em mm² (`estratos.json`):

| classe | 1ª fronteira | 2ª fronteira |
|---|---|---|
| Ischemia | 660,021433 | 1738,143167 |
| Bleeding | 252,875733 | 693,353100 |
| *externo (descritivo)* | 404,104733 | 1117,288133 |

A mediana da lesão de `Bleeding` é menos de metade da de `Ischemia` — exatamente a assimetria que D-21 cita e o motivo de estratificar por tamanho.

### Trilha B

| | interno | externo |
|---|---|---|
| `alvo_trilha_b = true` | 2.204 | 63 |
| `avaliacao_trilha_b = true` | 6.630 | 193 |

Todas as 2.204 positivas internas têm máscara utilizável; as 7 de máscara vazia são da External_Test, por isso o interno tem avaliação igual ao total.

### `split_externo.csv`

**200 linhas**, íntegras (D-19). `classe`: 70 `externo_positivo` e 130 `externo_negativo`. **Nenhuma recebe `Ischemia` ou `Bleeding`**, porque o `labels.csv` da External_Test é binário e não traz subtipo.

### Saída de `validar_splits.py` (exit 0)

```
split_interno.csv: 6630 linhas
split_externo.csv: 200 linhas
[OK  ] 1. teste disjunto de treino/validacao: 994 em teste, 5636 em treino+validacao, 0 em comum
[OK  ] 2. sha256_pixeldata unico na uniao dos dois CSVs: 6830 hashes distintos em 6830 imagens; 0 repetidos
[OK  ] 3. proporcoes 70/15/15 por estrato: maior desvio 0.60 imagem em Ischemia_t2/validacao (57 de 376) (tolerancia 1)
[OK  ] 4. External_Test fora do pool interno: 0 ids em comum
[OK  ] 4b. grupo External_Test ausente do interno: grupos no interno: ['Bleeding', 'Ischemia', 'Normal']
[OK  ] 5. Bleeding/12002 ausente do pool interno (D-23): id 12002 ausente
[OK  ] 6. tamanho da validacao externa: 200 linhas (D-19)
[OK  ] 7. exclusoes com escopo=total ausentes dos dois CSVs: 20 exclusoes totais; 0 ainda presentes

RESULTADO: todas as 7 verificacoes passaram
```

## Estado do congelamento

**O CONJUNTO DE TESTE ESTÁ CONGELADO DESDE O COMMIT `6c8aa4b`, de 2026-11-12.**

Qualquer regeração do split **invalida comparações com qualquer resultado já produzido** — regerar depois de treinar não é um recomeço, é a perda da capacidade de comparar. Todo número do artigo pressupõe exatamente esta partição.

### Task 4 — a conferência que precedeu o congelamento

A Task 3 gerou os três artefatos e **não** os commitou; eles ficaram na árvore de trabalho até a conferência. A usuária recebeu os 7 itens com números reais (contagens por split e classe, estratos e fronteiras, exclusões por motivo e escopo, tamanho da External_Test, ausência de `Bleeding/12002`, as duas colunas de Trilha B e a saída completa de `validar_splits.py`), e os números foram reconferidos de forma independente pelo orquestrador antes de chegarem a ela — inclusive a identidade `2.204 = 1.130 + 1.074` e `193 = 200 − 7`. Só depois do aprovado veio `6c8aa4b`, com os três arquivos e nada mais: o commit do congelamento é o que alguém vai querer achar, citar e eventualmente reverter isoladamente, e misturá-lo com documentação atrapalharia as três coisas.

Aceitos explicitamente no checkpoint, sem alteração: o tercil descritivo da External_Test, `estratos.json` sem carimbo de tempo, e `*.json text eol=lf`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 2 - Correção crítica] `*.json text eol=lf` no `.gitattributes`**

- **Found during:** Task 1 (aviso de CRLF no primeiro commit)
- **Issue:** `core.autocrlf=true` nesta máquina. `.gitattributes` já fixava LF para `*.csv` e `*.sh`, mas não para `*.json`. `estratos.json` é verificado por regeneração byte a byte; depois de commitado, o checkout o devolveria em CRLF e a verificação falharia em outra máquina — por configuração de git, não por defeito do código. Exatamente o tipo de falha que o plano previne com `lineterminator="\n"` e que ficaria pela metade sem isto.
- **Fix:** regra acrescentada ao `.gitattributes`, com o motivo no comentário.
- **Commit:** `7e940fe`

### Adições além do especificado

- `test_normal_entra_na_avaliacao_da_trilha_b_sem_ser_alvo`: as duas colunas são o ponto da decisão, e sem teste a distinção poderia ser colapsada num refactor sem nada ficar vermelho (Rule 2).
- `test_funcao_de_avaliacao_le_teste_e_externo`, que também exige recusa de `treino`/`validacao` no avaliador: a metade recíproca da guarda de D-22.
- `test_regeneracao_dos_splits_reais_e_byte_identica` (marcador `base`): o plano pedia regeneração idêntica só em fixture; a propriedade que interessa é a do artefato real.
- Verificação `4b` em `validar_splits.py` (grupo `External_Test` ausente do interno), além da disjunção por `id`.

## Para a seção de métodos e de limitações do artigo

1. **A validação externa não pode afirmar nada sobre subtipo.** `split_externo.csv` usa `externo_positivo`/`externo_negativo` porque o `labels.csv` da External_Test é binário. Desempenho por subtipo é **não mensurável** na validação externa; só o teste interno o sustenta.
2. **O tercil da External_Test é descritivo**, calculado sobre as fronteiras das duas classes com lesão juntas, e não é estrato de sorteio — não há sorteio na validação externa.
3. **O teste interno com lesão tem 330 imagens**; é esse o n que sustenta os ICs por bootstrap da Trilha B.

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova fora do `<threat_model>`. T-02-12, T-02-13, T-02-15, T-02-16, T-02-19 e T-02-20 têm teste correspondente; T-02-17 foi exercido de verdade (geração sem commit + conferência humana antes do congelamento); T-02-14 segue aceita por decisão explícita da usuária.

## Verification

- `uv run pytest` → **184 passed** (eram 166)
- `uv run pytest -m base` → 12 passed (eram 10)
- `uv run python .../validar_splits.py ...` → exit 0, 7/7
- Gate do plano em `gerar_splits.py`: `default_rng` ✓, sem `fixar_sementes` ✓, sem scikit-learn ✓, `lineterminator` ✓
- `git status --porcelain 02-dados/splits/` antes do checkpoint → os três artefatos como `??`, não commitados ✓
- Após o aprovado: `6c8aa4b` com exatamente os três artefatos de dados, sem documentação junto ✓

## Self-Check: PASSED

- `04-experimentos/preprocessamento/gerar_splits.py` — FOUND
- `04-experimentos/preprocessamento/validar_splits.py` — FOUND
- `04-experimentos/treinamento/dados.py` — FOUND
- `04-experimentos/avaliacao/dados_avaliacao.py` — FOUND
- `02-dados/splits/split_interno.csv` (6.631 linhas com cabeçalho) — FOUND, congelado em `6c8aa4b`
- `02-dados/splits/split_externo.csv` (201 linhas com cabeçalho) — FOUND, congelado em `6c8aa4b`
- `02-dados/splits/estratos.json` — FOUND, congelado em `6c8aa4b`
- Commits `2f1bc57`, `7bb6ce3`, `d94d9d4`, `88d47c6`, `7e940fe`, `d356338`, `fb67921`, `6c8aa4b` — FOUND
