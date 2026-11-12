---
phase: 02-pr-processamento-e-splits-congelados
plan: 04
subsystem: preprocessing
tags: [dedup, sha256, pixeldata, exclusoes, csv, configuracao, yaml, dice, d-23, d-24, d-26, d-30]

requires:
  - phase: 02-03
    provides: "derivar_mascara e medir_area em treinamento/mascaras.py"
  - phase: 01
    provides: "configuracao.py (_construir, _tipo_do_campo) e integridade/gerar_manifesto.py (listar_arquivos)"
provides:
  - "ConfiguracaoPreprocessamento dentro de ConfiguracaoExperimento, lida do YAML versionado"
  - "02-dados/splits/exclusoes.csv — lista de exclusão versionada com motivo (PREP-03, D-26)"
  - "preprocessamento/deduplicar.py — hash de PixelData, D-23/D-24/D-30 aplicados"
  - "dice_entre_anotacoes: teto empírico do Dice medido na própria base"
affects: [02-05, 02-06, phase-04-treinamento, phase-05-avaliacao, artigo-limitacoes]

tech-stack:
  added: []
  patterns:
    - "Espelho validado: constante de módulo é a fonte de verdade, o YAML a declara para ser citável, e um teste exige igualdade"
    - "Preservação seletiva na reescrita de artefato versionado: o gerador recusa apagar linhas que outro processo aprovou"
    - "Asserção sobre artefato versionado contada POR MOTIVO, nunca pelo total de linhas"

key-files:
  created:
    - 04-experimentos/preprocessamento/deduplicar.py
    - 04-experimentos/testes/test_dedup.py
    - 02-dados/splits/exclusoes.csv
  modified:
    - 04-experimentos/treinamento/configuracao.py
    - 04-experimentos/configuracoes/unet-base.yaml
    - 04-experimentos/testes/test_configuracao.py

key-decisions:
  - "Critério de máscara vazia fixado em area_px == 0, estrito — concorda por construção com o area_mm2 > 0 do plano 02-06"
  - "Nenhuma imagem de Bleeding tem máscara vazia sob D-25: as 5 'cor atípica' da auditoria antiga eram artefato do método que casava cor, e a derivação OVERLAY−PNG as recupera. As exclusões por mascara_vazia são 7, todas na External_Test, não 12"
  - "O caso-limite de área é registrado como a MENOR lesão anotada da base (Bleeding/12817, 56 px), e não por um limiar de fração — um limiar de 0,001 da imagem marcaria 175 imagens de Bleeding e não significaria nada"
  - "ConfiguracaoPreprocessamento tem default em ConfiguracaoExperimento, para não quebrar as configurações montadas por dicionário na Phase 1"

requirements-completed: [PREP-03, PREP-06]

duration: 42min
completed: 2026-11-12
---

# Phase 02 Plano 04: Deduplicação e configuração de pré-processamento — Summary

**A base foi deduplicada por hash de `PixelData` antes de qualquer split: 20 grupos / 40 imagens, com a contaminação `Bleeding/12002 ≡ External_Test/15325` resolvida a favor da independência da validação externa, e a lista de exclusão versionada com motivo, escopo, sobrevivente e o Dice entre as anotações divergentes.**

## Performance

- **Duration:** ~42 min
- **Tasks:** 2/2
- **Files:** 3 criados, 3 modificados
- **Suíte:** **147 testes passando** (eram 126) — 142 fora do marcador `base`, 5 com a base real

## Accomplishments

### Task 1 — configuração versionada (commit `d48c556`)

- `ConfiguracaoPreprocessamento` entra em `ConfiguracaoExperimento` **com default**, de modo que `--set preprocessamento.lado_alvo=256` funciona pelo caminho genérico de `_tipo_do_campo`, sem código novo de parsing, e as configurações montadas por dicionário na Phase 1 continuam válidas.
- **Espelho validado** resolve a duplicidade de fonte de verdade: `limiar_diferenca`, `hu_minimo` e `hu_maximo` continuam sendo constante de módulo (fonte operacional) e aparecem no YAML apenas para serem citáveis; `test_config_espelha_as_constantes_do_modulo` exige igualdade com `mascaras.LIMIAR_DIFERENCA`, `imagem.HU_MINIMO/HU_MAXIMO` e `geometria.LADO_ALVO`. Os comentários do YAML dizem em letras maiúsculas que as três chaves são declarativas e que `--set` sobre elas quebra o teste de propósito.
- Cinco pré-condições com `ValueError` citando o valor: limiar fora de [1, 63], `lado_alvo` ≤ 0, `hu_minimo >= hu_maximo`, `versao_cache` vazia e `versao_cache` com separador ou `..` (T-02-18).
- `test_configuracao_dados_nao_aceita_split_teste` trava a metade declarativa de D-22/PREP-06 em três frentes: o campo não existe na dataclass, o construtor recusa o kwarg, e `--set dados.split_teste=...` falha.

### Task 2 — `deduplicar.py` e `exclusoes.csv` (commit `0cb4bdd`)

- Travessia reusa `listar_arquivos` de `gerar_manifesto.py` (recusa symlink/junction, pula lixo de sistema) filtrando a subpasta `DICOM`. Hash dos **bytes crus de `PixelData`**, sem decodificar o pixel — `test_hash_e_do_pixel_data_e_nao_do_arquivo` prova que dois DICOMs com cabeçalhos diferentes e mesmo pixel colidem de propósito.
- **D-23 tem precedência explícita sobre D-24** em `escolher_sobrevivente`: se o grupo toca a `External_Test`, é a cópia externa que fica, independentemente do ID. O código também recusa, com erro, uma duplicata interna à `External_Test`, caso que a base atual não tem e para o qual não existe regra decidida.
- Sem `try/except` em todo o arquivo (verificado). OVERLAY ausente, PNG ilegível ou DICOM sem `PixelData` param o script.
- Reexecução: `ler_preservados` mantém as linhas `hu_implausivel` e **levanta erro** diante de motivo desconhecido. Reexecutar sobre o arquivo real produziu CSV **byte-idêntico** (`cmp` limpo).

## Resultados medidos

### Contagens finais por motivo e escopo

| motivo | escopo | linhas | observação |
|---|---|---|---|
| `duplicata_exata` | `total` | 20 | 20 chaves SHA-256 distintas; 40 imagens envolvidas (20 excluídas + 20 sobreviventes) |
| `mascara_vazia` | `trilha_b` | 7 | todas na `External_Test`, rótulo `Stroke = 1` sem anotação |
| `hu_implausivel` | — | 0 | não é preenchido por este plano; nasce do checkpoint do plano 02-05 |
| **total** | | **27** | |

Distribuição das duplicatas: 18 pares internos ao `Bleeding`, 1 par interno ao `Normal` (`14293` sai, `11129` fica — sem OVERLAY, logo sem Dice) e 1 par atravessando pastas (`Bleeding/12002` sai, `External_Test/15325` fica).

### `dice_entre_anotacoes` — conferido contra a pesquisa

Os 19 pares com OVERLAY nos dois lados foram recalculados: **14 em 1,0000** e **5 divergentes**, que batem **exatamente** com a medição da pesquisa:

| par | Dice recalculado | Dice da pesquisa |
|---|---|---|
| `10039 ↔ 11123` | 0,8365 | 0,8365 |
| `12002 ↔ 15325` | 0,8692 | 0,8692 |
| `14098 ↔ 15506` | 0,8770 | 0,8770 |
| `11716 ↔ 12033` | 0,9127 | 0,9127 |
| `13385 ↔ 14040` | 0,9749 | 0,9749 |

Nenhuma divergência a explicar. O teste `base` assevera a tupla ordenada dos cinco valores.

### Para a seção de limitações do artigo — lembrete explícito

Dois fatos **precisam** entrar na seção de limitações/discussão, e nenhum dos dois é defeito deste pipeline:

1. **Contaminação da base pública (D-23).** O conjunto `External_Test` do Brain Stroke CT Dataset v3 **não é totalmente independente**: `External_Test/15325` é byte a byte idêntico, no `PixelData`, a `Bleeding/12002`. A decisão aqui preserva a `External_Test` com 200 imagens 100% não vistas, ao custo de 1 imagem com lesão no pool de treino. É propriedade da base, e um revisor que a descubra sem que o artigo a declare derruba a afirmação de generalização inteira.
2. **Variabilidade inter-anotação medida na própria base (D-30).** Cinco imagens duplicadas foram anotadas duas vezes, com Dice entre as duas anotações de 0,8365 a 0,9749. É um **teto empírico do Dice alcançável**: um modelo em 0,90 está dentro do ruído da verdade de referência, e o artigo precisa interpretar os números com isso em vista.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Dado] As exclusões por `mascara_vazia` são 7, não 12 — e nenhuma está em `Bleeding`**

- **Found during:** Task 2
- **Issue:** o plano e D-26 previam 12 exclusões (5 em `Bleeding` com área ≈ 0, das quais 4 exatamente 0, mais 7 na `External_Test`). A medição com a derivação de D-25 (`OVERLAY − PNG`, commit `1539bbf`) encontra **zero** imagens de `Bleeding` com `area_px == 0`. A menor lesão anotada do grupo tem **56 px** (`Bleeding/12817`).
- **Causa:** as 5 imagens de `Bleeding` "com área ≈ 0" da auditoria antiga são justamente as de **cor atípica** de overlay. O método que casava o canal vermelho não enxergava a anotação delas e reportava área 0; a diferença `OVERLAY − PNG` as recupera — que é literalmente o motivo de D-25 existir. **Não há perda de dado: as 5 imagens têm anotação e permanecem na Trilha B.**
- **Fix:** o plano manda "confirmar as contagens pela medição, não assumi-las", e foi o que o script faz. As 7 exclusões remanescentes são todas da `External_Test`, com `Stroke = 1` e máscara vazia — exatamente os 70 positivos menos os 63 com MASKS anotadas, número já provado no plano 02-03.
- **Impacto a jusante:** o plano 02-06 ganha 5 imagens de `Bleeding` na população dos tercis em relação ao previsto, e a declaração de limitações do artigo deve dizer **7**, não 12.
- **Commit:** `0cb4bdd`

**2. [Rule 1 - Bug] O caso-limite por fração da imagem marcava 175 imagens**

- **Found during:** Task 2
- **Issue:** a primeira implementação registrava como caso-limite toda lesão com `area_fracao <= 0.001` — o número que o plano cita para "a quinta imagem". Na base real isso marca **175 imagens de `Bleeding` e 57 de `Ischemia`**: 0,001 de 512×512 são 262 px, que é uma lesão pequena comum, não um caso-limite.
- **Fix:** o caso-limite passou a ser **a menor lesão anotada da base**, calculada na própria passada: `Bleeding/12817` com 56 px. A nota vai no `detalhe` das linhas `mascara_vazia`, deixando visível onde fica a fronteira do critério estrito. A constante de fração foi removida.
- **Commit:** `0cb4bdd`

### Adições além do especificado

- `test_hash_e_do_pixel_data_e_nao_do_arquivo`: sem ele, uma regressão que hasheasse o arquivo inteiro passaria em todos os outros testes da mini-base (onde os cabeçalhos também diferem apenas por UID) e simplesmente deixaria de achar duplicatas na base real.
- `test_motivo_desconhecido_no_csv_existente_e_erro`: a outra metade da preservação — preservar às cegas esconderia um schema divergente (Rule 2).
- `escolher_sobrevivente` recusa duplicata interna à `External_Test` com erro explicativo, em vez de escolher uma arbitrariamente (Rule 2).

## Verification

- `uv run pytest -m "not base"` → **142 passed**
- `uv run pytest` → **147 passed** (eram 126; nenhuma regressão)
- `uv run python .../deduplicar.py ...` duas vezes → `cmp` **byte-idêntico**
- `git check-ignore 02-dados/splits/exclusoes.csv` → **não ignorado**, arquivo rastreado
- `grep "try:" deduplicar.py` → **0 ocorrências**
- Gate do plano: 20 chaves distintas, nenhuma linha sem motivo, `dice_entre_anotacoes` preenchido → **OK**

## Known Stubs

Nenhum. A coluna `hu_implausivel` está vazia **por decisão do plano**, não por stub: ela só pode ser preenchida pelo checkpoint de aprovação da usuária no plano 02-05.

## Threat Flags

Nenhuma superfície nova fora do `<threat_model>`. T-02-15 a T-02-19 estão todas cobertas por teste.

## Self-Check: PASSED

- `04-experimentos/preprocessamento/deduplicar.py` — FOUND
- `04-experimentos/testes/test_dedup.py` — FOUND
- `02-dados/splits/exclusoes.csv` — FOUND (rastreado)
- Commits `d48c556`, `0cb4bdd` — FOUND

## Para o próximo plano (02-05)

- `materializar.py` **não escreve** em `exclusoes.csv`: ele levanta candidatas a `hu_implausivel` e o checkpoint da usuária decide. `deduplicar.py` já preserva as linhas aprovadas numa reexecução.
- O plano 02-06 deve ler `exclusoes.csv` filtrando por `escopo`: `total` tira do pool inteiro, `trilha_b` só da segmentação.
- A população dos tercis tem **5 imagens de `Bleeding` a mais** do que o previsto em D-26 — ver a deviation 1 acima.
