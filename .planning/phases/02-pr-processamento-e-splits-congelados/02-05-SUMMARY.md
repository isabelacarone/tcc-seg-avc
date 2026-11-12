---
phase: 02-pr-processamento-e-splits-congelados
plan: 05
subsystem: preprocessing
tags: [cache, hu, int16, mascara, uint8, geometria, afericao, veredito, d-19, d-27, d-28]

requires:
  - phase: 02-02
    provides: "ler_bruto, converter_para_hu, amostrar_ar, moda_do_parenquima"
  - phase: 02-03
    provides: "redimensionar_par (spacings keyword-only obrigatorios), derivar_mascara, medir_area"
  - phase: 02-04
    provides: "exclusoes.csv com escopo, ConfiguracaoPreprocessamento, sha256_do_pixel_data, ler_rotulos_externos"
provides:
  - "cache de pre-processamento em TCC_RAIZ_SAIDA/preproc/v1/ — 6.830 HU int16 + 6.830 mascaras uint8"
  - "indice_cache.csv com geometria, spacings, area, rotulo e sha256_pixeldata por imagem"
  - "afericao_hu.csv — evidencia citavel de PREP-01 sobre a base inteira, nao sobre amostra"
  - "candidatas_hu_implausivel.csv — 12 candidatas, todas com aprovada=nao"
affects: [02-06, phase-04-treinamento, phase-05-avaliacao, artigo-metodos, artigo-limitacoes]

tech-stack:
  added: []
  patterns:
    - "Veredito com valor para 'medida inaplicavel', distinto de 'medida reprovada' — ausencia de medida nao e evidencia de defeito"
    - "O script levanta candidatas, a usuaria decide: artefato de candidatas com coluna de aprovacao, separado do artefato de exclusao"
    - "Artefato de evidencia escrito uma unica vez ao final: interrupcao nao deixa indice parcial que uma execucao seguinte leria como completo"
    - "Aferir na mesma travessia e sobre o mesmo array que vai para o disco, para que o aferido e o materializado nao possam divergir"

key-files:
  created:
    - 04-experimentos/preprocessamento/materializar.py
    - 04-experimentos/preprocessamento/afericao_hu.csv
    - 04-experimentos/preprocessamento/candidatas_hu_implausivel.csv
    - 04-experimentos/testes/test_materializar.py
  modified:
    - 04-experimentos/testes/test_base_real.py

key-decisions:
  - "Nenhuma das 12 candidatas e excluida (decisao da usuaria no checkpoint): o ancora de AR esta correto em todas (-986 a -1000 HU), as 12 se espalham por 3 combinacoes de (Intercept, BitsStored, PixelRepresentation) em proporcoes quase iguais, e o corte em 10 HU corta uma cauda continua de uma distribuicao medida em 319 imagens e aplicada a 6.830"
  - "exclusoes.csv permanece com 27 linhas e zero hu_implausivel; a decisao fica registrada como aprovada=nao, nao como campo em branco"
  - "O cache materializa HU, nao os canais janelados (D-28): trocar de janela nao pode custar re-materializar 5 GiB"
  - "A mascara e materializada pela MESMA chamada de redimensionar_par da imagem — e o unico caminho em que as 256 nao-quadradas reais passam juntas pela transformacao"
  - "A External_Test nao traz subtipo: labels.csv e binario (130 negativas / 70 positivas), entao a validacao externa nao pode afirmar nada sobre isquemico vs. hemorragico"

requirements-completed: [PREP-01, PREP-02, PREP-04]

duration: ~75min
completed: 2026-11-12
---

# Phase 02 Plano 05: Cache materializado e aferição de HU — Summary

**O cache de pré-processamento foi materializado para as 6.830 imagens do pool — HU `int16` e máscara `uint8` pela mesma transformação, 5,01 GiB — e a conversão HU foi aferida em todas elas: 97,83% `ok`, nenhuma com o âncora de ar fora da tolerância, e as 12 candidatas levantadas foram rejeitadas pela usuária porque o que destoa nelas é um indicador secundário, não a conversão.**

## Performance

- **Duration:** ~75 min (dos quais ~22 min de materialização da base)
- **Tasks:** 2/2 automáticas + checkpoint decidido
- **Files:** 4 criados, 1 modificado
- **Suíte:** **166 testes passando** (eram 147) — nenhuma regressão

## Accomplishments

### Task 1 — `materializar.py`: cache HU `int16` + máscara `uint8` (commit `a7460f3`)

- Imagem e máscara passam **juntas** por `redimensionar_par`, com os `PixelSpacing` nativos do DICOM (a assinatura mudou no commit `c9d3beb`: os dois spacings são keyword-only e obrigatórios). É o que prova o critério 3 do ROADMAP, e as 256 não-quadradas só percorrem esse caminho aqui.
- **Área medida na resolução nativa**, antes do resize: é a área física real que os tercis do plano 02-06 consomem. `test_area_e_medida_na_resolucao_nativa` exerce o caso 640×512, em que medir depois faria a área cair pelo quadrado do fator.
- `sha256_pixeldata` em **todas** as 6.830 linhas, não só nas duplicadas. `test_indice_tem_sha256_pixeldata_por_imagem` também exige que ele **nunca** coincida com `sha256_origem`: se coincidisse, um dos dois estaria sendo calculado errado.
- `Normal` recebe máscara zero construída, e o teste verifica que a pasta `OVERLAY` do grupo **não existe** — se o código tentasse abri-la, o teste quebraria em vez de passar por um `try/except` que também engoliria um OVERLAY perdido de verdade.
- Rótulo da `External_Test` vem do `labels.csv`; `id` ausente **para o script**, porque 0 é uma afirmação ("esta imagem é normal"), não um default.
- Sem `try/except` largo no arquivo. O índice é escrito **uma única vez ao final**: `test_arquivo_indecodificavel_para_o_script` exige que uma falha no meio não deixe `indice_cache.csv` parcial, que é o perigo real — uma execução seguinte o leria como a base inteira.

### Task 2 — aferição com veredito por imagem (commit `5632f80`)

- A aferição roda na **mesma travessia** e sobre **o mesmo array de HU** que vai para o disco: medir numa segunda passada custaria outra decodificação da base e permitiria que a imagem aferida e a materializada divergissem.
- **Aplicabilidade antes de conformidade.** Imagem sem ar (< 500 amostras) ou sem parênquima (< 5% da imagem em [10,70] HU, ou `ValueError` de `moda_do_parenquima`) sai `indeterminado` e **nunca é julgada** — julgá-la produziria candidata a exclusão a partir de uma medida que não significa nada.
- O único `except` do módulo é um `except ValueError` em torno de `moda_do_parenquima`, que é como ela sinaliza "não há parênquima suficiente". Um `except Exception` ali transformaria qualquer defeito real em `indeterminado` e a aferição viraria decoração.
- As tolerâncias existem em dois lugares (script e `test_base_real.py`) e `test_tolerancias_do_script_e_dos_testes_sao_as_mesmas` exige igualdade — duas cópias que divergissem fariam a suíte aprovar uma base que o artefato reprova.

## Resultados medidos

### Conjunto aferido, declarado em números

| | imagens |
|---|---|
| base | 6.850 |
| − exclusões com `escopo = total` (duplicatas, D-23/D-24) | −20 |
| **materializadas e aferidas** | **6.830** |

As 7 exclusões de `mascara_vazia` têm `escopo = trilha_b` e **permanecem no cache**: elas continuam na Trilha A, onde o rótulo é a verdade. O que define a remoção é o escopo, nunca o motivo — `test_exclusao_total_sai_do_cache_e_trilha_b_permanece` trava isso.

Distribuição: `Normal` 4.426, `Ischemia` 1.130, `Bleeding` 1.074, `External_Test` 200. Rótulo 0 em 4.556 e 1 em 2.274. Com lesão anotada (`area_px > 0`): 2.267.

### Veredito nas 6.830

| veredito | imagens | % |
|---|---|---|
| `ok` | 6.682 | 97,83% |
| `indeterminado` | 136 | 1,99% |
| `parenquima_fora_da_tolerancia` | 12 | 0,18% |
| **`ar_fora_da_tolerancia`** | **0** | **0,00%** |

**As 136 indeterminadas são todas por falta de parênquima, nenhuma por falta de ar** (129 em `Normal`, 5 em `Ischemia`, 2 na `External_Test`) — são fatias de vértice e de base de crânio, exatamente o que o veredito existe para acomodar. A mediana do ar ficou em **[−1020, −946] HU** nas 6.694 em que foi medível: dentro da tolerância sem nenhuma exceção, em toda a base.

### Veredito × combinação de `(Intercept, BitsStored, PixelRepresentation)`

| Intercept | BitsStored | PR | total | ok | indeterminado | parênquima fora |
|---|---|---|---|---|---|---|
| −1024 | 12 | 0 | 1.961 | 1.941 | 20 | 0 |
| −1024 | 16 | 1 | 2.568 | 2.503 | 59 | 6 |
| −1200 | 12 | 0 | 34 | 34 | 0 | 0 |
| −8192 | 16 | 0 | 407 | 397 | 9 | 1 |
| 0 | 12 | 1 | **15** | **15** | 0 | 0 |
| 0 | 13 | 1 | 186 | 177 | 9 | 0 |
| 0 | 16 | 1 | 1.659 | 1.615 | 39 | 5 |

### Open Question 4 — fechada

A combinação `(0, 12, 1)` com 15 imagens é exatamente o conjunto de **JPEG Lossless, Non-Hierarchical, First-Order Prediction (Process 14 SV1)** — os 15 arquivos que levantavam `RuntimeError` na Phase 1 (D-29) e a única combinação sem aferição na pesquisa. **Todos os 15 saem `ok`**, com ar entre −975 e −1001 HU e moda do parênquima entre 27 e 33 HU: 14 em `Ischemia` e 1 na `External_Test`. A conversão HU está correta também nessa sintaxe de transferência, e isso agora é medido, não presumido.

### As 12 candidatas e a decisão da usuária — NENHUMA excluída

Todas as 12 são do grupo `Normal`, todas com `motivo = parenquima_fora_da_tolerancia`, todas marcadas **`aprovada = nao`**. Os quatro pontos apresentados no checkpoint:

1. **O âncora de ar está correto nas 12** (−986 a −1000 HU). A conversão HU dessas imagens está certa; o que destoa é um indicador **secundário**, dependente do conteúdo da fatia.
2. **Não há erro sistemático.** As 12 se espalham por 3 combinações, em proporções quase iguais da respectiva combinação: 6/2.568 = 0,23%, 1/407 = 0,25%, 5/1.659 = 0,30%. Concentração numa combinação indicaria defeito de conversão — e nesse caso a resposta correta seria corrigir a conversão, não excluir imagens. Dispersão uniforme indica variação de conteúdo.
3. **O corte em 10 HU é arbitrário em relação ao dado.** A distribuição da moda nas 6.694 medíveis tem p5 = 25, p50 = 33, p95 = 43, e a cauda inferior é **contínua**: 5 imagens reprovam com moda 9 HU e 5 passam com moda 11 HU — mesma população, separada por um limiar que veio de 319 imagens (faixa observada 15–61) e foi aplicado a 6.830. A única descontinuidade real do histograma é a lacuna em [3, 6) HU, que isola 3 imagens com moda 1 HU; nem essas foram excluídas.
4. **Nenhuma candidata é da `External_Test`.** D-19 fica intacta e a validação externa permanece com 200 imagens.

`exclusoes.csv` **não ganhou nenhuma linha** neste plano: segue com 27 (20 `duplicata_exata` + 7 `mascara_vazia`) e zero `hu_implausivel`.

### Cache em disco

| | arquivos | tamanho |
|---|---|---|
| `hu/` (`int16` 512×512) | 6.830 | 3,34 GiB |
| `mascara/` (`uint8` 512×512) | 6.830 | 1,67 GiB |
| **total** | **13.660** | **5,01 GiB** |

Os 3,34 GiB estimados pela pesquisa estavam **exatos** para a parte de HU; o total subiu para 5,01 GiB porque a pesquisa não contava a máscara. Em `C:\dev\uvv\tcc-runs\preproc\v1\`, fora de pasta sincronizada (D-12), com 271 GiB livres antes — folga confortável. Se fosse `float32` de 2 canais janelados seriam 13,4 GiB, e trocar uma janela exigiria regerar tudo.

### Shapes não-quadrados efetivamente exercitados

**256 imagens** (3,7% da base) passaram pelo resize de D-27, em **27 shapes distintos**, todas com o maior lado > 512 — logo sempre *downscale*, que é o que torna `anti_aliasing=True` obrigatório na imagem. Extremos: `788×512` (1 imagem), `759×512` (7) e, do outro lado do eixo, `512×611` (16). Os mais frequentes são `574×512` (17) e `512×611` (16). `test_spacing_efetivo_preserva_a_identidade_fisica` verifica, em cada linha do índice, que `spacing_efetivo × 512 == spacing_nativo × max(lado_nativo)` — a identidade que mantém HD95/ASSD em milímetros e cuja quebra não dispararia nenhuma asserção de forma.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Bloqueio] `redimensionar_par` exige os spacings nativos como keyword-only**

- **Found during:** Task 1
- **Issue:** o bloco `<interfaces>` do plano documenta `redimensionar_par(hu, mascara, linhas, colunas)`, assinatura que deixou de existir no commit `c9d3beb`.
- **Fix:** `materializar.py` lê `PixelSpacing` do DICOM e passa `spacing_linha=`/`spacing_coluna=`. `ler_metadados` **exige** o atributo: `PixelSpacing` ausente é erro, não default de 1,0 mm — com um default a área em mm² e o espaçamento efetivo sairiam errados em silêncio e HD95/ASSD herdariam o erro sem nenhum sinal. É o mesmo motivo pelo qual o default foi removido de `redimensionar_par`.
- **Commit:** `a7460f3`

### Adições além do especificado

- `test_exclusao_total_sai_do_cache_e_trilha_b_permanece`: sem ele, filtrar por **motivo** em vez de **escopo** passaria em todos os outros testes e removeria do classificador as 7 imagens que D-26 manda manter na Trilha A (Rule 2).
- `test_tolerancias_do_script_e_dos_testes_sao_as_mesmas`: o mesmo padrão de espelho validado que o plano 02-04 estabeleceu, aplicado às quatro tolerâncias duplicadas entre `materializar.py` e `test_base_real.py`.
- `test_candidata_nasce_sem_aprovacao` e a asserção recíproca em `test_indeterminado_nao_vira_candidata` (toda candidata tem veredito de violação): a metade que faltava do contrato do artefato de candidatas.

## Para a seção de métodos e de limitações do artigo

1. **A aferição de PREP-01 cobre a base inteira, não uma amostra.** `afericao_hu.csv` tem uma linha por imagem materializada, com os valores medidos — é a evidência citável de que a conversão HU está correta em 6.830 imagens, incluindo as 15 de uma sintaxe de transferência que a pesquisa não tinha aferido.
2. **A `External_Test` não traz subtipo.** `labels.csv` é binário (130 negativas, 70 positivas). A validação externa pode afirmar "detectou AVC", nunca "distinguiu isquêmico de hemorrágico".
3. **12 imagens têm moda do parênquima abaixo da tolerância e foram mantidas, por decisão explícita.** Não é omissão: está registrado em `candidatas_hu_implausivel.csv` com `aprovada = nao` e com a justificativa acima. Um revisor que encontre os valores vai encontrar junto a decisão e o motivo.

## Verification

- `uv run pytest` → **166 passed** (eram 147; nenhuma regressão)
- `uv run pytest 04-experimentos/testes/test_materializar.py` → 14 passed
- `uv run pytest -m base` → 10 passed (os 5 novos deixaram de pular quando os artefatos passaram a existir)
- Gate do plano em `materializar.py`: `int16` ✓, `uint8` ✓, `redimensionar_par` ✓, nenhum `except Exception` ✓
- `indice_cache.csv`: 6.830 linhas, **0** sem `sha256_pixeldata`, **0** sem `rotulo`, 6.830 hashes de `PixelData` distintos, **0** linhas em que `sha256_pixeldata == sha256_origem`
- `git check-ignore` em `afericao_hu.csv` e `candidatas_hu_implausivel.csv` → não ignorados, ambos rastreados

## Known Stubs

Nenhum.

## Threat Flags

Nenhuma superfície nova fora do `<threat_model>`. T-02-07 a T-02-11 e T-02-18 estão todas cobertas por teste; T-02-10 (imagem sem medida excluída por engano) é a que o veredito `indeterminado` e o checkpoint da usuária mitigam, e os dois foram exercidos de verdade neste plano.

## Self-Check: PASSED

- `04-experimentos/preprocessamento/materializar.py` — FOUND
- `04-experimentos/preprocessamento/afericao_hu.csv` — FOUND (6.831 linhas com cabeçalho)
- `04-experimentos/preprocessamento/candidatas_hu_implausivel.csv` — FOUND (13 linhas com cabeçalho)
- `04-experimentos/testes/test_materializar.py` — FOUND
- Commits `a7460f3`, `5632f80` — FOUND

## Para o próximo plano (02-06)

- O pool do split é o `indice_cache.csv`: **6.830 imagens**, com `rotulo`, `area_px`/`area_mm2`/`fracao_area` já medidas na resolução nativa e `sha256_pixeldata` em todas as linhas — é por ele que a duplicata entre splits se detecta por conteúdo, nunca por `sha256_origem`.
- A população dos tercis (`area_mm2 > 0`) tem **2.267 imagens**; descontando as 7 de `escopo = trilha_b`, a Trilha B trabalha sobre esse conjunto.
- `exclusoes.csv` continua com 27 linhas. Ler **sempre** filtrando por `escopo`.
- O cache é de 5,01 GiB em `C:\dev\uvv\tcc-runs\preproc\v1\` e está fora do repositório: qualquer teste que o leia precisa pular quando ele está ausente, como `_indice_do_cache` faz.
