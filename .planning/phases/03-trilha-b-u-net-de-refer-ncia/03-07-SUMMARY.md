---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 07
subsystem: verificacao
tags: [smoke-test, d-46, vram, checkpoint-humano, seg-01, seg-02, seg-04, fecho-de-fase]
requires: ["03-01", "03-03", "03-04", "03-05", "03-06"]
provides:
  - "`test_smoke_cpu.py` — o critério 4 do ROADMAP, literalmente"
  - "pico de VRAM observável por fase (treino/validação) e em toda época"
  - "execução real de 2 épocas na RTX 2060 conferida pela pesquisadora"
  - "rastreabilidade de SEG-01, SEG-02 e SEG-04 atualizada"
affects: ["Phase 4", "Phase 5"]
tech-stack:
  added: []
  patterns:
    - "smoke test auto-contido que NUNCA pula, contra o padrão de `skip` dos testes que leem a base"
    - "medição de memória separada por fase com `reset_peak_memory_stats`, em vez de um máximo acumulado do processo"
key-files:
  created:
    - 04-experimentos/testes/test_smoke_cpu.py
  modified:
    - 04-experimentos/treinamento/laco.py
    - .planning/REQUIREMENTS.md
decisions:
  - "O pico de VRAM é medido POR FASE e em TODA época: um máximo acumulado lido uma vez não distingue treino de validação, e foi essa indistinção que quase fez a fase fechar com uma explicação errada"
  - "A validação fica FORA do `autocast` e continua assim: envolvê-la mudaria o Dice por época, que é o critério de escolha do `melhor.pth` — é protocolo, não otimização"
  - "A divergência 3,76 vs 1,92 GiB é registrada como falha da ESTIMATIVA (não modelava as ativações do backward), não como pendência de investigação: nenhuma ação depende da resposta"
  - "SEG-04 marcada completa COM nota de escopo: esta fase entrega validação e treino; o teste congelado é da Phase 5, por D-22"
metrics:
  duration: ~175min
  completed: 2026-11-13
---

# Phase 03 Plan 07: Fecho da fase — smoke test, execução real e rastreabilidade — Summary

Os quatro critérios do ROADMAP provados, e uma explicação errada derrubada pela medição: o pico
de VRAM da RTX 2060 não vem do passo de treino, vem da **validação em fp32** — ela roda fora do
`autocast`, e a dobra de precisão mais que anula a economia do `no_grad`.

## O que foi feito

| Tarefa | O quê | Commit |
|---|---|---|
| 1 | Smoke test de CPU fim a fim (D-46; critério 4 do ROADMAP) | `ea6baa7` |
| 2 | Checkpoint humano: execução real de 2 épocas na RTX 2060 | aprovado, com uma exigência (ver abaixo) |
| — | Pico de VRAM medido por fase e em toda época | `bbe0656` |
| — | Reservado da validação + margem lida do driver | `be1828d` |
| 3 | SEG-01/SEG-02/SEG-04 na rastreabilidade | `42948dc` |

## O smoke test, e a regra que ele quebra de propósito

`test_smoke_cpu.py` percorre treino → checkpoint → calibração → inferência → máscara `.npy` em
**44 segundos**, em CPU, sobre o cache sintético do 03-01. Três testes, todos marcados
`@pytest.mark.smoke`.

Duas escolhas merecem registro porque são o contrário do que o resto da suíte faz:

- **Ele nunca pula.** A fixture `raiz_base` faz `pytest.skip` quando a base não está no disco, e
  isso é certo: a base é gitignored, e falhar ali deixaria a suíte vermelha por um motivo que não
  é defeito do código. O smoke faz o oposto porque o dado dele é sintético e auto-contido. Um
  smoke que pulasse quando o cache real falta não protegeria exatamente quem mais precisa dele:
  quem acabou de clonar o repositório (D-46).
- **64×64, e não um brinquedo menor.** 64 é divisível por 2⁵, então o teste exercita a **mesma**
  U-Net de 5 níveis do protocolo. Um lado não divisível exigiria um caminho alternativo no
  código, e o teste deixaria de provar a arquitetura real — provaria uma versão reduzida dela,
  que não é a que produz número de artigo.

Nenhum caminho especial de código foi criado (W4): a CLI real é apontada para o cache sintético
só por `--set`, porque a fixture do 03-01 devolve `raiz_saida` e `versao` no mesmo layout que
`materializar.raiz_do_cache` compõe. Esse era o teste do contrato do 03-01, e ele passou.

A fixture `flags_torch_restaurados` está pendurada na fixture de treino, por onde todo teste do
módulo passa — e não em cada teste. É a mesma proteção por construção que o 03-06 adotou depois
de o determinismo estrito vazar para a sessão inteira do pytest. Pendurá-la teste a teste
deixaria o próximo reintroduzir o vazamento por esquecimento.

Duas consequências aceitas e escritas na docstring, para não serem redescobertas como bug:
`n_workers=0` (obrigatório no Windows dentro do pytest) faz a augmentação não variar entre
épocas — o smoke não afirma nada sobre variação de augmentação; e o módulo não usa a fixture
`repositorio_git`, porque `execucao.principal` grava a proveniência contra `RAIZ_REPOSITORIO` sem
parâmetro de injeção. Quem exercita a proveniência com repositório controlado é `test_registro.py`.

## A execução real, e o que ela mostrou

Execução de 2 épocas em `C:\dev\uvv\tcc-runs\unet-base-20261113-115012\`, com o comando do plano.

**Artefatos:** os 4 da D-13 mais `metricas.jsonl`, `melhor.pth`, `ultimo.pth` e
`calibracao_limiar.json` com a grade de 91 pontos. Nada faltou. `metricas.csv` com as três colunas
novas (`taxa_fp_validacao`, `perda_ce_treino`, `perda_dice_treino`).

**Tempo:** 200,8 s na 1ª época e 163,4 s na 2ª (a primeira é mais lenta porque o autotuner do
cuDNN ainda escolhe algoritmos — é a D-15 funcionando). 100 épocas ≈ **4h30**, provavelmente
menos, com a parada antecipada.

**A armadilha da D-35 não passou:** contador de positivas da época 1 = **750**, exatamente as 750
imagens `Bleeding` de treino do split congelado. Se o filtro fosse `alvo_trilha_b` em vez de
`classe == "Bleeding"`, as 791 isquêmicas teriam entrado junto e o contador mostraria 1.541. O
número foi reproduzido nas três execuções desta sessão.

**Curvas:**

| Época | perda_treino | perda_validacao | dice_validacao | perda_ce_treino | perda_dice_treino |
|---|---|---|---|---|---|
| 1 | 0,6575 | 0,5811 | 0,5583 | 0,3492 | 0,9657 |
| 2 | 0,5378 | 0,5364 | **0,5846** | 0,1441 | 0,9316 |

Os termos separados justificam a si mesmos já na segunda época: a entropia cruzada despencou
(0,349 → 0,144) enquanto o termo de Dice mal se moveu (0,966 → 0,932). Num problema com um pixel
de lesão para centenas de fundo, acertar pixel a pixel se consegue quase sem localizar a lesão —
é o Dice que mede localização. Uma perda total agregada esconderia isso.

**Inferência sobre a validação com o `melhor.pth` produzido:** 997 máscaras `uint8` + 997 mapas de
probabilidade `float32`, batendo com as 997 imagens de validação do split congelado;
`predicoes.csv` com 997 linhas e `predicoes.json` presente. O limiar veio do checkpoint, não da
linha de comando.

## O achado: o pico de VRAM vem da validação, e por um motivo que ninguém tinha visto

A primeira leitura da execução deu **4,84 GiB** de pico contra os **1,92 GiB** previstos na
pesquisa — 2,5× a previsão, e o plano manda investigar acima de ~3 GiB. A explicação que eu
propus no checkpoint ("o pico inclui a validação") foi corretamente recusada pela pesquisadora,
com um furo que eu não tinha visto: **a validação roda sob `no_grad`, que não guarda as ativações
intermediárias, então deveria consumir MENOS que o treino, não mais.**

A medição dirigida (duas execuções de 1 época, com `reset_peak_memory_stats()` separando as
fases) mostrou que a conclusão estava certa e o raciocínio errado:

| | Medição 1 | Medição 2 |
|---|---|---|
| Pico do **passo de treino** (allocated) | 3,758 GiB | 3,757 GiB |
| Pico do **passo de treino** (reserved) | 4,127 GiB | 4,121 GiB |
| Pico da **validação** (allocated) | 4,764 GiB | 4,573 GiB |
| Pico da **validação** (reserved) | — | **4,955 GiB** |
| Total da placa (driver) | — | 6,000 GiB |

**A causa real:** `autocast` aparece **uma única vez** em `laco.py` — na linha do laço de treino.
`avaliar` roda a mesma U-Net em **fp32 puro**, e ainda faz `torch.softmax(logits.float(), ...)`.
As ativações fp32 transitórias de uma rede de 5 níveis em 512×512 superam as ativações fp16 do
treino **mesmo com os gradientes guardados**. A economia do `no_grad` é mais que anulada pela
dobra de precisão.

O passo de treino é reprodutível ao MiB entre as duas execuções (3,758 / 3,757): comportamento
estável, não erro intermitente.

### A divergência 3,76 vs 1,92 GiB: falha da estimativa, não do código

O passo de treino sozinho também ficou quase 2× acima da previsão da pesquisa, e isso **não** é
explicado pela validação. A conclusão registrada, após decisão da pesquisadora, é que **a
estimativa de 1,92 GiB não modelava as ativações guardadas para o backward nos níveis de
resolução cheia** — subestimação banal numa conta de papel. Não é pendência de investigação:

- a contagem de parâmetros está travada por teste em **20,61 M**, então a arquitetura não divergiu
  da D-34;
- o número é reprodutível ao MiB;
- com ou sem a explicação formal, a configuração citável é a mesma e a margem é a mesma. Nenhuma
  ação depende da resposta.

### Um número do driver que ficou sem reconciliação

Ao fim da época, `mem_get_info` reporta **1,89 GiB em uso** na placa (4,110 GiB livres de 6,000),
o que não deveria coexistir com 4,96 GiB *reservados* pelo allocator — o torch normalmente não
devolve o cache ao driver sem `empty_cache()`. **Causa provável: os `expandable_segments` do
PyTorch 2.x.** Fica registrado como **observado e não reconciliado**, de propósito: construir uma
afirmação de margem em cima de um número que não se entende seria escolher a interpretação mais
conveniente e chamá-la de medição.

## Pontos a observar na rodada longa de 100 épocas

**1. Margem de ~10% no pico da validação.** 4,955 GiB reservados contra os 6,000 GiB da placa,
menos o contexto CUDA (algumas centenas de MiB que o torch nunca contabiliza) — algo entre 0,5 e
0,7 GiB livres no momento mais apertado. **Instrução operacional: não usar a máquina durante as
~4h30 de treino.** O risco não é o treino estourar sozinho (as três execuções desta sessão
couberam, sem nenhum passo pulado); é outra coisa na GPU — o navegador, o Windows desenhando a
área de trabalho — empurrar a validação para fora da memória no meio da madrugada.

**2. A validação em fp32 é o que domina o pico, e envolvê-la em `autocast` é mudança de
protocolo.** Isso dobraria a margem, e é por isso que precisa estar escrito: a validação em fp16
mudaria o Dice de cada época na terceira casa, e o Dice por época é o **critério de escolha do
`melhor.pth`**. Registrado aqui como **opção conhecida e deliberadamente não exercida**, para que
ninguém a "descubra" daqui a seis meses e a aplique como ajuste técnico inofensivo. Pelo mesmo
motivo, `treino.batch_size` e `treino.usar_amp` ficaram intocados.

**3. O limiar calibrado pousou na borda da grade.** Limiar 0,95, que é o último ponto da grade da
D-44 (0,05–0,95), com `taxa_fp_validacao = 1,0` nas duas épocas — toda imagem `Normal` da
validação recebeu algum pixel de hemorragia no limiar de validação 0,5 (área média falsamente
predita de 1.513 px na época 1, caindo para 1.087 na época 2). A curva sobe monotonicamente até o
último ponto, o que significa que o ótimo verdadeiro provavelmente está *acima* de 0,95.

Isso é esperado com 2 de 100 épocas, e a tendência já aponta na direção certa. **O critério
explícito de quando vira problema:** se depois do treino completo o limiar calibrado continuar na
borda **E** a taxa de FP continuar perto de 1,0, a grade da D-44 está estreita demais para este
modelo — e aí é **discussão de protocolo, não ajuste silencioso**.

**4. A divergência 3,76 vs 1,92 GiB**, como registrado acima.

A instrumentação para observar tudo isso já está no lugar: o pico passou a ser medido **em toda
época** (antes, só na primeira), separado em treino/validação, com `allocated` **e** `reserved`,
mais a leitura do driver. Registrar só na primeira época não mostraria crescimento por
fragmentação do allocator ao longo da rodada longa. Nenhum artefato novo foi inventado: tudo entra
no `metricas.jsonl` de diagnóstico que a D-13 já define, e o cabeçalho do `metricas.csv` não mudou.

## Parecer sobre os requisitos da fase

`requirements.mark-complete` **não** foi executado — é do orquestrador. O parecer, com evidência:

### SEG-01 — **ATENDIDO**

> U-Net de referência treina na tarefa de segmentação de hemorragia usando a PerdaCombinada (CE
> ponderada + Dice suavizado) já implementada.

Atendido sem ressalva, e provado por execução real, não por teste isolado. A U-Net de 5 níveis
(20,61 M parâmetros, travados por teste) treinou sobre o cache real de 6.830 imagens, com a
`PerdaCombinada` produzindo os dois termos separados que aparecem no `metricas.csv`
(`perda_ce_treino` 0,349 → 0,144; `perda_dice_treino` 0,966 → 0,932). O Dice de validação subiu de
0,5583 para 0,5846 em duas épocas. As imagens que entraram são as 750 `Bleeding` de treino, não as
1.541 com lesão anotada — a Trilha B treinou sobre hemorragia, que é o que o requisito pede.

### SEG-02 — **ATENDIDO**

> Loop de treino registra curvas de perda/métricas, salva checkpoints em pasta fora do sync do
> OneDrive e aplica critério de parada definido no plano.

Atendido nas três partes, cada uma com evidência no disco:

- **Curvas:** `metricas.csv` (as 7 colunas de `COLUNAS_METRICAS`) e `metricas.jsonl` (com as
  diagnósticas: passos pulados, picos de VRAM, segundos, taxa de aprendizado, contagens de
  positivas e negativas).
- **Fora do sync:** os checkpoints foram gravados em `C:\dev\uvv\tcc-runs\`, resolvido por
  `resolver_raiz_saida` a partir de `TCC_RAIZ_SAIDA`, que a D-12 exige fora de qualquer pasta
  sincronizada. Não há default silencioso: a ausência das três fontes é erro explicativo.
- **Critério de parada:** parada antecipada por paciência (15 épocas sem ganho de Dice de
  validação, D-38), implementada e coberta pelos testes do 03-05. A execução de 2 épocas não a
  exercitou — ela terminou por `epocas=2` —, mas o caminho de código está verde na suíte.

### SEG-04 — **ATENDIDO COM REDAÇÃO EMENDADA** (não "atendido como escrito")

> Inferência determinística gera máscaras preditas para os conjuntos de validação **e teste**,
> prontas para o módulo de avaliação.

**A inferência determinística existe, está provada e gera máscaras — mas esta fase entrega
`validacao` e `treino`, não `teste`, e isso é deliberado.** O conjunto de teste está congelado
desde o commit `6c8aa4b` (D-22), e `carregar_split` **recusa** `"teste"` por construção, com teste
de AST contra o import inverso. As máscaras do teste congelado são da **Phase 5**, produzidas pelo
ponto de entrada separado `avaliacao/`.

Não é lacuna: é a separação que protege o teste. A Phase 3 **não poderia** produzir as máscaras de
teste sem furar o congelamento da partição, que é o que dá valor aos números do artigo. Marcar
SEG-04 como atendido sem essa nota faria a tabela de rastreabilidade afirmar que as máscaras de
teste existem — por isso a nota entrou na tabela e no texto do requisito, não só aqui.

O que está entregue e provado: máscara binária `uint8` para todos os splits permitidos, mapa de
probabilidade `float32` **apenas** na validação (decisão da pesquisadora no 03-06, garantida por
construção e por teste de disco), determinismo byte a byte provado em CPU **e** na RTX 2060, e
recusa de checkpoint sem limiar calibrado. Na execução real: 997 máscaras + 997 mapas de
probabilidade para a validação.

**Recomendação ao orquestrador:** marcar os três como completos, com a nota de escopo da SEG-04
preservada. Se o projeto preferir rigor literal, a alternativa é deixar SEG-04 como *parcial* até
a Phase 5 — mas isso criaria um requisito aberto por duas fases para descrever uma separação que é
intencional, e a nota já diz exatamente a mesma coisa sem esse custo.

## Verificação

- `uv run pytest -m smoke` → **4 passam** em 44 s (3 novos + 1 já marcado), sem GPU, sem a base
  real e sem o cache de 5 GiB. Nenhum pula.
- `uv run pytest -m "not gpu and not cache"` → **306 passam**, 0 falhas.
- `uv run pytest` (suíte completa, com GPU) → **308 passam**, 0 falhas. Eram 305 no fim do 03-06.
- `grep -E "SEG-0[124] \| Phase 3 \| Complete \(03-" .planning/REQUIREMENTS.md` → 3 linhas.
- Execução real de 2 épocas + 2 de 1 época na RTX 2060, conferidas pela pesquisadora no checkpoint.

### Os 4 critérios do ROADMAP

| Critério | Como foi provado |
|---|---|
| 1 — pipeline treina fim a fim na GPU | execução real de 2 épocas conferida pela pesquisadora, + o smoke como proxy automatizado |
| 2 — laço registra curvas, salva checkpoints e para | testes do 03-05, verdes; artefatos conferidos na execução real |
| 3 — inferência determinística | testes do 03-06, byte a byte em CPU e CUDA |
| 4 — smoke test de CPU fim a fim | `test_smoke_cpu.py` (este plano) |

## Desvios do plano

**1. [Exigido pela pesquisadora no checkpoint] Medição do pico de VRAM por fase**

- **Previsto no plano:** o checkpoint só conferia o pico contra o esperado de ~1,92 GiB.
- **O que aconteceu:** o pico medido foi 4,84 GiB, e a explicação que propus ("inclui a
  validação") tinha um furo apontado pela pesquisadora — sob `no_grad` a validação deveria
  consumir *menos*. Ela recusou fechar a fase sem medição.
- **Resolução:** `reset_peak_memory_stats()` separando as fases, `allocated` e `reserved`,
  registro em toda época, e a margem lida do driver por `mem_get_info`. A medição achou a causa
  real (validação em fp32, fora do `autocast`), que nem a minha explicação nem o palpite dela
  continham.
- **Commits:** `bbe0656`, `be1828d`.
- **Por que isso não é escopo extra:** sem a separação, a fase fecharia com uma explicação errada
  registrada como fato, e a rodada de 100 épocas partiria de uma margem desconhecida.

**2. [Rule 1 — defeito no próprio teste] Nome de coluna errado no índice de predições**

- **Encontrado em:** Tarefa 1, na primeira execução do smoke.
- **Questão:** o teste lia `caminho_mascara`; a coluna real de `COLUNAS_PREDICOES` é
  `caminho_predicao`.
- **Resolução:** corrigido, e o teste passou a comparar o cabeçalho inteiro contra a constante
  `COLUNAS_PREDICOES` — ficou mais exigente, não menos. Commit `ea6baa7`.

**3. [Desvio da letra do plano, declarado] A fixture `repositorio_git` não foi usada**

- **Previsto no plano:** usar `repositorio_git` para a proveniência, no molde de `test_registro`.
- **O que impede:** `execucao.principal` grava a proveniência contra `RAIZ_REPOSITORIO`, sem
  parâmetro de injeção. Injetá-la exigiria mudar a CLI só para o teste — exatamente o "caminho
  especial de código" que o W4 do plano proíbe.
- **Resolução:** o smoke lê o repositório real, o que é inofensivo porque `--exigir-arvore-limpa`
  fica desligado. O porquê está na docstring do módulo. Quem exercita a proveniência com
  repositório controlado continua sendo `test_registro.py`.

Nenhuma dependência nova foi instalada em toda a fase (T-03-SC permanece `accept`).

## Known Stubs

Nenhum. Nenhum caminho de código deste plano devolve valor vazio, placeholder ou "não implementado
nesta fase".

## Threat Flags

Nenhuma superfície nova. As três ameaças do registro do plano:

| Ameaça | Estado | Evidência |
|---|---|---|
| T-03-18 (execução real tocar o split de teste) | mitigada | o treino lê por `carregar_split`, que recusa `"teste"` (D-22); a inferência da execução real rodou só sobre `validacao`; teste de AST contra o import inverso |
| T-03-19 (OOM na RTX 2060) | aceita, agora **medida** | pico real de 4,96 GiB reservados contra 6,00 GiB — margem de ~10%, menor que a prevista. Contingência documentada (`--set treino.usar_amp=false`) **não** exercida: mudaria a configuração citável |
| T-03-SC (instalação de pacote) | aceita | nenhuma dependência nova em toda a fase |

## TDD Gate Compliance

**Tarefa 1 não teve fase RED, e isso é esperado por desenho do plano.** O smoke test é prova
adicional sobre um pipeline que os planos 03-03 a 03-06 já entregaram — ele não acrescenta
comportamento, e um RED só existiria se eu quebrasse o código de propósito para vê-lo falhar. O
que impede o teste de ser tautológico é ele exercitar os **pontos de entrada reais**
(`execucao.principal` e `inferencia.principal`) por `--set`, sem nenhum atalho: um desacordo entre
o layout do cache da fixture e o que a CLI compõe apareceria como falha, e foi justamente um
desacordo de nome de coluna que ele pegou na primeira execução.

Os commits `bbe0656` e `be1828d` são `feat`, não refactor: acrescentam medição que não existia.

## Self-Check: PASSED

- `04-experimentos/testes/test_smoke_cpu.py` — FOUND (3 testes, todos `smoke`, nenhum pula)
- `04-experimentos/treinamento/laco.py` — FOUND (modificado: medição por fase, em toda época)
- `.planning/REQUIREMENTS.md` — FOUND (SEG-01/02/04 em `Complete (03-NN: ...)`, com a nota da
  SEG-04; SEG-03 intocada)
- Commits `ea6baa7`, `bbe0656`, `42948dc`, `be1828d` — FOUND
- Nenhum `.pth` commitado; os artefatos das três execuções vivem em `C:\dev\uvv\tcc-runs`, fora do
  repositório. Nenhuma deleção de arquivo rastreado no intervalo `ce1c53a..HEAD`
