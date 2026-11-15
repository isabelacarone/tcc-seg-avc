---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 06
subsystem: inferencia
tags: [inferencia, determinismo, d-22, d-42, d-44, d-45, seg-04, checkpoint-humano]
requires: ["03-03", "03-04", "03-05"]
provides:
  - "`inferencia.py` — ponto de entrada determinístico que a Phase 5 vai usar"
  - "`fixar_determinismo`, `carregar_checkpoint`, `deve_gravar_probabilidade`, `inferir`"
  - "`exigir_configuracao_compativel`, `exigir_predicoes_ausentes`, `construir_parser`, `principal`"
  - "`COLUNAS_PREDICOES`, `ARQUIVO_INDICE_PREDICOES`, `ARQUIVO_METADADOS_PREDICOES`"
  - "contrato de entrada da Phase 5: máscara uint8 + probabilidade só na validação"
affects: [03-07, "Phase 5"]
tech-stack:
  added: []
  patterns:
    - "variável de ambiente lida na inicialização definida antes de qualquer import de terceiros"
    - "autorização de escrita concentrada numa função única, provada no disco e não na intenção"
    - "configuração comparada por bloco inteiro contra o checkpoint, nunca por lista de chaves"
key-files:
  created:
    - 04-experimentos/treinamento/inferencia.py
    - 04-experimentos/testes/test_inferencia.py
  modified: []
decisions:
  - "Probabilidade float32 gravada APENAS no split `validacao` — decisão da pesquisadora no checkpoint; o que protege o teste congelado é o arquivo não existir"
  - "`fixar_determinismo` mora em `inferencia.py` e não em `sementes.py`: a D-42 vale só na inferência, a D-15 quer o oposto no treino"
  - "Não existe `--limiar` na CLI: o limiar é artefato da execução (D-44), e aceitá-lo permitiria garimpo silencioso"
  - "`janela` e `preprocessamento` comparados por BLOCO INTEIRO contra o checkpoint; uma lista enumerada de chaves envelheceria em silêncio"
  - "`flags_torch_restaurados` pendurada em `treino_minimo`, não em cada teste: proteção por construção contra o vazamento do determinismo estrito"
metrics:
  duration: ~65min
  completed: 2026-11-13
---

# Phase 03 Plan 06: Inferência determinística — Summary

O critério 3 do ROADMAP fechado e **provado**, não declarado: duas execuções do script
`inferencia.py` sobre a mesma entrada produzem `.npy` byte a byte idênticos, em CPU e na RTX 2060,
e um checkpoint sem limiar calibrado é recusado em vez de inferido com um 0,5 implícito.

## O que foi feito

| Tarefa | O quê | Commits |
|---|---|---|
| 1 | Checkpoint humano: formato das máscaras preditas | aprovado com mudança (ver abaixo) |
| 2 | `inferencia.py` determinístico | `45921bd` (RED) → `3cee2a6` (GREEN) |
| 3 | Prova de determinismo por subprocesso (CPU + CUDA) | `5c516ba` |
| — | Contenção do vazamento de estado global | `165e6c7` |

## A decisão do checkpoint, e por que ela não é detalhe de implementação

O plano propunha **só máscara binária**. A pesquisadora aprovou com uma mudança, que vale
registrar inteira porque é decisão de protocolo:

- **Máscara binária** `uint8` em {0,1} para **todos** os splits, em
  `<destino>/predicoes/<split>/mascara/<grupo>/<id>.npy`.
- **Mapa de probabilidade** `float32` **apenas** para `validacao`, em
  `.../probabilidade/<grupo>/<id>.npy`. **Nunca** para o teste.

O argumento das duas pontas: a probabilidade **na validação** é o que permite produzir curva ROC/PR
e discutir a escolha do limiar sem reinferir — pedido comum de revisor. A probabilidade **do
teste** é exatamente o artefato que torna fácil, meses depois, "experimentar outro limiar no
teste": o garimpo que o congelamento da partição (D-22, commit `6c8aa4b`) existe para impedir.
**O que protege o teste é o arquivo não existir, não a disciplina de quem o leria.**

A assimetria é garantida **por construção**, não por convenção, em três camadas:

1. `carregar_split` recusa `"teste"` inteiro (D-22) — `test_split_teste_e_inatingivel`.
2. A autorização de gravar float32 mora numa função única, `deve_gravar_probabilidade`, com
   comparação **exata** contra `SPLIT_COM_PROBABILIDADE` — sem `strip` nem `lower`, porque
   normalizar a entrada é como `"Teste "` passaria a valer `"teste"`. Parametrizado sobre
   `treino`, `teste`, `externo` e `"validacao "` (com espaço).
3. A prova está **no disco**, não na função: rodar a CLI sobre `treino` e exigir que todo `.npy`
   do destino inteiro seja `uint8` e que a pasta `probabilidade/` não exista
   (`test_nenhum_float32_vai_ao_disco_fora_da_validacao`).

`predicoes.csv` carrega `caminho_probabilidade` **sempre**, vazia quando não há: um CSV que mudasse
de forma entre splits obrigaria a Phase 5 a sniffar o cabeçalho. `predicoes.json` carrega
`probabilidade_gravada`, para a Phase 5 não precisar adivinhar pelo disco.

## A chamada sem sintoma desta vez: a ordem do `CUBLAS_WORKSPACE_CONFIG`

O cuBLAS lê essa variável na **inicialização da biblioteca**. Defini-la depois do `import torch`
não produz erro, não produz aviso e não muda shape nenhum — produz um processo que *declara*
determinismo e não o tem. Por isso ela é a primeira linha executável do módulo, e o teste a verifica
**pela árvore sintática**, não por busca de texto: a própria docstring fala de `import torch`, e um
teste textual acusaria a ordem errada (foi o que aconteceu na primeira versão do teste).
`test_modulo_define_cublas_antes_de_importar_torch` exige que só `from __future__` e `import os`
precedam a atribuição, e que ela venha antes de qualquer import de torch.

Um valor herdado do ambiente com outro conteúdo é `RuntimeError`, **não** sobrescrita: o valor já
foi lido, então corrigi-lo naquele ponto seria a pior das três saídas possíveis.

## O que o teste de CPU prova, e o que não prova

Está escrito na docstring do módulo de teste, não deixado implícito. A CPU é determinística por
padrão: as duas execuções coincidiriam **mesmo com `fixar_determinismo()` vazia**, então o teste de
CPU, sozinho, é parcialmente tautológico quanto ao determinismo. Ele vale por outros dois motivos —
prova o ponto de entrada fim a fim (carregamento do checkpoint, ordem do DataLoader, binarização,
escrita dos `.npy` e dos dois índices) e roda em qualquer máquina. A prova do determinismo **em si**
são `test_inferencia_identica_byte_a_byte_cuda` (que passou na RTX 2060) mais o controle negativo
`test_fixar_determinismo_liga_os_flags`.

Os testes chamam o **subprocesso** e não a função porque `CUBLAS_WORKSPACE_CONFIG` precisa estar no
ambiente antes do `import torch`, e no pytest o torch já foi importado na coleta. O ganho adicional
é que `sys.executable inferencia.py` prova o ponto de entrada que a Phase 5 vai usar.

## Decisões que mudam o número, e por isso ficaram escritas

- **Não existe `--limiar`.** A D-44 diz que o limiar é artefato da execução, calibrado na validação
  e congelado antes do teste. Aceitá-lo na linha de comando permitiria garimpar um número melhor
  sem que nada registrasse a tentativa. `test_cli_nao_aceita_limiar` lê a fonte.
- **`limiar is None` é erro, nunca default.** `ultimo.pth` grava `None` para sempre (03-05), e esse
  é o estado de um treino interrompido antes da calibração. O teste usa o `ultimo.pth` **real** —
  não um checkpoint fabricado à mão — e exige `ValueError` citando o caminho e mandando concluir a
  calibração.
- **`janela` e `preprocessamento` comparados por bloco inteiro.** Além das janelas, divergem em
  silêncio `lado_alvo`, `hu_minimo`/`hu_maximo` e `limiar_diferenca`, todas mudando o conteúdo do
  cache. `versao_cache` sozinha não basta: é nome de pasta, não prova de conteúdo. O bloco inteiro
  resiste a uma chave nova; uma lista enumerada envelheceria em silêncio, que é o defeito que ela
  deveria pegar. `caminho_exclusoes` e `caminho_split_interno` ficam **fora** da comparação — não
  mudam o pré-processamento — e `caminho_split_interno` vai gravado em `predicoes.json`, porque
  muda **quais** imagens foram inferidas.
- **`fixar_determinismo` mora aqui, não em `sementes.py`.** `fixar_sementes` define
  deliberadamente o oposto dos dois flags de cuDNN por causa da D-15 (o autotuner vale mais que a
  reprodutibilidade bit a bit de uma época intermediária). Mover a função ligaria determinismo
  estrito no treino.
- **Associação predição↔registro é posicional**, e só é correta porque `shuffle=False`. Há guarda
  explícita: se o DataLoader devolver contagem diferente de `len(registros)`, é `RuntimeError`.

## Limite de escopo declarado

SEG-04 fala em "conjuntos de validação **e teste**". Esta fase entrega **validação e treino**; as
máscaras do teste congelado são da **Phase 5**, pelo ponto de entrada separado `avaliacao/`, por
D-22. Não é lacuna do plano — é a separação que protege o teste. O orquestrador deve levar isso em
conta ao fechar SEG-04 no fim da fase.

## Verificação

- `uv run pytest -k inferencia`: 20 passam (Tarefa 2).
- `uv run pytest -k byte_a_byte`: 2 passam — CPU **e CUDA**, a versão CUDA executada de fato na
  RTX 2060 (não pulada).
- `uv run python 04-experimentos/treinamento/inferencia.py --help`: expõe `--checkpoint`,
  `--config`, `--split`, `--destino`, `--device`, `--forcar`, `--set`. Nenhum `--limiar`.
- `uv run pytest` (suíte completa, com GPU): **305 passam**, 0 falhas (eram 283 após o 03-05).

## Desvios do plano

**1. [Aprovado no checkpoint] Mapa de probabilidade na validação**

- **Previsto no plano:** só máscara binária, sem mapa de probabilidade, em todos os splits.
- **Decidido pela pesquisadora:** probabilidade `float32` **também**, mas exclusivamente no split
  `validacao`, com a assimetria garantida por construção e coberta por teste de disco.
- **Impacto:** `COLUNAS_PREDICOES` ganhou `caminho_probabilidade`; `predicoes.json` ganhou
  `probabilidade_gravada`; nasceram `SUBPASTA_PROBABILIDADE` e `deve_gravar_probabilidade`.
- **Commit:** `3cee2a6`.

**2. [Rule 1 — defeito no próprio teste] A ordem do `CUBLAS_WORKSPACE_CONFIG` lida como texto**

- **Encontrado em:** Tarefa 2, no primeiro GREEN.
- **Questão:** `test_modulo_define_cublas_antes_de_importar_torch` comparava posições de string na
  fonte. A docstring do módulo menciona `import torch`, então o teste falhava num código correto.
- **Resolução:** reescrito sobre `ast`, exigindo que a atribuição seja o terceiro nó do corpo
  (depois de `__future__` e `import os`) e preceda todo import de torch. O teste ficou **mais**
  exigente, não menos. Commit `3cee2a6`.

**3. [Rule 1 — vazamento de estado global] Determinismo estrito contaminando a sessão do pytest**

- **Encontrado em:** depois da Tarefa 3, na suíte completa. Dois testes de outros módulos
  quebraram: `test_sementes.py::test_benchmark_ligado_e_determinismo_estrito_desligado` — que
  afirma literalmente a D-15 — e `test_metricas.py::test_dice_amp_igual_a_fp32_para_lesao_minima`.
- **Questão:** é exatamente o W8 que o plano antecipou. Meus testes da Tarefa 2 chamavam
  `inferencia.principal` **in-process**, e `principal` chama `fixar_determinismo()`, que liga
  `use_deterministic_algorithms(True)` para o processo inteiro. O plano manda não fazer isso sem a
  fixture `flags_torch_restaurados`; eu a usei só no controle negativo.
- **Resolução:** a fixture passou a ser dependência de `treino_minimo`, por onde **todo** teste
  in-process já passa. Proteção por construção, e não por lembrança — pendurá-la em cada teste
  deixaria o próximo reintroduzir o vazamento por esquecimento. O porquê está escrito na docstring
  da fixture, nomeando os dois testes que quebraram. Commit `165e6c7`.
- **Observação que vale guardar:** o par de testes que quebrou é um detector involuntário de
  vazamento de determinismo. Vale não "consertá-los" no futuro tornando-os tolerantes.

Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`).

## Requisitos

`requirements.mark-complete` **não** foi executado para SEG-04 (nem SEG-01/SEG-02), conforme
instrução do orquestrador: quem as marca é ele, no fecho da fase. Ver o limite de escopo acima
antes de marcar SEG-04.

## Known Stubs

Nenhum. Nenhum caminho de código devolve valor vazio, placeholder ou "não implementado nesta fase".

## Threat Flags

Nenhuma superfície nova. As quatro ameaças do registro do plano estão endereçadas:

| Ameaça | Estado | Evidência |
|---|---|---|
| T-03-14 (`torch.load` de checkpoint não confiável) | mitigada | `weights_only=True` sempre; `test_carregar_checkpoint_usa_weights_only` exige que `weights_only=False` não apareça na fonte |
| T-03-15 (predições de duas execuções misturadas) | mitigada | `exigir_predicoes_ausentes` no molde de `exigir_cache_ausente`; `test_segunda_execucao_sem_forcar_falha` |
| T-03-16 (inferência sobre o teste congelado) | mitigada | `carregar_split` recusa `"teste"` (D-22) **e** nenhum float32 sai fora da validação — dois testes |
| T-03-17 (máscara sem proveniência) | mitigada | `predicoes.json` com as 11 chaves; `test_predicoes_json_registra_a_proveniencia` |

## TDD Gate Compliance

- **Tarefa 2:** ciclo respeitado, RED observado — `ImportError: cannot import name 'inferencia'`
  (`45921bd`), seguido de GREEN (`3cee2a6`).
- **Tarefa 3:** os testes passaram na primeira execução, **sem** fase RED. Isso é esperado e não é
  violação: a Tarefa 3 é, por desenho do plano, prova adicional sobre o ponto de entrada que a
  Tarefa 2 já entregou — ela não acrescenta comportamento. O que impede os testes de serem
  tautológicos é o controle negativo `test_fixar_determinismo_liga_os_flags`, que falharia com
  `fixar_determinismo` vazia, e a versão CUDA.
- Sem fase REFACTOR. O commit `165e6c7` é `fix`, não refactor: corrige um defeito real da suíte.

## Self-Check: PASSED

- `04-experimentos/treinamento/inferencia.py` — FOUND (555 linhas; `fixar_determinismo`,
  `deve_gravar_probabilidade`, `carregar_checkpoint`, `exigir_configuracao_compativel`,
  `exigir_predicoes_ausentes`, `inferir`, `construir_parser`, `principal`)
- `04-experimentos/testes/test_inferencia.py` — FOUND (551 linhas, 20 testes)
- Commits `45921bd`, `3cee2a6`, `5c516ba`, `165e6c7` — FOUND
- Nenhum `.pth` commitado; nenhuma deleção de arquivo rastreado no intervalo `9f33a81..HEAD`
