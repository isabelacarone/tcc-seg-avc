---
phase: 01-funda-o-e-reprodutibilidade
plan: 02
subsystem: infra-de-experimentos
tags: [reprodutibilidade, yaml, sementes, proveniencia, claim-2024, logging-local]
status: complete
requires:
  - "01-01: guarda_ambiente.sh, TCC_RAIZ_SAIDA, ambiente uv --frozen, pythonpath pytest, pacote treinamento rastreado"
provides:
  - "SEMENTE_PROTOCOLO=42 com fonte unica (treinamento/sementes.py)"
  - "par worker_init_fn + generator para DataLoader reproduzivel com num_workers > 0"
  - "ConfiguracaoExperimento: schema YAML completo, validado, com overrides tipados"
  - "unet-base.yaml como configuracao de referencia citavel (CLAIM item 25)"
  - "coleta de proveniencia por git status --porcelain + importlib.metadata + torch"
  - "criar_execucao: os quatro artefatos de D-13 por execucao"
  - "registrar_metricas_da_epoca: CSV + JSONL locais, sem servico remoto"
  - "CLI 04-experimentos/treinamento/execucao.py com --config/--set/--exigir-arvore-limpa"
affects:
  - "01-ambiente/AMBIENTE.md"
  - "04-experimentos/testes/conftest.py"
tech-stack:
  added:
    - "pyyaml 6.0.3 (safe_load; ja pinado em 01-01, agora efetivamente usado)"
  patterns:
    - "parametro `repositorio` em toda leitura de git, para que teste nunca leia o repositorio real"
    - "conversao de override pelo tipo declarado no campo da dataclass, via get_type_hints"
    - "heuristica de pasta sincronizada avaliada ANTES de criar diretorio"
    - "asserção de comportamento (sys.modules, flags do cudnn, YAMLError) em vez de grep de texto"
key-files:
  created:
    - "04-experimentos/treinamento/sementes.py"
    - "04-experimentos/treinamento/configuracao.py"
    - "04-experimentos/treinamento/proveniencia.py"
    - "04-experimentos/treinamento/registro.py"
    - "04-experimentos/treinamento/execucao.py"
    - "04-experimentos/configuracoes/unet-base.yaml"
    - "04-experimentos/testes/test_sementes.py"
    - "04-experimentos/testes/test_configuracao.py"
    - "04-experimentos/testes/test_proveniencia.py"
    - "04-experimentos/testes/test_registro.py"
  modified:
    - "04-experimentos/testes/conftest.py"
    - "01-ambiente/AMBIENTE.md"
decisions:
  - "chave YAML de topo e `nome_experimento`, nao `experimento` do RESEARCH.md: o nome aparece em nome de diretorio de execucao e precisa dizer o que e"
  - "`saida.raiz: null` no YAML de referencia: o artefato citavel declara a chave e delega o valor, que e especifico da maquina, a TCC_RAIZ_SAIDA"
  - "metricas gravadas em CSV **e** JSONL: o CSV e a tabela do artigo com cabecalho estavel, o JSONL aceita campos extras da Phase 3 sem renegociar o cabecalho"
  - "`distribuicoes_instaladas()` gravado ao lado de `versoes_pacotes()`: o item 23 do CLAIM pede o stack completo, inclusive transitivas"
metrics:
  duration: "~40 min"
  completed: 2026-11-11
  tasks_completed: "4 de 4"
  tests: "42 passando (30 novos neste plano)"
---

# Phase 01 Plano 02: Infraestrutura de Experimentos Summary

Pacote `treinamento` passa a oferecer semente 42 de fonte única, YAML de experimento
validado com overrides tipados, e um `criar_execucao` que grava por execução a configuração
efetiva, o commit git com estado da árvore, o ambiente com GPU detectada e o arquivo de
métricas — os artefatos que atendem aos itens 23, 25 e 42 do CLAIM 2024.

## O que foi entregue

| Task | Entrega | Commit |
|---|---|---|
| 1 | `sementes.py` com `SEMENTE_PROTOCOLO`, `fixar_sementes` e `semear_worker`; determinismo da D-15 provado por comportamento | `b09db37` |
| 2 | `unet-base.yaml` com schema completo e `configuracao.py` com `safe_load`, overrides tipados e precedência da raiz de saída | `3e37223` |
| 3 | `proveniencia.py` (commit, `--porcelain`, versões, ambiente/GPU) e a fixture `repositorio_git` no `conftest.py` | `869b787` |
| 4 | `registro.py` com os quatro artefatos de D-13, `execucao.py` com a CLI real, e `AMBIENTE.md` atualizado | `cb8e875` |

## Decisões e descobertas

**A precedência da raiz de saída caiu naturalmente em dois passos, não em quatro.** Como
`--set` é aplicado ao dicionário **antes** da construção da dataclass, `config.saida.raiz`
já carrega o resultado de `--set > YAML`. `resolver_raiz_saida` só precisa então consultar
`TCC_RAIZ_SAIDA` e, na ausência das três fontes, erguer o erro explicativo. O teste
`test_precedencia_da_raiz_de_saida` exercita os três níveis em sequência sobre o YAML real.

**A heurística do OneDrive roda antes do `mkdir`, e isso é parte do contrato.** O esqueleto
do RESEARCH.md criava o diretório e só depois checava o caminho — o que significaria ter
criado uma pasta de experimento dentro do sync antes de recusá-la. `test_raiz_saida_dentro_do_onedrive_falha`
asserta `not caminho.exists()` justamente para travar essa ordem.

**Override tipado pelo campo, não pelo YAML.** `aplicar_overrides` resolve o caminho pontuado
contra a árvore de dataclasses com `get_type_hints`, de modo que `treino.usar_amp=false`
chega como `bool` e `treino.batch_size=2` como `int`, e `treino.peso_hemorragia=null` como
`None` (o campo é `float | None`). Uma parte do caminho que não corresponda a campo declarado
levanta erro listando as chaves válidas daquele nível — um typo em `--set` nunca cria
parâmetro novo. É também a defesa estrutural do teste congelado:
`--set dados.split_teste=qualquer.csv` **falha**, porque a chave não existe no schema.

**O parâmetro `repositorio` resolveu um teste que seria não-determinístico.** `commit_git` e
`estado_da_arvore` recebem o diretório do repositório, e todo teste de árvore suja aponta
para a fixture `repositorio_git` (um `git init` em `tmp_path` com `user.email`/`user.name`
locais e `commit.gpgsign=false`). Rodar a suíte com o repositório real sujo ou limpo não
altera nenhum resultado — e a suíte foi, de fato, rodada nos dois estados durante a execução
deste plano.

**`test_arvore_suja_detectada` usa arquivo apenas não rastreado**, sem `git add`. É o caso
exato que `git describe --dirty` ignoraria, e portanto a prova comportamental de que
`git status --porcelain` está em uso, em vez de um grep no fonte.

**A CLI foi exercitada de verdade, não apenas pelo parser.** Uma execução real produziu:

```
C:\tcc-runs\unet-base-20261111-110519\
  configuracao_efetiva.yaml   batch_size: 2 (override aplicado), semente_aplicada: 42
  proveniencia_git.json       commit 869b787, branch master, arvore_suja: true + aviso
  ambiente.json               "NVIDIA GeForce RTX 2060", cuda_disponivel: true
  metricas.csv                epoca,perda_treino,perda_validacao,dice_validacao
```

O aviso de árvore suja apareceu no console e no artefato, e a execução concluiu — exatamente
o comportamento padrão que a D-13 pede.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Bloqueio] Import de um módulo de apoio inexistente em `test_registro.py`**

- **Found during:** Task 4, ao escrever o arquivo de teste
- **Issue:** o arquivo foi escrito com `from treinamento.testes_apoio import YAML_REFERENCIA`,
  módulo que não existe no pacote. A suíte inteira falharia na coleta.
- **Fix:** `YAML_REFERENCIA` passou a ser derivado localmente de
  `Path(__file__).resolve().parents[1]`, igual ao que `test_configuracao.py` já fazia.
- **Files modified:** `04-experimentos/testes/test_registro.py`
- **Commit:** `cb8e875`

### Escolhas de nomenclatura divergentes do RESEARCH.md (registradas, não desvios de comportamento)

| RESEARCH.md § Pattern 2 | Implementado | Por que |
|---|---|---|
| `experimento: unet-base` | `nome_experimento: unet-base` | o valor compõe o nome do diretório de execução; o plano cita `nome_experimento` na `<action>` da Task 2 |
| `saida.raiz: C:/tcc-runs` | `saida.raiz: null` | o YAML é commitado e citável, e um caminho absoluto de máquina dentro dele forçaria commit a cada troca de máquina — a chave fica declarada e o valor delegado a `TCC_RAIZ_SAIDA` |
| `janela.parenquima: {centro: 40, largura: 80}` | mesmo conteúdo em forma de bloco | legibilidade do diff do git; os valores são idênticos |

Chaves acrescentadas ao schema além da lista do RESEARCH.md, por exigência explícita da
`<action>` da Task 2: `treino.paciencia_parada` e `treino.otimizador`.

### Nomes de teste acrescentados além do `<behavior>`

Os nomes exigidos pelo plano estão todos presentes (verificado em `--collect-only`). Foram
acrescentados seis testes: `test_semear_worker_propaga_para_numpy_e_random`,
`test_diretorio_de_execucao_recusa_escapar_da_raiz`, `test_commit_git_traz_commit_e_branch`,
`test_serializacao_mantem_acentos_legiveis`, `test_ambiente_execucao_funciona_sem_gpu`,
`test_registro_nao_importa_servico_remoto` e `test_configuracao_de_referencia_segue_carregavel`.
Os dois últimos cobrem critérios de aceitação que o plano enunciava como comandos de shell —
transformá-los em teste os torna permanentes em vez de verificados uma única vez.

## TDD Gate Compliance

As quatro tarefas estão marcadas `tdd="true"`, mas a ordenação dentro de cada `<action>`
coloca a criação do módulo antes do arquivo de teste. Não houve, portanto, ciclo
RED→GREEN por feature: módulo e teste foram escritos na mesma tarefa e commitados juntos num
`feat(...)`, sem commit `test(...)` separado. Isso é consequência direta da forma do plano,
não desvio de execução — mesma situação registrada no SUMMARY de 01-01.

Houve um RED genuíno: a primeira coleta de `test_registro.py` falhou pelo import inexistente
descrito no desvio 1, antes de qualquer asserção rodar.

## Verificação executada

```
uv run pytest -q                                              42 passed
  test_sementes.py                                            6 passed
  test_configuracao.py                                        9 passed
  test_proveniencia.py                                        7 passed
  test_registro.py                                            8 passed
  test_integridade.py + test_perdas.py (de 01-01)             12 passed, intactos
grep -r -l '^SEMENTE_PROTOCOLO\s*=' --include='*.py' 04-experimentos | wc -l    1
grep -F -c 'batch_size' unet-base.yaml                        2
grep -F -c 'usar_amp'   unet-base.yaml                        2
grep -F -c 'split_teste' unet-base.yaml                       0
grep -c -E '^SEMENTE_PROTOCOLO\s*=' configuracao.py           0
grep -c 'from treinamento.sementes import' configuracao.py    1
uv run python -c "... from treinamento.configuracao import ConfiguracaoExperimento"   ok
uv run python -c "... versoes_pacotes(['pacote-que-nao-existe'])"   {'pacote-que-nao-existe': None}
uv run python .../execucao.py --help | grep -F -- '--exigir-arvore-limpa'    presente
uv run python .../execucao.py --help | grep -F -- '--set'                    presente
uv run python -c "... import treinamento.registro; tensorboard/wandb not in sys.modules"   ok
execucao.py --config unet-base.yaml --set treino.batch_size=2                 4 artefatos gravados
  ambiente.json -> "NVIDIA GeForce RTX 2060", cuda_disponivel: true
  metricas.csv  -> cabecalho sem \r
grep -c -F -- '--exigir-arvore-limpa' 01-ambiente/AMBIENTE.md                 2
grep -c -F 'CLAIM' 01-ambiente/AMBIENTE.md                                    4
--collect-only: os 6 nomes de <behavior> da Task 4 presentes                  confirmado
git diff --diff-filter=D HEAD~1 HEAD                                          nenhuma delecao
```

## Known Stubs

**`execucao.py` não treina nada** — e isso é intencional e declarado pelo plano: "o laço de
treino em si **não** pertence a esta fase — Phase 3 o preenche; aqui o ponto de entrada
apenas prepara e registra a execução". O script imprime explicitamente
`"laço de treino não implementado nesta fase (Phase 3)"` em vez de simular progresso.

**Chaves órfãs no YAML por uma fase** — `janela`, `modelo`, `treino.epocas`,
`treino.taxa_aprendizado`, `treino.otimizador`, `treino.n_workers`,
`treino.paciencia_parada`, `treino.peso_hemorragia`, `dados.*` são validadas mas ainda não
lidas por nenhum laço. Decisão já tomada pelo orquestrador do plano: construir o schema
completo agora, porque mudá-lo depois invalidaria um YAML já versionado e citado. Phases 2 e
3 passam a lê-las.

## Threat Flags

Nenhuma superfície nova fora do `<threat_model>` do plano. As dez mitigações previstas estão
implementadas e provadas por comportamento:

| Threat | Prova |
|---|---|
| T-01-10 (YAML inseguro) | `test_yaml_nao_instancia_objetos` rejeita `!!python/object/apply:os.system` |
| T-01-11 (path traversal) | `test_diretorio_de_execucao_fica_dentro_da_raiz` e `test_raiz_saida_dentro_do_onedrive_falha` |
| T-01-12 (resultado de código não commitado) | `test_arvore_suja_detectada` com arquivo só não rastreado + os dois lados da flag |
| T-01-13 (override com typo) | `test_override_de_chave_inexistente_falha`, incluindo `dados.split_teste` |
| T-01-14 (metadados para terceiros) | `test_registro_nao_importa_servico_remoto` sobre `sys.modules` |
| T-01-15 (default silencioso de raiz) | `test_raiz_saida_ausente_falha` |
| T-01-16 (semente em dois lugares) | `test_semente_protocolo_tem_fonte_unica` + contagem escopada a `*.py` |
| T-01-17 (num_workers irreproduzível) | `semear_worker` entregue e coberto por `test_semear_worker_propaga_para_numpy_e_random` |
| T-01-18 (credencial) | aceito; nenhuma credencial introduzida, YAML só com hiperparâmetros e caminhos |
| T-01-SC (instalação de pacote) | nenhuma dependência nova; `pyproject.toml` e `uv.lock` intocados |

## Próximo plano

A fase 01 tem dois planos e ambos foram executados. Pendências que atravessam para fora
deste plano:

1. **Checkpoint humano da Task 5 do plano 01-01** continua aberto: confirmar visualmente que
   `C:\tcc-venv` e `C:\tcc-runs` não constam na lista de pastas sincronizadas do OneDrive. A
   rejeição por substring é heurística, não prova.
2. **Item 43 do CLAIM 2024** (depósito público do código) diferido para a Phase 5, agora
   registrado em `01-ambiente/AMBIENTE.md`.
3. **Phase 2** consome daqui o `ConfiguracaoExperimento` já validado e pode ler
   `dados.*` e `janela.*` sem alterar o schema.

## Self-Check: PASSED

Os 10 arquivos criados e os 2 modificados existem em disco; os 4 commits de tarefa
(`b09db37`, `3e37223`, `869b787`, `cb8e875`) existem no git; a suíte de 42 testes está verde.
