---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 02
subsystem: configuracao-do-experimento
tags: [yaml, claim-2024, schema-tipado, d-47, d-32, d-36, d-39]
requires: []
provides:
  - "YAML citável corrigido (`canais_entrada: 2`, sem caminho inexistente)"
  - "fonte única do caminho do split: `preprocessamento.caminho_split_interno`"
  - "dataclasses `ConfiguracaoAugmentacao`, `ConfiguracaoAgendador`, `ConfiguracaoGradeLimiares`"
  - "`ConfiguracaoTreino.device`, `.proporcao_negativas`, `.limiar_validacao`"
  - "`ConfiguracaoModelo.canais_por_nivel` (declarativa)"
affects: [03-03, 03-04, 03-05, 03-06, 03-07]
tech-stack:
  added: []
  patterns:
    - "chave declarativa = espelho validado de constante de módulo"
    - "validação de relação entre campos no bloco que vê os dois valores"
key-files:
  created: []
  modified:
    - 04-experimentos/configuracoes/unet-base.yaml
    - 04-experimentos/treinamento/configuracao.py
    - 04-experimentos/testes/test_configuracao.py
decisions:
  - "`limiar_parada` renomeado para `limiar_validacao` (decisão da usuária no checkpoint): quando um nome precisa de aviso em caixa alta dizendo o que ele NÃO é, o nome está errado"
  - "D-39 com `p_rotacao` e `p_escala` separadas em vez de `p_afim` única; a composição segue numa única matriz afim, com uma única interpolação (D-27)"
  - "`ConfiguracaoModelo.__post_init__` valida `canais_entrada > 0` e não trava em 2: travar impediria o estudo de sensibilidade com uma janela só"
  - "A relação `agendador.paciencia < paciencia_parada` é validada em `ConfiguracaoTreino`, único ponto em que os dois valores são visíveis"
metrics:
  duration: ~20min
  completed: 2026-11-13
---

# Phase 03 Plan 02: Correção do YAML citável e schema tipado — Summary

O artefato citável do artigo deixou de apontar para dois arquivos que nunca existiram e de
declarar um canal de entrada contra as duas janelas do protocolo; os hiperparâmetros da
D-36/D-38/D-39 e do agendador passam a ser citáveis, com schema tipado que valida cada um
citando o valor recebido.

## O que foi feito

| Tarefa | O quê | Commit |
|---|---|---|
| 1 | Checkpoint `human-verify` — nomes das chaves aprovados pela usuária, com uma troca | — |
| 2 (RED) | 7 testes novos + 13 casos parametrizados de contrato do YAML | `e22b9f9` |
| 2 (GREEN) | YAML corrigido + schema tipado dos blocos novos | `286997f` |

### Resultado do checkpoint

A usuária aprovou a proposta com **uma troca de nome**: `limiar_parada` → **`limiar_validacao`**.
O motivo registrado é bom e vale guardar: o nome antigo sugeria "critério de parada" e exigiu um
comentário em caixa alta avisando que não era o limiar de inferência — *quando um nome precisa de
aviso em caixa alta, o nome está errado*, e este YAML vira citação do artigo. O comentário
permaneceu, mas agora como esclarecimento (participa da escolha do checkpoint; o limiar de
inferência é calibrado sobre `grade_limiares`), não como correção do nome.

Na granularidade da D-39, a usuária confirmou **separar** `p_rotacao` e `p_escala`, com a
exigência explícita de que a composição continue numa única matriz afim e uma única interpolação —
registrada na docstring de `ConfiguracaoAugmentacao` em voz alta, para que os planos 03-03/03-05
não a implementem como duas reamostragens encadeadas.

### As três mudanças de conteúdo

**(a) D-47 — fonte única do split.** `dados.split_treino` e `dados.split_validacao` apontavam para
`02-dados/splits/treino.csv` e `validacao.csv`; a pasta contém apenas `estratos.json`,
`exclusoes.csv`, `split_externo.csv` e `split_interno.csv`. O split real é um arquivo único com o
rótulo numa coluna, já declarado em `preprocessamento.caminho_split_interno`. `ConfiguracaoDados`
ficou com um campo só, `raiz_dataset`.

A **garantia estrutural contra o teste mudou de lugar**, e isso está escrito em voz alta tanto na
docstring do módulo quanto na de `ConfiguracaoDados`: era a ausência da chave `split_teste` ao
lado das duas chaves de split; agora é a guarda de `carregar_split` (D-22), verificada por teste.
É mais forte, não mais fraca — a versão anterior dependia de alguém não acrescentar uma chave,
esta depende de código executado com falha observável. O lado declarativo continua testado
(`--set dados.split_teste=...` é erro de chave inexistente).

**(b) D-32** — `canais_entrada: 2` (uma janela por canal, D-28) e `canais_por_nivel:
[32, 64, 128, 256, 512]` como chave declarativa, com o mesmo aviso em caixa alta das três de
`preprocessamento`.

**(c) D-36/D-38/D-39 + agendador** — `treino:` ganhou `device`, `proporcao_negativas`,
`limiar_validacao`, e os blocos `augmentacao`, `agendador` e `grade_limiares` (declarativa).
Todos os campos novos nascem **com default**, pelo mesmo motivo já escrito para
`ConfiguracaoExperimento.preprocessamento`: as configurações montadas por dicionário nos testes
existentes não podem deixar de ser válidas porque o schema cresceu.

### Detalhes de implementação que valem registro

- `canais_por_nivel` é declarada `tuple[int, ...]` e normalizada de lista para tupla em
  `__post_init__` via `object.__setattr__` — o YAML entrega lista, e a configuração é imutável
  por contrato.
- `ConfiguracaoModelo` valida `canais_entrada > 0`, **não** `== 2`. Travar em 2 impediria um
  estudo de sensibilidade com uma janela só, que é experimento legítimo; o espelho com o
  protocolo é responsabilidade do teste.
- A relação `agendador.paciencia < paciencia_parada` é validada em `ConfiguracaoTreino`, e não em
  `ConfiguracaoAgendador`, porque é o único ponto em que os dois valores são visíveis ao mesmo
  tempo. A mensagem cita **os dois** valores, já que o erro é da relação.
- A validação de `versao_cache` contra separador de caminho e `..` (T-03-02) foi preservada
  intacta — nenhuma edição tocou o bloco `preprocessamento`.

## Verificação

- `uv run pytest 04-experimentos/testes/test_configuracao.py -q`: **39 passam** (eram 19).
- `uv run pytest -q` (suíte completa): **207 passam**, 0 falhas (eram 189 após o 03-01).
- `uv run python 04-experimentos/treinamento/execucao.py --config .../unet-base.yaml --set treino.epocas=1`:
  carrega o YAML corrigido, fixa a semente 42 e prepara o diretório de execução.

Novo teste de regressão do defeito que a D-47 corrigiu: `test_yaml_nao_declara_caminho_inexistente`
varre o YAML e falha se qualquer chave `caminho*` apontar para algo que não existe no repositório.
A chave antiga ficou dois planos no arquivo sem que código nenhum a lesse — ou seja, sem que nada
acusasse; agora acusa.

## Desvios do plano

Nenhum. A única alteração em relação ao texto do plano é a troca de nome `limiar_parada` →
`limiar_validacao`, que veio da própria usuária no checkpoint — é o resultado do checkpoint, não
um desvio.

Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`).

## Lacuna deixada de propósito (ordenação)

Os **dois testes de espelho declarativo** não foram escritos aqui:

- `modelo.canais_por_nivel` ↔ `modelo.CANAIS_POR_NIVEL`
- `treino.grade_limiares` ↔ `metricas.GRADE_LIMIARES_PADRAO`

Ambos dependem de módulos que nascem nos planos 03-03/03-04. Escrevê-los agora com
`pytest.importorskip` esconderia a lacuna atrás de um teste que passa sem verificar nada. O **plano
03-04 já os reivindica** e é onde devem entrar. Até lá, as duas chaves são declarativas **sem
espelho validado** — a situação que a docstring de `ConfiguracaoPreprocessamento` descreve como a
que o teste de espelho existe para evitar. É uma dívida com prazo, não um descuido.

## Requisitos

`requirements.mark-complete` **não** foi executado para SEG-01/SEG-02, conforme instrução do
orquestrador: essas IDs aparecem no frontmatter de todos os planos da fase, mas só são satisfeitas
no fecho dela.

## Known Stubs

Nenhum. Nenhum valor vazio ou placeholder foi introduzido.

## Threat Flags

Nenhuma superfície nova. T-03-02 (`--set` compondo caminho de diretório) segue mitigada pela
validação intacta de `versao_cache`; T-03-03 (configuração expor o split de teste) segue mitigada,
e a mitigação ficou mais forte — passou de ausência de chave para guarda executada e testada.

## TDD Gate Compliance

Ciclo respeitado nesta ordem: `test(03-02)` `e22b9f9` com RED observado
(`ImportError: cannot import name 'ConfiguracaoAgendador'` na coleta) → `feat(03-02)` `286997f`
verde. Sem fase REFACTOR: não houve limpeza a fazer depois do GREEN.

## Self-Check: PASSED

- `04-experimentos/configuracoes/unet-base.yaml` — FOUND (`canais_entrada: 2`, `limiar_validacao: 0.5`)
- `04-experimentos/treinamento/configuracao.py` — FOUND (`class ConfiguracaoAugmentacao`)
- `04-experimentos/testes/test_configuracao.py` — FOUND (`test_config_split_tem_fonte_unica`)
- `02-dados/splits/split_interno.csv` — FOUND (alvo da fonte única)
- Commits `e22b9f9`, `286997f` — FOUND
