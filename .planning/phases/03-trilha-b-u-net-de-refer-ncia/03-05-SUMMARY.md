---
phase: 03-trilha-b-u-net-de-refer-ncia
plan: 05
subsystem: laco-de-treino
tags: [treino, amp, parada-antecipada, checkpoint, calibracao, d-13, d-37, d-38, d-40, d-44, d-48]
requires: ["03-03", "03-04"]
provides:
  - "`treinar`, `avaliar`, `deve_parar`, `salvar_checkpoint`, `calibrar_e_gravar`"
  - "`ResultadoTreino`, `ARQUIVO_MELHOR`, `ARQUIVO_ULTIMO`, `ARQUIVO_CALIBRACAO`"
  - "`execucao.resolver_caminho_split` e a CLI treinando de verdade"
  - "`COLUNAS_METRICAS` com taxa de FP e os dois termos separados da perda"
affects: [03-06, 03-07, "Phase 5"]
tech-stack:
  added: []
  patterns:
    - "checkpoint serializado só com primitivos e tensores, via round-trip de JSON"
    - "limiar de parada declarado no YAML; limiar de inferência só existe depois da calibração"
    - "contagens da época lidas do lote efetivamente iterado, nunca de constante"
key-files:
  created:
    - 04-experimentos/treinamento/laco.py
    - 04-experimentos/testes/test_laco.py
  modified:
    - 04-experimentos/treinamento/registro.py
    - 04-experimentos/treinamento/execucao.py
    - 04-experimentos/testes/test_registro.py
decisions:
  - "`COLUNAS_METRICAS` estendida no módulo, não passada em `criar_execucao`: no call site, dois chamadores divergiriam em silêncio e dois experimentos teriam cabeçalhos diferentes"
  - "`avaliar` separa positivas de negativas pela máscara de REFERÊNCIA, e `treinar` só lhe entrega a validação filtrada por `indices_por_classe` — uma passada só, sem segundo DataLoader"
  - "A calibração recarrega `melhor.pth` em vez de reusar os pesos da última época: calibrar sobre pesos diferentes dos publicados daria um limiar nunca medido para o modelo do artigo"
  - "`ultimo.pth` grava `limiar=None` para sempre; só `melhor.pth` é regravado após a calibração — é o que faz um treino interrompido ser recusável pelo 03-06"
metrics:
  duration: ~50min
  completed: 2026-11-13
---

# Phase 03 Plan 05: Laço de treino, parada antecipada e calibração — Summary

O critério 2 do ROADMAP fechado: `execucao.py` treina de verdade, cada época vira linha de CSV e
de JSONL, a parada antecipada é provável sem treinar rede nenhuma, e o limiar de inferência sai
calibrado com a curva inteira gravada ao lado.

## O que foi feito

| Tarefa | O quê | Commits |
|---|---|---|
| 1 | `COLUNAS_METRICAS` com FP e os termos separados da perda | `d46fd64` (RED) → `85f15a3` (GREEN) |
| 2 | `laco.py` — época, AMP, parada antecipada, dois checkpoints | `e6abee8` (RED) → `d13eddd` (GREEN) |
| 3 | Calibração do limiar + encaixe em `execucao.py` | `07499d2` (RED) → `fec2d3e` (GREEN), `bbbdf12` |

## A chamada sem sintoma: `definir_epoca`

A D-37 é violada em silêncio por uma linha ausente — sem erro, sem aviso, sem mudança de shape, e
com um único sintoma: um número pior no artigo. Por isso ela não ficou coberta por leitura de
fonte, mas por um **espião**: `test_laco_chama_definir_epoca_em_toda_epoca` troca
`laco.AmostradorBalanceado` por uma subclasse que registra cada época recebida, treina 3 épocas no
cache sintético e exige 3 chamadas com 3 valores distintos. Remover a linha do laço derruba o
teste; movê-la para fora do `for` também.

## Decisões que mudam o número, e por isso ficaram escritas

- **O limiar da validação por época vem do YAML.** Um `0.5` embutido escolheria o checkpoint sem
  aparecer na configuração citável nem na curva — hiperparâmetro não declarado (CLAIM 2024,
  item 25). O teste lê a fonte de `laco.py` e exige que a string `0.5` **não** apareça nela, além
  de treinar duas vezes com limiares opostos e exigir Dice de validação diferente.
- **`limiar=None` é o estado normal do treino.** Os dois `.pth` gravam `None` do começo ao fim; só
  a calibração regrava `melhor.pth`. Gravar o limiar de parada no campo do limiar de inferência
  faria um treino interrompido na época 40 parecer calibrado, e o 03-06 o aceitaria.
- **Checkpoint sem objeto Python algum** (T-03-10). A configuração passa por
  `json.loads(json.dumps(...))` antes de ir ao `.pth`: isso converte tuplas em listas e faz
  qualquer tipo exótico falhar **na gravação**, não na desserialização do próximo plano.
  `test_checkpoint_carrega_com_weights_only_true` abre os dois arquivos com `weights_only=True`.
- **Passos pulados pelo `GradScaler` contados e registrados.** Vários por época significam que o
  número do artigo veio de menos atualizações do que o log de épocas sugere.
- **`n_positivas_epoca`/`n_negativas_epoca` lidos do lote iterado** (D-48), via
  `alvos.sum(dim=(1,2)) > 0` — nunca de constante. É o que torna executável a conferência manual
  do 03-07: se a contagem não bater com o nº de `Bleeding` do CSV, a armadilha da D-35 passou.
- **A paciência do agendador é validada contra a da parada**, com erro explicativo: um agendador
  que reduz a taxa depois de a parada ter disparado é decorativo.

## Limitação a declarar no artigo

A calibração do limiar varre a grade sobre as **mesmas** imagens de validação que selecionaram o
checkpoint (D-40). É um pequeno otimismo na validação, aceitável porque o número publicado vem do
teste congelado, que não participa nem da parada nem da varredura (D-22, `carregar_split` recusa
`"teste"` — coberto por `test_calibracao_usa_apenas_validacao`). A limitação está escrita na
docstring de `calibrar_e_gravar`.

## Limite declarado: a retomada NÃO foi entregue

`ultimo.pth` grava `estado_otimizador`, `estado_escalonador`, `estado_agendador` e
`epocas_sem_ganho`, e há teste exigindo essas quatro chaves. **Nenhum código desta fase consome o
arquivo.** A retomada da D-41 fica deferida: o `.pth` existe para que uma interrupção na época 80
seja recuperável por trabalho futuro, não porque a retomada esteja implementada.

## Verificação

- `uv run pytest -k "colunas_metricas or registro"`: 17 passam.
- `uv run pytest 04-experimentos/testes/test_laco.py`: 20 passam.
- `uv run pytest -m "not gpu and not cache"`: **282 passam** (eram 260 após o 03-04).
- `uv run pytest` (suíte completa, com GPU): **283 passam**, 0 falhas (eram 261).
- `execucao.principal(["--config", ..., "--set", "treino.epocas=1"])` roda ponta a ponta e deixa
  os 4 artefatos da D-13 mais `melhor.pth`, `ultimo.pth` e `calibracao_limiar.json`
  (`test_execucao_treina_ponta_a_ponta`).

## Desvios do plano

**1. [Rule 1 — chave inexistente] `treino.limiar_parada` não existe; a chave é `limiar_validacao`**

- **Encontrado em:** Tarefa 2, antes do RED.
- **Questão:** o plano cita `config.treino.limiar_parada` em três lugares. O schema entregue pelo
  03-02 e o YAML versionado declaram `treino.limiar_validacao` — e o YAML é artefato citável, cujo
  nome de chave não se muda por conveniência de um plano posterior.
- **Resolução:** usada `limiar_validacao` no código e no teste, renomeado para
  `test_limiar_de_validacao_vem_do_yaml`. A intenção do plano (nenhum literal de limiar no código)
  ficou preservada e verificável: o teste exige que a string `0.5` não apareça em `laco.py`.

**2. [Rule 2 — contrato faltando] `ResultadoTreino.calibracao` admite `None`**

- O `<interfaces>` declara o campo como `ResultadoCalibracao` puro. Mantê-lo obrigatório impediria
  a Tarefa 2 de existir sozinha e, mais relevante, não teria valor para representar um treino
  interrompido. Ficou `ResultadoCalibracao | None = None`; numa execução completa ele nunca é
  `None` (`test_calibracao_usa_apenas_validacao` exige o objeto).

**3. [Rule 1 — teste herdado invalidado] `test_cli_coleta_proveniencia_do_repositorio_do_projeto`**

- **Encontrado em:** Tarefa 3, depois do GREEN.
- **Questão:** o teste chamava `principal` com o YAML de referência. Com a CLI treinando de
  verdade, ele passou a exigir o cache real de 5 GiB e falhava com `FileNotFoundError` — vermelho
  por um motivo que não é defeito do código.
- **Resolução:** o teste passou a apontar para a fixture `cache_sintetico` por `--set`, e a contar
  os diretórios por `glob("unet-base-*")` (a raiz de saída agora também hospeda `preproc/`). A
  asserção que importa — a proveniência vir do repositório do projeto, não do `cwd` — está
  intacta. Commit `bbbdf12`.

**4. [Rule 2 — decisão não coberta pelo plano] separação positivas/negativas na validação**

- O plano pede Dice nas `Bleeding` e taxa de FP nas `Normal` sem dizer como `avaliar` recebe as
  duas. Montar dois DataLoaders duplicaria a passada; `avaliar` separa pela **máscara de
  referência** e `treinar` lhe entrega apenas a validação já filtrada por `indices_por_classe`, de
  modo que a referência vazia é exatamente a `Normal`. O Dice ignora as negativas de propósito:
  uma imagem sadia com predição vazia valeria 1,0 e inflaria a métrica de parada.

Nenhuma dependência nova foi instalada (T-03-SC permanece `accept`).

## Requisitos

`requirements.mark-complete` **não** foi executado para SEG-02 (nem SEG-01/SEG-04), conforme
instrução do orquestrador: quem as marca é ele, no fecho da fase.

## Known Stubs

Nenhum. O único limite é a retomada da D-41, declarado acima como deferido — não é stub: não há
código de retomada escrito e nenhum teste finge que há.

## Threat Flags

Nenhuma superfície nova.

| Ameaça | Estado | Evidência |
|---|---|---|
| T-03-10 (`torch.load` com objetos Python) | mitigada | `test_checkpoint_carrega_com_weights_only_true` nos dois `.pth` |
| T-03-11 (teste influenciando parada ou limiar) | mitigada | só `carregar_split` é usada; `test_calibracao_usa_apenas_validacao` |
| T-03-12 (limiar sem auditoria) | mitigada | `calibracao_limiar.json` com os 91 pontos e as quatro séries |
| T-03-13 (OOM engolido) | mitigada | `test_treino_nao_captura_excecao_larga` (sem `except Exception`) |

## TDD Gate Compliance

Ciclo respeitado nas três tarefas, com RED observado em cada uma: `AssertionError` nas colunas
(T1), `ImportError: cannot import name 'laco'` (T2) e cinco falhas de calibração/CLI (T3). Sem
fase REFACTOR — não houve limpeza pendente após o GREEN.

## Self-Check: PASSED

- `04-experimentos/treinamento/laco.py` — FOUND (626 linhas; `treinar`, `avaliar`, `deve_parar`,
  `salvar_checkpoint`, `calibrar_e_gravar`)
- `04-experimentos/testes/test_laco.py` — FOUND (20 testes)
- `04-experimentos/treinamento/execucao.py` — FOUND (`resolver_caminho_split`, chamada a
  `treinar`, nenhum "não implementado nesta fase")
- `04-experimentos/treinamento/registro.py` — FOUND (`COLUNAS_METRICAS` com 7 colunas)
- Commits `d46fd64`, `85f15a3`, `e6abee8`, `d13eddd`, `07499d2`, `fec2d3e`, `bbbdf12` — FOUND
