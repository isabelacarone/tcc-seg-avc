---
phase: 01-funda-o-e-reprodutibilidade
plan: 01
subsystem: ambiente-e-integridade
tags: [reprodutibilidade, uv, pytest, integridade, sha256, onedrive]
status: checkpoint-pendente
requires: []
provides:
  - "guarda de pre-condicao do ambiente (01-ambiente/guarda_ambiente.sh)"
  - "raiz de saida canonica TCC_RAIZ_SAIDA=C:\\tcc-runs (consumida por configuracao.py no plano 01-02)"
  - "ambiente Python 3.12 pinado e reproduzivel por uv sync --frozen"
  - "infraestrutura pytest operacional (pythonpath=04-experimentos)"
  - "pacote treinamento rastreado pelo git"
  - "manifesto de integridade da base commitado e verificavel"
affects:
  - ".gitignore"
  - ".gitattributes"
tech-stack:
  added:
    - "uv 0.12.23 (modo projeto: pyproject.toml + uv.lock)"
    - "CPython 3.12.15"
    - "torch 2.14.1+cu130 / torchvision 0.29.1+cu130"
    - "pytest 9.2.0"
  patterns:
    - "guarda sourcada na MESMA invocacao de shell que o comando uv"
    - "falha fechado em vez de instrucao em prosa"
    - "asserção executável em vez de 'inspecionar o lock'"
key-files:
  created:
    - "01-ambiente/guarda_ambiente.sh"
    - "01-ambiente/AMBIENTE.md"
    - "01-ambiente/verificar_indice_lock.py"
    - ".python-version"
    - "pyproject.toml"
    - "uv.lock"
    - "requirements.txt"
    - ".gitattributes"
    - "04-experimentos/treinamento/__init__.py"
    - "04-experimentos/integridade/gerar_manifesto.py"
    - "04-experimentos/integridade/verificar_integridade.py"
    - "04-experimentos/testes/conftest.py"
    - "04-experimentos/testes/test_integridade.py"
    - "04-experimentos/testes/test_perdas.py"
    - "02-dados/manifesto_integridade.csv"
  modified:
    - ".gitignore"
decisions:
  - "D-05 implementado como grupo PEP 735 (uv sync --group nnunet), nao extra: com package = false o projeto nao e distribuido e extras nao carregam semantica"
  - "requires-python travado em ==3.12.* porque o Python global desta maquina e 3.14.7 e >= travaria silenciosamente nele"
  - "a guarda le o valor do processo antes do escopo User, o que a torna testavel e preserva override legitimo"
  - ".gitattributes forca LF em *.sh: core.autocrlf converteria a guarda para CRLF e o bash nao a interpretaria apos um novo clone"
metrics:
  duration: "~30 min"
  completed: 2026-11-11
  tasks_completed: "4 de 5 (Task 5 e checkpoint humano)"
  tests: "12 passando em 3,37 s"
---

# Phase 01 Plano 01: Fundação e Reprodutibilidade Summary

Ambiente Python 3.12 pinado com torch cu130 e reproduzível por `uv sync --frozen`, com o venv
de ~5 GB e as saídas de treino movidos para fora do sync do OneDrive por uma guarda que falha
fechado, mais manifesto SHA-256 de 16.324 arquivos commitado e suíte pytest verde.

## O que foi entregue

| Task | Entrega | Commit |
|---|---|---|
| 1 | Raízes `C:\tcc-venv` e `C:\tcc-runs` fora do OneDrive, guarda de pré-condição, pacote `treinamento` rastreado | `efcccc6` |
| 2 | `pyproject.toml` + `uv.lock` + `requirements.txt`, Python 3.12.15, torch cu130, infraestrutura pytest | `0a97c62` |
| 3 | Manifesto SHA-256 determinístico (16.324 arquivos, 1,94 MB) e verificador em três categorias | `609f9e5` |
| 4 | Suíte pytest inicial: 12 testes, 3,37 s, sem GPU e sem a base real | `e705166` |
| 5 | **Checkpoint humano — pendente** (ver seção abaixo) | — |

## Decisões e descobertas

**A guarda é o coração deste plano, e por um motivo concreto.** O escopo `User` de uma
variável de ambiente do Windows nunca é herdado por um processo já em execução, e neste
harness o estado do shell não persiste entre invocações de ferramenta. Sourçar a guarda numa
chamada e rodar `uv` na seguinte deixaria `UV_PROJECT_ENVIRONMENT` vazia e o `uv` criaria um
`.venv` de ~5 GB dentro da pasta sincronizada do OneDrive — que não lê `.gitignore`. Todos os
comandos `uv` deste plano foram executados na forma
`source 01-ambiente/guarda_ambiente.sh && uv ...` dentro da mesma invocação, e a asserção
`test ! -d .venv` foi reconfirmada **depois** do `uv sync`.

**O ambiente resolvido ficou em `C:\tcc-venv\venv-tcc`**, com `sys.prefix` comprovadamente
sem a substring `OneDrive`. 107 pacotes no lock, 37 instalados no conjunto padrão + `dev`.

**A restrição do índice CUDA deixou de ser prosa.** `01-ambiente/verificar_indice_lock.py` lê
o `uv.lock` com `tomllib` e falha com código ≠ 0 se qualquer pacote fora de
`{torch, torchvision, nvidia-*}` tiver sido servido por `pytorch.org`. Resultado: nenhum.

**`requirements.txt` não divergiu do lock.** A re-exportação de checagem usa `--no-header`
(o cabeçalho embutiria a linha de comando e tornaria qualquer comparação impossível),
`--frozen` (para que verificar não possa mutar o lock) e um caminho de `mktemp`.

**O manifesto ficou irmão de `dataset/`, não dentro.** A regra ampla `02-dados/dataset/` o
engoliria em silêncio e REPRO-02 passaria a estar "atendido" sem artefato. Geração medida em
56,7 s a frio e verificação em 9,2 s morno sobre 1,53 GB; regenerar para um caminho temporário
e comparar por `diff` não produziu diferença.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Bloqueio] Leitura do escopo `User` na guarda não funcionava**

- **Found during:** Task 1, no primeiro teste da guarda
- **Issue:** `powershell -NoProfile -Command '...$args[0]...' "$nome"` devolvia vazio. O
  `-Command` do PowerShell **não** vincula argumentos posicionais a `$args`, de modo que a
  guarda reportava "variável vazia" mesmo com o valor gravado no escopo `User`. Falhava
  fechado, portanto não havia risco de dano — mas a guarda seria inutilizável num shell novo.
- **Fix:** o nome da variável passa pelo ambiente do processo
  (`GUARDA_NOME_VARIAVEL="$nome" powershell ... '$env:GUARDA_NOME_VARIAVEL'`), mantendo o
  script de `-Command` entre aspas simples conforme a regra 6 de `<regras_de_verificabilidade>`.
- **Files modified:** `01-ambiente/guarda_ambiente.sh`
- **Commit:** `efcccc6`

**2. [Rule 2 - Correção crítica] `.gitattributes` forçando LF em `*.sh`**

- **Found during:** Task 1, ao commitar
- **Issue:** o git avisou `LF will be replaced by CRLF the next time Git touches it` para
  `guarda_ambiente.sh`. Com `core.autocrlf` ativo, um novo clone receberia a guarda com CRLF
  e o `bash` não conseguiria interpretá-la. A guarda é pré-condição de todo comando `uv` desta
  fase: quebrá-la num clone limpo reintroduziria exatamente o risco de ~5 GB no OneDrive.
- **Fix:** `.gitattributes` com `*.sh text eol=lf` e `*.csv text eol=lf` (o manifesto é
  comparado byte a byte por `diff` para provar determinismo).
- **Files modified:** `.gitattributes` (novo)
- **Commit:** `efcccc6`

**3. [Rule 1 - Bug] Testes gravavam o manifesto dentro da própria base sob teste**

- **Found during:** Task 4, primeira execução de `uv run pytest -q` (5 testes vermelhos)
- **Issue:** a fixture `base_minima` usa `tmp_path` como raiz da base, e os testes gravavam o
  CSV de manifesto em `tmp_path / "manifesto.csv"` — dentro da árvore varrida. O próprio
  manifesto era então contado como arquivo da base, quebrando a contagem de 3 arquivos e
  fazendo o verificador reportar `sobrando: 1`. Bug nos testes, não no código sob teste.
- **Fix:** destinos passaram a usar `tmp_path_factory.mktemp("saida")`, fora da base. A
  fixture `base_minima` foi preservada **verbatim** como manda o plano.
- **Files modified:** `04-experimentos/testes/test_integridade.py`
- **Commit:** `e705166`

### Divergência de semântica num critério de aceitação (sem mudança de código)

O critério da Task 3 pede que `git check-ignore -v 02-dados/manifesto_integridade.csv` **saia
1**, e simultaneamente que a negação `!02-dados/manifesto_integridade.csv` esteja presente no
`.gitignore`. Os dois são incompatíveis: com `-v`, o `git check-ignore` relata também padrões
de **negação** e sai **0** quando qualquer padrão casa, inclusive um que desfaz a exclusão.

Aplicando a regra 1 do próprio plano (asserção de comportamento tem precedência sobre
asserção de texto), o estado observável foi verificado pela forma que o `<verify>` do plano
já usa e que mede a exclusão de fato:

```
git check-ignore -q 02-dados/manifesto_integridade.csv   # exit 1 = NAO ignorado  ✓
git check-ignore    02-dados/manifesto_integridade.csv   # exit 1                 ✓
git ls-files 02-dados/                                   # 02-dados/manifesto_integridade.csv  ✓
```

O arquivo está rastreado e commitado. Nenhuma ação pendente — apenas o registro de que o
critério, na forma literal com `-v`, é inverificável junto da negação que ele próprio exige.

## TDD Gate Compliance

A Task 4 está marcada `tdd="true"`, mas a ordenação do plano coloca a criação do código sob
teste na Task 3, **antes** da Task 4. Não houve portanto um ciclo RED→GREEN por feature: o
commit de testes (`e705166`) é um `test(...)` que segue os `feat(...)` do código que ele
cobre. Isso é consequência direta da ordenação do plano, não um desvio de execução.

Houve um RED genuíno e útil: a primeira execução da suíte deixou 5 testes vermelhos, que
revelaram o bug de fixture descrito no desvio 3 acima.

## Verificação executada

```
bash 01-ambiente/guarda_ambiente.sh                         exit 0, imprime as duas raizes
  variavel invalida injetada no processo                     exit 1  (falha fechado)
  escopo User limpo e processo ausente                        exit 1
  .venv presente na raiz                                      exit 1; apos remover, exit 0
  source que falha                                            shell continua vivo, $? = 1
printenv UV_PROJECT_ENVIRONMENT apos source                  C:\tcc-venv\venv-tcc
C:\tcc-runs gravavel (arquivo-sonda criado e removido)        OK
test ! -d .venv  /  test ! -e ./-                             OK (depois do uv sync)
uv sync --frozen                                              Checked 37 packages
python                                                        3.12.15
sys.prefix                                                    C:\tcc-venv\venv-tcc (sem OneDrive)
torch / torchvision                                           2.14.1+cu130 / 0.29.1+cu130
import nnunetv2                                               falha (grupo nao instalado)  OK
verificar_indice_lock.py                                      exit 0, nenhum infrator
drift de requirements.txt (--no-header --frozen + diff)        sem diferenca
requirements.txt contem "uv export"                           0 ocorrencias
verificar_integridade.py contra a base real                   exit 0 em 9,2 s, 16.324 arquivos
determinismo do manifesto (regerar + diff)                     sem diferenca
barras invertidas no CSV                                       0
CR no CSV                                                      0
paralelismo em gerar_manifesto.py                              nenhum
git diff --stat comparar_kaggle.py                             vazio (D-09 respeitada)
git ls-files 04-experimentos/treinamento/perdas.py             rastreado
uv run pytest -q                                               12 passed in 3,37 s
04-experimentos/testes/__init__.py                             ausente  OK
04-experimentos/treinamento/__pycache__                        removido  OK
```

## Known Stubs

Nenhum. Todo módulo entregue está completo e exercitado por teste ou por verificação de
ambiente.

## Threat Flags

Nenhuma superfície de segurança nova fora do `<threat_model>` do plano. As mitigações
previstas foram implementadas: T-01-01 e T-01-05 (manifesto commitado, não ignorado,
verificador com saída ≠ 0), T-01-02 e T-01-03 (lock com hashes, pin `==`, checagem de drift),
T-01-04 (`explicit = true` provado por script), T-01-08 (guarda falhando fechado) e T-01-09
(`perdas.py` rastreado).

## Checkpoint pendente — Task 5

A parte automatizável do checkpoint **passou nesta máquina**:

```
torch.cuda.is_available()      True
'sm_75' in get_arch_list()     True   (['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120'])
torch.cuda.get_device_name(0)  NVIDIA GeForce RTX 2060
```

**Dispositivo registrado conforme pede a Task 5: NVIDIA GeForce RTX 2060.**

Resta a confirmação que nenhum teste consegue fazer de forma portável: que `C:\tcc-venv` e
`C:\tcc-runs` não constam na lista de pastas sincronizadas do OneDrive. A rejeição por
substring `OneDrive` na guarda é uma **heurística** — ela pega a configuração padrão do
Windows, mas não detectaria uma pasta sincronizada com nome arbitrário. Essa confirmação
não foi auto-aprovada e aguarda a usuária.

## Próximo plano

O plano 01-02 entrega REPRO-03 (configuração YAML, sementes, proveniência, registro de
execução) e consome daqui: a variável `TCC_RAIZ_SAIDA`, a guarda, a infraestrutura pytest e o
pacote `treinamento` rastreado.

## Self-Check: PASSED

Todos os 16 artefatos declarados existem em disco e os 4 commits de tarefa existem no git.
