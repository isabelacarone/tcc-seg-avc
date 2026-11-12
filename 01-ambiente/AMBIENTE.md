# Ambiente de execução do pipeline (REPRO-01)

Este documento é o registro do ambiente declarado que o CLAIM 2024 exige: qualquer número
que chegue ao artigo de resultados precisa ser rastreável até o ambiente descrito aqui.

## Onde o projeto vive

**Desde 2026-11-12 o repositório está em `C:\dev\uvv\tcc`, fora de qualquer pasta sincronizada** (entre 2026-11-11 e 2026-11-12 ficou em `C:\tcc`).
Antes vivia em `C:\Users\<usuária>\OneDrive\Desktop\tcc`, e foi essa condição que motivou
o desenho descrito abaixo.

Duas consequências de ter saído do OneDrive:

- **O risco que originou este documento desapareceu.** Sync concorrendo com escrita de
  checkpoints não é mais possível.
- **O backup deixou de ser automático e passou a ser deliberado.** Ver a seção
  "Backup: três pernas" abaixo.

### A prova de que as raízes de escrita não são sincronizadas

A guarda `guarda_ambiente.sh` recusa caminho que contenha a substring `OneDrive`, o que é
**heurística**: pega a configuração padrão do Windows, não uma pasta sincronizada com outro
nome. A confirmação de fato vem do registro, e foi feita em 2026-11-11:

```powershell
# A unica raiz de sincronizacao desta maquina.
Get-ChildItem "HKCU:\Software\Microsoft\OneDrive\Accounts" |
  ForEach-Object { (Get-ItemProperty $_.PSPath).UserFolder }
# -> C:\Users\<usuaria>\OneDrive        (conta Personal)
# -> (vazio)                            (conta Business1, nao configurada)
```

Só existe uma raiz, `C:\Users\<usuária>\OneDrive`. `C:\dev\uvv\tcc`, `C:\dev\uvv\tcc-venv` e `C:\dev\uvv\tcc-runs`
estão fora dela, portanto o OneDrive não tem por onde alcançá-los. Isso satisfaz o
checkpoint humano da Task 5 do plano 01-01 com evidência, não com inspeção visual.

**Reavaliar se:** a conta `Business1` passar a ter `UserFolder` preenchido, ou se alguma
pasta nova for adicionada ao sync. A Área de Trabalho e Documentos **são** redirecionados
para dentro do OneDrive, então salvar qualquer artefato do TCC no Desktop o devolve ao
sync — os caminhos canônicos acima são os únicos lugares seguros.

## Por que as duas raízes externas continuam existindo

As raízes `C:\dev\uvv\tcc-venv` e `C:\dev\uvv\tcc-runs` **seguem fora do repositório**, agora por motivos
de versionamento e tamanho, não de sincronização:

1. **O ambiente virtual não pertence ao repositório.** Passa de 3,4 GB — a wheel do `torch`
   com build CUDA `cu130` tem 1,99 GB sozinha — e é reconstruível com `uv sync --frozen`.
2. **Checkpoints e saídas de treino são escrita intensa e repetida**, e não são artefato
   versionável: o que o artigo cita é a configuração e o registro da execução, não o `.pth`.

A guarda abaixo permanece válida e continua recusando raiz dentro de pasta sincronizada —
é cinto de segurança para o caso de alguém apontar a saída para um caminho do OneDrive.

As duas raízes (D-12):

| Variável de ambiente (escopo `User`) | Valor | Papel |
|---|---|---|
| `UV_PROJECT_ENVIRONMENT` | `C:\dev\uvv\tcc-venv\venv-tcc` | ambiente virtual do `uv` (~5 GB) |
| `TCC_RAIZ_SAIDA` | `C:\dev\uvv\tcc-runs` | saídas, checkpoints e registro de cada execução |

`TCC_RAIZ_SAIDA` é o **nome canônico** consumido pelo módulo de configuração do plano
01-02. Não criar um nome alternativo.

## Backup: três pernas

Sair do OneDrive eliminou o risco de sync concorrendo com escrita de checkpoints e, em
troca, tirou o backup automático. O desenho deliberado que substituiu isso:

| Perna | O que cobre | Como se atualiza |
|---|---|---|
| `C:\dev\uvv\tcc` | trabalho corrente | é a cópia de trabalho |
| GitHub privado `isabelacarone/tcc-seg-avc` | código, `.planning/`, `.docx` do artigo, manifesto | `git push` — **manual** |
| SSD externo (`<unidade>:\backup-tcc`) | tudo, inclusive a base de 1,5 GB | `01-ambiente/backup-ssd.ps1` |

```powershell
# Backup completo e verificado. Incremental: rodadas seguintes copiam só o que mudou.
powershell -File 01-ambiente/backup-ssd.ps1 -Destino E:   # ajuste a letra da unidade
```

O script faz três coisas, e a terceira é a que distingue backup de cópia:

1. Espelha a árvore com `robocopy /MIR`, incluindo o `.git` e a base gitignored, excluindo
   só caches reconstrutíveis (`__pycache__`, `.pytest_cache`).
2. Mantém um `git clone --mirror` separado — se o `.git` da cópia corromper, o histórico
   ainda sai do mirror.
3. Roda `verificar_integridade.py` **contra a base já copiada no SSD**, comparando com o
   manifesto SHA-256. Um backup que não confere byte a byte não é backup. Em 2026-11-11:
   0 faltando, 0 sobrando, 0 divergente, em 2,4 min.

Duas guardas do script, para quem for mexer nele: recusa destino no mesmo disco da origem
ou dentro do OneDrive, e recusa espelhar sobre pasta que tenha conteúdo sem o marcador
`.backup-tcc.json` — `/MIR` apaga no destino o que não existe na origem, e isso não pode
atingir arquivos alheios no SSD. O marcador é escrito **antes** da cópia, de propósito:
escrito no fim, uma execução interrompida se trancaria para fora da própria pasta.

### O que nenhuma das três pernas cobre

As três cópias ficam no mesmo local físico. Isso protege contra falha de disco e erro de
operação, que são os riscos prováveis, mas **não** contra incêndio, roubo ou enchente. O
GitHub é a única perna fora de casa e não tem a base.

A consequência prática é a hierarquia do que é insubstituível: os `.docx` do artigo e o
código **estão** no GitHub e sobrevivem à perda da casa, desde que os commits sejam
enviados — commit não enviado é trabalho sem cópia fora da máquina. A base de 1,5 GB não
está em nenhuma perna remota, mas é redownloadável do Kaggle, e o manifesto versionado
prova que o que for rebaixado é a mesma base, bit a bit. Nenhum resultado do artigo
depende de um arquivo que só exista aqui.

## A guarda `guarda_ambiente.sh` é obrigatória

O escopo `User` de uma variável de ambiente do Windows **nunca** é herdado por um processo
já em execução, e "reabra o shell" não é um passo executável por um agente. Sem a guarda,
o primeiro `uv sync` criaria um `.venv` de mais de 3 GB dentro do repositório — hoje isso
custaria versionamento sujo e espaço desperdiçado; quando o projeto estava no OneDrive,
custaria o sync de 5 GB. Em qualquer dos casos, a verificação posterior só descobriria o
problema com o dano feito, e é por isso que a guarda falha **antes** de agir.

Regra operacional, sem exceção: **todo** comando `uv` roda na forma abaixo, dentro da
**mesma** invocação de shell.

```bash
source 01-ambiente/guarda_ambiente.sh && uv sync
```

A guarda falha fechado (código ≠ 0) se:

- `UV_PROJECT_ENVIRONMENT` ou `TCC_RAIZ_SAIDA` estiver vazia no processo e no escopo `User`;
- qualquer um dos dois valores contiver a substring `OneDrive`;
- existir um diretório `.venv` na raiz do repositório.

Precedência de leitura: vale o valor já presente no ambiente do processo; o escopo `User`
é consultado apenas quando a variável do processo está ausente ou vazia. Isso preserva um
override legítimo e torna a guarda testável.

A guarda usa `return`, nunca `exit`, e não usa `set -e` — ela funciona tanto sourçada
quanto executada por `bash`, sem derrubar o shell de quem a chama.

> **Limite conhecido:** a rejeição por substring `OneDrive` é uma **heurística**. Ela pega
> a configuração padrão do Windows, mas não detectaria uma pasta sincronizada com nome
> arbitrário. Por isso a confirmação visual na configuração do OneDrive continua sendo um
> passo manual do checklist desta fase.

## Como recriar o ambiente em outra máquina

```powershell
# 1. Raízes de escrita fora de qualquer pasta sincronizada.
New-Item -ItemType Directory -Force -Path "C:\dev\uvv\tcc-venv"
New-Item -ItemType Directory -Force -Path "C:\dev\uvv\tcc-runs"
[Environment]::SetEnvironmentVariable("UV_PROJECT_ENVIRONMENT", "C:\dev\uvv\tcc-venv\venv-tcc", "User")
[Environment]::SetEnvironmentVariable("TCC_RAIZ_SAIDA", "C:\dev\uvv\tcc-runs", "User")
```

Em seguida, num shell **novo** (para herdar o escopo `User`):

```bash
source 01-ambiente/guarda_ambiente.sh && uv sync --frozen
```

Em outro sistema operacional, ajustar os caminhos para fora de qualquer pasta
sincronizada e manter os mesmos nomes de variável.

## Comandos de verificação

```bash
# A guarda resolve as duas raízes e sai 0.
bash 01-ambiente/guarda_ambiente.sh

# A raiz de saída é gravável.
powershell -NoProfile -Command '"sonda" | Out-File "C:\dev\uvv\tcc-runs\.sonda"; Remove-Item "C:\dev\uvv\tcc-runs\.sonda"'

# O interpretador resolvido é 3.12 e está fora do OneDrive.
source 01-ambiente/guarda_ambiente.sh && uv run python -c "import sys; print(sys.version_info[:2], sys.prefix)"
```

## Ambiente declarado (REPRO-01)

| Item | Valor |
|---|---|
| Gerenciador | `uv` 0.12.23 |
| Python | CPython 3.12.15, fixado por `.python-version` e `requires-python = "==3.12.*"` |
| Build de GPU | `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130` |
| Índice CUDA | `https://download.pytorch.org/whl/cu130`, com `explicit = true` |
| Pacotes resolvidos | 110 no lock; 40 instalados no ambiente padrão + `dev` |
| Testes | `pytest==9.2.0` (grupo `dev`) |

### Decodificadores DICOM e suas licenças (D-29)

A base é 100% comprimida, e os 15 DICOMs em `JPEG Lossless, Non-Hierarchical, First-Order
Prediction (Process 14 SV1)` levantavam `RuntimeError` em `ds.pixel_array` até a Phase 2.
Os três plugins abaixo foram adicionados ao ambiente pinado na Phase 2 (plano 02-01):

| Pacote | Versão | Origem | Licença |
|---|---|---|---|
| `pylibjpeg` | 2.1.0 | `github.com/pydicom/pylibjpeg` | campo `License` **vazio** no PyPI; o classificador do pacote instalado diz MIT |
| `pylibjpeg-libjpeg` | 2.5.0 | `github.com/pydicom/pylibjpeg-libjpeg` | **GPL v3.0** (classificadores: GPLv3 e *Other/Proprietary*) |
| `pylibjpeg-openjpeg` | 2.6.0 | `github.com/pydicom/pylibjpeg-openjpeg` | MIT |

Licenças lidas dos metadados dos pacotes já instalados
(`importlib.metadata.metadata(nome)`), não de memória.

**A GPL v3.0 do `pylibjpeg-libjpeg` não cria obrigação enquanto o código não é
distribuído** — o uso privado, local, para produzir números do artigo não é distribuição.
**Mas o depósito público do código (item 43 do CLAIM 2024, diferido para a Phase 5) exige
decisão sobre isso antes de acontecer**: ou o repositório adota licença compatível, ou a
dependência GPL é isolada/substituída, ou o depósito declara explicitamente a situação.
A decisão de instalar mesmo assim foi da usuária, informada da licença de cada pacote,
no checkpoint de legitimidade do plano 02-01.

`requires-python` usa `==3.12.*`, e **não** `>=3.12`: com `>=`, o `uv` resolveria para o
Python mais novo disponível (3.14 nesta máquina) e o lock deixaria de representar 3.12.

`torch` e `torchvision` são pinados com `==` porque `cu130` é o único índice que oferece
par completo para `cp312`/`win_amd64`. Um `uv lock` posterior subiria o torch para 2.15 e
quebraria o par. **Se esta fase ficar ~2 semanas sem execução, revalidar a tabela de
índices torch/torchvision antes de qualquer novo lock.**

## Comandos

```bash
# Desenvolvimento: pode atualizar o lock se o pyproject.toml mudou.
source 01-ambiente/guarda_ambiente.sh && uv sync

# RODADAS DE RESULTADOS: usa o lock exatamente como está e falha se ele
# estiver obsoleto. É este o comando para qualquer número que vá para o
# artigo — `uv sync` simples poderia mudar o ambiente silenciosamente.
source 01-ambiente/guarda_ambiente.sh && uv sync --frozen

# Suíte de testes.
source 01-ambiente/guarda_ambiente.sh && uv run pytest -q

# nnU-Net (D-05): declarado agora, instalado só na Phase 4.
source 01-ambiente/guarda_ambiente.sh && uv sync --group nnunet

# Re-exportar requirements.txt (REPRO-01). A flag --no-header e obrigatoria:
# sem ela o uv embute a linha de comando que gerou o arquivo, e qualquer
# re-exportacao difere do arquivo commitado so por esse cabecalho, tornando
# impossivel checar divergencia. Nao usar `-o -`: o uv grava um arquivo
# chamado literalmente `-` em vez de escrever em stdout.
source 01-ambiente/guarda_ambiente.sh && uv export --format requirements-txt \
    --no-hashes --no-emit-project --no-header -o requirements.txt

# O indice do PyTorch nao serviu nenhum pacote nao-torch.
source 01-ambiente/guarda_ambiente.sh && uv run python 01-ambiente/verificar_indice_lock.py

# Integridade da base (REPRO-02), sob demanda: ~5,5 s morno, ~50 s a frio.
source 01-ambiente/guarda_ambiente.sh && uv run python \
    04-experimentos/integridade/verificar_integridade.py \
    02-dados/dataset 02-dados/manifesto_integridade.csv
```

## O diretório de uma execução (REPRO-03)

Cada execução de experimento cria um diretório próprio dentro da raiz de saída
(`TCC_RAIZ_SAIDA`, hoje `C:\dev\uvv\tcc-runs`), nomeado
`<nome_experimento>-<AAAAMMDD-HHMMSS>`. A raiz vem da precedência
`--set saida.raiz=...` > chave `saida.raiz` do YAML > `TCC_RAIZ_SAIDA` >
**erro explicativo**. Não existe default silencioso: um `./saidas` recriaria
exatamente o problema que a D-12 existe para evitar.

O diretório contém os quatro artefatos da D-13:

| Arquivo | Conteúdo | Item do CLAIM 2024 |
|---|---|---|
| `configuracao_efetiva.yaml` | configuração após os overrides de `--set`, mais a semente aplicada | **25** |
| `proveniencia_git.json` | commit, forma curta, branch, `arvore_suja`, lista de caminhos sujos e o aviso quando houver | **42** |
| `ambiente.json` | versões dos pacotes relevantes, dump completo das distribuições instaladas, Python, torch, CUDA, cuDNN e GPUs detectadas | **23** |
| `metricas.csv` (+ `metricas.jsonl`) | métricas por época; CSV é a tabela do artigo, JSONL aceita campos extras | **25** |

Preparar uma execução:

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python \
    04-experimentos/treinamento/execucao.py \
    --config 04-experimentos/configuracoes/unet-base.yaml \
    --set treino.batch_size=2
```

O laço de treino em si é da Phase 3; nesta fase o ponto de entrada apenas
prepara e registra a execução.

### `--exigir-arvore-limpa`

A flag é **opt-in e desligada por padrão**. Com ela desligada, uma árvore de
trabalho suja apenas gera aviso — no console e dentro de
`proveniencia_git.json` — e a execução segue, porque exploração diária não
pode ser bloqueada por um arquivo não commitado. Com ela ligada, a execução
**falha** antes de qualquer escrita, citando os caminhos sujos.

> **Recomendação para a Phase 5:** ligar `--exigir-arvore-limpa` em **todas** as
> rodadas de resultados. É o que garante que nenhum número do artigo venha de
> código que não existe em nenhum commit.

A detecção usa `git status --porcelain`, nunca `git describe --dirty`: o
`--dirty` ignora arquivos **não rastreados**, e um módulo novo ainda não
adicionado ao índice é exatamente o caso que invalida a rastreabilidade de um
resultado.

### Determinismo declarado (D-15)

A semente do protocolo é 42, fixada em `random`, `numpy` e `torch` por
`treinamento/sementes.py`, com `cudnn.benchmark` **ligado** e determinismo
estrito **desligado**. A consequência é declarada, não acidental: as execuções
**não são bit a bit idênticas**, e a variação residual entra no artigo como
limitação. O par `worker_init_fn` + `generator` do DataLoader é obrigatório —
sem ele, `num_workers > 0` torna a execução irreproduzível mesmo com
`torch.manual_seed`.

### Logging local, sem terceiros (D-14)

O registro é CSV/JSONL + console. TensorBoard, Weights & Biases e qualquer
serviço remoto são **proibidos**: são dados médicos, e o protocolo precisa ser
auditável sem depender de terceiros. As figuras do artigo são geradas depois,
com matplotlib, a partir destes arquivos.

### Aderência ao CLAIM 2024 — o que já está entregue e o que foi diferido

Os itens **23**, **25** e **42** do checklist CLAIM 2024 são atendidos pelos
artefatos acima, produzidos a cada execução, somados a `uv.lock` e
`requirements.txt` commitados. O item **24** fica parcialmente atendido: a
semente é registrada, mas a distribuição de inicialização dos pesos e a origem
dos pesos pré-treinados da ResNet-50 (Trilha A) só podem ser registradas quando
os modelos existirem, nas Phases 3 e 6.

> **Diferido para a Phase 5:** o item **43** pede o depósito de todo o código em
> **repositório publicamente acessível**. Está fora do escopo da Phase 1 por
> decisão da usuária e deve ser retomado junto da escrita dos resultados.
