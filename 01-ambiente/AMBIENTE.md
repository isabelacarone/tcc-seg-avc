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

## A guarda `guarda_nnunet.sh` (Phase 4, D-05)

O nnU-Net **não** recebe caminhos por argumento: ele lê `nnUNet_raw`,
`nnUNet_preprocessed` e `nnUNet_results` do ambiente. Como estado de shell não
persiste entre invocações — a mesma regra permanente que criou a
`guarda_ambiente.sh` —, a forma canônica de qualquer comando do nnU-Net é:

```bash
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_<comando> ...
```

`guarda_nnunet.sh` faz `source` da `guarda_ambiente.sh` irmã (resolvida pelo
caminho do próprio arquivo, nunca pelo diretório de trabalho) e **propaga a
falha** dela: se `TCC_RAIZ_SAIDA` não resolver, nada é exportado. Ela exporta
seis variáveis:

| Variável | Valor | Por quê |
|---|---|---|
| `nnUNet_raw` | `$TCC_RAIZ_SAIDA/nnunet/raw` | D-12: dezenas de GiB fora do repositório e do sync |
| `nnUNet_preprocessed` | `$TCC_RAIZ_SAIDA/nnunet/preprocessed` | idem |
| `nnUNet_results` | `$TCC_RAIZ_SAIDA/nnunet/results` | idem |
| `TCC_EXECUCAO_NNUNET` | `$TCC_RAIZ_SAIDA/nnunet/execucao-referencia` | **nome fixo**, sem carimbo de tempo: é por ela que os testes de artefato do plano 04-03 acham a execução real. Com nome imprevisível eles pulariam sempre e a suíte ficaria verde sem ter verificado nada. O diretório **não** é criado pela guarda |
| `nnUNet_n_proc_DA` | `4` | guarda, não afinação (ver abaixo) |
| `nnUNet_def_n_proc` | `4` | idem |

`get_allowed_n_proc_DA()` do nnU-Net é uma tabela de hostnames do DKFZ:
qualquer máquina fora daquele cluster cai no default de **12** workers `spawn`,
cada um recarregando o torch inteiro. Numa RTX 2060 de 6 GiB em Windows (sem
`fork`) isso sozinho inviabiliza a rodada. Não "otimizar" o valor de volta.

### O idioma de `uv` que de fato funciona (verificado em 2026-11-15)

Com **uv 0.12.23**, as duas formas resolvem os console scripts do nnU-Net:

```bash
source 01-ambiente/guarda_ambiente.sh && uv run --group nnunet nnUNetv2_train -h   # funciona
source 01-ambiente/guarda_ambiente.sh && uv run nnUNetv2_train -h                  # também funciona
```

A segunda funciona porque esta versão do `uv` não poda do ambiente os grupos
não-default já sincronizados. **A forma canônica dos planos 04-02 e 04-03 é a
primeira**, com `--group nnunet` explícito: ela não depende desse
comportamento, que já mudou entre versões do `uv`.

### Antes da rodada longa: Microsoft Defender

**Ação da usuária, não do agente** (cobrada no checkpoint do plano 04-02):
excluir `C:\dev\uvv\tcc-runs` da verificação em tempo real do Microsoft
Defender antes do pré-processamento e do treino do nnU-Net. O nnU-Net escreve
milhares de arquivos `.b2nd`/`.npy` e lê cada um a cada época; com o Defender
ativo sobre essa pasta, o custo de I/O domina o tempo de rodada.

## Janela de GPU e rodada noturna do nnU-Net

**Regra (decisão da pesquisadora, 2026-11-17):** o treino longo só ocupa a GPU
das **18:30 às 08:00** do dia seguinte. A regra está no código que dispara o
treino, não na disciplina de quem roda:

- `01-ambiente/rodada_noturna_nnunet.sh {inicio|retomada|parar} [--simular]`
  recusa `inicio`/`retomada` fora da janela (código 3), roda **só** o comando do
  04-03 (`nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz`,
  mais `--c` na retomada) através da `guarda_nnunet.sh`, recusa `inicio` com
  `fold_0` existente e `retomada` sem `checkpoint_latest.pth` ou com
  `checkpoint_final.pth` (código 4), e recusa se já há rodada viva (código 5).
  A hora falsa `TCC_AGORA_HHMM` só vale com `--simular` (sem ele, código 6).
- `01-ambiente/agendar_rodada_nnunet.ps1` registra duas tarefas **de disparo
  único** no Agendador do Windows: `TCC-nnUNet-rodada` às 18:30 da data e
  `TCC-nnUNet-parar` às 08:00 do dia seguinte. Recusa data passada e nunca
  sobrescreve tarefa existente.

```powershell
# Conferir sem registrar nada (sempre primeiro).
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data 2026-11-18 -Modo inicio -Simular

# Agendar uma rodada do zero, ou a retomada de uma rodada parcial (--c).
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data 2026-11-18 -Modo inicio
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data 2026-11-18 -Modo retomada

# Remover as duas tarefas e conferir que estão ausentes.
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Remover
Get-ScheduledTask -TaskName "TCC-nnUNet-*" -ErrorAction SilentlyContinue   # não deve listar nada
```

```bash
# O lançador também pode ser simulado à mão (nunca chama o nnU-Net).
TCC_AGORA_HHMM=1830 bash 01-ambiente/rodada_noturna_nnunet.sh inicio --simular
```

**Log e PID:** em `$TCC_RAIZ_SAIDA/nnunet/rodada-noturna/`. Cada rodada grava
`rodada-<modo>-<AAAAMMDD-HHMMSS>.log` com data, modo, commit, número de linhas
de `git status --porcelain`, o comando, o estado da GPU (`nvidia-smi`), a saída
inteira do treino e, ao fim, o código de saída e a última linha `Epoch` do
`training_log`. Enquanto o treino roda, `rodada.winpid` guarda o PID Windows do
bash do lançador. Se a guarda falhar antes de existir log (sem
`TCC_RAIZ_SAIDA`), o único rastro é o "Último resultado" da tarefa no
Agendador (código 2).

**Parada das 08:00:** se o PID ainda está vivo, `taskkill /T /F` encerra a árvore
inteira (bash → uv → python e workers), anexa ao log "parada pela janela de GPU
às HH:MM; última época: …" e remove o arquivo de PID. **Custo:** a retomada com
`--c` volta ao último `checkpoint_latest.pth`, gravado a cada 50 épocas; até 49
épocas são refeitas na noite seguinte (no 04-03 as retomadas custaram 34 e 8).

**Pré-voo antes de agendar (a rodada leva ~10 h, 141,7 s/época):**

- Windows Update **pausado** para a noite (a rodada do 04-03 caiu na época 208
  às 23:10, junto com o Windows Update) e **nenhum reinício pendente**.
- Suspensão/hibernação em **"Nunca"** na tomada.
- Sessão **logada** com a tela bloqueada — a tarefa usa logon interativo sem
  senha guardada e não roda com a sessão encerrada.
- Máquina sem uso durante a janela.

**Depois da rodada:** remover as duas tarefas com `-Remover` e conferir que
`Get-ScheduledTask -TaskName "TCC-nnUNet-*"` não lista nada. Elas são de
disparo único, mas uma tarefa esquecida é um gatilho de GPU sem dono.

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

# nnU-Net (D-05): instalado na Phase 4, plano 04-01.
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

## Testes no CI e na máquina local

O CI ([`.github/workflows/testes.yml`](../.github/workflows/testes.yml)) roda a cada PR e a cada
push na `master`. Ele usa um runner self-hosted dentro do Ubuntu do WSL2 do mini PC, com os
rótulos `self-hosted` e `linux-wsl`.

- O venv e as saídas ficam em `/home/laptop/tcc-ci/`, fora do checkout, como a guarda exige.
- `TMPDIR` aponta para o disco porque o `/tmp` do WSL é um tmpfs de cerca de 4 GB, e a suíte grava
  mais que isso.

**Por que não o Windows do mini PC.** O Smart App Control bloqueia, por reputação, binários não
assinados do venv (`pytest.exe`, `_openjpeg.pyd`, `_libjpeg.pyd`), com o erro `os error 4551`. Ele
não aceita exceção por arquivo, e desligá-lo é irreversível.

**O que o CI não cobre e onde isso roda:**

| Testes | Por que pulam no CI | Onde rodar |
|---|---|---|
| `gpu` e `base` | o runner não tem CUDA nem a base | máquina local: `uv run pytest -m "gpu or base"` |
| artefatos de execução real (`--exigir-execucao`) | precisam de `tcc-runs` | máquina local, com `TCC_EXECUCAO_UNET` e, para o nnU-Net, `guarda_nnunet.sh` |
| 5 de `test_rodada_noturna.py` | dependem de `tasklist`, `taskkill` e do Agendador do Windows | disparo manual do workflow com `windows: true` (runner Windows do GitHub, gasta minutos) |

Antes de cada merge, a suíte completa roda também na máquina local. Em 02/12/2026 ela deu 995
passados, 14 pulados e nenhuma falha.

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
