# Ambiente de execução do pipeline (REPRO-01)

Este documento é o registro do ambiente declarado que o CLAIM 2024 exige: qualquer número
que chegue ao artigo de resultados precisa ser rastreável até o ambiente descrito aqui.

## Por que existem duas raízes fora do OneDrive

O repositório vive dentro da pasta sincronizada do OneDrive
(`C:\Users\<usuária>\OneDrive\Desktop\tcc`). Duas consequências práticas:

1. **O OneDrive não lê `.gitignore`.** Um diretório ignorado pelo git continua sendo
   sincronizado. O ambiente virtual do projeto passa de 5 GB — a wheel do `torch` com
   build CUDA `cu130` tem 1,99 GB sozinha — e o sync tentaria subir tudo.
2. **Checkpoints e saídas de treino são escrita intensa e repetida.** Sincronizar um
   `.pth` reescrito a cada época trava a máquina sem nenhum ganho.

Por isso duas raízes distintas, ambas **fora** da árvore sincronizada (D-12):

| Variável de ambiente (escopo `User`) | Valor | Papel |
|---|---|---|
| `UV_PROJECT_ENVIRONMENT` | `C:\tcc-venv\venv-tcc` | ambiente virtual do `uv` (~5 GB) |
| `TCC_RAIZ_SAIDA` | `C:\tcc-runs` | saídas, checkpoints e registro de cada execução |

`TCC_RAIZ_SAIDA` é o **nome canônico** consumido pelo módulo de configuração do plano
01-02. Não criar um nome alternativo.

## A guarda `guarda_ambiente.sh` é obrigatória

O escopo `User` de uma variável de ambiente do Windows **nunca** é herdado por um processo
já em execução, e "reabra o shell" não é um passo executável por um agente. Sem a guarda,
o primeiro `uv sync` criaria um `.venv` de ~5 GB dentro do OneDrive — e qualquer
verificação posterior só descobriria o problema com o dano feito.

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
New-Item -ItemType Directory -Force -Path "C:\tcc-venv"
New-Item -ItemType Directory -Force -Path "C:\tcc-runs"
[Environment]::SetEnvironmentVariable("UV_PROJECT_ENVIRONMENT", "C:\tcc-venv\venv-tcc", "User")
[Environment]::SetEnvironmentVariable("TCC_RAIZ_SAIDA", "C:\tcc-runs", "User")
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
powershell -NoProfile -Command '"sonda" | Out-File "C:\tcc-runs\.sonda"; Remove-Item "C:\tcc-runs\.sonda"'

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
| Pacotes resolvidos | 107 no lock; 37 instalados no ambiente padrão + `dev` |
| Testes | `pytest==9.2.0` (grupo `dev`) |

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
