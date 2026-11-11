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
