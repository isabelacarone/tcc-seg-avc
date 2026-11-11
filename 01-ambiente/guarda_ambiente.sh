#!/usr/bin/env bash
# Guarda de pre-condicao do ambiente (D-12 e blocker de ordenacao da Phase 1).
#
# POR QUE ESTA GUARDA EXISTE
# --------------------------
# O repositorio vive dentro da pasta sincronizada do OneDrive, e o ambiente
# virtual do projeto passa de 5 GB (a wheel do torch cu130 sozinha tem 1,99 GB).
# O OneDrive nao le `.gitignore`: um `.venv` criado na raiz seria sincronizado.
# A variavel `UV_PROJECT_ENVIRONMENT` move o venv para fora do sync, mas o
# escopo `User` de uma variavel de ambiente do Windows NUNCA e herdado por um
# processo ja em execucao. Logo, qualquer invocacao de `uv` precisa carregar
# esta guarda na MESMA invocacao de shell:
#
#     source 01-ambiente/guarda_ambiente.sh && uv sync
#
# A guarda falha fechado: na duvida, aborta antes de o `uv` escrever qualquer
# coisa. Vale igualmente para `uv lock`, `uv sync`, `uv export` e `uv run`.
#
# CONTRATO DE TERMINACAO
# ----------------------
# O script e usado nas duas formas, `source` e `bash`. Por isso o corpo vive
# numa funcao e o encerramento usa `return`, nunca `exit`: um `exit` dentro de
# um script sourcado mataria o shell de quem o chamou. Tambem nao se usa
# `set -e`, que vazaria para o shell chamador. Uma guarda que derruba o shell
# do executor por uma checagem benigna seria um modo de falha proprio.
#
# PRECEDENCIA DE LEITURA
# ----------------------
# Vale o valor ja presente no ambiente do processo, quando houver; o escopo
# `User` do Windows e consultado apenas quando a variavel do processo esta
# ausente ou vazia. Isso preserva override legitimo e torna a guarda testavel
# (da para injetar um valor invalido no processo e observar a falha).
#
# LIMITE CONHECIDO
# ----------------
# A rejeicao por substring `OneDrive` e HEURISTICA: pega a configuracao padrao
# do Windows, nao uma pasta sincronizada com nome arbitrario. Ver a nota em
# 01-ambiente/AMBIENTE.md e a confirmacao visual exigida na Task 5.

_guarda_ler_escopo_usuario() {
    local nome="$1"
    # O script de -Command fica entre aspas SIMPLES: com aspas duplas o bash
    # expandiria $env:... para vazio antes de o PowerShell ver o script. O nome
    # da variavel chega pelo ambiente do processo porque -Command nao vincula
    # argumentos posicionais a $args.
    GUARDA_NOME_VARIAVEL="$nome" powershell -NoProfile -Command \
        '[Environment]::GetEnvironmentVariable($env:GUARDA_NOME_VARIAVEL, "User")' \
        2>/dev/null | tr -d '\r'
}

_guarda_resolver_variavel() {
    local nome="$1"
    local valor="${!nome}"

    if [ -z "$valor" ]; then
        valor="$(_guarda_ler_escopo_usuario "$nome")"
    fi

    valor="${valor%$'\r'}"

    if [ -z "$valor" ]; then
        echo "guarda_ambiente: $nome esta vazia no processo e no escopo User." >&2
        echo "guarda_ambiente: defina-a antes de invocar qualquer comando uv." >&2
        return 1
    fi

    if [ "${valor#*OneDrive}" != "$valor" ]; then
        echo "guarda_ambiente: $nome aponta para dentro do OneDrive; recebido $valor" >&2
        return 1
    fi

    export "$nome=$valor"
    echo "guarda_ambiente: $nome=$valor"
    return 0
}

_guarda_ambiente() {
    local raiz_repositorio
    raiz_repositorio="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1

    if [ -d "$raiz_repositorio/.venv" ]; then
        echo "guarda_ambiente: existe um diretorio .venv na raiz do repositorio" >&2
        echo "guarda_ambiente: ele estaria dentro do sync do OneDrive; remova-o" >&2
        echo "guarda_ambiente: recebido $raiz_repositorio/.venv" >&2
        return 1
    fi

    _guarda_resolver_variavel UV_PROJECT_ENVIRONMENT || return 1
    _guarda_resolver_variavel TCC_RAIZ_SAIDA || return 1

    return 0
}

_guarda_ambiente
