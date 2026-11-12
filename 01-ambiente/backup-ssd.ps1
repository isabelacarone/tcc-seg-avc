<#
Backup local do projeto TCC para SSD externo.

Terceira perna da estrategia de backup: maquina (C:\dev\uvv\tcc) + GitHub (codigo e
escrita, repo privado) + SSD (TUDO, inclusive a base de 1,5 GB que por decisao
do protocolo nao vai para o git).

O que copia:
  1. Espelho completo de C:\dev\uvv\tcc, incluindo .git e a base gitignored.
  2. Clone --mirror do repositorio (cinto de seguranca: se o .git da copia
     corromper, o mirror ainda reconstroi todo o historico).
  3. Verificacao da base copiada contra o manifesto SHA-256 (D-10) — o backup
     so vale se os bytes no SSD forem os bytes certos.

Uso:
  powershell -File backup-tcc-ssd.ps1 -Destino E:
  powershell -File backup-tcc-ssd.ps1 -Destino E: -PularVerificacao

Seguranca: usa robocopy /MIR, que APAGA no destino o que nao existe na origem.
Para nao destruir dados alheios, o script escreve um marcador na pasta de
destino e se recusa a espelhar sobre uma pasta que tenha conteudo sem esse
marcador.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Destino,

    [string]$Origem = "C:\dev\uvv\tcc",

    [switch]$PularVerificacao
)

$ErrorActionPreference = "Stop"
$inicio = Get-Date

# --- Pre-condicoes -----------------------------------------------------------

if (-not (Test-Path -LiteralPath $Origem)) {
    throw "Origem nao encontrada: $Origem"
}

# Aceita "E:", "E:\" ou um caminho completo ja apontando para a pasta de backup.
if ($Destino -match '^[A-Za-z]:\\?$') {
    $raizDestino = $Destino.TrimEnd('\') + '\'
    $pastaBackup = Join-Path $raizDestino "backup-tcc"
} else {
    $raizDestino = [System.IO.Path]::GetPathRoot($Destino)
    $pastaBackup = $Destino
}

if (-not (Test-Path -LiteralPath $raizDestino -ErrorAction SilentlyContinue)) {
    throw "Destino nao montado: $raizDestino -- conecte o SSD e confira a letra com Get-Volume"
}

if ($raizDestino.TrimEnd('\') -ieq (Split-Path -Qualifier $Origem)) {
    throw "Destino esta no mesmo disco da origem ($raizDestino) -- um backup no mesmo disco nao protege de nada"
}

if ($pastaBackup -like "*OneDrive*") {
    throw "Destino dentro do OneDrive ($pastaBackup) -- o projeto foi deliberadamente tirado de pasta sincronizada"
}

# Espaco: origem + folga de 15% para o mirror do git e metadados.
$bytesOrigem = (Get-ChildItem -LiteralPath $Origem -Recurse -File -Force -ErrorAction SilentlyContinue |
    Measure-Object -Property Length -Sum).Sum
$precisaGB = [math]::Round(($bytesOrigem * 1.15) / 1GB, 2)
$volume = Get-Volume -DriveLetter $raizDestino.Substring(0, 1) -ErrorAction SilentlyContinue
if ($volume) {
    $livreGB = [math]::Round($volume.SizeRemaining / 1GB, 2)
    if ($livreGB -lt $precisaGB) {
        throw "Espaco insuficiente no destino: $livreGB GB livres, precisa de ~$precisaGB GB"
    }
    Write-Host "Destino: $pastaBackup ($livreGB GB livres, backup precisa de ~$precisaGB GB)"
}

# Guarda do /MIR: nao espelhar sobre pasta com conteudo de terceiros.
#
# O marcador e escrito ANTES da copia, nao depois. Ele responde "esta pasta e
# minha?", nao "o ultimo backup terminou?". Escrever so no fim faria uma
# execucao interrompida trancar o script para fora da propria pasta que ela
# acabou de criar -- foi o que aconteceu na primeira rodada.
$marcador = Join-Path $pastaBackup ".backup-tcc.json"
if (Test-Path -LiteralPath $pastaBackup) {
    $temConteudo = @(Get-ChildItem -LiteralPath $pastaBackup -Force -ErrorAction SilentlyContinue).Count -gt 0
    if ($temConteudo -and -not (Test-Path -LiteralPath $marcador)) {
        throw "A pasta $pastaBackup tem conteudo mas nao tem o marcador .backup-tcc.json. robocopy /MIR apagaria esse conteudo. Escolha outra pasta com -Destino <caminho> ou esvazie essa."
    }
} else {
    New-Item -ItemType Directory -Path $pastaBackup -Force | Out-Null
}

# Reivindica a pasta imediatamente, para que uma interrupcao nao se autobloqueie.
if (-not (Test-Path -LiteralPath $marcador)) {
    [ordered]@{
        origem = $Origem
        quando = (Get-Date).ToString("o")
        estado = "em andamento (primeira rodada)"
    } | ConvertTo-Json | Set-Content -LiteralPath $marcador -Encoding utf8
}

# --- 1. Espelho dos arquivos -------------------------------------------------

$pastaArvore = Join-Path $pastaBackup "tcc"
$log = Join-Path $pastaBackup "robocopy-ultimo.log"

Write-Host ""
Write-Host "[1/3] Espelhando $Origem -> $pastaArvore (inclui .git e a base)..."

# /MIR espelha (copia novos/alterados, remove o que saiu da origem).
# /XD exclui caches reconstrutiveis: nao sao dados, so inflam o backup.
# /DST corrige a hora no horario de verao; /R:2 /W:2 nao travam em arquivo preso.
$argsRobocopy = @(
    $Origem, $pastaArvore,
    "/MIR", "/DST", "/R:2", "/W:2", "/MT:8",
    "/XD", "__pycache__", ".pytest_cache", ".mypy_cache",
    "/NFL", "/NDL", "/NP",
    "/LOG:$log"
)
& robocopy @argsRobocopy | Out-Null
$codigoRobocopy = $LASTEXITCODE

# robocopy: 0-7 = sucesso (0 nada a fazer, 1 copiou, 2 extras removidos, 4 incompativeis).
# >= 8 = falha real de copia.
if ($codigoRobocopy -ge 8) {
    throw "robocopy falhou com codigo $codigoRobocopy -- veja $log"
}
Write-Host "      ok (codigo robocopy $codigoRobocopy; log em $log)"

# --- 2. Mirror do repositorio git -------------------------------------------

$mirror = Join-Path $pastaBackup "tcc-git-mirror.git"
Write-Host "[2/3] Atualizando mirror do git -> $mirror ..."

# NAO usar 2>&1 aqui: no Windows PowerShell 5.1 isso embrulha cada linha de
# stderr do git num ErrorRecord (NativeCommandError) e aborta o script, mesmo
# com o git retornando 0 -- e o git escreve progresso normal em stderr.
if (Test-Path -LiteralPath (Join-Path $mirror "HEAD")) {
    # Reaponta o remoto para a origem ATUAL antes de buscar. Sem isso, mover o
    # repositorio de pasta faz o mirror continuar buscando no caminho antigo e
    # falhar com "does not appear to be a git repository" - aconteceu na mudanca
    # de C:\tcc para C:\dev\uvv\tcc.
    & git --git-dir=$mirror remote set-url origin $Origem | Out-Null
    & git --git-dir=$mirror remote update --prune | Out-Null
} else {
    if (Test-Path -LiteralPath $mirror) { Remove-Item -LiteralPath $mirror -Recurse -Force }
    & git clone --mirror $Origem $mirror | Out-Null
}
if ($LASTEXITCODE -ne 0) { throw "mirror do git falhou (codigo $LASTEXITCODE)" }

$commits = (& git --git-dir=$mirror rev-list --count --all).Trim()
Write-Host "      ok ($commits commits no mirror)"

# --- 3. Verificacao de integridade da base copiada ---------------------------

$manifesto = Join-Path $pastaArvore "02-dados\manifesto_integridade.csv"
$verificador = Join-Path $pastaArvore "04-experimentos\integridade\verificar_integridade.py"
$baseCopiada = Join-Path $pastaArvore "02-dados\dataset"
$resultadoVerificacao = "pulada"

if ($PularVerificacao) {
    Write-Host "[3/3] Verificacao da base PULADA por -PularVerificacao"
} elseif (-not (Test-Path -LiteralPath $baseCopiada)) {
    Write-Host "[3/3] Base nao encontrada na copia -- nada a verificar"
    $resultadoVerificacao = "sem base"
} else {
    Write-Host "[3/3] Verificando a base no SSD contra o manifesto SHA-256 (demora; le 1,5 GB)..."
    $python = if ($env:UV_PROJECT_ENVIRONMENT) {
        Join-Path $env:UV_PROJECT_ENVIRONMENT "Scripts\python.exe"
    } else { "python" }
    if (-not (Test-Path -LiteralPath $python)) { $python = "python" }

    & $python $verificador $baseCopiada $manifesto
    if ($LASTEXITCODE -eq 0) {
        Write-Host "      ok -- a base no SSD confere byte a byte com o manifesto"
        $resultadoVerificacao = "ok"
    } else {
        Write-Warning "A base no SSD DIVERGE do manifesto (codigo $LASTEXITCODE). O backup dos arquivos existe, mas NAO esta validado -- veja as categorias acima."
        $resultadoVerificacao = "divergente"
    }
}

# --- Marcador e resumo -------------------------------------------------------

$duracao = [math]::Round(((Get-Date) - $inicio).TotalMinutes, 1)
$commitAtual = (& git -C $Origem rev-parse HEAD).Trim()

[ordered]@{
    origem              = $Origem
    quando              = (Get-Date).ToString("o")
    commit              = $commitAtual
    commits_no_mirror   = $commits
    codigo_robocopy     = $codigoRobocopy
    verificacao_da_base = $resultadoVerificacao
    duracao_minutos     = $duracao
} | ConvertTo-Json | Set-Content -LiteralPath $marcador -Encoding utf8

Write-Host ""
Write-Host "Backup concluido em $duracao min"
Write-Host "  arvore:  $pastaArvore"
Write-Host "  mirror:  $mirror"
Write-Host "  commit:  $commitAtual"
Write-Host "  base:    $resultadoVerificacao"
