<#
Agendamento one-shot da rodada noturna do nnU-Net (Phase 4, plano 04-06).

JANELA DE GPU
  Decisao da pesquisadora em 2026-11-17: o treino longo so ocupa a GPU das
  18:30 as 08:00 do dia seguinte. Este script registra DUAS tarefas no
  Agendador do Windows, ambas de disparo unico na data pedida:
    TCC-nnUNet-rodada  18:30 da data   bash -l rodada_noturna_nnunet.sh <inicio|retomada>
    TCC-nnUNet-parar   08:00 seguinte  bash -l rodada_noturna_nnunet.sh parar
  -Dataset <nome> (opcional, ex.: Dataset502_AVCTC2D, protocolo v2) acrescenta
  --dataset <nome> as duas acoes; sem ele as acoes sao as do Dataset501.
  Quem impoe a janela e o lancador (recusa fora de 18:30-08:00, codigo 3); o
  agendamento so o dispara na hora certa e garante a parada.

POR QUE Register-ScheduledTask E NAO schtasks /SD
  A data do schtasks depende do formato regional (dd/mm/aaaa em pt-BR): o
  mesmo comando agenda dias diferentes em maquinas diferentes. O schtasks
  tambem nao expoe as opcoes de bateria. Com ParseExact "yyyy-MM-dd" a data e
  inequivoca.

ESCOLHAS DELIBERADAS
  - Sem -StartWhenAvailable: uma rodada perdida (maquina desligada as 18:30)
    NAO dispara depois; e o lancador recusaria fora da janela de qualquer modo.
  - Nunca sobrescreve tarefa existente (sem -Force): use -Remover antes.
  - Principal Interactive, RunLevel Limited, sem senha guardada: a tarefa so
    roda com a usuaria logada (tela bloqueada serve, sessao encerrada nao).
  - -Remover confere, depois de remover, que as duas tarefas estao ausentes.

USO
  powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data 2026-11-18 -Modo inicio -Simular
  powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data 2026-11-18 -Modo retomada
  powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Remover

Arquivo em ASCII de proposito: o Windows PowerShell 5.1 le .ps1 sem BOM como
ANSI e corromperia acentos.
#>

[CmdletBinding()]
param(
    [string]$Data,

    [ValidateSet("inicio", "retomada")]
    [string]$Modo,

    [ValidatePattern('^Dataset[0-9]{3}_[A-Za-z0-9]+$')]
    [string]$Dataset,

    [switch]$Simular,

    [switch]$Remover
)

$ErrorActionPreference = "Stop"

$NomeRodada = "TCC-nnUNet-rodada"
$NomeParada = "TCC-nnUNet-parar"
$Bash = "C:\Program Files\Git\bin\bash.exe"
$Script = Join-Path $PSScriptRoot "rodada_noturna_nnunet.sh"
$Repositorio = Split-Path -Parent $PSScriptRoot

function Falhar([string]$Mensagem) {
    [Console]::Error.WriteLine("agendar_rodada: $Mensagem")
    exit 1
}

function Tarefa-Existe([string]$Nome) {
    $null -ne (Get-ScheduledTask -TaskName $Nome -ErrorAction SilentlyContinue)
}

# --- Remocao -------------------------------------------------------------------

if ($Remover) {
    foreach ($nome in @($NomeRodada, $NomeParada)) {
        if (Tarefa-Existe $nome) {
            if ($Simular) {
                Write-Output "agendar_rodada: simulado; removeria $nome"
            } else {
                Unregister-ScheduledTask -TaskName $nome -Confirm:$false
                Write-Output "agendar_rodada: $nome removida"
            }
        } else {
            Write-Output "agendar_rodada: $nome ja estava ausente"
        }
    }
    if ($Simular) { exit 0 }
    $restantes = @($NomeRodada, $NomeParada) | Where-Object { Tarefa-Existe $_ }
    if ($restantes) {
        Falhar "tarefas ainda presentes apos a remocao: $($restantes -join ', ')"
    }
    Write-Output "agendar_rodada: tarefas removidas e ausentes"
    exit 0
}

# --- Pre-condicoes do agendamento ------------------------------------------------

if (-not $Data) { Falhar "informe -Data yyyy-MM-dd (ou use -Remover)" }
if (-not $Modo) { Falhar "informe -Modo inicio|retomada" }
if (-not (Test-Path -LiteralPath $Bash)) { Falhar "Git Bash nao encontrado; recebido $Bash" }
if (-not (Test-Path -LiteralPath $Script)) { Falhar "lancador nao encontrado; recebido $Script" }

try {
    $dia = [datetime]::ParseExact($Data, "yyyy-MM-dd", [Globalization.CultureInfo]::InvariantCulture)
} catch {
    Falhar "data invalida (esperado yyyy-MM-dd); recebido $Data"
}

$inicio = $dia.Date.AddHours(18).AddMinutes(30)
$parada = $dia.Date.AddDays(1).AddHours(8)

if ($inicio -le (Get-Date)) {
    Falhar "o inicio $($inicio.ToString('yyyy-MM-dd HH:mm')) da data $Data ja passou; escolha uma data futura"
}

foreach ($nome in @($NomeRodada, $NomeParada)) {
    if (Tarefa-Existe $nome) {
        Falhar "a tarefa $nome ja existe; nada foi sobrescrito. Rode com -Remover antes de agendar de novo"
    }
}

# --- Definicao das tarefas -----------------------------------------------------

$sufixoDataset = ""
if ($Dataset) { $sufixoDataset = " --dataset $Dataset" }
$argRodada = "-l `"$Script`" $Modo$sufixoDataset"
$argParada = "-l `"$Script`" parar$sufixoDataset"

$acaoRodada = New-ScheduledTaskAction -Execute $Bash -Argument $argRodada -WorkingDirectory $Repositorio
$acaoParada = New-ScheduledTaskAction -Execute $Bash -Argument $argParada -WorkingDirectory $Repositorio

$gatilhoRodada = New-ScheduledTaskTrigger -Once -At $inicio
$gatilhoParada = New-ScheduledTaskTrigger -Once -At $parada

$configuracoes = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -WakeToRun `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 14)

$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Write-Output "agendar_rodada: $NomeRodada  gatilho unico $($inicio.ToString('yyyy-MM-dd HH:mm'))"
Write-Output "agendar_rodada:   acao: `"$Bash`" $argRodada  (em $Repositorio)"
Write-Output "agendar_rodada: $NomeParada  gatilho unico $($parada.ToString('yyyy-MM-dd HH:mm'))"
Write-Output "agendar_rodada:   acao: `"$Bash`" $argParada  (em $Repositorio)"
Write-Output "agendar_rodada: configuracoes: bateria permitida, acordar para rodar, instancias IgnoreNew, limite 14 h, sem StartWhenAvailable"
Write-Output "agendar_rodada: principal: $env:USERNAME, Interactive, Limited (exige sessao logada)"

if ($Simular) {
    Write-Output "agendar_rodada: simulado; nenhuma tarefa foi registrada"
    exit 0
}

# --- Registro real (so depois da aprovacao da pesquisadora, plano 04-08) --------

Register-ScheduledTask -TaskName $NomeRodada -Action $acaoRodada -Trigger $gatilhoRodada `
    -Settings $configuracoes -Principal $principal | Out-Null
Register-ScheduledTask -TaskName $NomeParada -Action $acaoParada -Trigger $gatilhoParada `
    -Settings $configuracoes -Principal $principal | Out-Null

foreach ($nome in @($NomeRodada, $NomeParada)) {
    $info = Get-ScheduledTaskInfo -TaskName $nome
    Write-Output "agendar_rodada: $nome registrada; proxima execucao $($info.NextRunTime.ToString('yyyy-MM-dd HH:mm'))"
}
exit 0
