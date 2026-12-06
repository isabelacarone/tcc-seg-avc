# Proveniência dos artefatos do nnU-Net no protocolo v2 (D-81, Phase 06.1)

Estes arquivos **não** são editados à mão. São cópias, com nome estável, do que o nnU-Net decidiu
sozinho para o `Dataset502_AVCTC2D`, o dataset reconvertido a partir do split v2 (agrupado por
pseudo-paciente, congelado em `dea9620`). Os do v1 (`Dataset501_AVCTC2D`) ficam intactos em
`04-experimentos/configuracoes/nnunet/`.

**Plano recalculado no 502; igual ao do 501 exceto a janela de intensidade (D-81).** O fingerprint
depende das hemorragias de treino e validação, que mudaram com o split; o plano
`nnUNetPlans_6GB` foi recalculado, e o teste `test_artefatos_nnunet_v2.py` prova que nenhuma outra
chave do `plans.json` mudou. A medição de VRAM do `04-MEDICAO.md` (pico de treino 4.587 MiB,
validação 1.683 MiB, teto 5.632 MiB) continua valendo.

## Comandos que geraram os originais

Executados em 2026-12-03, só em CPU (nenhum processo de GPU), sobre o split v2 congelado em
`dea9620` e com o código no commit `f5b1a31`. nnunetv2 2.8.1, torch 2.14.1+cu130, SimpleITK 2.5.7.
`$nnUNet_raw` e `$nnUNet_preprocessed` são resolvidos por `01-ambiente/guarda_nnunet.sh`
(`C:\dev\uvv\tcc-runs\nnunet\`, que é uma junção para `D:\tcc-runs\nnunet\`).

```bash
# 1. conversão (3 min): 2.275 casos = 2 x 664 Bleeding de treino + 947 de validação
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet python 04-experimentos/nnunet_trilha_b/conversao.py \
  --config 04-experimentos/configuracoes/unet-base-v2.yaml --destino "$nnUNet_raw/Dataset502_AVCTC2D"

# 2. splits_final.json (fold 0 único), nos dois lugares
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet python 04-experimentos/nnunet_trilha_b/splits.py \
  --config 04-experimentos/configuracoes/unet-base-v2.yaml --destino-raw "$nnUNet_raw/Dataset502_AVCTC2D" \
  --destino-versionado 02-dados/splits/v2/nnunet/splits_final.json

# 3. planejamento e pré-processamento (CPU, 9 min)
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_plan_and_preprocess \
  -d 502 -c 2d -gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB \
  --verify_dataset_integrity -npfp 4 -np 4 --clean
```

Log do passo 3: `C:\dev\uvv\tcc-runs\nnunet\plan_and_preprocess-06.1-14.log` (fora do git). O
`--clean` só limpa o `Dataset502_AVCTC2D`; nenhum artefato do `Dataset501_AVCTC2D` (raw,
preprocessed, results) foi alterado, e o `splits_final.json` do v1 segue com sha256
iniciando em `6f1a79d4c9ba` (travado por teste).

## De onde veio cada cópia

| Arquivo versionado | Caminho de origem | Comando |
|---|---|---|
| `plans.json` | `$nnUNet_preprocessed/Dataset502_AVCTC2D/nnUNetPlans_6GB.json` | `cp` |
| `dataset_fingerprint.json` | `$nnUNet_preprocessed/Dataset502_AVCTC2D/dataset_fingerprint.json` | `cp` |
| `dataset.json` | `$nnUNet_raw/Dataset502_AVCTC2D/dataset.json` | `cp` (escrito por `conversao.py`) |
| `../../../02-dados/splits/v2/nnunet/splits_final.json` | gerado pelo passo 2 | `splits.py` |

O nnU-Net, no Windows, grava `plans.json` e `dataset_fingerprint.json` com fim de linha CRLF; as
duas cópias foram normalizadas para LF (`sed 's/\r$//'`), que é o que o `.gitattributes`
(`*.json text eol=lf`) manda e o que o v1 tem. O conteúdo JSON é o mesmo.

## Contagens

| Conjunto | Casos |
|---|---|
| treino (1:1) | 1.328 = 664 Bleeding + 664 Normal (semente 42, `selecionar_casos`) |
| validação | 947 = 142 Bleeding + 165 Ischemia + 640 Normal (a validação v2 inteira) |
| `imagesTr` / `labelsTr` | 2.275 / 2.275 |
| teste v2 em train/val | 0 (travado por teste) |

Rótulo zerado em todo caso que não é Bleeding (CR-01): 0 labels não vazios em 1.469 casos
não-Bleeding. Spacing e shape são uniformes (`(999, 1, 1)` e `(1, 512, 512)`), como no v1.

## O que o planejador decidiu (igual ao v1)

- `patch_size = [512, 512]`, `batch_size = 8`, 8 estágios, `normalization_schemes == ["CTNormalization"]`
- `configurations` contém apenas `2d`

## Equivalência com o plano do 501

Diferenças campo a campo entre o `plans.json` do 501 e o do 502 (todas as demais chaves, em
qualquer profundidade, são idênticas):

| Chave | 501 (v1) | 502 (v2) |
|---|---|---|
| `dataset_name` | `Dataset501_AVCTC2D` | `Dataset502_AVCTC2D` |
| `foreground_intensity_properties_per_channel.0.mean` | 51,4657 | 51,0702 |
| `foreground_intensity_properties_per_channel.0.std` | 18,6759 | 18,8882 |
| `foreground_intensity_properties_per_channel.0.percentile_00_5` | 15,0 | 16,0 |

`median`, `min`, `max` e `percentile_99_5` do fingerprint são iguais (51,0; −146,0; 1356,0; 89,0).

## Janela HU efetiva do nnU-Net v2 (D-58)

Do `dataset_fingerprint.json` versionado, canal 0, em HU (a intensidade não é tocada na conversão):

| Estatística | Valor (HU) |
|---|---|
| `mean` | 51,0702 |
| `std` | 18,8882 |
| `percentile_00_5` | 16,0 |
| `percentile_99_5` | 89,0 |
| `median` | 51,0 |
| `min` | −146,0 |
| `max` | 1356,0 |

A `CTNormalization` clipa em [`percentile_00_5`, `percentile_99_5`] = **[16, 89] HU** e então
subtrai `mean` e divide por `std` (no v1, [15, 89] HU). As estatísticas vêm só dos pixels de
hemorragia anotada das imagens `Bleeding` de treino **e** de validação (no nnU-Net a validação
vive em `imagesTr`), como no v1.

## Lançador da noite 1 (U-Net v2 e ResNets v2)
Os dois scripts abaixo vivem **fora do git**, em `C:/dev/uvv/tcc-runs/rodada-v2/` (artefato operacional, molde de `trilha-a/rodada_trilha_a.sh`). O texto integral e o sha256 estão aqui para que o rastro exista (T-06.1-54). Recusam começar fora de 18:30–08:00 (código 3), têm `--simular`, rodam a U-Net e depois as ResNets binária, ternária e subtipo (sempre com os YAMLs `-v2`) e param no primeiro erro. O prazo das ResNets é 07:45 do fim da janela (15 min antes das 08:00, para a calibração do limiar caber na janela); a tarefa de parada das 08:00 é a rede de segurança. A noite 2 (nnU-Net 502) usa os scripts versionados `01-ambiente/rodada_noturna_nnunet.sh --dataset Dataset502_AVCTC2D` e `01-ambiente/agendar_rodada_nnunet.ps1 -Dataset Dataset502_AVCTC2D`, sem lançador novo.

### `rodada_v2.sh`

sha256: `90166f86fae904ab65a3d9b83695e1fd9e4f2b16622638a9e3346b2b1252d658`

````bash
#!/usr/bin/env bash
# Rodada noturna v2, noite 1 (Phase 06.1, plano 14): U-Net v2 -> ResNet binaria ->
# ternaria -> subtipo, uma por vez, sempre com os YAMLs -v2. Fora do git de
# proposito (artefato operacional, molde de trilha-a/rodada_trilha_a.sh); o texto
# e o sha256 ficam no PROVENIENCIA.md de 04-experimentos/configuracoes/nnunet-v2/.
#
# USO
#     bash rodada_v2.sh [--simular] [--a-partir-de {unet|binaria|ternaria|subtipo}]
#
# JANELA DE GPU (decisao da pesquisadora, 2026-11-17): so das 18:30 as 08:00 do dia
# seguinte. Fora dela o script recusa com codigo 3, seja disparo manual ou tarefa
# atrasada. `TCC_AGORA_HHMM` so vale com --simular (sem --simular, codigo 6).
#
# PRAZO DAS RESNETS: 07:45 do fim da janela (15 min antes das 08:00, para a
# calibracao do limiar terminar dentro da janela). A U-Net nao tem --prazo; ela
# leva <= ~4h30 e comeca primeiro. Para no primeiro erro (codigo != 0), sem
# seguir para a etapa seguinte. --a-partir-de repete a noite depois de uma falha.
#
# CODIGOS: 0 ok/simulado | 1 uso invalido | 2 guarda/uv falhou | 3 fora da janela
#          4 etapa falhou ou faltou tempo | 6 TCC_AGORA_HHMM sem --simular

SIMULAR=0
A_PARTIR=unet
while [ $# -gt 0 ]; do
  case "$1" in
    --simular) SIMULAR=1; shift ;;
    --a-partir-de)
      [ $# -ge 2 ] || { echo "uso: rodada_v2.sh [--simular] [--a-partir-de etapa]" >&2; exit 1; }
      A_PARTIR="$2"; shift 2 ;;
    *) echo "uso: rodada_v2.sh [--simular] [--a-partir-de etapa]" >&2; exit 1 ;;
  esac
done
case "$A_PARTIR" in
  unet|binaria|ternaria|subtipo) ;;
  *) echo "rodada_v2: --a-partir-de invalido; recebido '$A_PARTIR'" >&2; exit 1 ;;
esac

if [ -n "${TCC_AGORA_HHMM+definida}" ] && [ "$SIMULAR" -ne 1 ]; then
  echo "rodada_v2: TCC_AGORA_HHMM so vale com --simular; recebido $TCC_AGORA_HHMM" >&2
  exit 6
fi

if [ "$SIMULAR" -eq 1 ] && [ -n "${TCC_AGORA_HHMM:-}" ]; then
  HHMM="$TCC_AGORA_HHMM"
else
  HHMM="$(date +%H%M)"
fi
if ! [[ "$HHMM" =~ ^([01][0-9]|2[0-3])[0-5][0-9]$ ]]; then
  echo "rodada_v2: hora invalida (esperado HHMM); recebido $HHMM" >&2
  exit 1
fi
if ! [ $((10#$HHMM)) -ge 1830 ] && ! [ $((10#$HHMM)) -lt 800 ]; then
  echo "rodada_v2: fora da janela de GPU (18:30-08:00); agora sao ${HHMM:0:2}:${HHMM:2:2}" >&2
  exit 3
fi
echo "rodada_v2: janela de GPU ok (${HHMM:0:2}:${HHMM:2:2} dentro de 18:30-08:00)"

# 08:00 do fim da janela: amanha se ja passou das 18:30, hoje se e madrugada.
if [ $((10#$HHMM)) -ge 1830 ]; then
  FIM_JANELA="$(date -d 'tomorrow 07:45' +%Y-%m-%dT%H:%M)"
else
  FIM_JANELA="$(date -d 'today 07:45' +%Y-%m-%dT%H:%M)"
fi
PRAZO="$FIM_JANELA"

LOGS="/c/dev/uvv/tcc-runs/rodada-v2"
RAIZ="/c/dev/uvv/tcc"
cd "$RAIZ" || exit 1
CARIMBO="$(date +%Y%m%d-%H%M%S)"

ETAPAS=(unet binaria ternaria subtipo)
comando_da_etapa() {
  case "$1" in
    unet)
      echo "uv run python -u 04-experimentos/treinamento/execucao.py --config 04-experimentos/configuracoes/unet-base-v2.yaml --exigir-arvore-limpa" ;;
    *)
      echo "uv run python -u 04-experimentos/treinamento/execucao_classificacao.py --config 04-experimentos/configuracoes/resnet50-$1-v2.yaml --exigir-arvore-limpa --prazo $PRAZO" ;;
  esac
}

if [ "$SIMULAR" -eq 1 ]; then
  echo "rodada_v2: simulado; nada e executado (prazo das ResNets $PRAZO)"
  ativo=0
  for etapa in "${ETAPAS[@]}"; do
    [ "$etapa" = "$A_PARTIR" ] && ativo=1
    [ "$ativo" -eq 1 ] || continue
    echo "etapa $etapa: $(comando_da_etapa "$etapa")"
    echo "  log: $LOGS/$etapa-$CARIMBO.log"
  done
  exit 0
fi

# shellcheck disable=SC1091
source 01-ambiente/guarda_ambiente.sh || { echo "rodada_v2: guarda_ambiente recusou" >&2; exit 2; }
command -v uv >/dev/null 2>&1 || { echo "rodada_v2: uv ausente do PATH" >&2; exit 2; }
mkdir -p "$LOGS" || exit 2
export PYTHONUNBUFFERED=1 PYTHONUTF8=1

{
  echo "inicio $(date -Iseconds)"
  echo "commit $(git rev-parse HEAD 2>&1)"
  echo "git status --porcelain: $(git status --porcelain 2>/dev/null | wc -l | tr -d ' ') linhas"
  echo "gpu $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1)"
  echo "a partir de $A_PARTIR; prazo das resnets $PRAZO"
} >> "$LOGS/rodada-$CARIMBO.log"

ativo=0
for etapa in "${ETAPAS[@]}"; do
  [ "$etapa" = "$A_PARTIR" ] && ativo=1
  [ "$ativo" -eq 1 ] || continue
  if [ "$etapa" != "unet" ]; then
    agora=$(date +%s); limite=$(date -d "$PRAZO" +%s)
    if [ $((limite - agora)) -lt 900 ]; then
      echo "faltou tempo para $etapa: menos de 15 min ate o prazo ($(date -Iseconds))" >> "$LOGS/rodada-$CARIMBO.log"
      echo "rodada_v2: faltou tempo para $etapa; repita com --a-partir-de $etapa em outra noite" >&2
      exit 4
    fi
  fi
  echo "comeca $etapa $(date -Iseconds)" >> "$LOGS/rodada-$CARIMBO.log"
  # shellcheck disable=SC2046
  $(comando_da_etapa "$etapa") > "$LOGS/$etapa-$CARIMBO.log" 2>&1
  codigo=$?
  echo "termina $etapa codigo $codigo $(date -Iseconds)" >> "$LOGS/rodada-$CARIMBO.log"
  if [ "$codigo" -ne 0 ]; then
    echo "rodada_v2: $etapa falhou (codigo $codigo); parando. Repita com --a-partir-de $etapa" >&2
    exit 4
  fi
done
echo "fim $(date -Iseconds)" >> "$LOGS/rodada-$CARIMBO.log"
exit 0
````

### `agendar_rodada_v2.ps1`

sha256: `10ddfaa1299db14c832330a93af49e3703c00325f64bd0dae99ffe0a2bab8b3f`

````powershell
<#
Agendamento one-shot da noite 1 do retreino v2 (Phase 06.1, plano 14): U-Net +
tres ResNets. Fora do git de proposito; texto e sha256 no PROVENIENCIA.md de
04-experimentos/configuracoes/nnunet-v2/. Molde: agendar_rodada_nnunet.ps1.

Registra DUAS tarefas de disparo unico:
  TCC-RodadaV2-noite1         18:30 da data   bash -l rodada_v2.sh
  TCC-RodadaV2-noite1-parar   08:00 seguinte  encerra rodada_v2 e os treinos v2
Quem impoe a janela e o lancador (codigo 3 fora de 18:30-08:00). Sem
-StartWhenAvailable (rodada perdida nao dispara depois), sem -Force (nunca
sobrescreve tarefa existente; use -Remover antes), principal Interactive/Limited.

USO
  powershell -NoProfile -ExecutionPolicy Bypass -File agendar_rodada_v2.ps1 -Data 2026-12-04 -Simular
  powershell -NoProfile -ExecutionPolicy Bypass -File agendar_rodada_v2.ps1 -Data 2026-12-04
  powershell -NoProfile -ExecutionPolicy Bypass -File agendar_rodada_v2.ps1 -Remover
  (-APartirDe unet|binaria|ternaria|subtipo repete a noite depois de uma falha)

ASCII de proposito: o PowerShell 5.1 le .ps1 sem BOM como ANSI.
#>

[CmdletBinding()]
param(
    [string]$Data,

    [ValidateSet("unet", "binaria", "ternaria", "subtipo")]
    [string]$APartirDe,

    [switch]$Simular,

    [switch]$Remover
)

$ErrorActionPreference = "Stop"

$NomeRodada = "TCC-RodadaV2-noite1"
$NomeParada = "TCC-RodadaV2-noite1-parar"
$Bash = "C:\Program Files\Git\bin\bash.exe"
$Dir = "C:\dev\uvv\tcc-runs\rodada-v2"
$Script = Join-Path $Dir "rodada_v2.sh"
$Repositorio = "C:\dev\uvv\tcc"

function Falhar([string]$Mensagem) {
    [Console]::Error.WriteLine("agendar_rodada_v2: $Mensagem")
    exit 1
}

function Tarefa-Existe([string]$Nome) {
    $null -ne (Get-ScheduledTask -TaskName $Nome -ErrorAction SilentlyContinue)
}

if ($Remover) {
    foreach ($nome in @($NomeRodada, $NomeParada)) {
        if (Tarefa-Existe $nome) {
            if ($Simular) {
                Write-Output "agendar_rodada_v2: simulado; removeria $nome"
            } else {
                Unregister-ScheduledTask -TaskName $nome -Confirm:$false
                Write-Output "agendar_rodada_v2: $nome removida"
            }
        } else {
            Write-Output "agendar_rodada_v2: $nome ja estava ausente"
        }
    }
    if ($Simular) { exit 0 }
    $restantes = @($NomeRodada, $NomeParada) | Where-Object { Tarefa-Existe $_ }
    if ($restantes) { Falhar "tarefas ainda presentes apos a remocao: $($restantes -join ', ')" }
    Write-Output "agendar_rodada_v2: tarefas removidas e ausentes"
    exit 0
}

if (-not $Data) { Falhar "informe -Data yyyy-MM-dd (ou use -Remover)" }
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

$sufixo = ""
if ($APartirDe) { $sufixo = " --a-partir-de $APartirDe" }
$argRodada = "-l `"$Script`"$sufixo"
$acaoRodada = New-ScheduledTaskAction -Execute $Bash -Argument $argRodada -WorkingDirectory $Repositorio

$cmd = "Get-CimInstance Win32_Process | Where-Object { `$_.ProcessId -ne `$PID -and (`$_.CommandLine -like '*rodada_v2.sh*' -or `$_.CommandLine -like '*treinamento/execucao.py*' -or `$_.CommandLine -like '*treinamento/execucao_classificacao.py*') } | ForEach-Object { Stop-Process -Id `$_.ProcessId -Force -ErrorAction SilentlyContinue }; Add-Content '$Dir\rodada-parada.log' ('parada de seguranca ' + (Get-Date -Format s))"
$argParada = "-NoProfile -Command `"$cmd`""
$acaoParada = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argParada

$gatilhoRodada = New-ScheduledTaskTrigger -Once -At $inicio
$gatilhoParada = New-ScheduledTaskTrigger -Once -At $parada

$configuracoes = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -WakeToRun `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 14)

$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Write-Output "agendar_rodada_v2: $NomeRodada  gatilho unico $($inicio.ToString('yyyy-MM-dd HH:mm'))"
Write-Output "agendar_rodada_v2:   acao: `"$Bash`" $argRodada  (em $Repositorio)"
Write-Output "agendar_rodada_v2: $NomeParada  gatilho unico $($parada.ToString('yyyy-MM-dd HH:mm'))"
Write-Output "agendar_rodada_v2:   acao: powershell.exe $argParada"
Write-Output "agendar_rodada_v2: configuracoes: bateria permitida, acordar para rodar, instancias IgnoreNew, limite 14 h, sem StartWhenAvailable"
Write-Output "agendar_rodada_v2: principal: $env:USERNAME, Interactive, Limited (exige sessao logada)"

if ($Simular) {
    Write-Output "agendar_rodada_v2: simulado; nenhuma tarefa foi registrada"
    exit 0
}

Register-ScheduledTask -TaskName $NomeRodada -Action $acaoRodada -Trigger $gatilhoRodada `
    -Settings $configuracoes -Principal $principal | Out-Null
Register-ScheduledTask -TaskName $NomeParada -Action $acaoParada -Trigger $gatilhoParada `
    -Settings $configuracoes -Principal $principal | Out-Null

foreach ($nome in @($NomeRodada, $NomeParada)) {
    $info = Get-ScheduledTaskInfo -TaskName $nome
    Write-Output "agendar_rodada_v2: $nome registrada; proxima execucao $($info.NextRunTime.ToString('yyyy-MM-dd HH:mm'))"
}
exit 0
````

## Execução real das noites (registrada em 2026-12-06)

Os lançadores acima foram usados assim, e as diferenças em relação ao plano ficam registradas aqui:

| Retreino | Como rodou | Quando | Commit |
|---|---|---|---|
| U-Net v2 | disparo manual por `tcc-runs/rodada-v2/rodada_v2_so_unet.sh` (sha256 `d940e923ecac…`): a etapa `unet` de `rodada_v2.sh`, mesmo comando e mesmo cabeçalho de log, sem seguir para as ResNets | 2026-12-03 23:24 → 2026-12-04 01:10 | `56bba6c` |
| ResNets v2 | tarefa `TCC-RodadaV2-noite1` registrada por `agendar_rodada_v2.ps1 -Data 2026-12-04 -APartirDe binaria` para 18:30; o gatilho foi movido depois para 20:00 por `Set-ScheduledTask`, a pedido da pesquisadora, sem editar o `.ps1` | 2026-12-04 20:01 → 2026-12-05 02:33 | `f996c60` |
| nnU-Net 502 | disparo manual por `01-ambiente/rodada_noturna_nnunet.sh inicio --dataset Dataset502_AVCTC2D`, sem tarefa agendada; terceira tentativa | 2026-12-05 23:13 → 2026-12-06 09:33 | `7a1ea9a` |

As duas primeiras tentativas do nnU-Net 502 (13:32, de dia, com a opção `--fora-da-janela` do
commit `9390cad`; e 19:21) travaram nas épocas 15 e 1 e estão em
`tcc-runs/nnunet/invalidado-travado-502-20261205-epoca15` e `…-epoca1`. A causa provável, a
disputa de VRAM com o container Docker `voicestudio`, está em `06.1-RODADA-NNUNET-502-20261205.md`.
