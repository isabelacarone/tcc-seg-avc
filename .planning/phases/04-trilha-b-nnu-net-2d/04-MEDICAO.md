# Medição da rodada de 1 época — Trilha B nnU-Net 2D

Rodada de medição executada em **2026-11-15**, antes de comprometer a noite de GPU. Comando,
numa única invocação de shell:

```bash
source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_train 501 2d 0 \
  -tr nnUNetTrainer_1epoch -p nnUNetPlans_6GB --npz
```

O `--npz` entra **já aqui**, e não só na rodada longa: é ele que grava os mapas de probabilidade,
e é o passo que mais pesa na validação. Medir sem ele mediria outra coisa.

Artefatos da medição (fora do git, em `C:\dev\uvv\tcc-runs\nnunet\`):

- `medicao/base_ociosa.csv` — leitura da linha de base
- `medicao/vram_1epoca.csv` — polling de 1 s, 374 amostras
- `results/Dataset501_AVCTC2D/nnUNetTrainer_1epoch__nnUNetPlans_6GB__2d/fold_0/` — log, checkpoints,
  `validation/` com 997 `.nii.gz` + 997 `.npz`

## Configuração que o nnU-Net escolheu

| Item | Valor |
|---|---|
| `patch_size` | `[512, 512]` |
| `batch_size` | `8` |
| `batch_dice` | `true` |
| arquitetura | `PlainConvUNet`, 8 estágios, `features_per_stage = (32, 64, 128, 256, 512, 512, 512, 512)` |
| normalização | `CTNormalization`, `use_mask_for_norm = [false]` |
| plano | `nnUNetPlans_6GB` (`-gpu_memory_target 5.5`) |

A grade continua 512×512 (`original_median_shape_after_transp == [1, 512, 512]`,
`median_relative_size_after_cropping == 1.0`): a reamostragem e o `crop_to_nonzero` são no-op,
como a D-49/D-54 exigem.

## VRAM — medida por polling externo de `nvidia-smi`

**`LIMITE_VRAM_MIB = 5632`** (5,5 GiB dos 6.144 MiB da RTX 2060). A regra é sobre o **pico
total** lido pelo polling, porque é ele que determina o OOM: a placa não distingue quem alocou.

| Grandeza | Valor (MiB) | Janela de carimbos | Amostras | Margem p/ 5.632 | Margem p/ 6.144 |
|---|---|---|---|---|---|
| `base_ociosa_mib` | **0** | 18:44:23 | 1 | — | — |
| `pico_treino_mib` | **4.587** | 18:44:52 – 18:47:35 (pico às 18:44:57) | 163 | **1.045** (18,6%) | 1.557 (25,3%) |
| `pico_validacao_mib` | **1.683** | 18:47:38 – 18:50:35 (pico às 18:47:39) | 177 | 3.949 (70,1%) | 4.461 |
| `pico_total_mib` | **4.587** | rodada inteira | 374 | 1.045 | 1.557 |

**Os dois picos são números diferentes, e é esse o ponto da medição.** Aqui a ordem se inverteu
em relação à Phase 3: o pico veio do **treino** (batch 8 de 512×512), não da validação. A
`perform_actual_validation` roda caso a caso, com batch efetivo 1, e custou menos de 1,7 GiB —
o que importa porque ela roda com `perform_everything_on_device=True` e **não expõe flag para
mudar**: um estouro ali aconteceria *depois* das 250 épocas, com o treino todo gasto (P8). Esse
risco está medido e descartado.

`base_ociosa_mib = 0` porque a RTX 2060 não está desenhando o desktop — logo
`pico_do_nnunet ≈ pico_total`, sem a correção que a linha de base existe para permitir.

**Reconciliação com a Phase 3, com a ressalva escrita:** a U-Net de referência marcou 4,95 GiB,
mas aquilo era `torch.cuda.max_memory_reserved()` — reserva **do nosso processo** —, e aqui é
`memory.used` da **placa inteira**. São grandezas diferentes e os números não se comparam
diretamente; entram só como ordem de grandeza. O que se herda da Phase 3 é a recomendação
**operacional**, que continua valendo: não usar a máquina durante a rodada longa.

**Limitação do método, registrada e não escondida:** o polling de 1 s **pode perder um pico
transitório** — uma alocação que dure menos que o intervalo de amostragem não aparece. Os
números acima são, portanto, um **limite inferior** do pico real, e o erro cai para o lado
perigoso. É parte do motivo de o limite ser 5.632 e não 6.000: a folga de ~500 MiB é, em
parte, orçamento para o que o polling não viu. Foram colhidas **374 amostras** (um CSV vazio
daria pico 0 e passaria verde sem ter medido nada — o `<verify>` exige `NR >= 10`).

## Tempo

| Fase | Medido |
|---|---|
| Época de treino (250 iterações) | **162,8 s** (log: `Epoch time: 162.8 s`) |
| Validação final dos 997 casos, com `--npz` | **≈ 176 s** (18:47:38 → 18:50:34) |
| Rodada inteira, incluindo partida | 6 min 13 s (18:44:23 → 18:50:36) |

### Extrapolação para 250 épocas (D-53)

```
250 × 162,8 s + 176 s = 40.876 s ≈ 11 h 21 min
```

Contra a estimativa de **~10 h** da D-53: a medição confirma a ordem de grandeza e fica ~14%
acima. A primeira época inclui aquecimento (compilação de kernels, aquecimento dos workers de
augmentação), então o valor real por época nas seguintes tende a ser igual ou menor — a
extrapolação é conservadora para cima.

## Atualizações e amostras, para o artigo

| | nnU-Net 2D (250 épocas) | U-Net de referência (Phase 3) | razão |
|---|---|---|---|
| atualizações | 250 × 250 = **62.500** | 65 × 375 = 24.375 | **2,6×** |
| amostras apresentadas | 62.500 × 8 = **500.000** | 97.500 | 5,1× |

É esse 2,6× que sustenta, no artigo, a frase "o nnU-Net não foi subtreinado em relação ao
baseline".

## RAM do sistema

| Item | Valor |
|---|---|
| RAM total da máquina | 32.530 MiB |
| RAM livre, ociosa | 13.648 MiB |
| Pico de RAM durante a rodada | **não capturado** |

O polling de RAM falhou: `wmic` **não existe** nesta instalação do Windows 11 (foi removido nas
builds 26xxx), e o CSV saiu com a segunda coluna vazia. O número não está estimado nem
inventado — está declarado como não medido. A forma que funciona aqui, para quem for remedir:

```bash
powershell -NoProfile -Command "\$o=Get-CimInstance Win32_OperatingSystem; \
  '{0},{1}' -f [int](\$o.TotalVisibleMemorySize/1024), [int](\$o.FreePhysicalMemory/1024)"
```

Evidência indireta sobre `nnUNet_n_proc_DA=4`: a rodada completa — treino **e** validação dos
997 com `--npz` — terminou com `exit=0`, sem `MemoryError`, sem queda de worker e sem swap
perceptível, numa máquina com 32 GiB e ~13,6 GiB livres. O valor 4 fica mantido; o default de
12 workers `spawn` continua sendo o que a guarda existe para impedir.

## Saúde da rodada

- `This split has 1500 training and 997 validation cases` no log, e **nenhuma** linha
  `Creating new 5-fold` / `I am now creating a random split`: o `splits_final.json` congelado
  foi o que o framework de fato usou (D-52).
- `validation/` com **997** `.nii.gz` e **997** `.npz`.
- `Mean Validation Dice: 0,1704` após **uma** época — número sem valor científico, registrado
  apenas como sinal de que o caminho inteiro executou e produziu predição não trivial.

## Decisão que estes números habilitam

O pico de treino (4.587 MiB) e o de validação (1.683 MiB) estão **ambos abaixo** de
`LIMITE_VRAM_MIB = 5632`. A condição de parada do plano não disparou: a opção
`replanejar-vram` **não é necessária**. O que resta é a escolha de orçamento de épocas, que é
da usuária — ver o checkpoint do plano 04-02.

## Autorização da usuária (checkpoint do 04-02, 2026-11-15)

Opção escolhida: **`manter-250`** — lançar a rodada longa com `nnUNetTrainer_250epochs`, como a
D-53 decidiu. Os números medidos sustentaram a escolha: pico de treino de 4.587 MiB contra o teto
de 5.632 MiB (18,6% de margem), pico de validação de apenas 1.683 MiB e 162,8 s/época →
≈ 11 h 21 min. A opção `replanejar-vram` foi explicitamente dispensada, e o orçamento de épocas
não foi reduzido: o argumento de 2,6× atualizações contra a U-Net de referência fica intacto.

**O nome do plano não mudou: `nnUNetPlans_6GB`.** É daqui que o plano 04-03 o lê, para o `-p` e
para os caminhos de `$nnUNet_results` (`<trainer>__nnUNetPlans_6GB__2d`).

Os três operacionais, confirmados pela usuária antes da noite de máquina:

1. `C:\dev\uvv\tcc-runs` **excluído do Microsoft Defender** — feito pela usuária e confirmado. É a
   mitigação do modo de queda conhecido (antivírus segurando handle num `.b2nd` durante o export
   de segmentação).
2. A máquina **não será usada** durante as ~11h20 da rodada — a recomendação operacional herdada
   da Phase 3.
3. Disco: **252 GiB livres** em `C:`, folga ampla para `nnUNet_results` mais os `.npz` dos 997.

A rodada longa **não foi lançada neste plano**: ela e seus artefatos pertencem ao plano 04-03.

## Pré-voo da rodada pós-CR-01 (2026-11-17)

Conferido entre 11:12 e 11:21 (horário local, -03:00) pelo plano 04-08, Tarefa 1. Nada foi
alterado no sistema; nenhuma tarefa foi registrada; a GPU não foi usada.

| # | Item | Resultado |
| --- | --- | --- |
| 1 | Git | OK |
| 2 | Suíte | OK |
| 3 | Disco nnU-Net | OK |
| 4 | GPU ociosa | OK |
| 5 | Windows Update / reinício | sem reinício pendente; **Update NÃO pausado** (ação da pesquisadora) |
| 6 | Energia | OK (suspender e hibernar em "Nunca" na tomada) |
| 7 | Tarefas antigas | OK (nenhuma) |
| 8 | Data candidata | **2026-11-17** (simulação OK) |
| 9 | Estimativa | término previsto ≈ 04:23; pior caso ≈ 05:51; ambos antes das 08:00 |

### 1. Git

```text
git branch --show-current                         -> feature/fase-04-trilha-b-nnu-net-2d
git fetch origin; git rev-list --left-right --count HEAD...origin/feature/fase-04-trilha-b-nnu-net-2d
                                                  -> 22 0   (22 commits locais, remoto não à frente)
git push origin feature/fase-04-trilha-b-nnu-net-2d   (sem --force)
                                                  -> 9100a44..03576e1
git rev-list ... (de novo)                        -> 0 0
git status --porcelain -- 04-experimentos 01-ambiente 02-dados   -> (vazio)
git rev-parse HEAD                                -> 03576e10ac6e9499c6f447ec2e77357e73d9efde
```

O único arquivo modificado na árvore é o `.docx` da pesquisadora em `03-escrita/`, que não
bloqueia e não foi tocado. **Commit de código da rodada: `03576e1`** (o commit deste pré-voo só
acrescenta esta seção em `.planning/`; nenhum arquivo de código muda).

### 2. Suíte

```text
source 01-ambiente/guarda_ambiente.sh && uv run pytest
  -> 407 passed, 14 skipped in 220.72s          (0 falhas)
source 01-ambiente/guarda_nnunet.sh && uv run pytest 04-experimentos/testes/test_artefatos_conversao_nnunet.py --exigir-execucao -rs
  -> 6 passed in 61.38s                          (0 skips)
```

Os 14 skips da suíte completa são os testes opt-in que só rodam sob `--exigir-execucao` ou com
artefatos de execução; o teste que importa para a rodada (artefatos da conversão) roda com 0 skips.

### 3. Estado de disco do nnU-Net

```text
fold_0 da rodada nova  $nnUNet_results/Dataset501_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0
                                                  -> AUSENTE
$TCC_EXECUCAO_NNUNET   C:\dev\uvv\tcc-runs/nnunet/execucao-referencia   -> AUSENTE
$nnUNet_preprocessed/Dataset501_AVCTC2D/nnUNetPlans_6GB_2d             -> existe
ls $nnUNet_results/Dataset501_AVCTC2D            -> nnUNetTrainer_1epoch__nnUNetPlans_6GB__2d
df -h C:\dev\uvv\tcc-runs                        -> 248G livres de 462G   (>= 15 GiB)
```

Equivalência do plano: `04-07-SUMMARY.md`, linhas 106–115 ("Equivalência contra 61a246b"):
`patch_size [512, 512] batch_size 8 n_stages 8` nos dois, "(a) plans sem intensidades iguais:
True". Janela HU efetiva nova: **[15, 89] HU** (linhas 121–131).

### 4. GPU

```text
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  -> NVIDIA GeForce RTX 2060, 982 MiB, 6144 MiB
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  -> 23800, [Insufficient Permissions]
     12412, C:\Windows\explorer.exe
```

Os dois PIDs não são computação: no `nvidia-smi` completo o único processo aparece como
`12412 C+G explorer.exe`, e `tasklist` identifica o 23800 como `dwm.exe` (gerenciador de janelas
do Windows), que o driver WDDM lista nessa consulta. Nenhum `python`/`uv`/`nnUNetv2_train` usa a
GPU: o único `python.exe` vivo (PID 11420) é o servidor LSP do formatador Black do VS Code, sem
GPU. Utilização 0%, P8. Os 982 MiB são da área de trabalho; com o pico de treino medido de
4.587 MiB, a soma (≈ 5,4 GiB) fica abaixo dos 6.144 MiB físicos.

### 5. Windows Update e reinício (leitura, sem admin)

```text
Test-Path HKLM:\...\WindowsUpdate\Auto Update\RebootRequired          -> False
Test-Path HKLM:\...\Component Based Servicing\RebootPending           -> False
HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings PauseUpdatesExpiryTime -> (ausente)
```

Sem reinício pendente. **O Windows Update NÃO está pausado** — ação da pesquisadora no
checkpoint (Configurações → Windows Update → Pausar atualizações → 1 semana).

### 6. Energia

```text
powercfg /getactivescheme                                   -> 381b4222-... (Equilibrado)
powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE  -> CA 0x00000000 | CC 0x00000000
powercfg /query SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE -> CA 0x00000000 | CC 0x7fffffff
Win32_Battery BatteryStatus=2 (na tomada), carga 100%
```

Suspensão e hibernação em "Nunca" na tomada: nada a ajustar.

### 7. Tarefas agendadas antigas

```text
Get-ScheduledTask -TaskName "TCC-nnUNet-*" -ErrorAction SilentlyContinue   -> (nada; contagem 0)
```

### 8. Data candidata e simulação

Agora (11:21) < 18:00 → candidata **2026-11-17**.

```text
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente/agendar_rodada_nnunet.ps1 -Data 2026-11-17 -Modo inicio -Simular
  agendar_rodada: TCC-nnUNet-rodada  gatilho unico 2026-11-17 18:30
  agendar_rodada:   acao: "C:\Program Files\Git\bin\bash.exe" -l "C:\dev\uvv\tcc\01-ambiente\rodada_noturna_nnunet.sh" inicio  (em C:\dev\uvv\tcc)
  agendar_rodada: TCC-nnUNet-parar  gatilho unico 2026-11-18 08:00
  agendar_rodada:   acao: "C:\Program Files\Git\bin\bash.exe" -l "C:\dev\uvv\tcc\01-ambiente\rodada_noturna_nnunet.sh" parar  (em C:\dev\uvv\tcc)
  agendar_rodada: configuracoes: bateria permitida, acordar para rodar, instancias IgnoreNew, limite 14 h, sem StartWhenAvailable
  agendar_rodada: principal: isabela carone, Interactive, Limited (exige sessao logada)
  agendar_rodada: simulado; nenhuma tarefa foi registrada

TCC_AGORA_HHMM=1830 bash 01-ambiente/rodada_noturna_nnunet.sh inicio --simular
  rodada_noturna: janela de GPU ok (18:30 dentro de 18:30-08:00)
  rodada_noturna: modo=inicio (simulado; nada é executado)
  rodada_noturna: fold=C:\dev\uvv\tcc-runs/nnunet/results/Dataset501_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0
  rodada_noturna: pid=C:\dev\uvv\tcc-runs/nnunet/rodada-noturna/rodada.winpid
  comando: uv run nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz
```

Depois das duas simulações, `Get-ScheduledTask "TCC-nnUNet-*"` continua com contagem 0.

### 9. Estimativa de término

| Cenário | s/época | Treino (250 ép.) | + validação 997 (`--npz`) | Total | Fim (início 18:30) | Folga até 08:00 |
| --- | --- | --- | --- | --- | --- | --- |
| Esperado (trecho final do 04-03) | 141,7 | 35.425 s | 176 s | 35.601 s ≈ 9 h 53 min | ≈ 04:23 | ≈ 3 h 37 min |
| Pior caso (medição de 1 época, 04-02) | 162,8 | 40.700 s | 176 s | 40.876 s ≈ 11 h 21 min | ≈ 05:51 | ≈ 2 h 09 min |

**Correção ao texto do plano:** o 04-08-PLAN dizia que o pior caso "não terminaria na primeira
noite". A janela 18:30–08:00 tem 13 h 30 min, então mesmo a 162,8 s/época a rodada termina por
volta de 05:51. Só não terminaria se a média passasse de ≈ 193 s/época
((48.600 − 176) / 250). Se a parada das 08:00 interromper a rodada, a retomada com `--c` volta ao
último `checkpoint_latest.pth` (múltiplo de 50 épocas).

### Aprovação e agendamento (Tarefa 3)

**Resposta da pesquisadora ao checkpoint, literal:** `feito`. A resposta veio pelo orquestrador,
que a tratou como aprovação para a noite de **2026-11-17**, a única data candidata apresentada.
O plano pedia o formato `aprovado AAAA-MM-DD`; a divergência está registrada no 04-08-SUMMARY.

Releitura dos itens 5 e 6 depois da confirmação (2026-11-17 12:47 -03:00):

```text
RebootRequired -> False | RebootPending -> False
PauseUpdatesStartTime      -> 2026-11-17T15:46:43Z
PauseUpdatesExpiryTime     -> 2026-12-01T15:46:34Z   (pausado até 01/12/2026, 12:46 local)
PauseQualityUpdatesEndTime -> 2026-12-01T15:46:34Z
STANDBYIDLE   CA 0x00000000 | CC 0x00000000
HIBERNATEIDLE CA 0x00000000 | CC 0x7fffffff
BatteryStatus 2 (na tomada)
```

A pausa confirmada pela pesquisadora (até 01/12/2026) é a mesma que o registro mostra.

Registro (2026-11-17 12:47:40):

```text
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente/agendar_rodada_nnunet.ps1 -Data 2026-11-17 -Modo inicio
  agendar_rodada: TCC-nnUNet-rodada registrada; proxima execucao 2026-11-17 18:30
  agendar_rodada: TCC-nnUNet-parar registrada; proxima execucao 2026-11-18 08:00
```

Conferência com `Get-ScheduledTask` / `Get-ScheduledTaskInfo`:

| Tarefa | NextRunTime | Gatilho | Ação | Logon |
| --- | --- | --- | --- | --- |
| TCC-nnUNet-rodada | 2026-11-17 18:30 | 2026-11-17T18:30:00-03:00 (único) | `bash.exe -l ".../rodada_noturna_nnunet.sh" inicio` em `C:\dev\uvv\tcc` | Interactive, Limited |
| TCC-nnUNet-parar | 2026-11-18 08:00 | 2026-11-18T08:00:00-03:00 (único) | `bash.exe -l ".../rodada_noturna_nnunet.sh" parar` em `C:\dev\uvv\tcc` | Interactive, Limited |

As duas: `State=Ready`, `WakeToRun=True`, `StopIfGoingOnBatteries=False`, limite PT14H,
`StartWhenAvailable=False`. Nenhum treino foi iniciado à mão: no fim do agendamento, `nvidia-smi`
só mostrava `dwm.exe` e `explorer.exe`, e não havia processo `uv`/`nnUNet`.

**Próximo passo:** o 04-09 começa na manhã de 2026-11-18. Ele lê o log em
`$TCC_RAIZ_SAIDA/nnunet/rodada-noturna/`, decide entre resultado final e retomada com `--c`, e
remove as duas tarefas com `-Remover`.

## Rodada pós-CR-01 (noite de 2026-11-17 → 2026-11-18)

Conferida em 2026-11-18 pelo plano 04-09, Tarefa 1. **Desfecho: (A) COMPLETA, numa única noite,
sem queda, sem parada das 08:00 e sem retomada com `--c`.**

```text
Log do lançador: $TCC_RAIZ_SAIDA/nnunet/rodada-noturna/rodada-inicio-20261117-183002.log
  início: 2026-11-17 18:30:02 | modo: inicio | commit: d322d721166018f6ff44804fb04067ff96f9ebf4
  comando: uv run nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz
  ...
  2026-11-18 04:32:32  Validation complete
  fim: código 0 às 04:32
  última época: 2026-11-18 04:29:06  Epoch time: 141.68 s
fold_0: training_log_2026_11_17_18_30_36.txt (único), checkpoint_final.pth e checkpoint_best.pth
  (04:29), debug.json, progress.png; validation/: 997 .nii.gz + 997 .npz + summary.json (04:32)
Épocas no log: 250 linhas "Epoch time" (Epoch 0 às 18:30:53, Epoch 249 concluída às 04:29:06)
Traceback no log: nenhum
```

| Medida | Valor |
| --- | --- |
| Início (lançador) | 2026-11-17 18:30:02 |
| Fim do treino | 2026-11-18 04:29:06 |
| Fim da validação | 2026-11-18 04:32:32 |
| Total | ≈ 10 h 02 min (estimativa do pré-voo: ≈ 9 h 53 min esperado, ≈ 11 h 21 min pior caso) |
| s/época, trecho final | 141,6–141,7 s (primeiras épocas: 142–151 s) |
| Noites usadas / retomadas / épocas refeitas | 1 / 0 / 0 |
| Dentro da janela 18:30–08:00 | sim (folga ≈ 3 h 28 min) |
| Melhor EMA pseudo Dice (checkpoint_best, não usado — D-56) | 0,8731 |

Encerramento (2026-11-18, manhã):

```text
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente/agendar_rodada_nnunet.ps1 -Remover
  agendar_rodada: TCC-nnUNet-rodada removida
  agendar_rodada: TCC-nnUNet-parar removida
  agendar_rodada: tarefas removidas e ausentes
Get-ScheduledTask -TaskName "TCC-nnUNet-*"   -> (nada)
nvidia-smi --query-compute-apps              -> 23800 (dwm.exe), 12412 explorer.exe; nenhum treino
Get-Process python*                          -> só o LSP do Black do VS Code (sem GPU)
```

### Sanidade da validação embutida (P5 — nunca resultado)

`04-experimentos/configuracoes/nnunet/treino/summary_validacao_nnunet.json`, chave
`foreground_mean.Dice`: **0,6839** (rodada pós-CR-01), contra **0,3925** da rodada invalidada
(medido contra 171 isquêmicas rotuladas como hemorragia). **É sanidade, com as convenções próprias
do nnU-Net, nunca resultado; o único número do artigo sai da Phase 5.** Mudou na direção esperada:
as 171 Ischemia agora têm GT vazio.

Decomposição por caso (997 casos da validação):

| Grupo | n | GT | Contribuição para a média do nnU-Net |
| --- | --- | --- | --- |
| Bleeding | 162 | com lesão | Dice médio 0,8359; mediana 0,9161; Dice global (pooled) 0,8891; 4 casos sem nenhuma predição (Dice 0) |
| Ischemia | 171 | vazio | 151 NaN (TN, excluídos da média); 20 com falso positivo (Dice 0) |
| Normal | 664 | vazio | 648 NaN (excluídos); 16 com falso positivo (Dice 0) |

Os 36 falsos positivos em GT vazio têm em média ≈ 238 px. Logo
0,684 = (162 × 0,836 + 36 × 0) / 198: o número mistura a qualidade nas Bleeding com a taxa de FP
em imagens sem lesão, e não é comparável ao 0,8487 da U-Net (outra convenção). A comparação entre
arquiteturas é da Phase 5 (AVAL-02).

Exportação para a Phase 5: `$TCC_EXECUCAO_NNUNET` = `C:\dev\uvv\tcc-runs\nnunet\execucao-referencia`,
`predicoes.csv` com 997 linhas; `predicoes.json` com `checkpoint` = caminho completo do
`checkpoint_final.pth`, `epoca_do_checkpoint` 250, `versao_torch` 2.14.1+cu130,
`plans_identifier` nnUNetPlans_6GB, `fold` 0, `limiar` null, `pos_processamento` false.

Conferências do log (único `training_log_2026_11_17_18_30_36.txt`): "Using splits from existing
split file" e "This split has 1500 training and 997 validation cases." presentes (no início e na
validação final); nenhuma ocorrência de "Creating new 5-fold", "I am now creating a random",
"Some validation cases are also in the training set" nem "old nnU-Net default plans". Nenhum
`postprocessing.pkl`/`postprocessing.json`/`inference_instructions.txt` sob
`$nnUNet_results/Dataset501_AVCTC2D` (D-45).

Testes (2026-11-18):

```text
source 01-ambiente/guarda_nnunet.sh && TCC_EXECUCAO_UNET="C:/dev/uvv/tcc-runs/unet-base-20261115-202130" \
  uv run pytest -vv -k "artefatos_treino_nnunet or artefatos_conversao_nnunet" --exigir-execucao -rs
  -> 16 passed, 405 deselected   (0 falhas, 0 skips)
source 01-ambiente/guarda_ambiente.sh && uv run pytest
  -> 407 passed, 14 skipped      (0 falhas; skips = opt-in de --exigir-execucao)
```

### Arquivamento em D: — CONCLUÍDO (2026-11-18)

Inicialmente adiado (SSD externo não montado; adiamento autorizado pela pesquisadora). Concluído em
2026-11-18 com o SSD montado como `D:`. A rodada pós-CR-01 passa a existir em dois discos.

Destino: `D:\tcc-runs-arquivo\nnunet-250epocas-fold0-pos-cr01\` (pasta nova; a pasta da rodada
invalidada `D:\tcc-runs-arquivo\nnunet-250epocas-fold0\` não foi tocada). Só cópia (`cp -n`, sem
sobrescrita); nada foi apagado nem movido em `C:\dev\uvv\tcc-runs` nem em `D:`. Os `.npz` crus de
`validation/` ficaram de fora (regeneráveis a partir do checkpoint).

Origens: `fold_0/` de `$nnUNet_results/Dataset501_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/`
(checkpoints, training_log, debug.json, progress.png; `validation/summary.json` copiado como
`summary_validacao_nnunet.json`), `tcc-runs\nnunet\rodada-noturna\rodada-inicio-20261117-183002.log`
e a pasta `tcc-runs\nnunet\execucao-referencia\` inteira.

| Arquivo | Bytes | md5 (origem = destino) | Resultado |
| --- | ---: | --- | --- |
| `checkpoint_final.pth` | 370.835.391 | `b013149ee4a670b8aefe3453c4f435cc` | OK |
| `checkpoint_best.pth` | 370.835.091 | `b6901a62c377afbb9975ec94ee0aaa3c` | OK |
| `training_log_2026_11_17_18_30_36.txt` | 237.060 | `45760dfc89e6025e8fd08f72a1d199c4` | OK |
| `debug.json` | 12.760 | `3d51ad72d78f7b20706251a584cf866f` | OK |
| `progress.png` | 669.956 | `7a9309d9b630762b1e0167abf358688b` | OK |
| `summary_validacao_nnunet.json` | 687.561 | `6248c1cf084813d972119875178c81d9` | OK |
| `rodada-inicio-20261117-183002.log` | 233.845 | `dbd53e1e07315ac963b8b83bc21c9ffd` | OK |
| `execucao-referencia/` (1996 arquivos) | 1.307.174.839 | conferidos arquivo a arquivo | 1996/1996 OK |

**Conferência md5, origem contra destino: 2003 arquivos, 2003 idênticos, 0 divergências.**

Pendência herdada do 04-07: `D:\tcc-runs-arquivo\nnunet-250epocas-fold0\INVALIDADO-CR01.txt` **já
existia** (criado em 2026-11-17 pelo 04-07, 787 bytes, conteúdo conferido); mantido sem alteração.

### Conferência da pesquisadora (checkpoint do 04-09, 2026-11-18)

**Resposta literal:** `Aprovado, pode prosseguir.` Conferidos: progress.png, Dice de sanidade
0,6839 (P5), figura `04-checkpoint-mascaras-pos-cr01.png` (Ischemia com referência vazia), tempos da
rodada, janela HU [15, 89] do PROVENIENCIA.md, tarefas ausentes. O arquivamento em D: foi
concluído depois, no mesmo dia (seção acima).
