---
phase: 04-trilha-b-nnu-net-2d
plan: 02
subsystem: planejamento-e-medicao-nnunet
tags: [nnunet, d-49, d-50, d-52, d-53, d-54, d-58, seg-03, vram, medicao]
requires: ["04-01", "02-06"]
provides:
  - "dataset nnU-Net materializado sobre a base real: 2.497 casos (1.500 treino + 997 validação)"
  - "`nnUNetPlans_6GB` — o nome do plano que todo comando do 04-03 passa em `-p`"
  - "`plans.json` + `dataset_fingerprint.json` + `dataset.json` versionados com `PROVENIENCIA.md` (D-50)"
  - "janela HU efetiva do nnU-Net: clipe em [9, 88] HU, para a descrição do modelo no artigo (D-58)"
  - "`04-MEDICAO.md` — pico de VRAM de treino e de validação medidos, tempo/época e extrapolação"
  - "autorização explícita da usuária para a rodada de 250 épocas"
affects: ["04-03", "Phase 5"]
tech-stack:
  patterns:
    - "orçamento de VRAM imposto pelo mecanismo oficial do framework (`-gpu_memory_target`), nunca por edição do `plans.json`"
    - "`-overwrite_plans_name` desde o planejamento: sem plano default no disco, esquecer o `-p` falha em vez de treinar a configuração errada"
    - "medir antes de gastar: rodada de 1 época com `--npz` separa o pico do treino do pico da validação final"
key-files:
  created:
    - 04-experimentos/configuracoes/nnunet/plans.json
    - 04-experimentos/configuracoes/nnunet/dataset_fingerprint.json
    - 04-experimentos/configuracoes/nnunet/dataset.json
    - 04-experimentos/configuracoes/nnunet/PROVENIENCIA.md
    - .planning/phases/04-trilha-b-nnu-net-2d/04-MEDICAO.md
  modified:
    - 02-dados/splits/nnunet/splits_final.json
decisions:
  - "[checkpoint] `manter-250`: a rodada longa vai com `nnUNetTrainer_250epochs` (D-53). O pico medido (4.587 MiB contra o teto de 5.632) não disparou a condição de parada, e reduzir o orçamento derrubaria a razão de 2,6× atualizações que o artigo usa"
  - "O nome do plano permanece `nnUNetPlans_6GB` — é contrato, propaga para `-p` e para os caminhos de `$nnUNet_results` no 04-03"
  - "A janela HU efetiva do nnU-Net é [9, 88] HU, lida do fingerprint — mais estreita que a de parênquima porque o extrator amostra SÓ pixels de hemorragia; é o nnU-Net sendo nnU-Net (D-49/D-58), não um defeito a corrigir"
  - "[usuária, fora do plano] Os runs serão arquivados no SSD externo `D:` DEPOIS de terminarem, nunca ao vivo — o treino continua escrevendo no NVMe interno (D-12 intacta)"
metrics:
  duration: ~95min
  completed: 2026-11-15
---

> Errata (CR-01, 2026-11-17): a conversão descrita aqui rotulava como hemorragia 171 imagens
> Ischemia da validação. Tudo o que neste documento depende daquele dataset está INVALIDADO: a
> janela [9, 88] HU e as estatísticas do fingerprint (mean 47,5168, std 20,0556), o plano versionado
> em 61a246b como "só pixels de hemorragia", e a rodada de 250 épocas autorizada a partir daqui.
> A medição de VRAM continua válida (plano provado equivalente no 04-07). Ver 04-07/04-09 e
> `04-experimentos/configuracoes/nnunet/PROVENIENCIA.md`.

# Phase 04 Plan 02: Planejamento sob 5,5 GB e medição antes da noite de GPU — Summary

O nnU-Net planejou sozinho sobre a base real (patch `[512, 512]`, batch 8, plano
`nnUNetPlans_6GB`), os artefatos citáveis entraram no git com proveniência, e uma rodada de 1
época com `--npz` **mediu** o que a Phase 3 havia errado por estimativa: pico de treino de
**4.587 MiB**, pico de validação de **1.683 MiB** e **162,8 s/época** — números que a usuária teve
na mão ao autorizar as 250 épocas.

## O que foi feito

### Tarefa 1 — converter, planejar e versionar (`61a246b`)

A conversão materializou **2.497 casos** em `imagesTr`/`labelsTr` (1.500 de treino — 750
`Bleeding` + 750 `Normal` — e 997 de validação), sem `imagesTs`: no nnU-Net a validação vive
dentro de `imagesTr`, e o teste segue congelado e fora do alcance do framework (D-22/D-52).

O `plan_and_preprocess` rodou com `-gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB
--verify_dataset_integrity -npfp 4 -np 4`. As cinco conferências de parada obrigatória passaram:

- `original_median_shape_after_transp == [1, 512, 512]` e
  `median_relative_size_after_cropping == 1.0` — reamostragem e `crop_to_nonzero` são **no-op**, a
  premissa da D-49/D-54 se sustenta;
- `configurations` contém **apenas** `2d`;
- `normalization_schemes == ["CTNormalization"]`, `use_mask_for_norm == [false]`;
- **não existe** `nnUNetPlans.json` (o default de 8 GB) no disco;
- o `splits_final.json` do `nnUNet_preprocessed` é **byte a byte** idêntico ao do `nnUNet_raw` e ao
  versionado em `02-dados/splits/nnunet/` (conferido por `cmp`, não a olho).

### Nome do plano, para o 04-03 ler daqui

> **`nnUNetPlans_6GB`.** Não mudou — a opção `replanejar-vram` não foi tomada. Todo comando do
> plano 04-03 passa `-p nnUNetPlans_6GB`, e os caminhos de `$nnUNet_results` são
> `<trainer>__nnUNetPlans_6GB__2d`.

### Janela HU efetiva do nnU-Net (D-58)

Do `dataset_fingerprint.json`, canal 0, em HU: `mean` 47,5168 · `std` 20,0556 ·
`percentile_00_5` **9,0** · `percentile_99_5` **88,0**. A `CTNormalization` clipa em
**[9, 88] HU** e então padroniza por `mean`/`std`.

**Caveat que precisa acompanhar o número no artigo:** o extrator de fingerprint usa
`foreground_mask = segmentation[0] > 0`, ou seja, as estatísticas vêm **só de pixels de
hemorragia** — as 750 imagens `Normal` do treino contribuem com zero amostra. Daí a janela ser
bem mais estreita que a de parênquima do protocolo, com osso e ar saturados. É comportamento do
framework, compatível com a D-49, e a resposta à pergunta "qual janela o nnU-Net usou?".

### Tarefa 2 — medir 1 época (`ede8080`)

| Grandeza | Valor | Margem para `LIMITE_VRAM_MIB = 5632` |
|---|---|---|
| `base_ociosa_mib` | 0 (a RTX 2060 não desenha o desktop) | — |
| `pico_treino_mib` | **4.587** | 1.045 MiB (18,6%) |
| `pico_validacao_mib` | **1.683** | 3.949 MiB (70,1%) |
| tempo/época (250 iterações) | **162,8 s** | — |
| validação dos 997 com `--npz` | ≈ 176 s | — |
| extrapolação 250 épocas | **≈ 11 h 21 min** | contra ~10 h da D-53 |

A ordem **se inverteu** em relação à Phase 3: aqui o pico veio do treino (batch 8 de 512×512), não
da validação. Isso importa porque a `perform_actual_validation` roda com
`perform_everything_on_device=True` e **não expõe flag para mudar** — um estouro ali aconteceria
depois das 250 épocas, com o treino todo gasto (P8). Esse risco está medido e descartado.

Saúde da rodada: `This split has 1500 training and 997 validation cases` no log, **nenhuma** linha
`Creating new 5-fold`, e `validation/` com 997 `.nii.gz` + 997 `.npz`. O `Mean Validation Dice`
de 0,1704 após uma época não tem valor científico — é só o sinal de que o caminho inteiro executou.

### Tarefa 3 — checkpoint de decisão (`1bdfb73`)

Apresentados os números, a usuária escolheu **`manter-250`**. Os três operacionais foram
confirmados: `C:\dev\uvv\tcc-runs` **excluído do Microsoft Defender**, máquina livre durante as
~11h20, e **252 GiB** livres em `C:`.

**A rodada longa NÃO foi lançada aqui** — ela e seus artefatos pertencem ao plano 04-03, como o
próprio plano determina ("não lançar a rodada longa antes dela").

## Deviations from Plan

### 1. [Rule 1 — limitação de ambiente] Pico de RAM do sistema não medido

- **Found during:** Tarefa 2
- **Issue:** o polling de RAM usava `wmic`, que **não existe** nesta instalação do Windows 11
  (removido nas builds 26xxx); o CSV saiu com a segunda coluna vazia.
- **Fix:** o número está declarado como **não medido** no `04-MEDICAO.md`, não estimado nem
  inventado, com a forma que funciona aqui (`Get-CimInstance Win32_OperatingSystem`) registrada
  para quem remedir. A validação de `nnUNet_n_proc_DA=4` ficou por evidência indireta: a rodada
  completa terminou com `exit=0`, sem `MemoryError` e sem queda de worker, numa máquina de 32 GiB
  com ~13,6 GiB livres. O valor 4 fica mantido.
- **Commit:** `ede8080`

### 2. [Rule 1 — instrução da usuária, fora do plano] Arquivar os runs no SSD externo `D:`

- **Found during:** checkpoint da Tarefa 3
- **Instrução:** manter um registro dos runs no SanDisk Extreme externo (`D:`, 931 GB, 913 GB
  livres), no formato **arquivar-no-fim, nunca espelhar ao vivo**: o treino continua escrevendo em
  `C:\dev\uvv\tcc-runs` no NVMe interno e, **quando um run termina**, seus artefatos são copiados
  para `D:\tcc-runs-arquivo\`.
- **Razão a registrar:** o SanDisk é externo; escrever as 11h de run ao vivo nele arriscaria
  perder o run inteiro se o disco se desconectar.
- **Escopo:** **nada foi movido e a D-12 não mudou.** É instrução **para o plano 04-03 executar
  depois** da rodada longa terminar.

## Pontos a observar no 04-03

1. `-p nnUNetPlans_6GB` em **todo** comando — não há plano default no disco, então esquecer o `-p`
   falha ruidosamente, que é o desenho.
2. A rodada longa leva **~11h20**: máquina sem uso, sem sono/hibernação.
3. Ao terminar, **copiar os artefatos do run para `D:\tcc-runs-arquivo\`** (deviation 2).
4. A janela HU **[9, 88]** e a razão de **2,6×** atualizações (62.500 contra 24.375) são números
   do artigo que nascem aqui — citá-los do `PROVENIENCIA.md` e do `04-MEDICAO.md`, não de memória.

## Self-Check: PASSED

- `04-experimentos/configuracoes/nnunet/{plans.json,dataset_fingerprint.json,dataset.json,PROVENIENCIA.md}` — FOUND
- `02-dados/splits/nnunet/splits_final.json` — FOUND
- `.planning/phases/04-trilha-b-nnu-net-2d/04-MEDICAO.md` — FOUND
- Commits `61a246b`, `ede8080`, `1bdfb73` — FOUND
