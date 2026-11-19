---
phase: 04-trilha-b-nnu-net-2d
plan: 07
subsystem: nnunet-trilha-b
tags: [nnunet, cr-01, proveniencia, fingerprint, quarentena, gap-closure]
requires:
  - "04-04 (conversao.py corrigida, --forcar, teste de artefato com --exigir-execucao)"
  - "04-05 (exportador endurecido)"
provides:
  - "dataset nnU-Net reconvertido sem CR-01 em tcc-runs/nnunet/raw (só 171 labels Ischemia mudaram)"
  - "preprocessed refeito do zero (--clean) com plano nnUNetPlans_6GB provado igual a 61a246b exceto intensidades"
  - "plans.json/dataset_fingerprint.json versionados novos; janela HU efetiva [15, 89] HU"
  - "rodada de 250 épocas em quarentena (tcc-runs/nnunet/invalidado-cr01/, git treino-invalidado-cr01/, D: marcado)"
affects:
  - "04-08 (noite de GPU pode ser autorizada: medição de VRAM continua válida)"
  - "04-09 (rodada válida grava em configuracoes/nnunet/treino/)"
tech-stack:
  added: []
  patterns:
    - "quarentena por movimento (nunca deleção) + LEIA-ME/INVALIDADO.md/INVALIDADO-CR01.txt"
    - "prova de equivalência de plano por igualdade de dicionário sem a chave de intensidade"
key-files:
  created:
    - 04-experimentos/configuracoes/nnunet/treino-invalidado-cr01/INVALIDADO.md
  modified:
    - 04-experimentos/configuracoes/nnunet/plans.json
    - 04-experimentos/configuracoes/nnunet/dataset_fingerprint.json
    - 04-experimentos/configuracoes/nnunet/PROVENIENCIA.md
    - .planning/phases/04-trilha-b-nnu-net-2d/04-CONTEXT.md
    - .planning/phases/04-trilha-b-nnu-net-2d/04-02-SUMMARY.md
    - .planning/phases/04-trilha-b-nnu-net-2d/04-03-SUMMARY.md
decisions:
  - "Janela HU efetiva do nnU-Net após o CR-01: [15, 89] HU (mean 51,4657, std 18,6759), lida do fingerprint novo; a [9, 88] HU antiga é inválida"
  - "Plano nnUNetPlans_6GB refeito é igual ao de 61a246b exceto foreground_intensity_properties_per_channel: a medição de VRAM do 04-MEDICAO continua válida e não houve remedição"
metrics:
  duration: "~22 min"
  completed: 2026-11-17
---

# Phase 4 Plan 07: Quarentena do CR-01, reconversão e replanejamento equivalente — Summary

A rodada contaminada pelo CR-01 está em quarentena sem nada apagado. A base real foi
reconvertida: só mudaram os 171 labels Ischemia da validação, e o `imagesTr` está byte a byte
igual. O `nnUNetPlans_6GB` foi refeito com `--clean` e é igual ao medido em `61a246b` em tudo,
exceto as intensidades. A janela HU efetiva passa de [9, 88] para **[15, 89] HU** e está citada a
partir do fingerprint em PROVENIENCIA.md e na D-58. O exportador endurecido rodou sobre a saída
real de 1 época (997 casos).

## Tarefa 1: quarentena, controle negativo e reconversão (sem commit)

**Espaço:** 250 GiB livres em `C:` (o mínimo pedido era 15 GiB).

**Quarentena** em `C:\dev\uvv\tcc-runs\nnunet\invalidado-cr01\`, toda feita com `mv` no mesmo
volume:

- `results-nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/` (antes em `$nnUNet_results/Dataset501_AVCTC2D/…`)
- `execucao-referencia/` (antes em `$TCC_EXECUCAO_NNUNET`)
- `preprocessed-Dataset501_AVCTC2D/` (antes em `$nnUNet_preprocessed/Dataset501_AVCTC2D`)
- `logs/`: `retomada-250ep.log`, `retomada-250ep.log.err`, `retomada2.log`, `retomada3.log`, `treino_final.log`
- `LEIA-ME.txt`: motivo, data, commit `1cf16ea`, cópia de D:, e a observação de que a rodada de 1 época ficou no lugar e também é do dataset antigo
- material de auditoria gravado ali: `manifesto-raw-antes.csv` (sha256 de 2.497 + 2.497 arquivos), `conversao-antes.csv`, `dataset-antes.json`, `labels-alterados.txt` (os 171 case_id), `plans-61a246b.json` e `fingerprint-61a246b.json`

**Controle negativo** (base antiga, `-k "raw and nenhum_nao_bleeding" --exigir-execucao`), que FALHOU
como esperado:

```
E       AssertionError: 171 casos n�o-Bleeding com pixel de hemorragia no labelsTr (CR-01), por exemplo ['Ischemia_10003', 'Ischemia_10024', 'Ischemia_10077', 'Ischemia_10101', 'Ischemia_10151']
FAILED 04-experimentos/testes/test_artefatos_conversao_nnunet.py::test_raw_nenhum_nao_bleeding_tem_pixel_de_hemorragia
```

**Reconversão** (`conversao.py --forcar`): `conversao: 2497 casos em C:\dev\uvv\tcc-runs\nnunet\raw\Dataset501_AVCTC2D` (2 min).

**Comparação com o manifesto (Passo 6):**

```
imagesTr: 2497 arquivos, 2497 sha256 identicos, 0 diferentes
labelsTr: 171 diferentes
case_id/split/classe iguais entre antigo e novo: True
alterados fora de (nao-Bleeding, validacao): []
alterados com label novo nao-zero: []
classes dos alterados: Counter({'Ischemia': 171})
esperado (nao-Bleeding, validacao, label antigo nao vazio): 171
conjunto alterado == conjunto esperado: True
gt_segmentations da quarentena == labelsTr antigo (sha256): True
```

O conjunto esperado foi calculado a partir do rótulo ANTIGO, lido do `gt_segmentations` da
quarentena. Antes, provei que esse `gt_segmentations` é idêntico, por sha256, ao `labelsTr` antigo
do manifesto. O `conversao.csv` e o `dataset.json` do raw também ficaram byte a byte iguais.

**Splits:** `splits.py` → `train=1500 val=997`. `git diff --exit-code 02-dados/splits/nnunet/splits_final.json`
saiu 0, e o `cmp` entre a cópia do raw e a versionada não acusou diferença. Nada a commitar.

**Prova positiva:** `pytest -k raw --exigir-execucao -rs` deu 3 passed e 0 skipped.

## Tarefa 2: replanejamento e equivalência (commit `3ed7ec6`)

Rodei `nnUNetv2_plan_and_preprocess -d 501 -c 2d -gpu_memory_target 5.5 -overwrite_plans_name nnUNetPlans_6GB --verify_dataset_integrity -npfp 4 -np 4 --clean`
em 3 min 22 s, só em CPU. O log completo está em `tcc-runs/nnunet/plan_and_preprocess-04-07.log`.

**Conferências de parada (todas OK):** `original_median_shape_after_transp [1, 512, 512]`,
`median_relative_size_after_cropping 1.0`, `configurations ['2d']`, `CTNormalization` com
`use_mask_for_norm [False]`. O `nnUNetPlans.json` não existe, e o `splits_final.json` do
preprocessed é igual (cmp) ao do raw e ao versionado.

**Equivalência contra 61a246b:**

```
61a246b patch_size [512, 512] batch_size 8 n_stages 8 features_per_stage [32, 64, 128, 256, 512, 512, 512, 512]
novo patch_size [512, 512] batch_size 8 n_stages 8 features_per_stage [32, 64, 128, 256, 512, 512, 512, 512]
(a) plans sem intensidades iguais: True
(b) spacings igual: True
(b) shapes_after_crop igual: True
(b) median_relative_size_after_cropping igual: True
(b) foreground_intensity_properties_per_channel DIFERENTE: True
```

O comando de verificação do plano imprime `[512, 512] 8 8`. Como o plano não mudou, não houve
remedição de VRAM.

**Janela HU nova (saída literal do Passo 4):**

```
mean 51.46570313540418
std 18.675936920049523
median 51.0
min -146.0
max 1356.0
percentile_00_5 15.0
percentile_99_5 89.0
```

**Versionamento:** `plans.json` e `dataset_fingerprint.json` mudaram só no bloco de intensidades
(12 linhas cada). O `dataset.json` ficou sem diff, porque labels e numTraining não mudaram.
`pytest test_artefatos_conversao_nnunet.py --exigir-execucao -rs` deu 6 passed e 0 skipped.

## Tarefa 3: proveniência, marcação e ensaio do exportador (commits `75c20ba`, `7ef09d3`)

- **PROVENIENCIA.md:**
  - comando novo com `--clean`, data e commits, e a entrada agora é o dataset reconvertido;
  - bloco de equivalência com o comando citado;
  - tabela nova da janela HU (15,0 / 89,0), com a saída literal do fingerprint;
  - mecânica corrigida: foreground = label > 0, só hemorragia das Bleeding de treino e validação;
  - nova seção "Versão invalidada (CR-01, 2026-11-17)".
- **D-58 (04-CONTEXT.md):** reescrita com a janela [15, 89] HU e a linha
  "Correção (2026-11-17, CR-01)". Nenhuma outra decisão foi tocada.
- **Erratas:** um bloco `> Errata (CR-01, 2026-11-17)` no topo de 04-02-SUMMARY e de 04-03-SUMMARY.
  O diff tem só inserções (+7 em cada).
- **git mv** de `configuracoes/nnunet/treino` para `treino-invalidado-cr01/`, com `INVALIDADO.md`.
  Nenhum código ou teste referenciava a pasta antiga.
- **D:** montado. Gravei `D:\tcc-runs-arquivo\nnunet-250epocas-fold0\INVALIDADO-CR01.txt` e não
  renomeei a pasta.
- **Ensaio do exportador** (1 época, `--forcar`), com destino `tcc-runs/nnunet/ensaio-exportador-1epoca`:
  `exportar_predicoes: 997 casos`, `predicoes.csv` com 997 linhas,
  `checkpoint = C:\dev\uvv\tcc-runs\nnunet\results\Dataset501_AVCTC2D\nnUNetTrainer_1epoch__nnUNetPlans_6GB__2d\fold_0\checkpoint_final.pth`
  (caminho absoluto), `epoca_do_checkpoint 1` e `versao_torch 2.14.1+cu130`, igual ao `torch_version`
  do debug.json. O IN-02 não recusou nenhum caso.

## Verificação geral

- `test_artefatos_conversao_nnunet.py --exigir-execucao -rs`: 6 passed, 0 skipped.
- Suíte completa (`source 01-ambiente/guarda_ambiente.sh && uv run pytest`): verde, exit 0, 421 testes (407 passed, 14 skipped). Os 14 skips são os testes de artefato real, que pulam porque esta invocação não carrega a `guarda_nnunet.sh`. Com a guarda e `--exigir-execucao`, os de conversão rodaram acima sem skip. Os de treino (`test_artefatos_treino_nnunet.py`) só passam a ter alvo na rodada nova do 04-09.
- Sem GPU de treino, sem tarefa agendada registrada e sem leitura do teste congelado.

## Deviations from Plan

**1. [Rule 2 - Auditoria] Material extra na quarentena para fechar o Passo 6 com rigor**
- **Contexto:** o Passo 6 pede que os labels alterados sejam exatamente "os não-Bleeding da validação com label antigo não vazio". O label antigo é sobrescrito pela reconversão.
- **Solução:** antes de reconverter, copiei `conversao-antes.csv` e `dataset-antes.json` para a quarentena. O "label antigo não vazio" foi lido do `gt_segmentations` em quarentena, depois de provar que ele é idêntico, por sha256, ao `labelsTr` antigo.
- **Commit:** nenhum (fica só em tcc-runs).

**2. [Nota] O log do plan_and_preprocess ficou em `tcc-runs/nnunet/plan_and_preprocess-04-07.log`.** Não é versionado.

Fora isso, o plano foi executado como escrito.

## Observações

- As cópias de `plans.json` e `dataset_fingerprint.json` no working tree estão em CRLF, como o
  nnU-Net as grava no Windows. O blob no git é LF, por causa de `*.json text eol=lf`.
  `test_preprocessed_copias_versionadas_batem` compara bytes do working tree com o preprocessed e
  passa. Um checkout limpo em outra máquina devolveria LF e faria esse teste falhar contra um
  preprocessed em CRLF. A situação já existia desde 61a246b e não é nova neste plano.
- `ensaio-exportador-1epoca` já existia (do 04-05) e foi sobrescrito com `--forcar`.

## Self-Check: PASSED
