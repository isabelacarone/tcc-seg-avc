---
criado: 2026-12-04
origem: rodada da U-Net v2 (06.1-RODADA-UNET-V2-20261204.md), issue #11
resolves_phase: 06.1
---

# Fechar o 06.1-14: agendar as ResNets v2 e o nnU-Net 502

A U-Net v2 já treinou. Ela rodou sozinha na madrugada de 2026-12-04, por disparo manual, e
terminou às 01:10 com código 0. O melhor checkpoint é o da época 26, com Dice de validação 0,8151
e limiar 0,87. Os detalhes estão em
`phases/06.1-protocolo-v2-split-agrupado-por-pseudo-paciente/06.1-RODADA-UNET-V2-20261204.md`.

**A pesquisadora vai decidir mais tarde em que horário as noites de treino vão rodar.** Antes
dessa decisão, nada será agendado.

## O que falta

- [ ] **Decidir o horário dos treinos** das duas rodadas abaixo. A janela padrão vai das 18:30 às
      08:00, e o lançador `rodada_v2.sh` recusa rodar fora dela (código 3). Se o horário mudar,
      é preciso rever essa guarda e o prazo das ResNets, fixado em 07:45.
- [x] **ResNets v2** (agendadas em 2026-12-04 para as 18:30 do mesmo dia: `TCC-RodadaV2-noite1` e `TCC-RodadaV2-noite1-parar` às 08:00 de 2026-12-05) (binária, ternária e subtipo, cerca de 4h no total):
      `agendar_rodada_v2.ps1 -Data <AAAA-MM-DD> -APartirDe binaria`.
- [ ] **nnU-Net 502** (250 épocas, cerca de 10h, pior caso 11h21):
      `agendar_rodada_nnunet.ps1 -Data <AAAA-MM-DD> -Modo inicio -Dataset Dataset502_AVCTC2D`.
      Se for cortado no fim da janela, retomar com `-Modo retomada`.
- [ ] **`PROVENIENCIA.md` v2:** registrar que a U-Net rodou pelo `tcc-runs/rodada-v2/rodada_v2_so_unet.sh`,
      fora do lançador agendado, com o texto e o sha256 do script, como foi feito para os outros dois
      lançadores.
- [ ] **`06.1-14-SUMMARY.md`** e atualização de STATE e ROADMAP, quando as duas rodadas estiverem
      agendadas.
- [ ] **06.1-15 e 06.1-16:** exportar `TCC_EXECUCAO_NNUNET=…/execucao-referencia-v2` depois do
      `source` do `guarda_nnunet.sh`, que hoje aponta para o v1. O exportador precisa de
      `--conversao-csv` explícito para o 502.
- [ ] **Conferência do 06.1-15:** registrar que o limiar da U-Net v2 mudou de 0,45 (v1) para 0,87.
      A curva de Dice é plana, com 0,005 de diferença entre os dois limiares.

## Checklist antes de cada noite

Windows Update pausado (a pausa venceu em 2026-12-01), máquina na tomada e sem suspensão, SSD D:
conectado (`tcc-runs` é uma junction para `D:\tcc-runs`), VS Code fechado, sessão bloqueada com
Win+L e árvore do git limpa na hora do início.

## Resolvido em 2026-12-06

As ResNets v2 rodaram em 2026-12-04 20:02 → 2026-12-05 02:33 e o nnU-Net 502 em 2026-12-05 23:13 → 2026-12-06 09:33, ambos com código 0. O 06.1-14 foi fechado com o SUMMARY (`06.1-14-SUMMARY.md`).
