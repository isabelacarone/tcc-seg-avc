# Diário das leituras do teste v2 (06.1-16)

Autorização da pesquisadora: 2026-12-07 ("Autorizado, voicestudio parado"). Commit: d3d9280.

## 1. Inferência U-Net v2 (etapa inferencia)

- Comando: `uv run python 04-experimentos/avaliacao/inferir_teste.py --config 04-experimentos/configuracoes/unet-base-v2.yaml --checkpoint /c/dev/uvv/tcc-runs/unet-base-v2-20261203-232414/melhor.pth`
- Início: 2026-12-07T17:18:25-03:00; duração 116s; código 0; device cuda
- Checkpoint sha256: 65e7d9b903f63b7194680b7893f19783dd9d68dfa3ebda57cd8f3ea3496f29f7
- Log: avaliacao-v2/l1-unet.log

## 2. Conversão do teste v2 para o nnU-Net 502 (etapa conversao)

- Comando: `uv run python 04-experimentos/avaliacao/converter_teste_nnunet.py --config 04-experimentos/configuracoes/unet-base-v2.yaml --checkpoint C:\dev\uvv\tcc-runs/nnunet/results/Dataset502_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/checkpoint_final.pth` (com guarda_nnunet.sh e TCC_EXECUCAO_NNUNET=C:\dev\uvv\tcc-runs/nnunet/execucao-referencia-v2)
- Início: 2026-12-07T17:20:34-03:00; duração 47s; código 0
- Checkpoint sha256: a4550408ed72c9425d52d59363885dec19deee207f15cdcd0f6e1ca3dd12c56d
- Log: avaliacao-v2/l2-conversao.log

## 3. Predição do nnU-Net 502 no teste v2 (nnUNetv2_predict, sem reserva própria: a reserva é a da conversão)

- Comando: `uv run nnUNetv2_predict -i C:\dev\uvv\tcc-runs/nnunet/entrada-teste-v2 -o C:\dev\uvv\tcc-runs/nnunet/results/Dataset502_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/predicao_teste -d 502 -c 2d -f 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB -chk checkpoint_final.pth`
- Início: 2026-12-07T17:21:35-03:00; duração 295s; código 0
- Log: avaliacao-v2/l3-predict.log

## 4. Exportação das predições do nnU-Net 502 (sem reserva: reformata as máscaras já preditas)

- Comando: `uv run --group nnunet python 04-experimentos/nnunet_trilha_b/exportar_predicoes.py --config 04-experimentos/configuracoes/unet-base-v2.yaml --raiz-predicoes C:\dev\uvv\tcc-runs/nnunet/results/Dataset502_AVCTC2D/nnUNetTrainer_250epochs__nnUNetPlans_6GB__2d/fold_0/predicao_teste --conversao-csv C:\dev\uvv\tcc-runs/nnunet/entrada-teste-v2/conversao_teste.csv --split teste --destino C:\dev\uvv\tcc-runs/nnunet/execucao-referencia-v2`
- Início: 2026-12-07T17:26:39-03:00; duração 30s; código 0
- Log: avaliacao-v2/l4-exportar.log

## 5. Avaliação da Trilha B, U-Net v2 × nnU-Net 502 (etapa avaliacao, duas reservas)

- Comando: `uv run python 04-experimentos/avaliacao/avaliar.py --config 04-experimentos/configuracoes/unet-base-v2.yaml --predicoes-a /c/dev/uvv/tcc-runs/unet-base-v2-20261203-232414/predicoes/teste --predicoes-b /c/dev/uvv/tcc-runs/nnunet/execucao-referencia-v2/predicoes/teste --destino C:\dev\uvv\tcc-runs/avaliacao-v2/segmentacao --pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`
- Início: 2026-12-07T17:27:16-03:00; duração 54s; código 0
- Log: avaliacao-v2/l5-avaliar.log

## 6. ResNet binaria no teste v2 (etapa inferencia+avaliacao)

- Comando: `uv run python 04-experimentos/avaliacao/avaliar_classificacao.py --config 04-experimentos/configuracoes/resnet50-binaria-v2.yaml --checkpoint /c/dev/uvv/tcc-runs/resnet50-binaria-v2-20261204-200331/melhor.pth --split teste --pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`
- Início: 2026-12-07T17:28:27-03:00; duração 121s; código 0
- Checkpoint sha256: befa66a0bd643614adbaf570ede2328bd7d3e218df4f5ffa958d9f8483481403
- Log: avaliacao-v2/l6-binaria-teste.log

## 7. ResNet ternaria no teste v2 (etapa inferencia+avaliacao)

- Comando: `uv run python 04-experimentos/avaliacao/avaliar_classificacao.py --config 04-experimentos/configuracoes/resnet50-ternaria-v2.yaml --checkpoint /c/dev/uvv/tcc-runs/resnet50-ternaria-v2-20261204-221324/melhor.pth --split teste --pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`
- Início: 2026-12-07T17:30:28-03:00; duração 256s; código 0
- Checkpoint sha256: bb9d8c75739f0469a8251751e4bbcfad64997b872fe5c19f6f52c298d61c0df9
- Log: avaliacao-v2/l7-ternaria-teste.log

## 8. ResNet subtipo no teste v2 (etapa inferencia+avaliacao)

- Comando: `uv run python 04-experimentos/avaliacao/avaliar_classificacao.py --config 04-experimentos/configuracoes/resnet50-subtipo-v2.yaml --checkpoint /c/dev/uvv/tcc-runs/resnet50-subtipo-v2-20261205-002409/melhor.pth --split teste --pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`
- Início: 2026-12-07T17:34:44-03:00; duração 89s; código 0
- Checkpoint sha256: 5971ccaf0f8deb2304154bfe23fbcae7fafae281d84f45093e883b9df678572b
- Log: avaliacao-v2/l8-subtipo-teste.log

## 9. ResNet binaria no externo v2 (etapa inferencia+avaliacao)

- Comando: `uv run python 04-experimentos/avaliacao/avaliar_classificacao.py --config 04-experimentos/configuracoes/resnet50-binaria-v2.yaml --checkpoint /c/dev/uvv/tcc-runs/resnet50-binaria-v2-20261204-200331/melhor.pth --split externo --pseudo-pacientes 02-dados/splits/v2/pseudo_pacientes.csv`
- Início: 2026-12-07T17:36:13-03:00; duração 97s; código 0
- Checkpoint sha256: befa66a0bd643614adbaf570ede2328bd7d3e218df4f5ffa958d9f8483481403
- Log: avaliacao-v2/l9-binaria-externo.log

