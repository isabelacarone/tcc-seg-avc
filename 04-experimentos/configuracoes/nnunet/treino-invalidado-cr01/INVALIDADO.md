# Proveniência invalidada (CR-01, 2026-11-17)

Os arquivos desta pasta (`training_log_*.txt`, `debug.json`, `progress.png`,
`summary_validacao_nnunet.json`) são da rodada de 250 épocas do plano 04-03, treinada sobre o
dataset nnU-Net convertido no 04-02. Aquela conversão rotulava como hemorragia (label 1) as
lesões de 171 imagens Ischemia da validação, o que contaminou o fingerprint de intensidade (logo a
normalização, clipe [9, 88] HU) e o rótulo de referência da validação.

- **Não citar no artigo.** Nenhum número daqui (inclusive o Dice de sanidade 0,3925) é resultado.
- Preservados só como histórico de proveniência; nada foi apagado.
- A rodada válida, sobre o dataset reconvertido (janela [15, 89] HU), estará em
  `04-experimentos/configuracoes/nnunet/treino/` a partir do plano 04-09.
- Detalhes e localização dos demais artefatos antigos: `../PROVENIENCIA.md`, seção
  "Versão invalidada (CR-01, 2026-11-17)".
