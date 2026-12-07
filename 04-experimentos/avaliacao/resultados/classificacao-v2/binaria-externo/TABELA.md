# Trilha A, tarefa `binaria`: Validação externa

- Imagens: 200 (contagem por classe: Normal 130, AVC 70)
- Decisão: limiar 0,1 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `AVC = 1`.
- Só a tarefa binária, sem quebra por classe (D-61): a External_Test não tem subtipo.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,9286 [0,8714; 0,9857] | 0,8846 [0,8308; 0,9385] | 0,9651 [0,9359; 0,9870] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.10` | 0,9000 [0,8550; 0,9400] |

## IC por pseudo-paciente: análise de sensibilidade (D-79)

- IC principal: por imagem (D-67). Sensibilidade: reamostra 200 pseudo-pacientes, estratificado pela classe do grupo, com as mesmas reamostragens e a mesma semente; a estimativa pontual é a mesma.

| Linha | Métrica | IC por imagem (unidade = imagem) | IC por pseudo-paciente (unidade = pseudo_paciente) |
|---|---|---|---|
| global | sensibilidade | 0,9286 [0,8714; 0,9857] | 0,9286 [0,8714; 0,9857] |
| global | especificidade | 0,8846 [0,8308; 0,9385] | 0,8846 [0,8308; 0,9385] |
| global | auc | 0,9651 [0,9359; 0,9870] | 0,9651 [0,9359; 0,9870] |
| global | `acuracia_no_limiar_0.10` | 0,9000 [0,8550; 0,9400] | 0,9000 [0,8550; 0,9400] |
