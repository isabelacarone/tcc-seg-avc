# Trilha A, tarefa `binaria`: Teste congelado

- Imagens: 948 (contagem por classe: Normal 641, AVC 307)
- Decisão: limiar 0,1 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `AVC = 1`.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,9186 [0,8860; 0,9479] | 0,9672 [0,9532; 0,9813] | 0,9846 [0,9756; 0,9919] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.10` | 0,9515 [0,9378; 0,9652] |

## IC por pseudo-paciente: análise de sensibilidade (D-79)

- IC principal: por imagem (D-67). Sensibilidade: reamostra 647 pseudo-pacientes, estratificado pela classe do grupo, com as mesmas reamostragens e a mesma semente; a estimativa pontual é a mesma.

| Linha | Métrica | IC por imagem (unidade = imagem) | IC por pseudo-paciente (unidade = pseudo_paciente) |
|---|---|---|---|
| global | sensibilidade | 0,9186 [0,8860; 0,9479] | 0,9186 [0,8713; 0,9567] |
| global | especificidade | 0,9672 [0,9532; 0,9813] | 0,9672 [0,9513; 0,9809] |
| global | auc | 0,9846 [0,9756; 0,9919] | 0,9846 [0,9707; 0,9944] |
| global | `acuracia_no_limiar_0.10` | 0,9515 [0,9378; 0,9652] | 0,9515 [0,9334; 0,9668] |
