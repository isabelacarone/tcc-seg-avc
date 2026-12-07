# Trilha A, tarefa `ternaria`: Teste congelado

- Imagens: 948 (contagem por classe: Normal 641, Ischemia 165, Bleeding 142)
- Decisão: `argmax` sobre os logits; esquema multiclasse OvR, macro-média simples (sem `weighted`).
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| Normal | 0,9828 [0,9719; 0,9922] | 0,8697 [0,8306; 0,9055] | 0,9847 [0,9769; 0,9912] |
| Ischemia | 0,8242 [0,7697; 0,8848] | 0,9732 [0,9617; 0,9847] | 0,9724 [0,9598; 0,9833] |
| Bleeding | 0,8310 [0,7676; 0,8873] | 0,9963 [0,9913; 1,0000] | 0,9868 [0,9755; 0,9950] |
| macro (OvR) | 0,8794 [0,8503; 0,9077] | 0,9464 [0,9332; 0,9596] | 0,9813 [0,9729; 0,9881] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_argmax` | 0,9325 [0,9167; 0,9483] |

## IC por pseudo-paciente: análise de sensibilidade (D-79)

- IC principal: por imagem (D-67). Sensibilidade: reamostra 647 pseudo-pacientes, estratificado pela classe do grupo, com as mesmas reamostragens e a mesma semente; a estimativa pontual é a mesma.

| Linha | Métrica | IC por imagem (unidade = imagem) | IC por pseudo-paciente (unidade = pseudo_paciente) |
|---|---|---|---|
| Normal | sensibilidade | 0,9828 [0,9719; 0,9922] | 0,9828 [0,9712; 0,9925] |
| Normal | especificidade | 0,8697 [0,8306; 0,9055] | 0,8697 [0,8063; 0,9226] |
| Normal | auc | 0,9847 [0,9769; 0,9912] | 0,9847 [0,9729; 0,9934] |
| Ischemia | sensibilidade | 0,8242 [0,7697; 0,8848] | 0,8242 [0,7164; 0,9157] |
| Ischemia | especificidade | 0,9732 [0,9617; 0,9847] | 0,9732 [0,9578; 0,9856] |
| Ischemia | auc | 0,9724 [0,9598; 0,9833] | 0,9724 [0,9495; 0,9879] |
| Bleeding | sensibilidade | 0,8310 [0,7676; 0,8873] | 0,8310 [0,7515; 0,9034] |
| Bleeding | especificidade | 0,9963 [0,9913; 1,0000] | 0,9963 [0,9914; 1,0000] |
| Bleeding | auc | 0,9868 [0,9755; 0,9950] | 0,9868 [0,9757; 0,9948] |
| macro (OvR) | sensibilidade | 0,8794 [0,8503; 0,9077] | 0,8794 [0,8341; 0,9192] |
| macro (OvR) | especificidade | 0,9464 [0,9332; 0,9596] | 0,9464 [0,9245; 0,9653] |
| macro (OvR) | auc | 0,9813 [0,9729; 0,9881] | 0,9813 [0,9692; 0,9903] |
| global | `acuracia_argmax` | 0,9325 [0,9167; 0,9483] | 0,9325 [0,9093; 0,9541] |
