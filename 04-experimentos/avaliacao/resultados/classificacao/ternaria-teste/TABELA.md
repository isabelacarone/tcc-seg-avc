# Trilha A, tarefa `ternaria`: Teste congelado

- Imagens: 994 (contagem por classe: Normal 664, Ischemia 168, Bleeding 162)
- Decisão: `argmax` sobre os logits; esquema multiclasse OvR, macro-média simples (sem `weighted`).
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| Normal | 0,9834 [0,9729; 0,9925] | 0,9697 [0,9485; 0,9879] | 0,9944 [0,9880; 0,9986] |
| Ischemia | 0,9583 [0,9286; 0,9821] | 0,9879 [0,9806; 0,9952] | 0,9967 [0,9921; 0,9994] |
| Bleeding | 0,9630 [0,9321; 0,9878] | 0,9952 [0,9904; 0,9988] | 0,9946 [0,9845; 0,9999] |
| macro (OvR) | 0,9682 [0,9534; 0,9819] | 0,9843 [0,9772; 0,9907] | 0,9952 [0,9892; 0,9991] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_argmax` | 0,9759 [0,9658; 0,9849] |
