# Trilha A, tarefa `binaria`: Validação externa

- Imagens: 200 (contagem por classe: Normal 130, AVC 70)
- Decisão: limiar 0,14 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `AVC = 1`.
- Só a tarefa binária, sem quebra por classe (D-61): a External_Test não tem subtipo.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,9000 [0,8286; 0,9571] | 0,9385 [0,8923; 0,9769] | 0,9811 [0,9629; 0,9936] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.14` | 0,9250 [0,8900; 0,9600] |
