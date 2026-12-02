# Trilha A, tarefa `subtipo`: Teste congelado

- Imagens: 330 (contagem por classe: Ischemia 168, Bleeding 162)
- Decisão: limiar 0,7 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `Bleeding = 1`.
- Subtipo = isquemia vs. hemorragia entre as positivas (D-60); `Bleeding = 1`, coerente com a Trilha B.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,9444 [0,9074; 0,9753] | 0,9940 [0,9821; 1,0000] | 0,9992 [0,9979; 0,9999] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.70` | 0,9697 [0,9515; 0,9879] |
