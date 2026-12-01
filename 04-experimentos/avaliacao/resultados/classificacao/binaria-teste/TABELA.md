# Trilha A, tarefa `binaria`: Teste congelado

- Imagens: 994 (contagem por classe: Normal 664, AVC 330)
- Decisão: limiar 0,14 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `AVC = 1`.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,9606 [0,9364; 0,9788] | 0,9804 [0,9699; 0,9895] | 0,9945 [0,9888; 0,9984] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.14` | 0,9738 [0,9638; 0,9829] |
