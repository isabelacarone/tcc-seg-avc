# Trilha A, tarefa `subtipo`: Teste congelado

- Imagens: 307 (contagem por classe: Ischemia 165, Bleeding 142)
- Decisão: limiar 0,3 na probabilidade da classe positiva, calibrado na validação (Youden).
- Classe positiva: `Bleeding = 1`.
- Subtipo = isquemia vs. hemorragia entre as positivas (D-60); `Bleeding = 1`, coerente com a Trilha B.
- IC de 95% por bootstrap percentil, 2000 reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42.
- Precisão da inferência: device `cuda`, AMP ligado (a da calibração do limiar).

| Linha | Sensibilidade | Especificidade | AUC |
|---|---|---|---|
| global | 0,8873 [0,8310; 0,9366] | 0,9758 [0,9515; 0,9939] | 0,9720 [0,9510; 0,9888] |

| Acurácia (regra) | Valor [IC inf; IC sup] |
|---|---|
| `acuracia_no_limiar_0.30` | 0,9349 [0,9088; 0,9609] |

## IC por pseudo-paciente: análise de sensibilidade (D-79)

- IC principal: por imagem (D-67). Sensibilidade: reamostra 128 pseudo-pacientes, estratificado pela classe do grupo, com as mesmas reamostragens e a mesma semente; a estimativa pontual é a mesma.

| Linha | Métrica | IC por imagem (unidade = imagem) | IC por pseudo-paciente (unidade = pseudo_paciente) |
|---|---|---|---|
| global | sensibilidade | 0,8873 [0,8310; 0,9366] | 0,8873 [0,8082; 0,9575] |
| global | especificidade | 0,9758 [0,9515; 0,9939] | 0,9758 [0,9458; 0,9947] |
| global | auc | 0,9720 [0,9510; 0,9888] | 0,9720 [0,9342; 0,9960] |
| global | `acuracia_no_limiar_0.30` | 0,9349 [0,9088; 0,9609] | 0,9349 [0,8898; 0,9714] |
