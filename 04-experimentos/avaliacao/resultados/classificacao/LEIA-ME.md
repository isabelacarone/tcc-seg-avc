# Resultados da Trilha A no teste congelado e no externo (CLS-04)

Cada pasta tem as três saídas de `04-experimentos/avaliacao/avaliar_classificacao.py`, copiadas
sem alteração das execuções em `tcc-runs`: `resultados.json` (fonte única dos números),
`resultados.csv` e `TABELA.md` (valor `[IC inf; IC sup]`, IC de 95% por bootstrap percentil, 2.000
reamostragens, unidade = imagem, estratificado pelo rótulo verdadeiro, semente 42).

O teste congelado foi lido **uma única vez por modelo**, em 2026-12-01, com a árvore git limpa e
o código no commit `d03cfd5`. A inferência usou a precisão da calibração do limiar: `cuda` com
AMP, lida da configuração gravada no checkpoint (os checkpoints de 18-19/11 são anteriores aos
campos `device_calibracao`/`amp_calibracao`). Os logits por imagem ficam fora do git, em
`predicoes/<split>/predicoes.csv` de cada execução, e as tabelas são refazíveis a partir deles
com `--so-metricas`, sem reler o teste.

| Pasta | Execução em `tcc-runs` (`melhor.pth`) | Split | sha256 do `predicoes.csv` |
|---|---|---|---|
| `binaria-teste` | `resnet50-binaria-20261118-224933` (época 32) | teste (994) | `bba4ef3975f5…` |
| `ternaria-teste` | `resnet50-ternaria-20261119-003437` (época 29) | teste (994) | `80249289cbb0…` |
| `subtipo-teste` | `resnet50-subtipo-20261119-021120` (época 36) | teste (330) | `7ae0ec6ce938…` |
| `binaria-externo` | `resnet50-binaria-20261118-224933` (época 32) | externo (200) | `e20f2dda1f42…` |

Os hashes completos dos `predicoes.csv` e `predicoes.json` estão em `resultados.json`
(`proveniencia_das_predicoes`) e, para o CSV, abaixo:

- `binaria-teste`: `bba4ef3975f553879292ef042d96e43e00c4c66bf4414cd540d6eea5dd4d1396`
- `ternaria-teste`: `80249289cbb09983dbfe3d5fdbff0b7ca0cde31d1646365527536e59a9d1e0af`
- `subtipo-teste`: `7ae0ec6ce9381f7bd51460554e427dd0bbd818d5d7b5b8a6edc3f9ab46f784b2`
- `binaria-externo`: `e20f2dda1f4291168448baf71ff78ab574525692a86762db238135a0e8b11827`

Convenções que mudam o número, e que o texto do artigo precisa repetir:

- **Subtipo = isquemia vs. hemorragia entre as positivas (D-60).** Classe positiva `Bleeding = 1`,
  coerente com a Trilha B. A base não tem rótulo de subtipo de hemorragia.
- **Externo só na binária, sem quebra por classe (D-61).** O `labels.csv` da External_Test é
  binário (130 negativas, 70 positivas) e não tem subtipo.
- **Ternária:** sens/esp one-vs-rest por classe e macro-média simples; AUC OvR macro como número
  principal. Sem `weighted`.
- **Acurácia sempre com a regra:** `acuracia_no_limiar_<limiar>` nas tarefas de 2 classes,
  `acuracia_argmax` na ternária.
- **Sem PatientID**, fatias do mesmo paciente entram como independentes na reamostragem e a
  largura do IC é subestimada.
