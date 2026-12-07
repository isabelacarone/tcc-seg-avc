# Resultados v2 da Trilha A no teste e no externo (CLS-04, protocolo v2)

Cada pasta traz as três saídas de `04-experimentos/avaliacao/avaliar_classificacao.py`, copiadas sem
alteração das execuções em `tcc-runs` e conferidas por comparação byte a byte:
- `resultados.json`: a fonte única dos números;
- `resultados.csv`;
- `TABELA.md`: valor `[IC inf; IC sup]`, IC de 95% por bootstrap percentil, 2.000 reamostragens,
  semente 42.

A tabela traz dois ICs. O **IC por imagem** (D-67) é estratificado pelo rótulo verdadeiro. O **IC por
pseudo-paciente** (D-79) reamostra os pseudo-pacientes de `02-dados/splits/v2/pseudo_pacientes.csv`,
estratificado pela classe do grupo.

## Como o teste foi lido

O teste v2 vem do split agrupado por pseudo-paciente, congelado em `dea9620`.
- **Leitura única:** cada modelo foi lido **uma única vez**, em 2026-12-07, sob o registro global de
  leituras (`tcc-runs/registro-leituras/`).
- **Condições:** a árvore git estava limpa e o código no commit `d3d9280`.
- **Autorização:** dada pela pesquisadora.
- **Precisão:** a inferência usou a da calibração do limiar, `cuda` com AMP.

Os logits por imagem ficam fora do git, em `predicoes/<split>/predicoes.csv` de cada execução, com
arquivamento em `D:\tcc-runs-arquivo\`. As tabelas podem ser refeitas a partir deles com
`--so-metricas`, sem reler o teste. O diário das leituras está em
`../../resultados-v2/LEITURAS-TESTE-V2.md`.

| Pasta | Execução em `tcc-runs` (`melhor.pth`) | Split | sha256 do `predicoes.csv` |
|---|---|---|---|
| `binaria-teste` | `resnet50-binaria-v2-20261204-200331` (época 32) | teste v2 (948) | `8a03c35a8a1a…` |
| `ternaria-teste` | `resnet50-ternaria-v2-20261204-221324` (época 25) | teste v2 (948) | `616593f7c95f…` |
| `subtipo-teste` | `resnet50-subtipo-v2-20261205-002409` (época 26) | teste v2 (307 positivas) | `6b5c1ddb3e17…` |
| `binaria-externo` | `resnet50-binaria-v2-20261204-200331` (época 32) | externo v2 (200) | `2cb9d163cf84…` |

Hashes completos (`predicoes.csv` / `predicoes.json`):

- `binaria-teste`: `8a03c35a8a1acbc74cc3a8c1bfd9b43d47079039ec2f471baa1ebf66d28e20fd` / `e1a803f5d06846101d94220baf5a7751f0c7a0e376af058d91bff8133c4bd3bd`
- `ternaria-teste`: `616593f7c95f8f0bda283cb4ec84b8d7af20a0ad02160fa611159962de55671e` / `e4c18d7c58e9bf8446c611a25f945a187590ed5be3e82962443e8d9d41877964`
- `subtipo-teste`: `6b5c1ddb3e1787764e82d5678820f68ad882d3515a2cc8b68dca7acc9ada2007` / `a2ed5938e75e67f8c167c9957e12b53e93788c0ec92775cb7a85d3df0842b6ad`
- `binaria-externo`: `2cb9d163cf84b659e16d1c40af717b3da8cb48bbd4c5491caab17f48cf7000da` / `1e8711eb393789ffe06e52ecc8d0ee2d9b3d88b5344fb5a876aef14b9764aeaf`

## Convenções que mudam o número

O texto do artigo precisa repetir estas convenções. São as mesmas do v1:

- **Subtipo = isquemia × hemorragia entre as positivas (D-60).** A classe positiva é `Bleeding = 1`.
- **Externo só na binária, sem quebra por classe (D-61).** O externo v2 tem as 200 imagens da
  External_Test, com 130 negativas e 70 positivas.
- **Ternária:** sensibilidade e especificidade one-vs-rest por classe, com macro-média simples. O
  número principal é a AUC OvR macro.
- **Acurácia sempre com a regra:** `acuracia_no_limiar_<limiar>` nas tarefas de 2 classes,
  `acuracia_argmax` na ternária.
- **Comparação com o v1:** o split v1 (por imagem) tinha vazamento entre pacientes (06-04). Os
  números v1 ficam como análise secundária, e a comparação que vale é esta.
