# Auditoria visual às cegas dos pseudo-pacientes (D-82)

Esta pasta guarda o **pré-registro** da auditoria (`preregistro.json`). Ele foi commitado
**antes** de qualquer par ser mostrado a quem julga. As regras abaixo estão fixadas nesse
commit e **não mudam depois do julgamento**: se mudassem, o τ e o gate poderiam ser
escolhidos olhando as respostas.

## O que a pesquisadora faz

1. Abrir os 60 PNGs em `$TCC_RAIZ_SAIDA/auditoria-cega-v2/pares/` (`par_001.png` a
   `par_060.png`). Cada PNG mostra duas tomografias lado a lado, na janela de parênquima
   (WL 40 / WW 80), com um traço cinza no meio.
2. Preencher a planilha `$TCC_RAIZ_SAIDA/auditoria-cega-v2/respostas.csv`. Ela abre no
   Excel pt-BR (separador `;`, UTF-8). A pergunta é uma só, na coluna `mesmo_paciente`:
   **mesmo paciente: `sim` / `nao` / `nao sei`**. Maiúsculas e acentos tanto faz (`Não`,
   `NAO SEI` valem). A coluna `observacao` é livre.
3. Salvar como **CSV UTF-8 (delimitado por vírgulas)**, mantendo o `;` como separador. Se
   o Excel salvar em outra codificação, a leitura recusa o arquivo em vez de adivinhar.
4. **Não abrir a pasta `chave/`.** Ela guarda o r, os ids e a faixa de cada par e só é
   aberta pela calibração, depois que as respostas estão prontas.

Se o orientador também julgar, ele preenche **uma cópia**, `respostas_orientador.csv`, de
forma independente, sem ver as respostas da pesquisadora. O kappa entre os dois é
registrado, e as divergências contam como "não sei" (D-82).

## Como as respostas serão lidas (fixado agora)

- **Amostra (D-82):** 60 pares, 12 por faixa de r: [0,90; 0,93), [0,93; 0,95), [0,95; 0,97),
  [0,97; 0,98) e ≥ 0,98. Só treino e validação v1, nunca o teste v1 nem o externo. Semente
  42, ordem embaralhada, r oculto. **Nenhuma imagem aparece em dois pares**, porque muitos
  pares vêm da mesma sequência de fatias.
- **"Não sei" é resposta legítima.** Fica **fora do denominador** das condições (a) e (b):
  a fração de "mesmo paciente" é sim / (sim + não) (D-89). Tem limite próprio, na condição
  (c), de 25% do total de pares.
- **Gate (D-71):** o critério de pseudo-paciente é confiável se (a) na faixa r ≥ 0,98 pelo
  menos 90% dos pares julgados são "mesmo paciente"; (b) existe uma faixa abaixo de 0,95
  com menos de 50%; (c) "não sei" fica em até 25% dos pares. Falha também se o maior
  pseudo-paciente do pool interno passar de 1% do pool. Qualquer falha leva ao caminho A.
- **τ (D-83):** o limite inferior da faixa mais baixa em que pelo menos 50% dos pares são
  "mesmo paciente", aplicado literalmente. Se o maior componente violar o limite de 1%,
  sobe-se uma faixa, uma única vez; se ainda violar, o gate falha.
- O `preregistro.json` guarda todas as constantes dessa regra e o sha256 delas
  (`sha256_regras`). A calibração e `exigir-gate` recusam regras diferentes das
  pré-registradas.

## Uso do teste v1 nesta auditoria

A regra do maior componente (> 1% do pool interno, D-71/D-83) usa as imagens do teste v1
só como nós do grafo de pixels — sem rótulo, sem modelo; nenhum parâmetro é escolhido a
partir delas.

## Integridade (commit-reveal)

O `preregistro.json` guarda o sha256 da chave (que fica fora do git), o sha256 de cada um
dos 60 PNGs e o sha256 da planilha em branco. A calibração (plano 06.1-06) recusa uma
chave ou um PNG que não bata com esses hashes. A chave só entra no repositório depois
do julgamento, na calibração.
