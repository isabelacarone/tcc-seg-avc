# Phase 6: Trilha A — Classificação ResNet-50 - Research

**Researched:** 2026-11-16
**Domain:** Transfer learning (ResNet-50/ImageNet) para classificação de TC de crânio, sobre a infra de treino da Phase 3
**Confidence:** MEDIUM-HIGH (API do torchvision e estado do código: HIGH; janelas e normalização: MEDIUM, com uma pendência explícita para a usuária; orçamento de VRAM: MEDIUM, exige medição em Wave 0)

---

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

- **D-60:** CLS-03 é **"isquemia vs. hemorragia entre as positivas"** — 2 classes, 2.204
  imagens, sem `Normal`. A base não tem rótulo de subtipo de hemorragia. Consequência
  obrigatória para o artigo: o texto precisa dizer *qual* subtipo e as limitações precisam
  declarar que a base não permite subtipos de hemorragia.
- **D-61:** O teste externo de 200 imagens entra **só na tarefa binária**, reportado à parte
  como validação externa. Nenhuma tabela de resultado externo pode ser quebrada por classe.
- **D-62:** **3 canais, cada um uma janela do protocolo.** Não replicar canal, não somar os
  pesos de `conv1`.
- **D-63:** A terceira janela é **parâmetro do YAML**, nunca constante no código. O cache da
  Phase 2 guarda HU, logo **não exige reconstrução do cache**.
- **D-64:** **Descongelamento progressivo** (cabeça primeiro, depois os blocos finais do
  backbone). O cronograma é hiperparâmetro do YAML versionado.
- **PENDENTE-06A:** **qual é a terceira janela não está decidido.** O researcher levanta
  citação e parametrização; a escolha final é da usuária. Ver `## PENDENTE-06A` abaixo.

### Claude's Discretion

- Estrutura interna dos módulos novos, nomes de funções e organização dos testes, seguindo as
  convenções já estabelecidas (português, snake_case, docstrings citando a seção do protocolo).
- Como as três tarefas compartilham a infra: uma única execução parametrizada por tarefa, ou
  três pontos de entrada. O critério é o da ROADMAP ("variantes reutilizando a mesma infra"),
  a forma é de implementação.
- Composição dos lotes para a tarefa ternária e de subtipo (a D-36 fixou 1:1 para a Trilha B,
  mas lá o problema era segmentação binária com 0,7% de área positiva; aqui o desbalanceamento
  é outro e o planner deve decidir com a evidência da base).

### Deferred Ideas (OUT OF SCOPE)

- Subtipos de hemorragia de verdade (EDH/SDH/IPH/SAH/IVH).
- Validação externa das tarefas ternária e de subtipo (a External_Test é binária).
- Comparação formal Trilha A vs. Trilha B — é análise de resultados, pertence à Phase 7/artigo.

**Também fora de escopo, por instrução do orquestrador:** qualquer trabalho de segmentação, e
qualquer leitura do teste congelado fora de `04-experimentos/avaliacao/`.
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Descrição | Suporte desta pesquisa |
|----|-----------|------------------------|
| CLS-01 | ResNet-50 ajustada (fine-tuning) realiza detecção binária AVC vs. normal | `## Standard Stack` (API `weights=ResNet50_Weights.*`, troca da `fc`), `## Pattern 2` (descongelamento), `## Pitfall 1` (resolução/VRAM), `## Pattern 1` (3 canais) |
| CLS-02 | ResNet-50 realiza classificação ternária (normal / isquemia / hemorragia) | `## Pattern 3` (uma execução parametrizada por `tarefa`), `## Desbalanceamento por tarefa` |
| CLS-03 | ResNet-50 realiza classificação de subtipos conforme o protocolo — **redefinida pela D-60** como isquemia vs. hemorragia entre as positivas | `## Pattern 3` (filtro de registros por tarefa), `## Desbalanceamento por tarefa` |
| CLS-04 | Sensibilidade, especificidade e AUC com ICs por bootstrap no teste congelado | `## Métricas de classificação`, `## Bootstrap: reusar a D-67`, `## Pitfall 4` (limiar calibrado na validação) |
</phase_requirements>

---

## Summary

Esta fase é, em termos de risco técnico, a mais barata do milestone: ResNet-50 com pesos do
ImageNet é a arquitetura mais documentada de visão computacional, o `torchvision` já está
pinado em `0.29.1+cu130`, e toda a infraestrutura cara — configuração YAML tipada com override,
sementes, procedência, registro de métricas por época, AMP, parada antecipada, cache de HU —
já existe e foi testada na Phase 3. O trabalho real desta fase é de **integração e de
protocolo**, não de arquitetura: estender o janelamento de 2 para 3 canais sem quebrar a
Trilha B, parametrizar uma execução por tarefa, e produzir métricas de classificação com IC
que conversem com o que a Phase 5 vai construir para a segmentação.

Três achados mudam o plano. Primeiro: **`carregar_split_de_avaliacao` já aceita `"externo"`**
(`04-experimentos/avaliacao/dados_avaliacao.py`, `SPLITS_DE_AVALIACAO = {"teste", "externo"}`)
— a preocupação registrada no `<code_context>` do CONTEXT.md não se confirma, e a D-61 não
custa trabalho de carregamento. Segundo: **`_construir` em `configuracao.py` não recursa em
campos cuja anotação é `Janela | None`**, porque testa `isinstance(tipo, type) and
is_dataclass(tipo)` e um `UnionType` falha nesse teste — adicionar a terceira janela como campo
opcional **sem corrigir `_construir`** entregaria silenciosamente um `dict` onde o código espera
uma `Janela`. Terceiro: a janela **ampla do protocolo (WL 80 / WW 200) já é, em valores, a
janela de sangue/subdural da literatura** — o que elimina um dos candidatos óbvios a terceira
janela e deixa a escolha real entre a *stroke window* estreita e a janela óssea.

Sobre a resolução de entrada, que o orquestrador pediu explicitamente: a recomendação é
**manter 512×512, sem redimensionar para 224**, com `batch_size` inicial 8 e AMP, e uma tarefa
de Wave 0 que **mede** o pico de VRAM antes de o treino longo começar. O argumento decisivo não
é de memória, é de sinal: a menor lesão anotada da base tem 56 px (STATE, plano 02-04); a 224
ela vira ~11 px, e os achados precoces de isquemia são diferenças de poucos HU em regiões
grandes mas de baixíssimo contraste, que uma redução de 5,2× em área apaga por média. O
`AdaptiveAvgPool2d` da ResNet-50 do torchvision aceita 512 nativamente (verificado: a saída de
`layer4` vira 16×16 em vez de 7×7), então não há obstáculo de implementação — só custo
computacional, ~5,2× em FLOPs por imagem (4,09 GFLOPs a 224 → ~21 GFLOPs a 512).

**Primary recommendation:** reusar os módulos de infraestrutura (`configuracao`, `sementes`,
`registro`, `proveniencia`, `imagem`, `execucao` como molde) e escrever um **laço irmão**
`treinamento/laco_classificacao.py` em vez de ramificar `laco.py` — "mesma infra" se cumpre
compartilhando os módulos de infraestrutura, não enfiando duas tarefas incompatíveis na mesma
função de 350 linhas.

---

## Architectural Responsibility Map

Não há tiers de aplicação aqui; o análogo útil é **qual módulo é dono de cada capacidade**.

| Capacidade | Módulo dono (primário) | Secundário | Razão |
|------------|------------------------|-----------|-------|
| Terceira janela / montagem de canais | `treinamento/imagem.py` (`montar_canais`) | `treinamento/configuracao.py` (`ConfiguracaoJanelas`) | O docstring de `montar_canais` declara esta pendência nominalmente; janela é parâmetro, o schema é dono do valor |
| Schema do experimento da Trilha A | `treinamento/configuracao.py` | `04-experimentos/configuracoes/resnet50-base.yaml` | `_construir` recusa chaves desconhecidas; bloco novo com default é o padrão já estabelecido |
| Construção do modelo + cabeça + grupos de descongelamento | `treinamento/modelo_classificacao.py` (novo) | — | `modelo.py` é a U-Net e nada mais; `construir_modelo` lá só entende `unet` |
| `Dataset` com alvo escalar | `treinamento/conjunto_dados.py` (classe irmã) | — | Reusa `aumentar_par` e `resolver_contido`; duplicar a afim seria duas fontes de verdade |
| Laço de treino / AMP / parada / checkpoints | `treinamento/laco_classificacao.py` (novo) | `treinamento/registro.py`, `proveniencia.py` | Ver `## Pattern 4` para a justificativa de não ramificar `laco.py` |
| Métricas (sens/esp/AUC) — **puras** | `treinamento/metricas_classificacao.py` (novo) | — | Regra já estabelecida: módulo de métricas não faz I/O nem lê YAML |
| Bootstrap / IC | `04-experimentos/avaliacao/` (compartilhado com a Phase 5, D-67) | — | "Há duas formas de obter o valor, nunca duas contas" |
| Leitura do teste congelado e do externo | `avaliacao/dados_avaliacao.py` (**já pronto**) | — | D-22; `SPLITS_DE_AVALIACAO` já inclui `"externo"` |

---

## Standard Stack

### Core

| Biblioteca | Versão (pinada no repo) | Propósito | Por que é o padrão |
|------------|------------------------|-----------|--------------------|
| `torch` | 2.14.1+cu130 | Treino, AMP (`torch.amp.GradScaler`), otimizador | Já é a base da Trilha B [VERIFIED: `pyproject.toml` linha 8, `uv.lock`] |
| `torchvision` | 0.29.1+cu130 | `resnet50` + `ResNet50_Weights` do ImageNet | Implementação de referência da ResNet-50; pesos oficiais versionados [VERIFIED: import executado no venv do projeto] |
| `scikit-learn` | 1.9.1 | `roc_auc_score`, `confusion_matrix`, `roc_curve` | Já está no lock (dependência transitiva do nnU-Net) [VERIFIED: `uv.lock`] |
| `numpy` | 2.5.4 | Métricas puras, bootstrap | Já é a base do `metricas.py` |

**Nada novo precisa ser instalado.** Esta fase não acrescenta nenhuma dependência ao
`pyproject.toml`. `scikit-learn` já está resolvido no `uv.lock`, mas **não está declarado como
dependência direta** — se o código do pipeline passar a importá-lo, ele deve ser promovido a
dependência direta em `pyproject.toml`, senão uma futura remoção do nnU-Net quebraria a Trilha A
em silêncio. [VERIFIED: `grep` em `pyproject.toml` não lista `scikit-learn` entre as dependências]

**Alternativa a `scikit-learn`, se a usuária preferir zero dependência nova direta:** AUC por
trapézio sobre a curva ROC é ~15 linhas de numpy e tem caso de teste analítico fácil (AUC de um
separador perfeito = 1,0; de um classificador aleatório = 0,5). Sensibilidade e especificidade
são contagens. Dado que o repositório já escreveu o próprio `dice_binario` em vez de importar,
isso é coerente com a cultura do projeto — mas AUC multiclasse OvR com empates é exatamente o
tipo de detalhe que vale delegar. **Recomendação: usar `scikit-learn` e promovê-lo a dependência
direta.** [ASSUMED — é julgamento, não fato verificável]

### API atual do torchvision (substitui `pretrained=`)

```python
from torchvision.models import resnet50, ResNet50_Weights

# DEFAULT == IMAGENET1K_V2 (acc@1 80.858); IMAGENET1K_V1 tem acc@1 76.13
modelo = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
modelo.fc = torch.nn.Linear(2048, n_classes)   # 2 ou 3
```

[CITED: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html]

**Qual enum escolher — e isto deve ir para o YAML, não para o código.** `IMAGENET1K_V2` tem
acc@1 muito melhor (80,86 vs 76,13), mas foi treinada com a *receita* moderna do torchvision
(mixup, cutmix, 600 épocas, label smoothing, EMA). `IMAGENET1K_V1` é o checkpoint clássico,
que é o que praticamente toda a literatura médica de transfer learning cita quando escreve
"ResNet-50 pré-treinada no ImageNet". **Para um artigo, `IMAGENET1K_V1` é o mais defensável e o
mais comparável com trabalhos anteriores**; a V2 é a escolha se o objetivo for desempenho máximo.
Em qualquer caso o valor pertence ao YAML (`modelo.pesos: IMAGENET1K_V1`), porque é literalmente
item 25 do CLAIM 2024. [CITED: tabela de acurácias na página oficial] [ASSUMED: a preferência
por V1 em literatura médica é julgamento meu, não medido]

**Estrutura verificada da ResNet-50** (executado no venv do projeto, torchvision 0.29.1):

```
children: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
conv1: Conv2d(3, 64, k=7, s=2, p=3, bias=False)   -> 9.408 pesos
fc:    Linear(2048 -> 1000)                        -> 2.049.000 pesos
total: 25,557 M parâmetros

layer1: 3 blocos,  0,22 M params
layer2: 4 blocos,  1,22 M params
layer3: 6 blocos,  7,10 M params
layer4: 3 blocos, 14,96 M params
```

[VERIFIED: execução local, `../tcc-venv/venv-tcc/Scripts/python.exe`]

Note a distribuição: `layer4` sozinha tem **58,5%** dos parâmetros do backbone. É por isso que
"descongelar layer4" é o primeiro degrau natural da D-64 — é onde está a capacidade, e é onde
estão as features mais específicas do ImageNet (as que menos transferem).

---

## Package Legitimacy Audit

Esta fase **não instala nenhum pacote novo**. Todas as bibliotecas usadas já estão no
`uv.lock` com hashes, resolvidas na Phase 1 (REPRO-01) e verificadas por `uv sync --frozen`.

| Pacote | Registro | Situação | Disposição |
|--------|----------|----------|------------|
| `torch` 2.14.1+cu130 | índice oficial PyTorch (`download.pytorch.org/whl/cu130`) | já no lock, já em uso | Aprovado, sem ação |
| `torchvision` 0.29.1+cu130 | índice oficial PyTorch | já no lock, já em uso | Aprovado, sem ação |
| `scikit-learn` 1.9.1 | PyPI | já no lock (transitivo) | **Promover a dependência direta** em `pyproject.toml` se o pipeline importá-lo |

**Pacotes removidos por veredito [SLOP]:** nenhum — nenhum pacote novo foi recomendado.
**Pacotes sinalizados [SUS]:** nenhum.

`slopcheck` não foi executado porque não há instalação nova a auditar; o risco que ele mitiga
(slopsquatting) não existe quando o conjunto de pacotes é o que já está pinado por hash.

---

## Architecture Patterns

### Diagrama do fluxo

```
split_interno.csv ──> dados.carregar_split("treino"|"validacao")   [guarda D-22]
                            │
                            ├─ filtro + mapeamento POR TAREFA
                            │    binaria : todos → rotulo (0/1)
                            │    ternaria: todos → {Normal:0, Ischemia:1, Bleeding:2}
                            │    subtipo : só positivas → {Ischemia:0, Bleeding:1}
                            v
                   ConjuntoClassificacao (cache HU .npy)
                            │
                   np.load(hu)  ──> aumentar_par (HU, D-39) ──> montar_canais(3 janelas)
                            │                                       │
                            │                                [0,1] por janela
                            │                                       │
                            │                            normalizar (ImageNet mean/std)
                            v                                       v
                   DataLoader (batch 8, AMP)  ────────────> ResNet-50
                                                   conv1/bn1/layer1..4/avgpool/fc(n_classes)
                            │                                       │
                   descongelamento progressivo (D-64, YAML)         │
                            │                                       v
                            │                           CrossEntropyLoss(weight=...)
                            v
                   laco_classificacao.treinar
                     ├─ por época: AUC de validação ──> parada antecipada + ReduceLROnPlateau
                     ├─ registro.py  (metricas.csv / metricas.jsonl)
                     ├─ proveniencia.py (commit, versões, GPU — D-13)
                     └─ melhor.pth / ultimo.pth  +  limiar calibrado na validação

                              ===== fronteira do congelamento (D-22) =====

04-experimentos/avaliacao/  ──> carregar_split_de_avaliacao("teste"|"externo")
                            ──> inferência única por modelo
                            ──> sens/esp/AUC + bootstrap percentil 2.000× (D-67)
                            ──> tabela interna  +  tabela externa SEPARADA (D-61, binária só)
```

### Estrutura de arquivos recomendada

```
04-experimentos/
├── configuracoes/
│   ├── unet-base.yaml                      # existente, NÃO deve quebrar
│   └── resnet50-base.yaml                  # novo
├── treinamento/
│   ├── imagem.py                           # ESTENDER: montar_canais 2→3 janelas
│   ├── configuracao.py                     # ESTENDER: janela.terceira + bloco classificacao
│   ├── conjunto_dados.py                   # ESTENDER: ConjuntoClassificacao
│   ├── modelo_classificacao.py             # novo: resnet50 + cabeça + grupos de parâmetro
│   ├── metricas_classificacao.py           # novo: PURO (sens/esp/AUC/matriz de confusão)
│   ├── laco_classificacao.py               # novo: laço irmão
│   └── execucao_classificacao.py           # novo: ponto de entrada, molde de execucao.py
└── avaliacao/
    └── ...                                 # compartilhado com a Phase 5 (bootstrap, D-67)
```

### Pattern 1: terceira janela sem quebrar a Trilha B

O problema concreto: `ConfiguracaoJanelas` tem hoje dois campos **obrigatórios**
(`parenquima`, `ampla`), e `unet-base.yaml` declara exatamente esses dois. Acrescentar um
terceiro campo obrigatório invalidaria um YAML já versionado e citado.

**A armadilha, verificada no código.** `_construir` (`configuracao.py:555-580`) só recursa em
sub-dataclasses quando `isinstance(tipo, type) and is_dataclass(tipo)`. Com
`from __future__ import annotations` + `get_type_hints`, a anotação `Janela | None` resolve para
um `UnionType`, que **não** é `type` — logo a condição é falsa, nenhuma recursão acontece, e o
`dict` cru do YAML é passado direto para o construtor de `ConfiguracaoJanelas`. Resultado:
`janelas.terceira` seria um `dict`, e `janelas.terceira.centro` levantaria `AttributeError` só
no primeiro `__getitem__` — ou seja, **depois** do setup, dentro de um worker do `DataLoader`.
Isso é precisamente o modo de falha que a D-18 (falha fechada) existe para evitar.

Note que `_converter_valor` (linha 466) **já** trata `Union`/`UnionType` corretamente para
`--set`; é só `_construir` que não trata. A assimetria é o bug.

**Correção recomendada** (uma tarefa própria, com teste):

```python
# configuracao.py, dentro do laço de _construir
tipo = declarados[campo.name]
if get_origin(tipo) in (Union, UnionType):          # desembrulha Optional
    alternativas = [arg for arg in get_args(tipo) if arg is not type(None)]
    if len(alternativas) == 1:
        tipo = alternativas[0]
if isinstance(tipo, type) and is_dataclass(tipo) and valor is not None:
    valor = _construir(tipo, valor, f"{prefixo}{campo.name}.")
```

Com isso:

```python
@dataclass(frozen=True)
class ConfiguracaoJanelas:
    parenquima: Janela
    ampla: Janela
    # None = 2 canais (Trilha B, D-28). Preenchida = 3 canais (Trilha A, D-62).
    # Sem default de VALOR: a terceira janela é escolha de protocolo (D-63) e
    # um default aqui seria hiperparâmetro escondido no código.
    terceira: Janela | None = None
```

e `montar_canais` empilha 2 ou 3 conforme `terceira is None`. A ordem continua contrato:
`[parenquima, ampla, terceira]`.

**Teste obrigatório (regressão da Trilha B):** carregar `unet-base.yaml` continua dando
`montar_canais(...).shape[0] == 2`. O `test_config_modelo_canais_entrada_igual_2`
(`test_configuracao.py:295`) é lido sobre `unet-base.yaml` especificamente — verificar isso ao
editar, porque um teste que valide "canais_entrada == 2" para *qualquer* configuração
quebraria com `resnet50-base.yaml`.

### Pattern 2: descongelamento progressivo (D-64)

Grupos naturais da ResNet-50 do torchvision, do mais genérico ao mais específico:

```
grupo 0 (nunca descongela, ou descongela por último): conv1, bn1
grupo 1: layer1   (0,22 M)   — bordas, texturas; transfere bem, raramente vale descongelar
grupo 2: layer2   (1,22 M)
grupo 3: layer3   (7,10 M)
grupo 4: layer4   (14,96 M)  — features mais específicas do ImageNet; primeiro degrau
grupo 5 (sempre treina): fc  (2,05 M para 1000 classes; 4.098 para 2 classes)
```

Expressão em YAML — cronograma declarado, não constante no código:

```yaml
classificacao:
  tarefa: binaria
  pesos: IMAGENET1K_V1
  descongelamento:
    # época → lista de grupos liberados A PARTIR dela. Cumulativo.
    - { epoca: 0,  grupos: [fc] }
    - { epoca: 5,  grupos: [layer4] }
    - { epoca: 10, grupos: [layer3] }
    # taxas discriminativas: cada grupo entra no otimizador com a sua
    taxas_por_grupo: { fc: 1.0e-3, layer4: 1.0e-4, layer3: 1.0e-5 }
```

**Como taxas discriminativas interagem com o cronograma — e o erro clássico.** Há duas formas
de implementar, e só uma é robusta:

- **Ruim:** reconstruir `torch.optim.Adam` a cada descongelamento. O Adam perde os momentos
  acumulados (`exp_avg`, `exp_avg_sq`) dos grupos que já treinavam, e a perda dá um salto
  visível na época do descongelamento — que depois é interpretado erroneamente como "o
  descongelamento piorou o modelo".
- **Recomendado:** criar o otimizador **uma vez**, no início, com **todos** os `param_groups` já
  declarados e as suas `lr` discriminativas, e implementar o descongelamento apenas alternando
  `param.requires_grad`. Parâmetros com `requires_grad=False` não recebem gradiente, e o Adam
  não os atualiza (o `p.grad is None` faz o `step` pular o parâmetro). Os momentos dos grupos já
  ativos sobrevivem intactos.

[ASSUMED: o argumento sobre perda de momento do Adam é raciocínio sobre a semântica documentada
do otimizador, não uma medição nesta base.]

**Dois cuidados que valem mencionar no plano:**

1. **BatchNorm não congela com `requires_grad=False`.** As estatísticas correntes
   (`running_mean`/`running_var`) continuam sendo atualizadas em `train()` mesmo com os pesos
   congelados. Com um domínio tão distante do ImageNet, isso faz as estatísticas derivarem
   durante a fase "só cabeça" — o que pode ser desejável (adapta ao domínio) ou indesejável
   (destrói a calibração pré-treinada antes de a cabeça estar pronta). A escolha deve ser
   **declarada** no YAML (`congelar_bn: true|false`), não deixada implícita. Congelar = chamar
   `.eval()` nos módulos `nn.BatchNorm2d` congelados a cada época. [ASSUMED: o comportamento do
   BN é documentado no PyTorch; qual escolha é melhor aqui não foi medido]
2. **Memória.** Na fase "só cabeça", nenhum gradiente do backbone é guardado, o consumo cai
   muito, e seria tentador usar batch maior nessa fase. **Não fazer isso**: batch variável entre
   fases muda a estatística do BN e o número efetivo de passos por época, e vira hiperparâmetro
   não declarado. Fixar o `batch_size` pelo pior caso (todos os grupos liberados).

### Pattern 3: uma execução parametrizada por tarefa

A ROADMAP pede "variantes reutilizando a mesma infra". O caminho mais limpo é **um ponto de
entrada** com `classificacao.tarefa` no YAML, e uma função pura que mapeia registros → rótulos:

```python
def rotulos_da_tarefa(
    registros: Sequence[RegistroSplit], tarefa: str
) -> tuple[list[RegistroSplit], list[int], tuple[str, ...]]:
    """Filtra os registros e devolve (registros, rótulos, nomes das classes).

    Devolve os três juntos de propósito: a tarefa `subtipo` REMOVE registros
    (D-60), e separar filtro de rotulagem deixaria os dois desalinhados por um
    descuido de índice.
    """
```

Três YAMLs irmãos (`resnet50-binaria.yaml`, `-ternaria.yaml`, `-subtipo.yaml`), ou um YAML base
com `--set classificacao.tarefa=ternaria`. **Recomendação: três YAMLs versionados**, porque cada
tarefa tem `n_classes` e pesos de classe diferentes, e o artigo precisa citar a configuração de
cada experimento separadamente (CLAIM 2024 item 25). Um YAML + `--set` deixa a configuração
efetiva só no artefato de execução, que não está versionado no git.

Contagens verificadas, para o planner dimensionar:

| Tarefa | N total | Classes | Treino (70%) ≈ | Validação ≈ | Teste ≈ |
|--------|---------|---------|----------------|-------------|---------|
| binária | 6.630 | 4.426 Normal : 2.204 AVC (2,01:1) | 4.639 | 997 | 994 |
| ternária | 6.630 | 4.426 : 1.130 Ischemia : 1.074 Bleeding | 4.639 | 997 | 994 |
| subtipo | 2.204 | 1.130 Ischemia : 1.074 Bleeding (1,05:1) | ~1.542 | ~331 | ~330 |
| externa (binária) | 200 | 130 neg : 70 pos | — | — | 200 |

A tarefa de subtipo tem **~1.542 imagens de treino** — é o experimento com maior risco de
sobreajuste, e é onde o descongelamento progressivo mais importa (liberar o backbone inteiro
com 1,5 k imagens destrói as features do ImageNet). Vale o planner declarar isso.

### Pattern 4: laço irmão, não ramificação de `laco.py`

**Recomendação: `treinamento/laco_classificacao.py` novo, e NÃO ramificar `laco.py`.**

Evidência: `laco.py` tem 837 linhas e é estruturalmente de segmentação. `treinar` instancia
`UNet(...)` diretamente e rejeita qualquer outra arquitetura; usa `PerdaCombinada`; faz parada
antecipada sobre Dice (`deve_parar(historico_dice, ...)`); chama `exigir_grade_declarada` e
`calibrar_e_gravar` sobre uma grade de limiares de máscara; e `_conjuntos` monta
`ConjuntoSegmentacao` + `AmostradorBalanceado` com um `Subset` restrito a Bleeding+Normal
(D-35), o que é uma regra de Trilha B que não tem análogo na Trilha A. Ramificar isso por
`if tarefa == ...` criaria uma função onde metade do corpo está morta em cada chamada — e o
pior: um bug introduzido na Trilha A poderia quebrar a Trilha B, que já produziu resultado.

**"Mesma infra" se cumpre assim**, e o plano deve dizê-lo com estes nomes:

| Módulo | Reuso |
|--------|-------|
| `configuracao.py` | **integral** (schema estendido, mesma carga/override/validação) |
| `sementes.py` | **integral** (`fixar_sementes`, `semear_worker`) |
| `proveniencia.py` | **integral** (D-13: commit, árvore, versões, GPU) |
| `registro.py` | **integral** (`metricas.csv` / `metricas.jsonl` por época) |
| `imagem.py` | **integral + estendido** (terceira janela) |
| `conjunto_dados.aumentar_par` | **integral** (a afim composta de D-27/D-39) |
| `conjunto_dados.resolver_contido` | **integral** (guarda de caminho do cache) |
| `execucao.py` | **molde** (mesma estrutura de parser, resolução de caminho, diretório de execução) |
| `laco.py` | **padrão copiado, código não** (AMP, parada antecipada, checkpoints melhor/último) |
| `modelo.py`, `perdas.py`, `metricas.py`, `inferencia.py`, `geometria.py`, `mascaras.py` | **não reusados** (segmentação) |

Pontuação honesta: isso é ~9 de 15 módulos reusados integralmente. Um verificador que peça
"reutilizou a mesma infra?" deve olhar essa tabela, não a ausência de um `if` em `laco.py`.

### Anti-padrões a evitar

- **Redimensionar para 224 "porque o ImageNet é 224".** Ver `## Pitfall 1`. A ResNet-50 é
  totalmente convolucional até o `AdaptiveAvgPool2d`; 512 funciona (verificado).
- **Reconstruir o otimizador a cada descongelamento.** Ver `## Pattern 2`.
- **Fixar o limiar de decisão em 0,5.** Ver `## Pitfall 4`.
- **Usar `pretrained=True`.** API antiga do torchvision; a atual é `weights=`.
- **Calcular estatísticas de normalização sobre treino+validação.** Vazamento. Se forem
  estatísticas da base, só do split de treino, e gravadas no artefato de execução.
- **Somar os pesos de `conv1` para aceitar 2 canais.** Já recusado pela D-62.
- **Importar `avaliacao` de dentro de `treinamento`.** Há um teste AST que falha
  (`test_nenhum_modulo_de_treinamento_importa_avaliacao`).

---

## PENDENTE-06A: qual é a terceira janela

**Esta seção é para a usuária decidir. A pesquisa não escolhe.**

Contexto já fixado: canal 0 = parênquima (WL 40 / WW 80), canal 1 = ampla (WL 80 / WW 200).

### Achado que reduz o espaço de escolha

A janela **ampla do protocolo (WL 80 / WW 200) já é, numericamente, a janela de sangue /
subdural da radiologia**. O Radiopaedia dá subdural W 130–300 / L 50–100; a solução de 5.º lugar
do desafio RSNA 2019 de hemorragia intracraniana usa literalmente `Subdural - window_width,
window_length = 200, 80`. [CITED: radiopaedia.org/articles/windowing-ct; CITED:
github.com/Anjum48/rsna-ich]

**Consequência:** o trio "cérebro + subdural + óssea", que é o padrão de facto da literatura de
hemorragia em TC, já tem dois terços preenchidos pelo protocolo atual, e a terceira posição
nesse esquema seria a **janela óssea**. Acrescentar uma janela de sangue separada seria um canal
quase redundante com o canal 1 — exatamente o defeito que a D-62 recusou ao rejeitar a
replicação do canal de parênquima.

### Opção A — *stroke window* estreita (a candidata nomeada no CONTEXT.md)

| Item | Valor |
|------|-------|
| Fonte citável primária | Lev MH, Farkas J, et al. *Acute Stroke: Improved Nonenhanced CT Detection — Benefits of Soft-Copy Interpretation by Using Variable Window Width and Center Level Settings.* **Radiology 1999;213(1):150-155.** DOI 10.1148/radiology.213.1.r99oc10150 |
| Valores **do artigo original** | **WL 32 / WW 8** (comparado contra o padrão do PACS da época, WL 20 / WW 80) |
| Valores "convencionais" de ensino | WL 30–35 / WW 30–40 (a WL 35 / WW 30 citada no CONTEXT.md cai nessa faixa) |
| Resultado reportado | Sensibilidade para AVC isquêmico agudo (<6 h) subiu de **57% para 71%**, sem perda de especificidade (100%), em 21 pacientes + 9 controles |
| O que acrescenta | Realça a diferenciação substância cinzenta/branca — o achado precoce de isquemia é justamente a perda dessa diferenciação |
| Para qual tarefa ajuda | **Ternária e subtipo** (separar Ischemia de Normal e de Bleeding). Pouco acrescenta à detecção de hemorragia, que já é hiperdensa e bem servida pelos canais 0 e 1 |
| Risco | Janela de 8–30 HU de largura **satura quase tudo**: o resultado de `aplicar_janela` será 0 ou 1 na maior parte da imagem, com informação concentrada numa faixa estreitíssima. O canal fica de altíssimo contraste e muito sensível a erro de calibração de HU (a pesquisa de calibração da Phase 2 mediu moda de parênquima variando 27–61 HU **entre imagens** — numa janela de WW 8 isso é um deslocamento de várias larguras de janela) |
| Caveat da literatura | Um estudo de 2025 (Alfadeel, *Sci. J. Univ. Benghazi*) e uma revisão citada no BJR observam que o ganho das *stroke windows* em scanners modernos não está quantificado e pode ser menor do que em 1999 |

**A tensão a decidir, declarada honestamente:** a WW 8 do artigo original é defensável por
citação mas provavelmente degenerada como canal de rede; a WW 30–35 do uso de ensino é mais
utilizável mas sua citação é mais fraca (material didático, não estudo primário). Se a opção A
for escolhida, **recomendo declarar no artigo a WL/WW exata usada e citar Lev 1999 como origem
do conceito**, não como fonte dos valores, se eles não forem 32/8.

### Opção B — janela óssea

| Item | Valor |
|------|-------|
| Fonte citável | Radiopaedia, *Windowing (CT)*; e a prática consolidada do desafio RSNA 2019 de hemorragia intracraniana, onde o trio cérebro/subdural/óssea é o pré-processamento padrão |
| Valores | As fontes divergem: **WL 600 / WW 2800** (usado em publicações) ou **WL 600 / WW 2000** (solução Kaggle). WL 500 / WW 2000 também aparece |
| O que acrescenta | Crânio, calcificações e fraturas. Dá à rede a **referência anatômica externa** — onde está o osso, portanto onde uma coleção extra-axial hiperdensa (epidural/subdural) está colada ao crânio vs. onde está dentro do parênquima |
| Para qual tarefa ajuda | **Binária e subtipo** (hemorragia). Ajuda a rede a não confundir volume parcial do osso com sangue — um falso positivo clássico |
| Risco | Nada acrescenta para isquemia precoce, que é o achado mais difícil da base (1.130 imagens) |
| Vantagem de comparabilidade | Fecha o trio canônico da literatura de TC de crânio, o que torna o pré-processamento deste trabalho **diretamente comparável** com a linha de trabalhos do RSNA ICH |

### Opção C — nenhuma janela nova: replicar ou deixar 2 canais

Já recusada pela D-62. Listada só para que o leitor do artigo saiba que foi considerada.

### Quadro comparativo

| | Opção A (*stroke*) | Opção B (óssea) |
|---|---|---|
| Ajuda a **isquemia** (a classe difícil) | **Sim, diretamente** | Não |
| Ajuda a **hemorragia** | Pouco (já coberta) | Sim (contexto do crânio) |
| Redundância com os canais 0 e 1 | Baixa, mas é um **zoom** do canal 0 | Nenhuma — faixa de HU disjunta |
| Robustez a erro de calibração de HU | **Baixa** (WW 8–35) | Alta (WW 2000+) |
| Força da citação para os valores exatos | Lev 1999 para 32/8; fraca para 35/30 | Prática consolidada; valores divergem 2000 vs 2800 |
| Alinhamento com o trio da literatura de TC de crânio | Não | **Sim** (completa cérebro+subdural+óssea) |

**O que a pesquisa NÃO faz:** escolher. A decisão é de protocolo. Um caminho intermediário
legítimo, se a usuária quiser evidência em vez de argumento: **treinar a tarefa binária com A e
com B e comparar a AUC de validação** (nunca a de teste) — custa dois treinos curtos e dá ao
artigo uma frase defensável sobre por que a terceira janela é aquela. Isso cabe no escopo da
fase como um experimento declarado, mas **tem de ser decidido antes de o plano ser escrito**,
porque muda o número de execuções.

---

## Normalização: aplicar ou não as estatísticas do ImageNet

**Pergunta:** a entrada é HU janelado para ~[0,1] por janela, não RGB do ImageNet. Aplica-se
mean/std do ImageNet mesmo assim?

**O que as fontes mostram.** Não existe estudo frente a frente que resolva isto. O que existe:

- A prática dominante em imagem médica com backbone do ImageNet é **janelar → escalar → aplicar
  mean/std do ImageNet**. [CITED: arxiv.org/pdf/2306.17555 — pipeline com camada de janelamento
  seguida de normalização pelas estatísticas do ImageNet; a própria publicação registra que o
  impacto dessa operação "remains unclear"]
- Há prática documentada do caminho alternativo: reescalar cada janela para 0–1 e usar uma
  média escolhida à mão/da base. [CITED: patente US 12626402, pipeline de TC de crânio]
- Em TC, o pré-treino no ImageNet continua sendo linha de base forte; há literatura de que o
  pré-treino importa menos do que se supõe em imagem médica. [CITED:
  research.google/blog/understanding-transfer-learning-for-medical-imaging]

**O argumento técnico que resolve a questão na prática, e que vale escrever no artigo.** Na
ResNet-50 do torchvision, `conv1` é imediatamente seguida por `bn1` — verificado na ordem dos
`children`. Uma normalização de entrada por canal é uma transformação **afim por canal**; uma
convolução é linear; e o BatchNorm logo em seguida **reestima e reaplica** média e variância por
canal de saída a cada lote, em modo de treino. Ou seja: durante o fine-tuning, qualquer escolha
afim de normalização de entrada é absorvida pelo `bn1` em poucos lotes. A escolha entre ImageNet
mean/std, estatísticas da base, ou nada, **muda o ponto de partida, não o espaço de soluções**.

Onde ela importa de verdade: (a) na **fase de cabeça congelada** da D-64, se `bn1` estiver em
`eval()` com as estatísticas do ImageNet travadas — aí uma entrada com estatística muito
diferente produz ativações fora da faixa calibrada e a cabeça aprende sobre features degradadas;
(b) na velocidade de convergência das primeiras épocas.

**Recomendação:** aplicar **mean/std do ImageNet** (`[0.485, 0.456, 0.406]` /
`[0.229, 0.224, 0.225]`), declarados como chave **declarativa** no YAML no mesmo molde das três
chaves declarativas de `preprocessamento` — valor citável, espelhado por teste contra a constante
do módulo. Razões, em ordem:

1. É a convenção que o revisor espera ler, e descrevê-la custa uma frase: *"as três janelas
   foram escaladas para [0,1] e normalizadas com as estatísticas do ImageNet, para respeitar o
   contrato de entrada dos pesos pré-treinados."*
2. Mantém o contrato documentado pelos próprios pesos do torchvision
   (`ResNet50_Weights.IMAGENET1K_V1.transforms`). [CITED: docs do torchvision]
3. Estatísticas da base exigiriam um artefato derivado novo (calculado **só no treino**, gravado,
   versionado, com teste de não-vazamento) — custo real para um ganho que o argumento do BN
   sugere ser marginal.

**Honestidade sobre a confiança:** MEDIUM. A recomendação é bem fundamentada em prática e em
argumento estrutural, mas não é medida nesta base. Se a usuária quiser evidência, é um
experimento de validação barato (dois treinos da binária), e deve ser decidido antes do plano.
**Não aplicar a transformação `.transforms()` do enum diretamente** — ela faz `Resize(256) +
CenterCrop(224)`, que destruiria a decisão de resolução da próxima seção.

---

## Resolução de entrada: 512 vs. 224, e o orçamento de VRAM

### Recomendação: **512×512, sem redimensionar.** `batch_size: 8`, AMP ligada.

**É possível?** Sim, verificado: a ResNet-50 do torchvision é convolucional até
`AdaptiveAvgPool2d`, e `layer4` devolve `(1, 2048, 16, 16)` para entrada 512 (contra `(1, 2048,
7, 7)` para 224). Nenhuma mudança de arquitetura é necessária. [VERIFIED: execução local]

**Por que 512 e não 224 — o argumento decisivo é de sinal, não de memória:**

1. **A menor lesão anotada da base tem 56 px** (`Bleeding/12817`, STATE/02-04). A 224×224 a área
   cai 5,2× e essa lesão vira ~11 px — menos de 4×3 pixels. A 224 ela não sobrevive ao
   `maxpool` + `conv1` (stride 2 cada): chega a `layer1` como menos de um pixel de feature.
2. **A isquemia precoce é diferença de poucos HU numa região grande e de baixíssimo contraste.**
   Interpolação bilinear é uma média local; média é exatamente a operação que apaga contraste
   baixo. Reduzir 5,2× em área antes de a rede ver é jogar fora o sinal que a tarefa ternária
   precisa.
3. **Comparabilidade entre trilhas**, que é valor declarado do projeto: o cache da Phase 2 é
   `lado_alvo: 512`, a U-Net da Trilha B treina a 512, e as métricas físicas (mm²) foram
   construídas sobre o espaçamento nessa resolução. Trabalhar a 224 faria as duas trilhas verem
   imagens diferentes, e a frase "as duas trilhas usam o mesmo pré-processamento" deixaria de
   ser verdadeira.
4. **O cache não precisa mudar.** Redimensionar para 224 adicionaria uma interpolação por
   amostra no `__getitem__` ou um segundo cache.

**Custo honesto de 512:** ~5,2× mais FLOPs por imagem (4,09 GFLOPs a 224 → ~21 GFLOPs a 512,
pela razão de área). [CITED: GFLOPs oficiais do torchvision] Numa RTX 2060 isso é a diferença
entre um treino de minutos e um de dezenas de minutos por época. Ainda assim, 4.639 imagens de
treino é um conjunto pequeno: mesmo a 512, uma época é ~580 passos a batch 8.

**Orçamento de VRAM — estimativa, com a medição delegada a Wave 0.**

| Item | Estimativa |
|------|-----------|
| Teto efetivo | ~5.632 MiB (6.144 MiB totais) |
| Pesos (25,56 M, fp32) | ~100 MiB |
| Gradientes (backbone inteiro liberado) | ~100 MiB |
| Estados do Adam (`exp_avg` + `exp_avg_sq`) | ~200 MiB |
| Sobra para ativações | ~5.200 MiB |
| Ativações por imagem a 512, AMP, backbone inteiro com gradiente | ~400–550 MiB (ordem de grandeza) |
| **`batch_size` estimado a 512** | **8** (confortável), 12 (apertado) |
| **`batch_size` estimado a 224** | ~40–48 |

[ASSUMED — a estimativa de ativação por imagem é extrapolação de números típicos de ResNet-50,
não medição. **A GPU estava ocupada durante esta pesquisa** (`nvidia-smi` mostrou 4.365 MiB em
uso por um processo Python — provavelmente o treino do nnU-Net da Phase 4), e medir teria
arriscado derrubar um treino em andamento.]

**Tarefa obrigatória de Wave 0 que o planner deve criar:** medir
`torch.cuda.max_memory_allocated()` para a ResNet-50 a 512 com AMP, varrendo `batch_size` em
{4, 8, 12, 16}, numa execução de 10 passos com todos os grupos descongelados (o pior caso), e
**gravar o resultado num artefato versionado**. O `batch_size` do YAML é então um número medido,
não um chute — exatamente como `unet-base.yaml` documenta `batch_size: 4 # RTX 2060 com 6 GB de
VRAM: acima disso estoura`.

**Degraus de recuo declarados, se a medição não fechar:** (1) `batch_size` 4 com acumulação de
gradiente 2 (batch efetivo 8, mesma estatística de BN? não — a BN vê 4; declarar); (2)
`torch.utils.checkpoint` em `layer3`/`layer4` (troca ~30% de tempo por grande economia de
memória); (3) resolução 384 (área 1,8× menor que 512, ainda 2,9× maior que 224). **224 é o
último recurso, não o padrão.**

---

## Desbalanceamento por tarefa

| Tarefa | Razão | Gravidade | Recomendação |
|--------|-------|-----------|--------------|
| binária | 4.426 : 2.204 = **2,01 : 1** | Leve | `CrossEntropyLoss(weight=...)` com pesos inversos à frequência **do split de treino** |
| ternária | 4.426 : 1.130 : 1.074 = **4,12 : 1,05 : 1** | Moderada | Idem, pesos inversos por classe |
| subtipo | 1.130 : 1.074 = **1,05 : 1** | **Praticamente balanceada** | **Sem peso** (`weight=None`), declarado |

**Por que perda ponderada e não reamostragem, aqui.** A D-36 fixou amostragem 1:1 para a Trilha
B, mas lá o problema era outro: segmentação binária com 0,7% de área positiva, onde a classe
positiva simplesmente não aparecia em muitos lotes. Aqui a razão mais severa é 4,12:1 numa
tarefa de imagem inteira — toda época vê todas as classes em quase todo lote. Reamostrar com
`WeightedRandomSampler` neste regime (a) descarta ou repete imagens, mudando o que "uma época"
significa e complicando a comparação entre tarefas; (b) não é necessário, porque a perda
ponderada obtém o mesmo reequilíbrio sem tocar na composição do conjunto; (c) seria uma
**terceira** definição de época no projeto. [ASSUMED — é julgamento metodológico fundamentado,
não resultado medido]

**O que é defensável escrever no artigo:** *"o desbalanceamento de classes foi tratado por
ponderação inversa à frequência na entropia cruzada, com os pesos calculados exclusivamente
sobre o conjunto de treino; a tarefa de isquemia vs. hemorragia, praticamente balanceada
(1,05:1), foi treinada sem ponderação."* Isso é verificável, declarado e reproduzível.

**Regras não negociáveis:**
- Os pesos saem **só do split de treino**. Calculá-los sobre a base inteira é vazamento do
  teste congelado para dentro do treino — e o `perdas.py` da Trilha B já registra essa regra nas
  suas linhas 19-22.
- O peso deve aparecer no **YAML** (`classificacao.pesos_classe: inversa | null | [1.0, 2.0]`),
  com `inversa` significando "calcular do treino em tempo de execução" e gravado no artefato de
  execução para ficar citável. Mesma lógica do `peso_hemorragia: null` da Trilha B.
- **Focal loss não é recomendada.** Ganharia pouco em 2:1 e acrescentaria dois hiperparâmetros
  (α, γ) a declarar e justificar.

---

## Métricas de classificação

### Binária (CLS-01) e subtipo (CLS-03)

Diretas, sobre a matriz de confusão num limiar: sensibilidade = TP/(TP+FN), especificidade =
TN/(TN+FP), AUC da ROC (independente de limiar). Para o subtipo, declarar **qual classe é a
"positiva"** — recomendo `Bleeding = 1`, para manter coerência com a Trilha B, cuja classe
positiva é hemorragia.

### Ternária (CLS-02) — a decisão que o orquestrador pediu

Sensibilidade e especificidade não são definidas para 3 classes sem convenção. A convenção
padrão e defensável é **one-vs-rest por classe**:

- Para cada classe *c*: sens(*c*) = acertos de *c* / total de *c* (é o **recall por classe**);
  esp(*c*) = TN/(TN+FP) tratando as outras duas como negativas.
- **Reportar as três linhas**, não só uma média. Para um artigo de AVC, a sensibilidade de
  `Ischemia` é a linha interessante — é a classe clinicamente difícil — e uma macro-média a
  esconderia.
- Reportar **também** a macro-média (média não ponderada das três), porque é um número único
  comparável entre trabalhos e não é inflado pela classe majoritária como a micro-média seria.

**AUC ternária.** `sklearn.metrics.roc_auc_score` oferece:

| Opção | O que é | Veredito |
|-------|---------|----------|
| `multi_class="ovr", average="macro"` | AUC de cada classe contra as outras, média simples | **Recomendado como número principal** |
| `multi_class="ovr", average=None` | AUC por classe | **Recomendado, reportar junto** |
| `multi_class="ovr", average="weighted"` | Ponderada pela prevalência | Evitar: inflado pela classe `Normal` (67%) |
| `multi_class="ovo", average="macro"` | Média sobre pares de classes | Alternativa defensável; insensível à prevalência. Mencionar na discussão se o leitor perguntar, mas um só esquema deve ser o reportado |

**Recomendação: OvR macro como número principal + AUC por classe na tabela**, com o esquema
declarado explicitamente no texto. Reportar dois esquemas sem dizer qual é o principal é o tipo
de ambiguidade que um revisor cobra.

**Regra de ouro:** OvR exige que as probabilidades somem 1 por amostra (saída de `softmax`), e
`roc_auc_score` com `multi_class` **valida** isso. Guardar os **logits**, não as probabilidades
binarizadas, nos artefatos de predição — o bootstrap e qualquer recalibração posterior precisam
delas.

### Bootstrap: reusar a D-67, não inventar

A Phase 5 já decidiu, para a segmentação: **2.000 reamostragens, método percentil, unidade =
imagem** (D-67, `05-CONTEXT.md`). **A Trilha A deve usar exatamente os mesmos parâmetros**, e
pelo mesmo motivo (a base não tem PatientID, logo fatias do mesmo paciente podem cair juntas
numa reamostragem, o que **subestima a largura do IC** — declarável, não corrigível). Usar
números diferentes entre as duas trilhas tornaria os ICs do artigo não comparáveis sem nenhuma
razão.

**Detalhe específico de classificação:** uma reamostragem pode produzir um conjunto com **zero
imagens de alguma classe**, e então a AUC daquela classe é indefinida. Isso tem que ser tratado
por **valor declarado**, nunca por aritmética silenciosa — exatamente a filosofia que a D-65
aplicou às distâncias degeneradas. Recomendação: **bootstrap estratificado por classe**, que
elimina o problema por construção e é a prática padrão para ICs de AUC; se a usuária preferir
bootstrap simples, então a reamostragem degenerada é descartada e **o número de descartes é
reportado**. Declarar qual dos dois.

**Dependência de sequenciamento, que o planner precisa ver:** o módulo de bootstrap ainda **não
existe** — `04-experimentos/avaliacao/` contém apenas `dados_avaliacao.py`, e o bootstrap é
entregável da Phase 5 (AVAL-04). A ROADMAP diz que a Phase 6 depende apenas da Phase 2, o que é
verdade para o *treino*, mas o plano **06-03** (avaliação com ICs) depende na prática de a
Phase 5 ter criado o bootstrap. Dois caminhos: (a) ordenar 06-03 depois da Phase 5 e reusar;
(b) se a Phase 6 chegar primeiro, a Phase 6 escreve o bootstrap genérico em `avaliacao/` e a
Phase 5 o reusa. **Qualquer um serve; o que não pode acontecer é duas implementações.**

---

## Don't Hand-Roll

| Problema | Não construir | Usar | Por quê |
|----------|---------------|------|---------|
| ResNet-50 | Blocos residuais à mão | `torchvision.models.resnet50` | Os pesos do ImageNet exigem a arquitetura exata (inclusive o detalhe V1.5: stride na 3×3, não na 1×1) |
| Download/verificação dos pesos | `urllib` + hash | `weights=ResNet50_Weights.IMAGENET1K_V1` | Verificação de hash e cache já embutidos |
| AUC multiclasse OvR | Laço sobre classes + trapézio | `sklearn.metrics.roc_auc_score(multi_class="ovr")` | Empates, classes ausentes e validação de soma-1 são casos-limite reais |
| Matriz de confusão | Contagens à mão | `sklearn.metrics.confusion_matrix(labels=...)` | O `labels=` explícito garante ordem fixa mesmo com classe ausente no lote |
| Augmentação afim | Nova rotação/escala | `conjunto_dados.aumentar_par` (D-27/D-39) | Já é uma única matriz afim com uma única interpolação, já testada |
| AMP | Escalonamento manual de loss | `torch.amp.GradScaler` como em `laco.py` | Mesma receita já validada na Trilha B |
| Procedência da execução | Novo registro | `proveniencia.py` + `registro.py` | São os 4 artefatos da D-13; recriá-los daria duas fontes de verdade |
| Carregar teste / externo | Novo leitor | `avaliacao.dados_avaliacao.carregar_split_de_avaliacao` | **Já aceita `"teste"` e `"externo"`** |
| Bootstrap | Segunda implementação | A da Phase 5 (D-67) | "Há duas formas de obter o valor, nunca duas contas" |

**Insight central:** nesta fase a tentação não é reescrever bibliotecas, é **reescrever o próprio
repositório**. Cada módulo novo que duplique algo de `treinamento/` cria uma segunda fonte de
verdade num projeto cujo valor declarado é rastreabilidade.

---

## Common Pitfalls

### Pitfall 1: redimensionar para 224 por hábito
**O que dá errado:** lesões pequenas (56 px é o mínimo da base) e a hipodensidade sutil da
isquemia precoce desaparecem na interpolação, e a Trilha A passa a ver imagens diferentes da
Trilha B.
**Por que acontece:** "ImageNet é 224" é reflexo. Mas a ResNet-50 é convolucional até o
`AdaptiveAvgPool2d`, que aceita qualquer tamanho.
**Como evitar:** 512 nativo, `batch_size` medido em Wave 0. Se não couber: 384, ou acumulação de
gradiente, ou `torch.utils.checkpoint` — nessa ordem, antes de reduzir a resolução.
**Sinal de alerta:** `batch_size` grande (≥32) no YAML significa que alguém reduziu a resolução
sem declarar.

### Pitfall 2: `ConfiguracaoJanelas.terceira` vira um `dict`
**O que dá errado:** `_construir` não recursa em `Janela | None`; o YAML entrega um `dict` cru,
e `AttributeError: 'dict' object has no attribute 'centro'` estoura dentro de um worker do
`DataLoader`, com rastreio confuso, depois de todo o setup.
**Por que acontece:** `_converter_valor` trata `UnionType` mas `_construir` não — assimetria
real no código, verificada.
**Como evitar:** corrigir `_construir` (ver `## Pattern 1`) numa tarefa própria, com um teste que
carregue um YAML com `janela.terceira` e asserte `isinstance(cfg.janela.terceira, Janela)`.
**Sinal de alerta:** o smoke test de CPU passa, mas o treino real falha no primeiro lote.

### Pitfall 3: o descongelamento reinicia o otimizador
**O que dá errado:** a perda salta na época do descongelamento; interpreta-se como "o
descongelamento piorou tudo" e a D-64 é abandonada por um artefato de implementação.
**Como evitar:** otimizador construído **uma vez** com todos os `param_groups`; descongelar só
alterna `requires_grad`.
**Sinal de alerta:** descontinuidade na curva de perda exatamente na época listada no cronograma.

### Pitfall 4: limiar de decisão fixo em 0,5
**O que dá errado:** com classes 2:1 e perda ponderada, o limiar que maximiza o equilíbrio
sensibilidade/especificidade não é 0,5. Reportar sens/esp a 0,5 subestima o modelo e torna os
números não comparáveis com trabalhos que calibram.
**Como evitar:** calibrar o limiar na **validação**, congelá-lo no checkpoint, e usar esse valor
no teste — exatamente o que a D-44 já estabeleceu para o Dice da Trilha B, e o padrão que
`laco.calibrar_e_gravar` já implementa para segmentação. A AUC é independente de limiar e deve
ser reportada ao lado, como a métrica que não depende dessa escolha.
**Sinal de alerta:** `limiar = 0.5` escrito em código em vez de lido do checkpoint.

### Pitfall 5: estatísticas de normalização ou pesos de classe calculados fora do treino
**O que dá errado:** vazamento do teste congelado, silencioso, que só aparece como "resultado
bom demais".
**Como evitar:** qualquer estatística derivada sai de `carregar_split(..., "treino")` e nada
mais; gravar no artefato de execução; teste que verifique.

### Pitfall 6: BatchNorm "congelada" que não está congelada
**O que dá errado:** `requires_grad=False` congela os pesos afins mas **não** as estatísticas
correntes, que continuam derivando em `train()`. Na fase "só cabeça" da D-64, isso significa que
o backbone muda de comportamento enquanto deveria estar fixo.
**Como evitar:** decidir e **declarar** (`classificacao.congelar_bn`); se `true`, chamar `.eval()`
nos `nn.BatchNorm2d` congelados no início de cada época.
**Sinal de alerta:** a métrica de validação cai nas primeiras épocas da fase de cabeça.

### Pitfall 7: a tarefa de subtipo sobreajusta
**O que dá errado:** ~1.542 imagens de treino com um backbone de 25,6 M parâmetros; liberar tudo
decora a base.
**Como evitar:** cronograma de descongelamento mais conservador para `subtipo` (talvez só `fc` +
`layer4`), declarado no YAML daquela tarefa — é a razão de os três YAMLs serem separados.
**Sinal de alerta:** AUC de treino → 1,0 enquanto a de validação estagna.

### Pitfall 8: `ResNet50_Weights.transforms()` aplicado direto
**O que dá errado:** a transformação oficial faz `Resize(256) + CenterCrop(224)` e normaliza
assumindo entrada RGB em [0,255]. Aplicá-la desfaria a decisão de resolução e cortaria as bordas
da imagem — onde hematomas subdurais vivem.
**Como evitar:** usar só os valores `mean`/`std` do enum, nunca o pipeline completo.

---

## Code Examples

### Construção do modelo e da cabeça

```python
# Fonte: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

def construir_resnet50(*, n_classes: int, pesos: str | None) -> nn.Module:
    """ResNet-50 com cabeça trocada para `n_classes` (Seção 2.x; CLS-01..CLS-03).

    `pesos` vem do YAML (D-11): "IMAGENET1K_V1", "IMAGENET1K_V2" ou None.
    A API `pretrained=` não é usada — foi substituída por `weights=`.
    """
    if n_classes < 2:
        raise ValueError(f"n_classes deve ser >= 2; recebido {n_classes}")
    enum = None if pesos is None else ResNet50_Weights[pesos]
    modelo = resnet50(weights=enum)
    modelo.fc = nn.Linear(modelo.fc.in_features, n_classes)  # in_features == 2048
    return modelo
```

*`ResNet50_Weights[pesos]` levanta `KeyError` para um nome inválido; convertê-lo num
`ValueError` com a lista de nomes válidos é o padrão D-18 do repositório.*

### Grupos de parâmetro e descongelamento

```python
GRUPOS: dict[str, tuple[str, ...]] = {
    "tronco": ("conv1", "bn1"),
    "layer1": ("layer1",),
    "layer2": ("layer2",),
    "layer3": ("layer3",),
    "layer4": ("layer4",),
    "fc": ("fc",),
}

def grupos_de_parametros(modelo: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Mapeia nome de grupo → parâmetros, para taxas discriminativas e D-64."""
    saida: dict[str, list[nn.Parameter]] = {nome: [] for nome in GRUPOS}
    for nome_param, parametro in modelo.named_parameters():
        raiz = nome_param.split(".", 1)[0]
        for nome_grupo, prefixos in GRUPOS.items():
            if raiz in prefixos:
                saida[nome_grupo].append(parametro)
                break
        else:
            raise ValueError(f"parâmetro {nome_param!r} não pertence a nenhum grupo conhecido")
    return saida

def aplicar_descongelamento(grupos, liberados: frozenset[str]) -> None:
    """Alterna `requires_grad`. NÃO reconstrói o otimizador (ver Pitfall 3)."""
    for nome, parametros in grupos.items():
        for parametro in parametros:
            parametro.requires_grad_(nome in liberados)
```

### AUC OvR macro para a tarefa ternária

```python
# Fonte: scikit-learn 1.9.1, sklearn.metrics.roc_auc_score
import numpy as np
from sklearn.metrics import roc_auc_score

def auc_ovr_macro(verdadeiros: np.ndarray, probabilidades: np.ndarray) -> float:
    """AUC one-vs-rest macro (CLS-02/CLS-04). `probabilidades` soma 1 por linha."""
    return float(roc_auc_score(verdadeiros, probabilidades, multi_class="ovr", average="macro"))

def auc_por_classe(verdadeiros: np.ndarray, probabilidades: np.ndarray) -> np.ndarray:
    return np.asarray(
        roc_auc_score(verdadeiros, probabilidades, multi_class="ovr", average=None), dtype=float
    )
```

### Sensibilidade/especificidade one-vs-rest, sem dependência

```python
def sensibilidade_especificidade_ovr(
    verdadeiros: np.ndarray, preditos: np.ndarray, n_classes: int
) -> list[tuple[float, float]]:
    """Por classe: (sensibilidade, especificidade), tratando as demais como negativas.

    Módulo PURO (sem I/O, sem YAML), como `treinamento/metricas.py`.
    """
    if verdadeiros.shape != preditos.shape:
        raise ValueError(
            f"verdadeiros e preditos discordam; recebido {verdadeiros.shape} e {preditos.shape}"
        )
    resultado = []
    for classe in range(n_classes):
        positivo_real = verdadeiros == classe
        positivo_predito = preditos == classe
        vp = int(np.sum(positivo_real & positivo_predito))
        fn = int(np.sum(positivo_real & ~positivo_predito))
        vn = int(np.sum(~positivo_real & ~positivo_predito))
        fp = int(np.sum(~positivo_real & positivo_predito))
        if vp + fn == 0:
            raise ValueError(f"nenhuma amostra da classe {classe}; sensibilidade indefinida")
        resultado.append((vp / (vp + fn), vn / (vn + fp) if vn + fp else float("nan")))
    return resultado
```

---

## Runtime State Inventory

Esta fase não é rename/refactor/migração, mas tem estado em disco que o planner precisa
considerar. Preenchido explicitamente para que "não verificado" não se confunda com "nada".

| Categoria | O que foi encontrado | Ação necessária |
|-----------|----------------------|-----------------|
| Dados armazenados | Cache de HU da Phase 2 em `<raiz_saida>/preproc/v1/` — guarda **HU**, não canais janelados | **Nenhuma.** A terceira janela é recalculada na leitura (D-63, verificado em `materializar.py`) |
| Splits versionados | `02-dados/splits/split_interno.csv` (6.630) e `split_externo.csv` (200) | Nenhuma. São consumidos como estão; as colunas `classe`/`grupo`/`rotulo` bastam para as três tarefas |
| Config de serviço viva | Nenhuma — o projeto não tem serviço externo | Nenhuma |
| Segredos / variáveis de ambiente | `TCC_RAIZ_SAIDA` já é usada por `resolver_raiz_saida`; a Trilha A grava sob a mesma raiz | Nenhuma |
| Artefatos de build / GPU | **A GPU estava ocupada durante esta pesquisa** (4.365 MiB em uso, processo Python — provavelmente o treino nnU-Net da Phase 4) | O treino da Trilha A **não pode** começar com a Phase 4 rodando: 6 GB não comportam os dois. Sequenciamento, não código |
| Estado registrado no SO | Nenhum (sem tarefa agendada, sem serviço) | Nenhuma |

---

## Project Constraints (from CLAUDE.md)

Diretrizes acionáveis que o planner deve verificar em cada tarefa:

- **Idioma:** português em tudo — código, comentários, docstrings, commits, docs.
- **Nomes:** `snake_case` em português para módulos e funções; `UPPER_SNAKE_CASE` para
  constantes; pastas `NN-nome-em-kebab`.
- **Estilo de código de pipeline** (não o dos scripts de auditoria): `from __future__ import
  annotations`, type hints, validação de formas com `ValueError` explicativo contendo o valor
  recebido, docstrings citando a seção do protocolo, 4 espaços, aspas duplas.
- **D-18 — falha fechada:** sem `try/except` largo em código de pipeline.
- **D-11 / CLAIM 2024 item 25:** hiperparâmetro no YAML versionado, nunca constante no código.
- **D-12:** checkpoints e saídas sob `<raiz_saida>`, fora de pasta sincronizada.
- **D-13:** os 4 artefatos de procedência por execução.
- **D-15:** semente 42.
- **D-22:** teste congelado só por `04-experimentos/avaliacao/`.
- **Git:** Conventional Commits em português com escopo; **um commit, uma preocupação**; branch
  `feature/fase-6-...`; `git fetch origin` + checagem de divergência antes de criar branch,
  commitar ou mergear; `uv run pytest` completo antes de qualquer merge; nunca `push --force` na
  `master`.
- **Fluxo GSD:** edições de arquivo passam por comando GSD (`/gsd-execute-phase` aqui).

---

## Validation Architecture

`workflow.nyquist_validation` está `true` em `.planning/config.json`.

### Test Framework

| Propriedade | Valor |
|-------------|-------|
| Framework | `pytest` (configurado em `pyproject.toml`; marcador `gpu` declarado) |
| Config | `pyproject.toml` (`[tool.pytest.ini_options]`), fixtures em `04-experimentos/testes/conftest.py` |
| Comando rápido | `uv run pytest 04-experimentos/testes/test_<modulo>.py -x -q` |
| Suíte completa | `uv run pytest` |
| Convenção estabelecida | Testes puros: só `tmp_path`, sem GPU, sem a base real (`conftest.py` docstring). Verificações de ambiente vivem nas tarefas de verificação do plano, não na suíte |

### Mapa requisito → teste

| Req | Comportamento | Tipo | Comando automatizado | Arquivo existe? |
|-----|---------------|------|----------------------|-----------------|
| CLS-01 | ResNet-50 com 3 canais e cabeça de 2 classes produz logits `(B, 2)` | unit | `uv run pytest 04-experimentos/testes/test_modelo_classificacao.py -x` | ❌ Wave 0 |
| CLS-01 | Smoke de treino em CPU, 1 época, base sintética minúscula, conclui e grava checkpoint | integration | `uv run pytest 04-experimentos/testes/test_smoke_cpu_classificacao.py -x` | ❌ Wave 0 |
| CLS-01/02/03 | `rotulos_da_tarefa` filtra e rotula corretamente as três tarefas (subtipo exclui `Normal`) | unit | `uv run pytest 04-experimentos/testes/test_conjunto_dados.py -k tarefa -x` | parcial — arquivo existe |
| CLS-02 | `n_classes=3` e matriz de confusão com `labels=` fixo mantêm ordem mesmo com classe ausente | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -x` | ❌ Wave 0 |
| CLS-04 | sens/esp/AUC têm valor analítico conhecido em caso sintético (separador perfeito → AUC 1,0; aleatório → 0,5) | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -k analitico -x` | ❌ Wave 0 |
| CLS-04 | IC por bootstrap de uma proporção conhecida contém o valor verdadeiro; semente fixa reproduz o IC | unit | `uv run pytest 04-experimentos/testes/test_metricas_classificacao.py -k bootstrap -x` | ❌ Wave 0 |
| D-62/D-63 | `montar_canais` com `terceira` preenchida devolve `(3, H, W)`; **com `unet-base.yaml` continua `(2, H, W)`** | unit (regressão) | `uv run pytest 04-experimentos/testes/test_imagem.py -k canais -x` | parcial — arquivo existe |
| D-63 | `_construir` desembrulha `Janela \| None` e devolve uma `Janela`, não um `dict` | unit | `uv run pytest 04-experimentos/testes/test_configuracao.py -k terceira -x` | parcial — arquivo existe |
| D-64 | `aplicar_descongelamento` libera exatamente os grupos pedidos; o otimizador não é reconstruído | unit | `uv run pytest 04-experimentos/testes/test_modelo_classificacao.py -k descongelamento -x` | ❌ Wave 0 |
| D-22 | nenhum módulo novo de `treinamento/` importa `avaliacao` (teste AST já existente estende-se sozinho) | unit | `uv run pytest 04-experimentos/testes/test_dados.py -k importa -x` | ✅ existe |
| D-61 | `carregar_split_de_avaliacao(..., "externo")` devolve 200 registros | unit | `uv run pytest 04-experimentos/testes/test_dados.py -k externo -x` | ✅ a função existe; o teste pode faltar |

### Taxa de amostragem

- **Por commit de tarefa:** `uv run pytest 04-experimentos/testes/test_<modulo_tocado>.py -x -q`
- **Por merge de wave:** `uv run pytest` (suíte completa)
- **Portão da fase:** suíte completa verde antes de `/gsd-verify-work`

### Lacunas de Wave 0

- [ ] `04-experimentos/testes/test_modelo_classificacao.py` — CLS-01, D-64
- [ ] `04-experimentos/testes/test_metricas_classificacao.py` — CLS-04
- [ ] `04-experimentos/testes/test_smoke_cpu_classificacao.py` — CLS-01 fim a fim em CPU
- [ ] Fixture de cache sintético com alvo escalar (estender `conftest.py`)
- [ ] **Tarefa de medição (não é teste):** pico de VRAM da ResNet-50 a 512 com AMP, varrendo
      `batch_size` ∈ {4, 8, 12, 16}, com resultado gravado em artefato versionado. **Só pode
      rodar com a GPU livre.**
- [ ] Promover `scikit-learn` a dependência direta em `pyproject.toml` + `uv lock`

---

## Security Domain

`security_enforcement` não está presente em `.planning/config.json` (logo, tratado como
habilitado). Esta é uma aplicação científica offline, sem rede, sem autenticação, sem dados de
usuário, e sem superfície de ataque externa. As categorias ASVS aplicáveis são poucas e já estão
cobertas por mecanismos existentes.

| Categoria ASVS | Aplica | Controle padrão no repositório |
|----------------|--------|-------------------------------|
| V2 Autenticação | não | Sem autenticação; executado localmente |
| V3 Sessão | não | Sem sessão |
| V4 Controle de acesso | não | Sem multiusuário |
| V5 Validação de entrada | **sim** | `resolver_contido` já impede caminho absoluto ou `..` vindo do CSV; `_construir` recusa chaves desconhecidas; `versao_cache` recusa separador de caminho |
| V6 Criptografia | parcial | SHA-256 do manifesto de integridade (REPRO-02) — integridade, não confidencialidade |
| V12 Arquivos | **sim** | Nenhum `np.load(..., allow_pickle=True)` deve ser introduzido — desserializaria código arbitrário de um `.npy` |

| Padrão de ameaça | STRIDE | Mitigação |
|------------------|--------|-----------|
| Caminho no CSV escapa do cache | Tampering | `resolver_contido` (já existe; reusar no `Dataset` novo) |
| `.npy` com pickle arbitrário | Elevation of Privilege | Nunca `allow_pickle=True`; o cache é gerado localmente |
| Pesos do ImageNet baixados da rede | Tampering | O `torchvision` verifica hash do checkpoint no download; **o download acontece uma vez e o arquivo fica no cache do torch** — vale registrar o hash do checkpoint no artefato de procedência (D-13), já que ele é entrada do experimento |
| Vazamento do teste congelado para o treino | Information Disclosure (analogia) | `carregar_split` recusa `"teste"`; teste AST impede o import cruzado |

**Item acionável real:** registrar, nos artefatos de procedência, **qual enum de pesos foi usado
e o hash do checkpoint carregado**. Hoje `proveniencia.py` registra commit, versões e GPU; os
pesos pré-treinados são uma entrada do experimento tão determinante quanto a semente, e sem isso
o experimento não é plenamente reproduzível. Isso é CLAIM 2024, não segurança — mas é o único
ponto desta seção com trabalho associado.

---

## Environment Availability

| Dependência | Exigida por | Disponível | Versão | Fallback |
|-------------|-------------|-----------|--------|----------|
| Python | tudo | ✓ | 3.12.15 (venv em `C:\dev\uvv\tcc-venv\venv-tcc`) | — |
| `torch` CUDA | treino | ✓ | 2.14.1+cu130 | CPU por `--set treino.device=cpu` (só smoke) |
| `torchvision` | ResNet-50 | ✓ | 0.29.1+cu130 (import verificado) | — |
| `scikit-learn` | métricas | ✓ no lock | 1.9.1 | numpy puro (~15 linhas para AUC) |
| GPU NVIDIA | treino real | ✓ mas **ocupada** | RTX 2060, 6.144 MiB totais, **4.365 MiB em uso** no momento da pesquisa | Nenhum — esperar a Phase 4 terminar |
| Pesos do ImageNet | transfer learning | **✗ não verificado** | — | Exigem download único (~98 MB) do `download.pytorch.org`; **precisa de rede na primeira execução** |
| Cache de HU da Phase 2 | `Dataset` | presumido ✓ (`<raiz_saida>/preproc/v1/`) | — | Regerar com `materializar.py` (caro) |

**Faltas sem fallback:** nenhuma, desde que haja rede uma vez para o checkpoint do ImageNet.

**Faltas com fallback:** `scikit-learn` como dependência direta (fallback: implementar as
métricas em numpy puro).

**Risco de sequenciamento, não de ambiente:** a GPU não comporta o treino do nnU-Net (Phase 4) e
o da ResNet-50 simultaneamente. Isso deve aparecer como pré-condição do plano 06-01, não ser
descoberto por um `CUDA out of memory`.

---

## State of the Art

| Abordagem antiga | Abordagem atual | Quando mudou | Impacto aqui |
|------------------|-----------------|--------------|--------------|
| `resnet50(pretrained=True)` | `resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)` | torchvision 0.13 (2022); `pretrained=` removido nas versões recentes | Usar a API nova — a antiga provavelmente nem existe em 0.29.1 |
| `torch.cuda.amp.autocast()` / `GradScaler()` | `torch.amp.autocast("cuda")` / `torch.amp.GradScaler("cuda")` | torch 2.3+ | `laco.py` já usa a forma nova (`GradScaler(tipo_dispositivo, enabled=...)`); copiar de lá |
| Só os pesos V1 do ImageNet | V1 e V2 (receita moderna, acc@1 80,86) | torchvision 0.13 | Escolha a declarar no YAML; V1 é o mais comparável com a literatura |
| Reamostragem para desbalanceamento | Perda ponderada (desbalanceamento leve) | — | Ver `## Desbalanceamento por tarefa` |
| Entrada fixa 224×224 | Entrada de resolução nativa (o `AdaptiveAvgPool2d` permite) | ResNet do torchvision sempre permitiu; a prática médica mudou | Ver `## Resolução de entrada` |

**Obsoleto / não usar:** `pretrained=`, `torch.cuda.amp.*`, `model.fc = nn.Linear(2048, n)` com
o 2048 escrito à mão (usar `modelo.fc.in_features`).

---

## Assumptions Log

| # | Afirmação | Seção | Risco se errado |
|---|-----------|-------|-----------------|
| A1 | Ativação da ResNet-50 a 512 com AMP ≈ 400–550 MiB/imagem, logo `batch_size` 8 cabe | Resolução de entrada | `CUDA out of memory` no primeiro treino. **Mitigado pela tarefa de medição de Wave 0** |
| A2 | `IMAGENET1K_V1` é mais comparável com a literatura médica que `V2` | Standard Stack | Baixo — é escolha editorial, e o YAML a torna trocável |
| A3 | Perda ponderada > reamostragem para razões ≤ 4:1 | Desbalanceamento | Médio — desempenho subótimo na ternária; detectável na AUC de validação |
| A4 | Normalização ImageNet ≈ equivalente a estatísticas da base, pelo argumento do `bn1` | Normalização | Médio — pior convergência inicial na fase de cabeça congelada. Testável com dois treinos |
| A5 | A WW 8 da *stroke window* original é degenerada como canal de rede | PENDENTE-06A | **Alto, se influenciar a escolha da usuária.** Não medido — é raciocínio sobre a faixa de HU e sobre a variação de calibração medida na Phase 2 |
| A6 | A perda de momento do Adam ao reconstruir o otimizador causa salto visível na perda | Pattern 2 / Pitfall 3 | Baixo — a recomendação (não reconstruir) é correta de qualquer forma |
| A7 | O processo Python que ocupa a GPU é o treino nnU-Net da Phase 4 | Environment | Baixo — o que importa é que a GPU está ocupada, não por quem |
| A8 | O cache de HU da Phase 2 existe e está íntegro em `<raiz_saida>/preproc/v1/` | Environment | Alto se falso — bloquearia a fase. Não verificado (fora do git) |

---

## Open Questions

1. **Qual é a terceira janela (PENDENTE-06A)**
   - O que se sabe: as duas opções reais são a *stroke window* estreita (Lev 1999, WL 32/WW 8;
     ou WL 35/WW 30 de uso didático) e a janela óssea (WL 600 / WW 2000 ou 2800). A janela de
     sangue/subdural está excluída por redundância com a janela ampla já existente.
   - O que não está claro: qual delas rende mais nesta base. A *stroke window* ajuda a isquemia,
     a óssea ajuda a hemorragia e à comparabilidade com a literatura RSNA.
   - Recomendação: **decisão da usuária antes do planejamento**, porque muda o YAML e,
     possivelmente, o número de execuções. Se ela preferir evidência a argumento, acrescentar
     um experimento declarado de validação (duas execuções binárias, comparação de AUC de
     validação) ao escopo da fase.

2. **`IMAGENET1K_V1` ou `V2`**
   - Decisão de uma linha no YAML, mas vai para o artigo. Recomendação: V1 por comparabilidade.

3. **Ordem entre a Phase 5 e o plano 06-03 (bootstrap compartilhado)**
   - O bootstrap da D-67 ainda não existe em `avaliacao/`. Quem escrever primeiro o escreve, e o
     outro reusa. Precisa de decisão explícita no plano para que não haja duas implementações.

4. **O cache de HU da Phase 2 ainda está íntegro?**
   - Vive fora do git (`<raiz_saida>/preproc/v1/`) e não foi verificado nesta pesquisa.
     Recomendação: pré-condição verificável na primeira tarefa do plano 06-01.

5. **Congelar ou não as estatísticas de BatchNorm na fase de cabeça (D-64)**
   - Discrição de implementação, mas tem de ser **declarada** no YAML. Sem medição que resolva.

---

## Sources

### Primárias (HIGH confidence)

- Código do repositório, lido nesta sessão: `treinamento/imagem.py`, `dados.py`,
  `configuracao.py`, `conjunto_dados.py`, `laco.py`, `execucao.py`, `modelo.py`, `metricas.py`,
  `preprocessamento/materializar.py`, `avaliacao/dados_avaliacao.py`,
  `configuracoes/unet-base.yaml`, `testes/conftest.py`, `pyproject.toml`, `uv.lock`
- Documentos de planejamento: `06-CONTEXT.md`, `05-CONTEXT.md` (D-65/D-66/D-67),
  `REQUIREMENTS.md`, `STATE.md`, `config.json`
- Execução local no venv do projeto (torchvision 0.29.1+cu130): estrutura, contagem de
  parâmetros por bloco e formas de saída da ResNet-50 a 224 e 512
- Documentação oficial do torchvision:
  https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html

### Secundárias (MEDIUM confidence)

- Lev MH, Farkas J, et al. *Acute Stroke: Improved Nonenhanced CT Detection — Benefits of
  Soft-Copy Interpretation by Using Variable Window Width and Center Level Settings.*
  Radiology 1999;213(1):150-155. https://pubs.rsna.org/doi/full/10.1148/radiology.213.1.r99oc10150
- Radiopaedia, *Windowing (CT)*: https://www.radiopaedia.org/articles/windowing-ct
  (cérebro W80/L40; subdural W130-300/L50-100)
- Radiopaedia, *CT head (subdural window)*: https://doi.org/10.53347/rID-48361
- Soluções do desafio RSNA 2019 de hemorragia intracraniana (janelas por canal):
  https://github.com/Anjum48/rsna-ich ; https://github.com/kshannon/intracranial-hemorrhage-detection
- https://arxiv.org/pdf/2306.17555 — janelamento seguido de normalização ImageNet; registra que
  o impacto é incerto
- https://research.google/blog/understanding-transfer-learning-for-medical-imaging/ — pré-treino
  no ImageNet não é determinante em imagem médica

### Terciárias (LOW confidence — marcadas para validação)

- Valores didáticos da *stroke window* (WL 30-35 / WW 30-40): material de ensino, não estudo
  primário
- Alfadeel, *Sci. J. Univ. Benghazi* (2025) — ganho reduzido das *stroke windows* em scanners
  modernos: https://journals.uob.edu.ly/index.php/sjuob/article/view/7328
- Discrepância WW 2000 vs 2800 para a janela óssea: as fontes divergem; se a opção B for
  escolhida, fixar um valor e citar a fonte exata dele

---

## Metadata

**Confiança por área:**

- Standard stack / API do torchvision: **HIGH** — documentação oficial + execução local no venv
  pinado do projeto
- Estado do código e pontos de integração: **HIGH** — todos os módulos citados foram lidos;
  o bug de `_construir` e o suporte a `"externo"` foram verificados por leitura direta
- Arquitetura e padrões (laço irmão, parametrização por tarefa): **HIGH** como argumento,
  MEDIUM como previsão de que o verificador aceitará "mesma infra" nessa forma
- Resolução de entrada / VRAM: **MEDIUM** — a viabilidade de 512 é verificada; o `batch_size` é
  estimativa e **exige medição em Wave 0**
- Normalização: **MEDIUM** — prática documentada + argumento estrutural, sem medição nesta base
- Terceira janela (PENDENTE-06A): **MEDIUM** — Lev 1999 é citação primária sólida; os valores
  "convencionais" de 35/30 têm procedência fraca. **Apresentado como comparação, não decidido**
- Métricas e bootstrap: **HIGH** — convenções padrão de scikit-learn + D-67 já decidida

**Data da pesquisa:** 2026-11-16
**Válido até:** 2026-12-16 (a stack é estável e está pinada por lock; a única coisa que envelhece
é a API do torchvision, e ela está travada em 0.29.1)
