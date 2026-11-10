# Phase 1: Fundação e Reprodutibilidade - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-11-10
**Phase:** 1-Fundação e Reprodutibilidade
**Areas discussed:** Ambiente e dependências, Manifesto de integridade, Infra de experimentos, Determinismo/Estrutura/Testes/Idioma

---

## Seleção de áreas

| Option | Description | Selected |
|--------|-------------|----------|
| Ambiente e dependências | venv vs. conda; torch CPU incompatível com GPU; conflitos do nnunetv2 | ✓ |
| Manifesto de integridade | comparar_kaggle.py só compara tamanhos; hash de arquivo vs. PixelData | ✓ |
| Infra de experimentos | Config, saídas fora do OneDrive, registro por run | ✓ |
| Determinismo e sementes | Determinismo estrito vs. apenas sementes fixas | (não selecionada inicialmente; discutida na rodada extra) |

---

## Ambiente e dependências

| Option | Description | Selected |
|--------|-------------|----------|
| venv + requirements.txt | Stdlib, nada a instalar, simples de documentar | |
| conda/mamba | Gerencia CUDA toolkit junto do Python | |
| uv | Rápido, lockfile com hashes (ótimo para CLAIM 2024), ferramenta externa | ✓ |

**User's choice:** uv
**Notes:** O lockfile com hashes pesou — é o que sustenta a declaração de ambiente exigida pelo CLAIM 2024.

| Option | Description | Selected |
|--------|-------------|----------|
| Fixar 3.11 ou 3.12 | Faixa homologada por torch, nnunetv2, SimpleITK, scikit-image | ✓ |
| Manter 3.14 | Sem reinstalação; risco de wheel faltando no nnU-Net | |
| Verificar na pesquisa | Deixar o agente de pesquisa confirmar antes de decidir | |

**User's choice:** Fixar 3.12

| Option | Description | Selected |
|--------|-------------|----------|
| requirements com índice CUDA | Uma única verdade, já pronto para treino | ✓ |
| Dois arquivos (CPU + GPU) | Mais flexível, duas verdades a manter | |
| Decidir na hora do treino | Postergar para a Phase 3 | |

**User's choice:** Índice CUDA declarado no arquivo de dependências

| Option | Description | Selected |
|--------|-------------|----------|
| Tudo o que o protocolo prevê | Conflitos aparecem agora, não no meio do treino | ✓ |
| Só o que o código usa hoje | Mais enxuto, descobre conflito tarde | |

**User's choice:** Tudo o que o protocolo prevê

### Desdobramento (modo de uso do uv)

| Option | Description | Selected |
|--------|-------------|----------|
| Projeto uv: pyproject.toml + uv.lock | `uv sync` reproduz do lock; uv fixa o próprio Python | ✓ |
| uv pip: requirements.in → requirements.txt | Formato clássico, mais familiar de citar | |

| Option | Description | Selected |
|--------|-------------|----------|
| Índice CUDA fixo no pyproject | Uma única verdade; `uv sync` traz o build de GPU | ✓ |
| Extras opcionais (cpu / cu124) | Flexível para alternar entre máquinas | |

| Option | Description | Selected |
|--------|-------------|----------|
| nnunetv2 como grupo opcional | Conflito isolado em vez de travar o ambiente | ✓ |
| nnunetv2 como dependência principal | Ambiente único para todas as fases | |
| Ambiente uv separado para nnU-Net | Isolamento total, dois ambientes a documentar | |

---

## Manifesto de integridade

| Option | Description | Selected |
|--------|-------------|----------|
| Hash do arquivo + tamanho | SHA-256 do arquivo completo; detecta qualquer alteração | ✓ |
| Hash do arquivo + hash do PixelData | Integridade e identidade da imagem; mais lento | |
| Só hash do PixelData | Não detecta mudança de metadados nem cobre PNG/OVERLAY | |

**User's choice:** Hash do arquivo + tamanho

| Option | Description | Selected |
|--------|-------------|----------|
| CSV | Diff legível no git, fácil em pandas | ✓ |
| JSON | Consistente com comparar_kaggle.py; diff pior | |
| Formato sha256sum | Verificável por ferramenta padrão; sem colunas extras | |

**User's choice:** CSV

| Option | Description | Selected |
|--------|-------------|----------|
| Manter comparar_kaggle.py e complementar | Script fica como registro da paridade com a v3 | ✓ |
| Estender o script existente | Um script só, mistura verificação remota e local | |

**User's choice:** Manter e complementar

| Option | Description | Selected |
|--------|-------------|----------|
| Script manual sob demanda | Hashear tudo a cada treino é lento | ✓ |
| Automático no início de cada treino | Nenhum resultado sai de base alterada, custa minutos | |
| Verificação rápida + completa | Contagem/tamanhos no treino, hashes manual | |

**User's choice:** Script manual sob demanda

---

## Infra de experimentos

| Option | Description | Selected |
|--------|-------------|----------|
| YAML por experimento | Artefato citável como configuração do resultado | ✓ |
| Dataclass Python + argparse | Tipado e validável pelo editor | |
| Só argparse | Simples, mas configuração vive no histórico do terminal | |

**User's choice:** YAML por experimento

| Option | Description | Selected |
|--------|-------------|----------|
| Fora do OneDrive, caminho em config | Elimina conflito de sync durante o treino | ✓ |
| Dentro do projeto, em pasta ignorada | Tudo junto, depende de excluir do sync no OneDrive | |

**User's choice:** Raiz de saída fora do OneDrive

| Option | Description | Selected |
|--------|-------------|----------|
| Cópia da config + sementes | Configuração efetiva após overrides | ✓ (após follow-up) |
| Commit git + estado da árvore | Liga o número ao código exato | ✓ (após follow-up) |
| Versões de pacotes e ambiente | torch/CUDA, Python, GPU — exigido pelo CLAIM | ✓ |
| Métricas por época em arquivo | Histórico para as curvas do artigo | ✓ |

**User's choice:** Inicialmente só versões de ambiente e métricas por época; após o trade-off ser apresentado (sem config e commit, um número do artigo não é rastreável até código e hiperparâmetros), a usuária confirmou incluir os quatro.
**Notes:** Decisão revisada deliberadamente — tratar config efetiva e commit git como requisito firme, não preferência.

| Option | Description | Selected |
|--------|-------------|----------|
| CSV/JSONL + console | Offline, sem conta; figuras depois com matplotlib | ✓ |
| TensorBoard | Curvas em tempo real, dependência e diretórios de eventos | |
| Weights & Biases | Rico e compartilhável, exige conta e envia metadados à nuvem | |

**User's choice:** CSV/JSONL + console

---

## Determinismo, estrutura, testes e idioma (rodada extra)

| Option | Description | Selected |
|--------|-------------|----------|
| Sementes fixas + benchmark ligado | Variação mínima aceitável; treino mais rápido | ✓ |
| Determinismo estrito | Reprodução exata, mais lento, operações sem versão determinística falham | |
| Estrito com escape por flag | Melhor dos dois, mais código | |

| Option | Description | Selected |
|--------|-------------|----------|
| Pacote em 04-experimentos/ | Mantém a convenção de pastas numeradas do TCC | ✓ |
| Pacote src/ na raiz | Imports limpos, quebra a convenção | |
| Scripts soltos como a auditoria | Simples, sem código compartilhável | |

| Option | Description | Selected |
|--------|-------------|----------|
| pytest com testes focados | Protege HU, janelamento, métricas e perdas | ✓ |
| Sem framework, validação por script | Menos infra, menos garantia | |

| Option | Description | Selected |
|--------|-------------|----------|
| Português, estilo perdas.py | Consistente com todo o repositório | ✓ |
| Português no código, inglês nas chaves de config | Alinhado com a literatura e o nnU-Net | |

---

## Claude's Discretion

- Nomes exatos de módulos, arquivos e chaves de YAML (respeitando português e o estilo de `perdas.py`).
- Colunas do CSV de manifesto e esquema do CSV/JSONL de métricas.
- Versão específica de CUDA do índice PyTorch, a confirmar na pesquisa conforme a GPU.
- Mecanismo de leitura da raiz de saída (variável de ambiente, chave de config, ou ambos).

## Deferred Ideas

- Dedup por hash de PixelData → Phase 2 (PREP-03).
- Instalação e validação do nnunetv2 → Phase 4 (o extra é apenas declarado aqui).
- Decisão da versão de CUDA conforme a GPU efetiva → quando a máquina de treino estiver definida.
- Determinismo estrito → descartado por ora; reabrir se exigirem reprodução bit a bit.
