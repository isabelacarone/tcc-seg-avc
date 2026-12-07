

<!-- GSD:project-start source:PROJECT.md -->
## Project

**Pipeline AVC-TC (Brain Stroke CT Dataset v3)**

Pipeline computacional completo e reprodutível do protocolo experimental do TCC: segmentação de hemorragias (Trilha B, eixo principal) e classificação de AVC (Trilha A, secundária) em tomografias de crânio do Brain Stroke CT Dataset v3. O código serve ao artigo científico — os números produzidos aqui alimentam o artigo de resultados previsto para 2027/1.

**Core Value:** Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado — se tudo o mais falhar, a Trilha B com U-Net de referência precisa gerar métricas defensáveis.

### Constraints

- **Hardware**: Treino em GPU local (NVIDIA) — pipeline deve rodar fim a fim na máquina da usuária; smoke tests em CPU permitidos
- **Protocolo científico**: Teste congelado desde o split; semente 42; métricas e janelas fixadas pelo protocolo do artigo — não são escolhas de implementação
- **Reprodutibilidade**: CLAIM 2024 pede versões declaradas — dependências pinadas obrigatórias antes dos resultados finais
- **Dados**: Base gitignored pelo tamanho; integridade garantida por manifesto de hashes versionado
- **Timeline**: Execução dos experimentos e artigo de resultados em 2027/1 — o pipeline precisa estar pronto e validado antes
<!-- GSD:project-end -->

<!-- GSD:stack-start source:codebase/STACK.md -->
## Technology Stack

## Languages
- Python 3.12 — todos os scripts de análise e o módulo de treinamento; a versão executável é pinada em `pyproject.toml` (`requires-python = "==3.12.*"`) e em `.python-version`, que são a fonte de verdade
- Nenhuma. Os demais artefatos do repositório são documentos Word (.docx) do artigo e da proposta.
## Runtime
- Python 3.12.15 gerenciado pelo uv (venv em `C:\dev\uvv\tcc-venv\venv-tcc`, fora do repositório)
- Windows 11. O projeto vive em `C:\dev\uvv\tcc`, fora de pasta sincronizada; saídas e checkpoints em `C:\dev\uvv\tcc-runs`
- **uv** em modo projeto: `pyproject.toml` + `uv.lock` com hashes; dependências pinadas (CLAIM 2024, item 23).
## Frameworks
- PyTorch 2.14.1+cu130 (build CUDA, pinado no lock) — perdas e treinamento em `04-experimentos/treinamento/perdas.py`
- pytest 9.2.0 (grupo `dev`), suíte em `04-experimentos/testes/` com marcadores `smoke`, `base` e `gpu`; CI num runner self-hosted no WSL2 (ver `codebase/TESTING.md`).
- Nenhum. Scripts executados diretamente com `python script.py <args>`.
## Key Dependencies
- `pydicom` — leitura dos DICOM e metadados (RescaleSlope/Intercept) em `04-experimentos/auditoria-base/auditar_base.py`
- `numpy` — operações de array em todos os scripts de auditoria
- `Pillow` (PIL) — leitura de PNG/OVERLAY/MASKS
- `torch` — função de perda combinada (`04-experimentos/treinamento/perdas.py`)
- nnU-Net (modo 2D) para a Trilha B
- torchvision/ResNet-50 para a Trilha A
## Configuration
- Configuração de experimento em **YAML versionado** (`04-experimentos/configuracoes/unet-base.yaml`), carregado por `treinamento/configuracao.py` com override tipado por `--set` (D-11). Os scripts de `auditoria-base/` continuam recebendo caminhos por `sys.argv` — são ferramentas descartáveis, não o padrão do pipeline.
- `.gitignore` exclui dados brutos (`02-dados/dataset/`), checkpoints (`*.pth`, `*.pt`, `*.ckpt`, `*.onnx`), builds de escrita (`03-escrita/build/`) e credenciais (`.env`, `kaggle.json`).
## Notas
- O torch instalado é build **CUDA** (`2.14.1+cu130`), com GPU detectada: NVIDIA GeForce RTX 2060, 6 GB. Os 6 GB de VRAM são restrição dura para as Phases 3 e 4 — batch pequeno e AMP.
- Semente padrão do protocolo: 42. Split estratificado 70/15/15 por imagem axial.
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

## Naming Patterns
- Scripts e módulos Python: snake_case em **português** (`auditar_base.py`, `validar_mascaras.py`, `perdas.py`)
- Pastas: `NN-nome-em-kebab` para estágios; subpastas temáticas em kebab-case (`auditoria-base`)
- Nomes em português: `calcular_peso_hemorragia`, `PerdaCombinada`, `DiceLossSuave`, `EntropiaCruzadaPonderada`
- Constantes em UPPER_SNAKE_CASE: `PESO_HEMORRAGIA_MAX`, `EPSILON_DICE`
- Em português, curtas nos scripts de auditoria (`rep`, `ids`, `uids`), descritivas no código de pipeline (`prob_hemorragia`, `soma_volumes`)
## Code Style
- Extremamente compactos: múltiplos statements por linha, imports agrupados (`import os,hashlib,json`), sem funções além do essencial
- Saída via `print` direto, muitas vezes com estruturas `Counter`/JSON cruas
- São ferramentas descartáveis de verificação — não imitar esse estilo em código de pipeline
- Docstrings detalhadas em português citando a seção do protocolo que o código implementa
- Type hints (`from __future__ import annotations`), validação de formas de tensores com `ValueError` explicativo
- Comentários apenas para restrições que o código não mostra (regras do protocolo, casos-limite)
- **Este é o estilo a seguir em código novo de treino/avaliação.**
- Sem formatter ou linter configurado. Indentação de 4 espaços, aspas duplas no código novo.
## Import Organization
- Código de pipeline: stdlib → terceiros (`torch`, `numpy`) → locais, com linha em branco entre grupos
- Scripts de auditoria: imports condensados no topo (não seguir)
## Error Handling
- Scripts de auditoria: `try/except` largo acumulando erros em lista para reportar no final (tolerante a arquivo ruim)
- Pipeline: validação de pré-condições com exceções específicas e mensagem com o valor recebido
## Comments & Documentation
- Idioma: **português** em tudo (código, comentários, commits, docs)
- Docstrings referenciam o protocolo de pesquisa (ex.: "Seção 2.7") — manter essa rastreabilidade
## Git Conventions
- Conventional Commits em português com escopo: `docs(artigo):`, `chore(dados):`
- Mensagens dizem o **porquê** da mudança; um commit por tarefa (regra GSD)
- Co-Authored-By de modelo Claude quando aplicável
- **Um commit, uma preocupação.** Não misturar tipos (`feat` com `test` com `docs`) no mesmo
  commit. Sinal de que passou do ponto: a mensagem precisa de "e" para descrever o que mudou.

### Branches (gitflow simplificado, adotado em 2026-11-12)

- **`master` é a linha estável** e **não recebe commit direto** de trabalho substancial. O nome
  `master` foi mantido deliberadamente, em vez de `main`: o que importa no gitflow é a branch
  ser a linha estável que só recebe merge, não como ela se chama.
- **Não há `develop`.** A camada de integração só ganha sentido quando várias features precisam
  conviver antes de um deploy; aqui há uma contribuidora e nenhuma produção. Features entram
  direto na `master` por PR.
- **Todo desenvolvimento vive numa `feature/*`**, uma por unidade de trabalho coesa:
  - fase do GSD → `feature/fase-{N}-{slug}` (o GSD cria sozinho; `git.branching_strategy` está
    em `phase`)
  - tarefa avulsa (`/gsd-quick`) → `feature/{slug}`
- **Exceção aceitável a commit direto na `master`:** mudança trivial e isolada que não compete
  com nenhum trabalho em andamento — corrigir um typo, ajustar o `.gitignore`. Na dúvida, abrir
  uma `feature/*`.

### Sincronizar antes de criar branch, commitar ou mergear

Obrigatório, e não é formalidade neste repositório: várias sessões e agentes escrevem aqui, e
já houve `master` local à frente do remoto no meio de uma fase.

```bash
git fetch origin
git rev-list --left-right --count <branch>...origin/<branch>
```

Remoto à frente → atualizar antes de continuar, nunca construir sobre base desatualizada.
Repetir a checagem imediatamente antes de qualquer merge ou push, não só no início.

### Antes de mergear

1. Rodar a suíte completa localmente (`uv run pytest`) — nunca mergear código não testado.
2. Sincronizar de novo.
3. Nunca `push --force` na `master` sem pedido explícito.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

## Pattern Overview
- Pastas numeradas por estágio do trabalho (referências → dados → escrita → experimentos → correções)
- Scripts Python autônomos, executados manualmente com caminhos via `sys.argv`
- Saída dos experimentos registrada em arquivos de texto commitados (ex.: `resultado_auditoria.txt`)
- Documentos Word são os artefatos principais da escrita; o código serve ao protocolo experimental
## Layers
- Purpose: artigo CBIS2026, proposta, template e rodadas de revisão do orientador
- Contains: `.docx`
- Depends on: resultados dos experimentos (números citados no artigo)
- Purpose: base bruta local (gitignored)
- Contains: DICOM/PNG/OVERLAY/MASKS do Brain Stroke CT Dataset v3; `INSTANCE2022/` vazio
- Used by: scripts de auditoria e, futuramente, pipeline de treino
- Purpose: código do protocolo
- Contains: `auditoria-base/` (3 scripts de verificação da base) e `treinamento/` (módulo `perdas.py`)
- Depends on: Dados; pydicom/numpy/PIL/torch
## Data Flow
- Sem estado em runtime. Estado do projeto em git + `.planning/` (GSD).
## Key Abstractions
- Unidade de organização da base; cada grupo tem DICOM/PNG e, quando há lesão, OVERLAY.
- Restrição do protocolo: não há PatientID nos metadados (base anonimizada), então split e métricas são por imagem, nunca por paciente.
- 0,5 × entropia cruzada ponderada (fundo=1, hemorragia=razão clampada em [1,20]) + 0,5 × Dice suavizado (eps=1e-6).
## Entry Points
- `04-experimentos/auditoria-base/auditar_base.py <raiz>` — auditoria completa de metadados/duplicatas/máscaras
- `04-experimentos/auditoria-base/validar_mascaras.py <raiz>` — valida derivação de máscaras OVERLAY−PNG
- `04-experimentos/auditoria-base/comparar_kaggle.py <raiz> <saida.json>` — confere base local vs. Kaggle
- `04-experimentos/treinamento/perdas.py` — módulo importável (sem main)
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->
## Project Skills

No project skills found. Add skills to any of: `.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.github/skills/`, or `.codex/skills/` with a `SKILL.md` index file.
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->

<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->

## Escrita humanizada (automática)

Todo texto em português feito para pessoas lerem ou ouvirem passa pela skill `humanizador-ptbr` (em `.claude/skills/`) antes de ser entregue, sem precisar pedir. O hook `.claude/hooks/humanizador.js` lembra isso a cada mensagem, do mesmo jeito que o RTK roda sozinho.

- Vale para: artigo, monografia, relatório, resposta ao orientador e documentação para pessoas. Em texto acadêmico, a formalidade fica: ABNT, termos técnicos e citações se mantêm.
- A skill tira o jeito de IA e nunca muda o que o texto afirma: números, métricas, resultados e referências ficam exatamente como estão.
- Não vale para código, comentário de código, mensagem de commit nem dados.
