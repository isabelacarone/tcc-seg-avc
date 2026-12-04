# Pipeline AVC-TC

Pipeline reprodutível do protocolo experimental do TCC sobre o **Brain Stroke CT Dataset v3**
(tomografias de crânio, cortes axiais 2D):

- **Trilha B, eixo principal:** segmentação de hemorragia com uma U-Net de referência e com o
  nnU-Net 2D (`nnunetv2` oficial), comparados nos mesmos splits.
- **Trilha A, secundária:** classificação de AVC com ResNet-50 (detecção binária, ternária e subtipos).

O código existe para produzir os números do artigo de resultados (previsto para 2027/1): Dice,
HD95, ASSD e intervalos de confiança por bootstrap, com o conjunto de teste congelado desde o split.

## Estado

| Fase | Conteúdo | Situação |
|---|---|---|
| 1 | Fundação e reprodutibilidade (ambiente pinado, manifesto de integridade) | concluída |
| 2 | Pré-processamento DICOM → HU → janelas, deduplicação e splits congelados | concluída |
| 3 | Trilha B: U-Net de referência | concluída |
| 4 | Trilha B: nnU-Net 2D | concluída |
| 5 | Avaliação de segmentação (Dice, HD95, ASSD, ICs) | concluída (split v1) |
| 6 | Trilha A: classificação com ResNet-50 | concluída (split v1) |
| 6.1 | Protocolo v2: split agrupado por pseudo-paciente, retreino e teste v2 | em execução (split v2 congelado; retreino a seguir) |
| 7 | Análises exploratórias (isquemia, posição da lesão) | a fazer, depois da 6.1 |

**Revisão do protocolo (dezembro de 2026).** Uma auditoria independente achou fatias do mesmo
paciente no treino e no teste do split v1, que é por imagem. Os números v1 estão corretos, mas são
otimistas. A Fase 6.1 refaz o split agrupando por pseudo-paciente e retreina os cinco modelos com
os mesmos hiperparâmetros. O v2 será o resultado principal, e o v1 entra como análise secundária.

O critério de pseudo-paciente foi calibrado só em treino e validação, por auditoria visual às cegas.
O gate de confiabilidade passou com τ = 0,90, e o split v2 está congelado desde o commit `dea9620`.

O resumo de cada retorno, com números e decisões, está em [ANDAMENTO.md](ANDAMENTO.md). O estado
detalhado e as decisões de cada fase ficam em [.planning/](.planning/): `ROADMAP.md`, `STATE.md` e
uma pasta por fase.

## Estrutura

```
00-referencias/        proposta e template do artigo
01-ambiente/           AMBIENTE.md, guardas de ambiente, agendamento das rodadas noturnas de GPU
02-dados/              manifesto de integridade e splits versionados (a base em si é gitignored)
03-escrita/            artigo (.docx)
04-experimentos/
  auditoria-base/      scripts descartáveis de auditoria da base
  preprocessamento/    deduplicação, materialização do cache em HU, geração e validação dos splits
  integridade/         geração e verificação do manifesto de hashes
  treinamento/         U-Net: configuração, dados, modelo, perdas, laço, inferência, métricas
  nnunet_trilha_b/     conversão para o formato nnU-Net, splits impostos e exportação das predições
  avaliacao/           leitura única do teste, métricas, bootstrap e tabelas de resultados
  configuracoes/       YAML dos experimentos e artefatos citáveis do nnU-Net (plans, fingerprint, logs)
  medicoes/            medições de VRAM que fixam batch_size
  testes/              suíte pytest
05-correcao-orientador/  rodadas de revisão do orientador
```

Duas pastas têm documento próprio:

- [02-dados/README.md](02-dados/README.md): a base, a limpeza, as máscaras, os splits v1 e v2 e
  quantas imagens cada modelo usa;
- [04-experimentos/README.md](04-experimentos/README.md): as arquiteturas (U-Net, nnU-Net 2D e
  ResNet-50), as entradas, o treino de cada modelo e as métricas.

## Ambiente

- Python 3.12 gerenciado pelo [uv](https://docs.astral.sh/uv/), com dependências pinadas em
  `uv.lock` (CLAIM 2024, item 23). PyTorch com build CUDA (`cu130`).
- GPU de referência: NVIDIA RTX 2060 com 6 GB. Os testes de fumaça rodam em CPU, sem a base.
- O ambiente virtual e as saídas ficam **fora do repositório**, apontados por variáveis de ambiente:

| Variável | Papel |
|---|---|
| `UV_PROJECT_ENVIRONMENT` | ambiente virtual do uv (~5 GB) |
| `TCC_RAIZ_SAIDA` | saídas, checkpoints e registro de cada execução |

Todo comando passa antes pela guarda, que confere essas variáveis e recusa pasta sincronizada:

```bash
source 01-ambiente/guarda_ambiente.sh && uv sync --frozen
source 01-ambiente/guarda_ambiente.sh && uv sync --group nnunet   # só para a Trilha B com nnU-Net
```

Detalhes, backup e justificativas em [01-ambiente/AMBIENTE.md](01-ambiente/AMBIENTE.md).

## Dados

A base não vai para o git pelo tamanho. Ela é colocada em `02-dados/dataset/` e conferida contra o
manifesto versionado:

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python \
    04-experimentos/integridade/verificar_integridade.py \
    02-dados/dataset 02-dados/manifesto_integridade.csv
```

Regras do protocolo que o código impõe:

- Os DICOM são anonimizados e não trazem PatientID.
  - O split v1 (`02-dados/splits/`) é **por imagem**. Por isso ele deixa fatias do mesmo paciente
    em lados diferentes, o que é declarado como limitação.
  - O split v2 (`02-dados/splits/v2/`, Fase 6.1) agrupa as imagens em pseudo-pacientes, montados
    por similaridade de pixels e por assinatura de aquisição DICOM. Cada grupo vai inteiro para um
    lado.
  - O split v1 nunca é sobrescrito.
- O split é 70/15/15, estratificado, com semente 42.
- O **teste fica congelado** e é lido uma única vez por modelo, só pelas CLIs de `avaliacao/`.
  - Um registro global de leituras recusa a segunda leitura do mesmo teste pelo mesmo checkpoint.
  - Um checkpoint só é avaliado no split em que foi treinado.
- Duplicatas (mesmo hash de PixelData) são removidas antes do split.
- No v2, imagens internas do mesmo pseudo-paciente de uma imagem externa saem do pool interno.

**Quantas imagens há em cada conjunto**

A base tem 6.850 imagens: 6.650 internas e 200 externas (`External_Test`). Sem as 20 duplicatas,
sobram 6.630 internas.

| Conjunto | Papel | Split v1 | Split v2 |
|---|---|---|---|
| Treino | ajusta os pesos | 4.639 | 4.418 |
| Validação | escolhe época e limiar | 997 | 947 |
| Teste | congelado, lido uma vez por modelo | 994 | 948 |
| Externo | só avaliação (Trilha A) | 200 | 200 |

No v2, 317 imagens internas saem do pool por compartilharem pseudo-paciente com o externo.

**Nenhuma rede treina com todas as imagens.** Cada uma usa um recorte do treino:

| Rede | Imagens de treino (v1 → v2) |
|---|---|
| U-Net | `Bleeding` (750 → 664) e o mesmo número de `Normal`, sorteadas de novo a cada época. `Ischemia` fica de fora: a tarefa é segmentar hemorragia |
| nnU-Net | As mesmas `Bleeding` e um sorteio fixo do mesmo número de `Normal` (1.500 → 1.328 casos) |
| ResNet binária e ternária | O treino inteiro (4.639 → 4.418) |
| ResNet subtipo | Só as positivas, `Ischemia` + `Bleeding` (1.541 → 1.425) |

As contagens por classe estão em [ANDAMENTO.md](ANDAMENTO.md).

## Como rodar

**Testes**

```bash
source 01-ambiente/guarda_ambiente.sh && uv run pytest -q            # suíte completa
source 01-ambiente/guarda_ambiente.sh && uv run pytest -m smoke      # pipeline inteiro em CPU, sem a base
```

Os testes que leem a base real (`base`) ou exigem CUDA (`gpu`) pulam sozinhos quando falta o
recurso. Os que conferem uma execução real são opt-in: sem `--exigir-execucao` eles pulam, e com a
opção o pulo vira erro.

```bash
source 01-ambiente/guarda_ambiente.sh && uv run pytest -m "gpu or base"   # na máquina com GPU e base
```

**CI.** O workflow [testes.yml](.github/workflows/testes.yml) roda num runner self-hosted do mini PC,
dentro do Ubuntu do WSL2, a cada PR e a cada push na `master`. Ele não tem GPU nem a base. Por isso,
antes de cada merge, a suíte completa roda também na máquina local, onde nada pula por falta de
recurso.

- O runner não é Windows porque o Smart App Control bloqueia binários não assinados do venv.
- Os cinco testes que dependem do Agendador do Windows rodam num runner Windows do GitHub. Isso só
  acontece quando o workflow é disparado à mão com `windows: true`.

**Treino da U-Net (Trilha B)**

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python 04-experimentos/treinamento/execucao.py \
    --config 04-experimentos/configuracoes/unet-base.yaml \
    --exigir-arvore-limpa
```

A configuração vem do YAML versionado. Para trocar um valor sem editar o arquivo, use `--set chave=valor`.
Cada execução grava sua configuração efetiva, as sementes e o commit em `$TCC_RAIZ_SAIDA`.
Nas rodadas que viram resultado, `--exigir-arvore-limpa` garante que nenhum número saia de código
não commitado.

**nnU-Net 2D (Trilha B)**

A conversão, os splits impostos e a exportação das predições estão em `04-experimentos/nnunet_trilha_b/`.
O treino longo roda de madrugada, numa janela de GPU, por tarefa agendada do Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 01-ambiente\agendar_rodada_nnunet.ps1 -Data AAAA-MM-DD -Modo inicio
```

## Convenções

- Tudo em português: código, comentários, commits e documentação. As docstrings citam a seção do
  protocolo que implementam.
- Commits em Conventional Commits, com escopo (`feat(06-01): ...`), um assunto por commit.
- A `master` é a linha estável e recebe só merge de `feature/*` por PR.

As regras completas para quem contribui (pessoas e agentes) estão em [CLAUDE.md](CLAUDE.md).
