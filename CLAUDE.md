# CLAUDE.md — TCC: Segmentação de AVC Hemorrágico em Tomografias Cerebrais

## Visão Geral do Projeto

Projeto de TCC de graduação em Sistemas de Informação com foco em **Visão Computacional e IA aplicada à saúde**.

**Objetivo:** Desenvolver e avaliar uma rede neural profunda para **segmentação automática de AVC hemorrágico** a partir de tomografias computadorizadas (TC) cerebrais em formato DICOM.

**Estudante:** Graduando em Sistemas de Informação - foco em Visão Computacional e IA médica
**Fase atual:** Definição de dataset + início do desenvolvimento do pipeline

**Mesmo não possuindo dataset próprio ainda, no momento se encontra utilizando dataset público do kaggle [https://www.kaggle.com/datasets/ozguraslank/brain-stroke-ct-dataset]**


---

## Ambiente 

| Componente     | Versão / Detalhe                   |
|----------------|------------------------------------|
| OS             | Ubuntu 24.04.4 LTS                 |
| GPU            | NVIDIA RTX 2060 — 6GB VRAM         |
| CPU            | Intel® Core™ i7-10750H × 12        |
| RAM            | 24GB                               |
| CUDA           | 12.8                               |
| Python         | 3.10                               |
| Conda env      | `tcc-seg-avc`                      |
| PyTorch        | cu121                              |
| MONAI          | Última estável                     |
| MONAI Label    | Instalado                          |
| 3D Slicer      | Instalado (plugin MONAI: instalado)|
| pydicom        | Instalado                          |
| nibabel        | Instalado                          |

### Ambiente conda

```bash
conda activate tcc-seg-avc
```

---

## Estrutura das pastas

```
tcc-avc/
├── CLAUDE.md
├── .claude/
│   └── commands/          # Agentes: /preprocess /train /evaluate /visualize
├── data/
│   ├── raw/               # DICOMs originais — NUNCA modificar !!!
│   ├── processed/         # NIfTI (.nii.gz) após conversão
│   │   ├── images/
│   │   └── labels/
│   ├── splits/            # JSON train/val/test
│   └── dataset.json       # Manifesto MONAI
├── src/
│   ├── preprocessing/     # dicom_loader, converter, transforms
│   ├── models/            # arquiteturas e losses
│   ├── training/          # trainer, callbacks, config
│   ├── evaluation/        # métricas e visualizador
│   └── utils/             # logger, seed
├── notebooks/             # Exploração e experimentos
├── configs/
│   └── experiments/       # YAML por experimento
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   ├── predictions/
│   └── figures/
├── docs/
│   ├── diario/            # Registro cronológico por sessão
│   ├── experimentos/      # Ficha de cada experimento
│   ├── referencias/       # Fichamento de artigos
│   └── relatorios/        # Relatórios para o orientador
└── tests/
```

---

## Dataset kaggle: Brain Stroke CT Dataset

- **Formato de entrada:** DICOM (.dcm) — séries de TC cerebral
- **Volume:** 6653 imagens rotuladas
- **Target:** Segmentação binária de hematoma
- **Labels:** Máscaras binárias (0 = fundo, 1 = hematoma)
- **Formato de trabalho:** NIfTI (.nii.gz) via `dcm2niix`

**Padrão de nomenclatura:**
```
images/ → case_XXXX_img.nii.gz
labels/ → case_XXXX_seg.nii.gz
```

---

## Restrições da GPU (RTX 2060 6GB)

- `batch_size` máximo: **2–4** para volumes 3D
- `patch_size` típico: **(96, 96, 96)**
- Sempre usar `torch.cuda.amp` (mixed precision)
- `CacheDataset` com `cache_rate=0.5`

---

## Convenções de Código

1. Type hints em todas as funções
2. Docstrings Google Style
3. Formatação: Black + isort
4. Commits: `feat:` `fix:` `data:` `docs:` `refactor:` `chore:` `build:`
5. Nunca modificar `data/raw/`
6. Cada experimento tem seu YAML em `configs/experiments/`

---

## Métricas Alvo

| Métrica     | Descrição                      |
|-------------|--------------------------------|
| Dice Score  | Métrica principal              |
| IoU         | Interseção sobre União         |
| HD95        | Hausdorff Distance 95%         |
| Sensitivity | Detectar hematoma presente     |
| Specificity | Evitar falsos positivos        |

**Referência:** Dice ≥ 0.75 para TC hemorrágica.

---

## Modelos a investigar..;

1. **UNet 3D** -- baseline
2. **SegResNet** -- utilizando por causa dos 6GB de VRAM
3. **SwinUNETR** -- se VRAM permitir

---

## Documentação (`docs/`)

| Pasta                | Uso                                      | Nomenclatura                      |
|----------------------|------------------------------------------|-----------------------------------|
| `docs/diario/`       | Registro por sessão de trabalho          | `YYYY-MM-DD_tema.md`              |
| `docs/experimentos/` | Ficha de cada experimento                | `exp_XXX_descricao.md`            |
| `docs/referencias/`  | Fichamento de artigos                    | `autor_ano_titulo_curto.md`       |
| `docs/relatorios/`   | Relatórios para o orientador             | `YYYY-MM_relatorio_orientador.md` |

---

## Notas para o Claude Code

- Sempre ativar `tcc-seg-avc` antes de rodar código
- Scripts em `src/`, notebooks em `notebooks/` (numerados)
- **Nunca tocar em `data/raw/`!!!!!!!!**
- Experimentos → YAML em `configs/experiments/`
- Decisões técnicas → sugerir registro em `docs/diario/`
- Ao concluir treino → preencher `docs/experimentos/`
- VRAM limitada → sugerir mixed precision e batch size reduzido
- Priorizar explicações didáticas
