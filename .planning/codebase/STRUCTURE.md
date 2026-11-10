# Codebase Structure

**Analysis Date:** 2026-11-10

## Directory Layout

```
tcc/
├── 00-referencias/
│   ├── proposta/                    # proposta-avc-revisada-completa.docx
│   └── template/                    # Template CBIS2026 do artigo
├── 02-dados/
│   └── dataset/                     # GITIGNORED — dados brutos (~1,5 GB)
│       ├── Brain_Stroke_CT_Dataset/ # v3 Kaggle/TEKNOFEST-2021
│       │   ├── Normal/{DICOM,PNG}
│       │   ├── Ischemia/{DICOM,PNG,OVERLAY}
│       │   ├── Bleeding/{DICOM,PNG,OVERLAY}
│       │   └── External_Test/{DICOM,PNG,OVERLAY,MASKS} + labels.csv
│       └── INSTANCE2022/            # vazio (reservado)
├── 03-escrita/
│   ├── artigo-cbis2026-projeto/     # artigo revisado (.docx)
│   └── build/                       # GITIGNORED — versões anonimizadas/PDF
├── 04-experimentos/
│   ├── auditoria-base/              # scripts de auditoria + resultado_auditoria.txt
│   └── treinamento/                 # perdas.py (função de perda combinada)
├── 05-correcao-orientador/          # rodadas de revisão do orientador (.docx)
├── .gitignore
└── CLAUDE.md                        # vazio
```

Obs.: não existe pasta `01-` — a numeração pula de 00 para 02.

## Directory Purposes

**04-experimentos/auditoria-base/:**
- Purpose: verificação da integridade e dos metadados da base
- Key files: `auditar_base.py`, `validar_mascaras.py`, `comparar_kaggle.py`, `resultado_auditoria.txt` (499 linhas, saída consolidada)

**04-experimentos/treinamento/:**
- Purpose: código do pipeline de treino (em construção)
- Key files: `perdas.py` — classes `PerdaCombinada`, `DiceLossSuave`, `EntropiaCruzadaPonderada`, helper `calcular_peso_hemorragia`

**03-escrita/ e 05-correcao-orientador/:**
- Purpose: artigo CBIS2026 e histórico de revisões do orientador; artefatos `.docx` versionados

## Key File Locations

**Entry Points:**
- `04-experimentos/auditoria-base/*.py` — rodados manualmente com caminho da base como argumento

**Configuration:**
- `.gitignore` — única configuração do repositório

**Core Logic:**
- `04-experimentos/treinamento/perdas.py` — perda da Seção 2.7 do protocolo

**Testing:**
- Inexistente no repositório (validações ad-hoc fora dele)

## Naming Conventions

**Files:** snake_case em português para `.py` (`auditar_base.py`, `validar_mascaras.py`); kebab-case em português para pastas e docx
**Directories:** prefixo numérico `NN-nome` para estágios do trabalho

## Where to Put New Code

- Pré-processamento, dataset/dataloader, treino, avaliação: novas subpastas de `04-experimentos/` (ex.: `04-experimentos/preprocessamento/`, `04-experimentos/avaliacao/`)
- Saídas geradas (checkpoints, predições): dentro de `04-experimentos/**/checkpoints/` ou similar — já cobertas pelo `.gitignore`
- Resultados numéricos citáveis: arquivos de texto/CSV pequenos commitados ao lado do script que os gerou (padrão do `resultado_auditoria.txt`)
