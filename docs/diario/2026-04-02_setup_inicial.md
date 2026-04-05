# 2026-04-02 — Setup inicial do projeto

> **Duração:** ~1 hora
> **Fase:** [x] Dataset

---

## 📌 Contexto

Execução do script `setup_tcc.sh` — criação da estrutura completa do projeto.

---

## ✅ O que foi feito

- Criada estrutura de pastas do projeto
- Configurado CLAUDE.md com contexto técnico do TCC
- Criados 4 agentes Claude Code: preprocess, train, evaluate, visualize
- Criados templates de documentação (diário, experimentos, referências, relatórios)
- Ambiente conda `tcc-seg-avc` já configurado previamente

---

## 🔀 Decisões tomadas

| Decisão | Alternativas | Motivo |
|---------|-------------|--------|
| SegResNet como modelo principal | UNet3D, SwinUNETR | Melhor custo-benefício para RTX 2060 6GB |
| NIfTI como formato de trabalho | DICOM direto | MONAI opera melhor; evita complexidade de séries |
| Janela WL=40 WW=40 para treino | WL=40 WW=80 | Foca na faixa de HU do sangue recente (50–80) |

---

## ➡️ Próximos passos

- [ ] Instalar plugin MONAI Label no 3D Slicer
- [ ] Converter primeiros DICOMs com `dcm2niix`
- [ ] Rodar notebook 01_exploracao_dataset.ipynb com dados reais
- [ ] Explorar distribuição das labels no dataset
- [ ] Definir split train/val/test (por paciente, não por slice)
