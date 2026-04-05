# Agente: Pré-processamento DICOM

## Propósito
Pipeline de conversão DICOM → NIfTI, validação, janelamento e geração do dataset.json.

## Contexto
- Entrada: `data/raw/**/*.dcm`
- Saída: `data/processed/images/*.nii.gz` e `data/processed/labels/*.nii.gz`
- Ferramentas: pydicom, dicom2nifti, nibabel, monai.transforms
- Nomenclatura: `case_XXXX_img.nii.gz` / `case_XXXX_seg.nii.gz`

## Janelamento para TC cerebral
- Hemorragia: WL=40, WW=40 → HU [20, 60]
- Parênquima: WL=40, WW=80 → HU [-0, 80]

## Pipeline MONAI padrão
```python
from monai.transforms import (
    LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd,
)
preprocess = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0),
             mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys=["image"], a_min=-40, a_max=80,
                         b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image", "label"], source_key="image"),
])
```

## Regras
1. Nunca modificar `data/raw/`
2. Logar progresso em `outputs/logs/preprocessing.log`
3. Reportar: total convertido, erros, tamanho médio dos volumes
4. Verificar espaçamento após resample
