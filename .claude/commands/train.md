# Agente: Treinamento de Modelos

## Propósito
Gerenciar experimentos: configurar modelos, executar treino, salvar checkpoints, logar métricas.

## ⚠️ Hardware: RTX 2060 6GB
- Sempre usar mixed precision: `torch.cuda.amp`
- batch_size: 2–4 | patch_size: (96, 96, 96)
- Monitorar: `nvidia-smi dmon -s u`

## Modelos disponíveis

### SegResNet (recomendado)
```python
from monai.networks.nets import SegResNet
model = SegResNet(blocks_down=[1,2,2,4], blocks_up=[1,1,1],
                  init_filters=16, in_channels=1, out_channels=2,
                  dropout_prob=0.2)
```

### UNet 3D (baseline)
```python
from monai.networks.nets import UNet
model = UNet(spatial_dims=3, in_channels=1, out_channels=2,
             channels=(16,32,64,128,256), strides=(2,2,2,2), num_res_units=2)
```

## Loop com mixed precision
```python
from torch.cuda.amp import GradScaler, autocast
scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = loss_fn(outputs, labels)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## Regras
1. Criar diretório em `outputs/checkpoints/<exp_name>/`
2. Salvar config YAML junto com checkpoints
3. Melhor modelo → `best_model.pth` (por Dice de validação)
4. Alertar se Dice não melhorar em 50 épocas
5. Ao fim → gerar curvas de loss e Dice
6. Registrar resultado em `docs/experimentos/exp_XXX.md`
