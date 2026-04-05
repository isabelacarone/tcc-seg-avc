# Agente: Visualização

## Propósito
Visualizar tomografias, máscaras, predições e curvas de treinamento.

## Configuração para figuras do TCC
```python
plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300,
    'font.size': 12, 'axes.titlesize': 13,
})
fig.savefig('outputs/figures/nome.png', dpi=300,
            bbox_inches='tight', facecolor='white')
```

## Funções principais

### TC com overlay
```python
def plot_ct_with_mask(image, mask, slice_idx=None, title=""):
    if slice_idx is None:
        slice_idx = mask.sum(axis=(0,1)).argmax()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image[:,:,slice_idx], cmap='gray')
    axes[1].imshow(mask[:,:,slice_idx], cmap='Reds', alpha=0.8)
    axes[2].imshow(image[:,:,slice_idx], cmap='gray')
    axes[2].imshow(mask[:,:,slice_idx], cmap='Reds', alpha=0.4)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
```

## Regras
1. Sempre aplicar janelamento antes de exibir TC bruta
2. Figuras para TCC: 300 DPI, fundo branco, legenda em português
3. `plt.close(fig)` após salvar para liberar memória
4. Colormaps: `gray` para TC, `Reds`/`Blues` para máscaras
