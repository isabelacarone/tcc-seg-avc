# 02-dados: o dataset

Este documento descreve a base usada no TCC. Mostra quantas imagens existem, como elas foram
limpas e divididas, e qual parte cada modelo usa. Serve de referência para colegas e para agentes
que trabalham no repositório. Todas as contagens saem dos CSVs versionados em `splits/`.

## Resumo em números

| | Imagens |
|---|---:|
| Base completa (Brain Stroke CT Dataset v3) | 6.850 |
| Internas: Normal, Ischemia e Bleeding | 6.650 |
| Externas: `External_Test`, conjunto à parte | 200 |
| Duplicatas removidas (mesmo PixelData) | 20 |
| **Pool interno do split v1** | **6.630** |
| Saem no v2 por serem do mesmo pseudo-paciente de uma externa | 317 |
| **Pool interno do split v2** | **6.313** |

| Conjunto | Split v1 (por imagem) | Split v2 (por pseudo-paciente, **principal**) |
|---|---:|---:|
| Treino | 4.639 | 4.418 |
| Validação | 997 | 947 |
| Teste (congelado) | 994 | 948 |
| Externo | 200 | 200 |

## Origem

- **Base:** Brain Stroke CT Dataset v3, publicada no Kaggle (`ozguraslank/brain-stroke-ct-dataset`,
  versão 3, de 2025-03-24). A licença no Kaggle é "Other (specified in description)".
- **Cópia local:** baixada em 2026-09-08. Foi conferida contra o Kaggle: os 16.324 arquivos e os
  1.530.251.813 bytes são iguais, sem divergência. A comparação está em
  `04-experimentos/auditoria-base/resultado_auditoria.txt`.
- **Formato:** tomografia de crânio sem contraste, em **cortes axiais 2D isolados**. Não há volumes
  3D.
- **Anonimização:** os DICOM não trazem `PatientID` nem `StudyInstanceUID`. Sem identificador de
  paciente, o split v1 foi feito por imagem, e o v2 precisou reconstruir grupos de paciente
  aproximados, os pseudo-pacientes (ver abaixo).

## Estrutura da base bruta

A base fica em `02-dados/dataset/`, fora do git pelo tamanho. A integridade é conferida pelo
manifesto de hashes versionado (`manifesto_integridade.csv`, 16.324 linhas):

```bash
source 01-ambiente/guarda_ambiente.sh && uv run python \
    04-experimentos/integridade/verificar_integridade.py \
    02-dados/dataset 02-dados/manifesto_integridade.csv
```

| Grupo | Imagens | DICOM | PNG | OVERLAY (lesão desenhada) | MASKS (máscara dos autores) |
|---|---:|:-:|:-:|:-:|:-:|
| `Normal` | 4.427 | sim | sim | não | não |
| `Ischemia` (AVC isquêmico) | 1.130 | sim | sim | sim | não |
| `Bleeding` (AVC hemorrágico) | 1.093 | sim | sim | sim | não |
| `External_Test` | 200 | sim | sim | sim | sim |

- O `External_Test` tem um `labels.csv` só binário: 70 positivas e 130 negativas, sem dizer se
  é isquemia ou hemorragia.
- A maior parte das imagens tem 512×512. 256 não são quadradas, com o maior lado acima de 512
  (até 788 linhas).
- Os DICOM são comprimidos: 6.835 em JPEG 2000 Lossless e 15 em JPEG Lossless.
- Os metadados variam de aparelho para aparelho:
  - `PixelSpacing`: 114 valores diferentes, o mais comum 0,488 mm;
  - `SliceThickness`: de 1,25 a 5 mm;
  - `RescaleIntercept`: −1024, 0, −8192 ou −1200.

  Por isso a conversão para HU usa sempre o `RescaleSlope` e o `RescaleIntercept` de cada arquivo.
- A pasta `INSTANCE2022/` existe vazia e está fora do escopo.

## Limpeza

| Exclusão | Imagens | Escopo | Regra |
|---|---:|---|---|
| Duplicata exata (mesmo hash de PixelData) | 20 (19 Bleeding, 1 Normal) | as duas trilhas | sobrevive o menor ID (D-24). Uma cópia de `Bleeding` igual a uma externa sai, e a externa fica (D-23) |
| Externa positiva sem máscara | 7 | só segmentação | o `labels.csv` diz positiva, mas a máscara dos autores está vazia; continua na classificação (D-26) |
| Mesmo pseudo-paciente de uma externa (só v2) | 317 (152 Normal, 39 Ischemia, 126 Bleeding) | as duas trilhas | o externo fica intacto; sai o grupo interno inteiro (D-85) |

Cada exclusão está listada, com o motivo, em `splits/exclusoes.csv` (v1, 27 linhas) e
`splits/v2/exclusoes.csv` (v2, 344 linhas).

Em 5 dos pares duplicados as duas cópias têm anotações diferentes, com Dice de 0,84 a 0,97 entre
elas. Isso dá uma ideia do teto de concordância das próprias máscaras da base.

## Máscaras de lesão

Só o `External_Test` traz máscara pronta. Nos grupos `Ischemia` e `Bleeding`, a máscara é
**derivada**: é a diferença entre o OVERLAY (imagem com a lesão pintada) e o PNG original. Um
pixel entra na máscara quando a diferença passa de 32 em algum canal RGB. No pior caso dos 563
pares medidos, a menor diferença não nula foi 64, então qualquer limiar entre 1 e 63 dá a mesma
máscara. As imagens `Normal` recebem máscara vazia.

**Validação da derivação:** no `External_Test`, que tem as duas versões, a máscara derivada
coincide com a dos autores em todas as 63 imagens com lesão (Dice mediano 1,0, mínimo 1,0).

A lesão é pequena: a área mediana é 0,67% da imagem em `Bleeding` e 1,51% em `Ischemia`. A menor
lesão da base tem 56 pixels.

## Pré-processamento

Código em `04-experimentos/preprocessamento/` e `04-experimentos/treinamento/imagem.py` e
`geometria.py`.

1. **DICOM → HU:** HU = valor bruto × `RescaleSlope` + `RescaleIntercept`, limitado a
   [−1024, 3071].
2. **Tamanho:** o maior lado vai para 512 sem distorcer a proporção, e o resto é preenchido no
   centro com −1024 HU (ar). O espaçamento efetivo de cada imagem fica gravado no split, nas
   colunas `spacing_efetivo_*`, para as distâncias em mm da avaliação.
3. **Cache:** o HU 512×512 (int16) e a máscara (uint8) de cada imagem ficam materializados em
   `$TCC_RAIZ_SAIDA/preproc/v1/`, fora do git, cerca de 5 GiB. As janelas são aplicadas na hora do
   treino, não no cache.
4. **Janelas de visualização,** convertidas em canais de entrada para as redes:

| Janela | Centro / largura (HU) | Faixa | Quem usa |
|---|---|---|---|
| Parênquima | 40 / 80 | 0 a 80 HU | U-Net e ResNets |
| Ampla | 80 / 200 | −20 a 180 HU | U-Net e ResNets |
| *Stroke window* (Lev et al., 1999) | 32 / 8 | 28 a 36 HU | só as ResNets |

O nnU-Net não usa essas janelas: recebe o HU cru e aplica a normalização própria dele. Detalhes
em [04-experimentos/README.md](../04-experimentos/README.md).

## Splits

As duas versões são 70/15/15, estratificadas por **classe × tercil de área da lesão**, com
semente 42. A estratificação por área evita que, por azar, o teste fique só com lesões muito
pequenas ou muito grandes. `Normal` é um estrato único. **Nenhum split é sobrescrito:** o v1 fica
em `splits/` e o v2 em `splits/v2/`.

### Split v1, por imagem (congelado em `6c8aa4b`, 2026-11-12)

| Classe | Treino | Validação | Teste | Total |
|---|---:|---:|---:|---:|
| Normal | 3.098 | 664 | 664 | 4.426 |
| Ischemia | 791 | 171 | 168 | 1.130 |
| Bleeding | 750 | 162 | 162 | 1.074 |
| **Total** | **4.639** | **997** | **994** | **6.630** |

**Problema encontrado (dezembro de 2026):** sem `PatientID`, o v1 sorteou cada imagem
separadamente. Assim, fatias vizinhas do mesmo exame caíram no treino e no teste ao mesmo tempo.
193 das 994 imagens de teste têm uma "gêmea" no treino, com correlação de pixels r ≥ 0,95. Um
classificador que só copia o rótulo da imagem de treino mais parecida acerta 93% do teste. Os
números do v1 estão corretos, mas são otimistas. Eles continuam como análise secundária.

### Split v2, por pseudo-paciente (congelado em `dea9620`, 2026-12-03): o principal

**Como os pseudo-pacientes são montados** (`04-experimentos/preprocessamento/pseudo_pacientes.py`):

1. Duas imagens só podem ser do mesmo paciente se tiverem a mesma **assinatura de aquisição**:
   linhas, colunas, `PixelSpacing`, `SliceThickness` e `RescaleIntercept`. São 328 assinaturas
   distintas.
2. Dentro da mesma assinatura, cada imagem vira um vetor de 4.096 posições: janela 40/80, média em
   blocos 8×8 e normalização. Duas imagens se ligam quando a **correlação de Pearson r ≥ 0,90**.
3. Um pseudo-paciente é cada grupo de imagens ligadas entre si, direta ou indiretamente
   (componente conexo do grafo). O grafo tem 3.852 ligações.

**Como o limiar τ = 0,90 foi escolhido:** por auditoria visual às cegas de 60 pares de imagens,
12 por faixa de r, só de treino e validação. Cada par foi julgado como "mesmo paciente", "não" ou
"não sei", com o r escondido. A semente, as regras e os arquivos foram registrados num commit antes
do julgamento. O critério de confiabilidade (gate D-71) passou com τ = 0,90, com duas ressalvas
registradas: uma condição passou no limite, e uma faixa intermediária saiu não monotônica.
Detalhes em `splits/v2/calibracao_tau.json` e `splits/v2/auditoria/LEIA-ME.md`.

**Resultado:**
- 4.293 pseudo-pacientes internos. 3.563 têm uma imagem só, e o maior tem 36.
- Cada grupo vai **inteiro** para um lado: 3.002 grupos no treino, 644 na validação e 647 no
  teste.
- O sorteio é guloso: os grupos maiores são posicionados primeiro, buscando o equilíbrio por
  estrato.

| Classe | Treino | Validação | Teste | Total |
|---|---:|---:|---:|---:|
| Normal | 2.993 | 640 | 641 | 4.274 |
| Ischemia | 761 | 165 | 165 | 1.091 |
| Bleeding | 664 | 142 | 142 | 948 |
| **Total** | **4.418** | **947** | **948** | **6.313** |

**Verificação de aceite** (`splits/v2/validacao_v2.txt`, 8 verificações, todas OK):
- nenhum par com r ≥ 0,90 entre o treino e a validação ou o teste;
- nenhum par com r ≥ 0,90 entre imagens internas e externas;
- os arquivos do v1 estão intactos.

O maior desvio da estratificação foi de −2,7 imagens (Ischemia no treino), aceito e declarado como
limitação.

**Custo declarado:** a exclusão por contato com o externo tirou 7,49% das lesões do pool, e 11,73%
das imagens `Bleeding`. Isso precisa constar no artigo da Trilha B.

## O que cada modelo usa

| Modelo | Treino (v1 → v2) | Validação, para quê | Teste |
|---|---|---|---|
| U-Net (segmentação de hemorragia) | todas as `Bleeding` (750 → 664) e o mesmo número de `Normal`, **sorteadas de novo a cada época**. `Ischemia` fica de fora | Dice nas `Bleeding` escolhe a época e o limiar; `Normal` mede falso positivo | 142 `Bleeding` (Dice, HD95, ASSD) e 641 `Normal` (falso positivo) |
| nnU-Net 2D (segmentação de hemorragia) | as mesmas `Bleeding` e um sorteio **fixo** do mesmo número de `Normal` (1.500 → 1.328 casos) | validação inteira (947), com máscara zerada fora das `Bleeding` | igual à U-Net |
| ResNet-50 binária (AVC × normal) | treino inteiro (4.639 → 4.418) | AUC escolhe a época; limiar de Youden | teste inteiro e **o externo (200)** |
| ResNet-50 ternária (normal / isquêmico / hemorrágico) | treino inteiro | AUC macro escolhe a época; decisão por argmax | teste inteiro |
| ResNet-50 subtipo (isquêmico × hemorrágico) | só as positivas, `Ischemia` + `Bleeding` (1.541 → 1.425) | AUC escolhe a época; limiar de Youden | positivas do teste |

- **A segmentação é só de hemorragia.** A isquemia entra apenas na classificação e, mais tarde,
  nas análises exploratórias.
- **O externo é usado só na ResNet binária.** O `labels.csv` dele não diz o tipo de AVC, então
  não serve para a ternária nem para o subtipo. As 63 externas com máscara não são avaliadas na
  segmentação hoje.

## Regras do conjunto de teste

- O teste é **congelado** desde o split e lido **uma única vez** por modelo. Isso só acontece
  pelas CLIs de `04-experimentos/avaliacao/`. O código de treino recusa carregar `teste`.
- Um registro global de leituras (`$TCC_RAIZ_SAIDA/registro-leituras/`) recusa uma segunda leitura
  do mesmo teste pelo mesmo checkpoint. Também recusa avaliar um checkpoint num split diferente
  daquele em que ele foi treinado.
- Regerar o split v2 invalida qualquer resultado v2.

## Arquivos desta pasta

| Caminho | Conteúdo | No git? |
|---|---|:-:|
| `dataset/` | base bruta (DICOM, PNG, OVERLAY, MASKS) | não |
| `manifesto_integridade.csv` | sha256 e tamanho de cada um dos 16.324 arquivos da base | sim |
| `splits/split_interno.csv`, `split_externo.csv` | split v1: uma linha por imagem, com classe, lado, estrato, área e espaçamento | sim |
| `splits/exclusoes.csv`, `estratos.json` | exclusões e fronteiras dos tercis do v1 | sim |
| `splits/nnunet/splits_final.json` | fold único imposto ao nnU-Net v1 (Dataset501) | sim |
| `splits/v2/split_interno.csv`, `split_externo.csv`, `exclusoes.csv`, `estratos.json` | os mesmos arquivos para o v2 | sim |
| `splits/v2/pseudo_pacientes.csv` | pseudo-paciente, assinatura e lado de cada imagem | sim |
| `splits/v2/assinaturas.csv`, `arestas.csv` | o grafo de similaridade | sim |
| `splits/v2/calibracao_tau.json`, `auditoria/` | auditoria às cegas e escolha do τ | sim |
| `splits/v2/contaminacao_externa.json` | grupos internos excluídos pelo contato com o externo | sim |
| `splits/v2/validacao_v2.txt` | as 8 verificações de aceite do v2 | sim |
| `splits/v2/nnunet/splits_final.json` | fold único imposto ao nnU-Net v2 (Dataset502) | sim |

O cache em HU, os dados convertidos do nnU-Net e os checkpoints ficam em `$TCC_RAIZ_SAIDA`
(`C:\dev\uvv\tcc-runs`), fora do repositório. O ambiente está descrito em
[01-ambiente/AMBIENTE.md](../01-ambiente/AMBIENTE.md).
