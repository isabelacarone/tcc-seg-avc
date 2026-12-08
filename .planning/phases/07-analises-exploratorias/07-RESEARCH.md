# Fase 7: Análises Exploratórias - Pesquisa

**Pesquisado em:** 2026-12-05
**Domínio:** análise exploratória descritiva sobre máscaras de referência, split v2 e saídas das ResNets/U-Net/nnU-Net (CPU apenas)
**Confiança geral:** MEDIA (o texto do protocolo sobre EXP é curto; o desenho dos métodos é recomendação, não exigência)

Legenda de proveniência: `[VERIFICADO: arquivo]` = lido no repositório nesta sessão; `[PROTOCOLO: seção]` = lido no
docx `05-correcao-orientador/Artigo_AVC_Protocolo_Revisado_CBIS2026.docx`; `[SUPOSIÇÃO]` = raciocínio meu, sem checagem.

Não existe CONTEXT.md da Fase 7 (não houve discuss-phase). Logo não há "User Constraints" travadas; as restrições
abaixo vêm do pedido da pesquisadora e do CLAUDE.md.

## Restrições do projeto (CLAUDE.md e pedido)

- Português em código, comentários, commits e docs; Conventional Commits com escopo; um commit, uma preocupação.
- Docstrings citam a seção do protocolo; type hints e `from __future__ import annotations`; aspas duplas.
- Teste v2 congelado (`dea9620`), lido uma vez por modelo, só pelas CLIs de `avaliacao/` e só no 06.1-16.
- Semente 42; bootstrap 2.000 reamostragens; pinagem via `uv.lock`; sem formatter.
- GPU ocupada pelo nnU-Net 502: fase só CPU. Branch `feature/fase-07-...` (gitflow do repositório), `uv run pytest` antes de mergear.
- Resultados exploratórios com rótulo explícito "exploratório" (ROADMAP, critério 3).

## Resumo

EXP-01 e EXP-02 são, no texto do projeto, duas frases curtas: "análise exploratória de isquemia executada e documentada
conforme o protocolo" e "análise de posição da lesão executada e documentada" `[VERIFICADO: .planning/REQUIREMENTS.md:42-43]`.
O critério de sucesso é só: um arquivo versionado por análise, e integração ao relatório consolidado com o rótulo
"exploratório" `[VERIFICADO: ROADMAP.md Phase 7]`. O protocolo não fixa método nem métrica para nenhuma das duas. O que ele
diz de concreto está em quatro trechos `[PROTOCOLO]`: (a) seção 1/objetivos: "investigar desempenho por tamanho e posição
da lesão"; (b) hemisfério só se a orientação anatômica for confirmada, senão apenas posição na matriz da imagem
(esquerda/direita conforme a metade ocupada pela máscara; bilateral; central), "sem atribuir lado do paciente"; (c) 9.3: as
análises de isquemia são "descritivas ou exploratórias", com diferenças, intervalos e N, sem selecionar só resultados
favoráveis; (d) limitações: "as análises anatômicas dependerão da orientação documentada".

Fato central que molda tudo: **isquemia não tem segmentação treinada** (U-Net e nnU-Net só aprendem hemorragia;
`Ischemia` fica fora, inclusive da escolha de limiar) `[VERIFICADO: 04-experimentos/README.md, 02-dados/README.md]`. O
protocolo prevê segmentação isquêmica exploratória com a U-Net `[PROTOCOLO 8.2]`, mas o ROADMAP e o escopo atual a
excluem; isso é uma divergência a decidir (Pergunta Q1). A isquemia, portanto, só pode ser analisada por (1) a
classificação das ResNets (ternária e subtipo) e (2) as máscaras de referência derivadas (OVERLAY - PNG), que existem
para todas as 1.091 `Ischemia` do pool v2 `[VERIFICADO: 02-dados/README.md]`.

**Recomendação principal:** 07-02 (posição) deve ser feito primeiro como estatística **descritiva sobre as máscaras de
referência de treino+validação** (sem modelo, sem teste), e o cruzamento posição x desempenho (erro por região) só
depois da leitura do teste v2 (06.1-16), sobre as predições já gravadas por ela. 07-01 (isquemia) idem: descritivo
primeiro (treino+validação), desempenho por subtipo/tamanho só com as saídas do teste v2 da 06.1-16.

## Mapa de responsabilidade arquitetural

Projeto offline de pesquisa, sem tiers web; o equivalente:

| Capacidade | Dono primário | Secundário | Razão |
|---|---|---|---|
| Ler máscaras/área/espaçamento | `02-dados/splits/v2/*.csv` + cache `tcc-runs/preproc/v1` | — | já materializados; o cache de máscaras 512x512 uint8 existe para todas as imagens |
| Centroide, quadrante, mapas de frequência | novo módulo em `04-experimentos/analises/` (sugestão) | `avaliacao/` | cálculo puro NumPy/SciPy sobre máscaras; não toca teste |
| Desempenho por estrato (tamanho, posição) | `avaliacao/` (CLIs com guarda) | `analises/` | qualquer coisa que leia teste passa por `registro_leituras.py` |
| IC e comparação | `avaliacao/bootstrap.py` | — | `ic_de_metrica(..., grupos=pseudo_paciente, estratificar_por=classe_do_grupo)` |
| Documento versionado | `.planning/` ou `04-experimentos/analises/resultados/` | relatório consolidado | critério 1 e 2 do ROADMAP |

## Pergunta 1: o que EXP-01 e EXP-02 exigem e com que dados

| Item | Fato | Fonte |
|---|---|---|
| Base | Brain Stroke CT v3; pool v2 interno 6.313 (Normal 4.274, Ischemia 1.091, Bleeding 948); externo 200 | VERIFICADO 02-dados/README.md |
| Split v2 | 70/15/15 por pseudo-paciente, semente 42: Ischemia 761/165/165, Bleeding 664/142/142 | VERIFICADO |
| Colunas úteis em `split_interno.csv` (v2) | `id, grupo, classe, split, tercil, estrato, area_px, area_mm2, fracao_area, spacing_efetivo_*, pseudo_paciente, caminho_mascara` | VERIFICADO (cabeçalho lido) |
| Sem PatientID/StudyUID | pseudo-pacientes = componentes conexos (mesma assinatura DICOM e r >= 0,90); 4.293 grupos, 3.563 unitários, maior 36 | VERIFICADO |
| Máscaras de isquemia | derivadas (OVERLAY - PNG, limiar 32), validadas no externo (Dice 1,0 em 63) mas **só em imagens com as duas versões**; a validação cobre derivação, não a veracidade clínica da anotação | VERIFICADO + PROTOCOLO (ressalva de RM nos casos isquêmicos) |
| Lesão pequena | mediana 0,67% (Bleeding), 1,51% (Ischemia) da imagem | VERIFICADO |
| Externo | só binário (70+/130-), sem tipo de AVC: inútil para isquemia vs hemorragia e para posição por tipo; 63 externas têm máscara | VERIFICADO |
| Sobreposição de lesões | protocolo prevê imagens com as duas lesões; a base real só tem pasta única por classe e a máscara derivada não distingue tipos | PROTOCOLO + VERIFICADO (não há máscara tipada) |
| Orientação anatômica | **não documentada** na base: DICOM sem PatientID; não verifiquei `ImageOrientationPatient`/`PatientPosition` | PROTOCOLO exige confirmar; verificação ainda por fazer (ver Q3) |

Consequência: lateralidade anatômica não pode ser afirmada; usar sempre o vocabulário do protocolo (posição na matriz,
metade esquerda/direita da imagem, bilateral, central) `[PROTOCOLO]`.

## Pergunta 2: artefatos reutilizáveis sem reler o teste congelado

Registro de leituras: chave = (sha256 do CSV do split, `teste|externo`, sha256 do checkpoint, etapa); reserva atômica
`O_EXCL`; reabrir só apagando o arquivo à mão; `treino`/`validação` não passam pelo registro `[VERIFICADO: avaliacao/registro_leituras.py]`.
Existem 8 arquivos em `tcc-runs/registro-leituras/` hoje (contagem; conteúdo não lido) `[VERIFICADO: ls]`.

| Artefato | Local | Pode usar na Fase 7? |
|---|---|---|
| Split v2 (CSVs, pseudo-pacientes, áreas, tercis) | `02-dados/splits/v2/` | Sim, sempre. Atenção: o CSV também lista linhas `teste` com `area`, `mascara`; usar **só linhas `treino` e `validacao`** até o 06.1-16 terminar (filtrar `split` explicitamente) |
| Máscaras de referência (cache) | `tcc-runs/preproc/v1/mascara` | Treino/validação: sim. Teste: só depois do 06.1-16, e preferencialmente lidas pela mesma via de avaliação (SUPOSIÇÃO: a trava do registro vale para modelo x split; ler só a máscara de referência de teste talvez não seja "leitura" no sentido do registro, mas a regra de projeto é não tocar; perguntar, Q5) |
| Checkpoints v2 `melhor.pth` (U-Net, 3 ResNets) | `tcc-runs/*-v2-*` | Pode carregar em CPU para inferir **treino/validação** (sem registro). Não inferir teste |
| `calibracao_limiar.json`, `metricas.csv/jsonl` por época (U-Net, ResNets) | pasta de cada execução | Sim: curvas e métricas de validação já gravadas, zero custo |
| nnU-Net 502 | treinando agora na GPU | Não usar ainda; só depois do término e do 06.1-15 |
| Predições do teste v2 | serão gravadas no 06.1-16 em `tcc-runs` | **Não existem ainda e não devem ser lidas por esta pesquisa.** Fase 7 deve depender explicitamente do 06.1-16 para qualquer análise por modelo no teste |
| Tabelas v1 (`avaliacao/resultados/classificacao/*`, `RELATORIO-SEGMENTACAO.md`) | repositório | Só como contexto secundário (v1 é otimista, D-78); não basear conclusões nele |
| `resultados-v2/` e `classificacao-v2/` | serão criados no 06.1-16 | Fonte oficial de números v2; reuso total depois do 06.1-16 |

Ressalva estatística (SUPOSIÇÃO, a registrar): inferir a **validação** com o modelo que a usou para escolher época e
limiar dá números otimistas; serve a análise descritiva/diagnóstica de erros, não a estimativa de desempenho. O
desempenho por subtipo/tamanho reportável é o do teste v2 (via 06.1-16).

## Pergunta 3: opções de método (CPU)

### 07-02 Posição da lesão

| Opção | O que mede | Prós | Contras | Custo |
|---|---|---|---|---|
| A. Centroide (linha, coluna) e bounding box das máscaras de referência, em pixels e normalizado pela área válida (`linhas_validas`/`colunas_validas`) | distribuição espacial por classe | trivial, determinístico, alinhado ao protocolo ("matriz da imagem") | pad central em 512 com -1024 altera a origem se não normalizar; pose da cabeça varia (sem registro) | minutos |
| B. Categoria do protocolo: esquerda / direita / bilateral / central por metade da máscara | tabela por classe e split | é exatamente o que o protocolo descreve; sem inventar lateralidade | "central = restrita à coluna central" precisa de definição operacional (largura da faixa central); lesões que cruzam a linha média são ambíguas | minutos |
| C. Quadrantes ou grade 3x3 sobre a caixa válida | contagem por célula | simples, legível | grade arbitrária; sem registro anatômico; tamanho de célula escolhido pós-hoc é grau de liberdade | minutos |
| D. Mapa de frequência (soma de máscaras, suavizado) por classe | heatmap Bleeding vs Ischemia | visual forte para o artigo | cabeças não registradas (tamanho, rotação, ângulo da gantry) borram o mapa; ler com cautela | minutos (6.313 x 512x512 uint8 cabem em memória por classe) |
| E. Lobo/região por atlas (MNI) | região anatômica | clinicamente interpretável | exige registro 2D->3D inviável com fatias isoladas sem nível da fatia; **desaconselhado** | alto, inviável |
| F. Cruzar posição com desempenho (Dice/FN/FP por posição) | erro por região | responde "desempenho por posição" do protocolo | só com predições do teste v2 (depois do 06.1-16); N pequeno por célula (teste v2: 142 Bleeding) | baixo, após 06.1-16 |

Recomendado (SUPOSIÇÃO de desenho): A + B + D descritivos em treino+validação agora (sem teste), com a definição de
"central" e a normalização fixadas e registradas **antes** de olhar o resultado; F depois do 06.1-16 apenas para
Bleeding (única classe com segmentação) com poucos estratos (3 ou 4 categorias B, nunca grade fina). C só se a
pesquisadora quiser; E descartado.

Detalhes a fixar na definição (pré-registro): centro da imagem = centro da área válida (não da matriz 512); espelhamento
(a augmentação usa flip horizontal) não afeta a análise de máscara de referência, mas afeta a leitura de "lado" pelo
modelo; a distinção de lado deve ser declarada como "lado da imagem".

### 07-01 Isquemia

| Opção | O que mede | Prós | Contras | Custo |
|---|---|---|---|---|
| A. Caracterização descritiva da isquemia no pool: contagem, área (px, mm², fração), tercis, posição (reuso do 07-02), espaçamento/aparelho | perfil dos dados | sem modelo, sem teste, rápida | descreve a base, não o desempenho | minutos |
| B. Desempenho das ResNets ternária e subtipo para Ischemia: sensibilidade, especificidade, AUC one-vs-rest, matriz de confusão (já reportados no CLS-04 v2) por **tercil de área** e por **posição** | desempenho por tamanho/posição | atende ao protocolo "desempenho por tamanho e posição"; usa o `estrato` já gravado | só no teste v2 (06.1-16); N Ischemia teste = 165, por tercil ~55; ICs largos; resultados exploratórios | baixo, após 06.1-16 |
| C. Análise de erros: confusões Ischemia->Normal e Ischemia<->Bleeding, listando características (área pequena, aparelho, espessura) | por que falha | útil à discussão | olhar imagens de teste individualmente tende a virar ajuste pós-hoc; só descritiva e sem retreino | baixo, após 06.1-16 |
| D. Saliência (Grad-CAM) da ResNet em imagens isquêmicas, comparada à máscara de referência | "a rede olha para a lesão?" | fala de localização sem segmentação | requer GPU ou CPU lenta (ResNet-50 512px, viável em CPU, ~poucos s/img), propenso a leitura subjetiva; ResNet foi treinada sem supervisão espacial; escopo extra | médio; **sugiro fora do escopo** |
| E. Segmentação isquêmica exploratória (U-Net com máscaras de isquemia) | previsto em PROTOCOLO 8.2 | cumpre o protocolo textual | exige treino em GPU e retreino; CONTEXT 06.1 e README dizem que isquemia fica fora da segmentação; GPU ocupada; fora do ROADMAP | alto (GPU), fora da Fase 7 como definida |
| F. Dois-lesões: contar imagens com as duas lesões | tratamento exigido por PROTOCOLO | cumpre exigência de explicitar | a base não traz máscara tipada; verificação viável só pela cor do OVERLAY (SUPOSIÇÃO, não checado) | médio |

Recomendado: A (agora) + B + C descritiva (depois do 06.1-16). D e E ficam como extensão declarada.

## Pergunta 4: riscos

1. **Sem PatientID**: unidade independente = pseudo-paciente (aproximação). Estatística por imagem subestima a
   incerteza; usar `ic_de_metrica(..., grupos=pseudo_paciente, estratificar_por=classe_do_grupo)` e, como o v2 manda,
   reportar também por imagem como sensibilidade `[VERIFICADO: bootstrap.py docstring; README 04-experimentos]`.
   Estratos de tamanho/posição **dentro** de uma classe: o grupo carrega a classe mais grave (D-74), então um grupo pode
   misturar classes; a reamostragem por grupo dentro de classe continua válida, mas estratificar por posição/tercil exige
   conferir que `estratificar_por` seja constante no grupo (exigência da função): a posição é por imagem, não por grupo.
   Para estratos por imagem, não usar `estratificar_por`; usar `grupos` sem estratificação ou criar o estrato do grupo
   (SUPOSIÇÃO: precisa teste unitário).
2. **N pequeno por célula**: teste v2 tem 142 Bleeding e 165 Ischemia; dividido em 3-4 categorias o IC fica enorme.
   Reportar N por célula, ICs e nunca p-valores de "melhor posição"; é exploratório `[PROTOCOLO 9.3]`.
3. **Múltiplas comparações / pós-hoc**: fixar as definições (central, normalização, categorias) em documento antes de
   calcular; sem seleção de resultados favoráveis `[PROTOCOLO 9.3]`.
4. **Vazamento de teste**: qualquer ponto que carregue `split == teste` no código novo é violação. Filtro explícito por
   split e um teste unitário que falha se o módulo de análise ler linhas de teste antes do 06.1-16.
5. **Desbalanceamento**: Normal 4.274 vs Ischemia 1.091; usar sensibilidade/especificidade por classe, não acurácia.
6. **Orientação não confirmada**: sem lateralidade; mapas de frequência e centroide misturam inclinações de cabeça.
   Verificar `ImageOrientationPatient`/`PatientPosition` (leitura de DICOM, só metadados) antes de qualquer afirmação.
7. **Máscara derivada**: erro de derivação é nulo onde validado, mas "região anotada de isquemia" pode ser pouco visível
   na TC `[PROTOCOLO 5]`; nenhuma alegação clínica.
8. **Contaminação do externo**: o v2 removeu 7,49% das lesões do pool (Bleeding -11,73%); as distribuições de posição do
   pool v2 podem diferir do pool v1, mencionar `[VERIFICADO: 02-dados/README.md]`.
9. **Cache em `tcc-runs/preproc/v1` e `exclusoes`**: a Fase 7 deve usar a lista do v2 (6.313), não do v1.
10. **GPU**: tudo em CPU; se carregar checkpoints, `map_location="cpu"` e `torch.set_grad_enabled(False)`; não importar
    nada que inicialize CUDA.

## Não reinventar

| Problema | Não construir | Usar |
|---|---|---|
| IC bootstrap por pseudo-paciente | reamostragem própria | `avaliacao/bootstrap.py` (`ic_de_metrica`, `ic_percentil`) |
| Mapa imagem -> pseudo-paciente | parser próprio | `avaliacao/mapa_pseudo_pacientes.py` (`ler_pseudo_pacientes`, `unidades_das_imagens`) |
| Leitura de teste | nova trava | `registro_leituras.py` (chave por checkpoint x split) |
| Centroide, componentes | loops em Python | `scipy.ndimage` (center_of_mass, label) e NumPy `[VERIFICADO: scipy 1.18.1 pinado no uv.lock, README 04]` |
| Métricas de classificação | reimplementar | `treinamento/metricas_classificacao.py`, `avaliacao/avaliar_classificacao.py` |
| Tabelas de resultados | formato novo | molde de `resultados.csv/.json` e `TABELA.md` das fases 5 e 6 |

Nenhum pacote novo é necessário (NumPy, SciPy, scikit-learn, matplotlib se já no lock; **matplotlib não verificado** no
`uv.lock`: checar antes de planejar figuras) [SUPOSIÇÃO]. Auditoria de pacotes: nenhuma instalação proposta.

## Padrões e estrutura sugerida (SUPOSIÇÃO de desenho)

```
04-experimentos/analises/            # novo, nome em português
  posicao_lesao.py                   # funções puras: centroide, categoria, mapa; sem I/O de teste
  perfil_isquemia.py                 # descritivo do pool + (depois) cortes de desempenho
  executar_analises.py               # CLI com --splits treino,validacao (padrão), recusa teste sem flag registrada
  resultados/                        # CSV/JSON/MD versionados, sem predições
04-experimentos/testes/test_analises_*.py   # marcadores smoke/base
```

Fluxo: `split_interno.csv v2 (treino,val)` -> máscaras do cache -> funções puras -> tabelas por classe e estrato -> `.md`
com rótulo "EXPLORATÓRIO". Etapa 2 (após 06.1-16): predições do teste v2 -> mesmas funções por estrato -> IC por
pseudo-paciente -> mesmo documento, seção separada.

Exemplo de IC por pseudo-paciente (padrão existente):

```python
# Fonte: 04-experimentos/avaliacao/bootstrap.py (ic_de_metrica) e mapa_pseudo_pacientes.py
pp, classe_grupo = unidades_das_imagens(chaves, mapa)
ic = ic_de_metrica(unidades, metrica, grupos=pp, estratificar_por=classe_grupo)
```

## Armadilhas

- Ler `teste` por engano ao somar "todas as imagens com máscara de isquemia": filtrar por `split` primeiro.
- Misturar pools v1 e v2 (caminhos de `splits/` vs `splits/v2/`).
- Centroide em coordenadas da matriz 512 padded vs. área válida: o padding é simétrico (`linhas_validas`/`colunas_validas`).
- Tratar `pp` unitário como independente: continua aproximação.
- Reportar "esquerda/direita" como lado do paciente.
- Hemisfério "central": sem definição operacional, vira escolha pós-hoc.

## Registro de suposições

| # | Suposição | Seção | Risco se errada |
|---|---|---|---|
| A1 | Ler só a máscara de referência de teste talvez não conte como "leitura" no registro | Perguntas 2 e 4 | quebra da regra do teste congelado; por isso recomendo nunca fazer antes do 06.1-16 |
| A2 | Inferir validação não é restrito pelo registro (README: treino/validação "lidos à vontade") | Pergunta 2 | baixo: confirmado no docstring do registro |
| A3 | Verificar orientação anatômica via metadados DICOM é viável | Pergunta 1 | pode não existir tag útil; então só posição na matriz |
| A4 | matplotlib presente no ambiente | Estrutura | trivial |
| A5 | `estratificar_por` com grupos exige estrato constante no grupo; estratos de posição por imagem precisam de tratamento | Riscos | IC incorreto ou exceção |
| A6 | Distinguir imagens com as duas lesões pelo OVERLAY é possível | Isquemia F | pode ser inviável; então declarar como limitação |
| A7 | Recomendações de método (A+B+D etc.) | Pergunta 3 | escolha da pesquisadora |

## Validação (sem config nyquist lido; assumida habilitada)

| Req | Comportamento | Tipo | Comando sugerido |
|---|---|---|---|
| EXP-02 | centroide/categoria corretos em máscaras sintéticas | unit (smoke) | `uv run pytest 04-experimentos/testes/test_analises_posicao.py -x` |
| EXP-02 | análise recusa linhas de teste antes do 06.1-16 | unit | idem |
| EXP-01 | perfil de isquemia reproduzível (semente 42) | unit | `test_analises_isquemia.py` |
| EXP-01/02 | IC por pseudo-paciente igual ao do `bootstrap.py` | unit | `test_analises_ic.py` |

Wave 0: criar os três arquivos de teste e `analises/__init__.py`. Suíte existente: pytest 9.2.0 em
`04-experimentos/testes/`, marcadores `smoke`, `base`, `gpu` `[VERIFICADO: CLAUDE.md]`.

## Segurança

Sem rede, sem entrada de usuário, sem segredos. Única ressalva: não commitar predições, logits nem `.npy` (regra D-42
do 06.1-16); dados da base são gitignored.

## Disponibilidade de ambiente

Python 3.12/uv, NumPy, SciPy, scikit-learn, PyTorch (build CUDA, usar CPU) já no lock `[VERIFICADO: CLAUDE.md]`. Cache de
HU/máscaras em `C:\dev\uvv\tcc-runs\preproc\v1` presente `[VERIFICADO: ls]`. Mini PC por SSH existe para CPU, mas não
é necessário.

## Divisão recomendada em planos

Manter 07-01 e 07-02 (ROADMAP), com subetapas e uma dependência de leitura:

**Plano 07-02 (posição), onda 1, executável agora, sem teste:**
1. Verificar orientação anatômica (metadados DICOM, só leitura de cabeçalho) e documentar.
2. Pré-registrar definições (centro, "central", categorias, normalização) em arquivo versionado antes de calcular.
3. Módulo `posicao_lesao.py` + testes; tabelas descritivas Bleeding vs Ischemia em treino+validação; mapas de frequência.
4. Documento `EXPLORATÓRIO` versionado.

**Plano 07-01 (isquemia), onda 1:** perfil descritivo do pool (área, tercil, aparelho, posição) em treino+validação.
**Onda 2 (bloqueada pelo 06.1-16):** desempenho das ResNets ternária/subtipo por tercil e posição no teste v2, com IC
por pseudo-paciente, matriz de confusão, análise de erros descritiva; integração ao relatório consolidado (06.1-17),
com rótulo "exploratório". Se o 06.1-16 atrasar, a Fase 7 pode fechar a onda 1 e deixar a onda 2 como plano 07-03
(ou tarefa) condicionado. Sugestão: manter ROADMAP em 2 planos e registrar a dependência.

## Perguntas abertas para a pesquisadora (RESOLVED em 2026-12-06; ver 07-CONTEXT.md, D-93 a D-100)

**Decididas em 2026-12-06:**

- **1:** a segmentação isquêmica não entra na Fase 7. Ela fica para uma fase posterior, a ser feita depois que
  a trilha de hemorragia estiver concluída. Não é descartada: a Fase 7 a declara adiada.
- **2:** a Fase 7 espera a leitura única do teste v2 (06.1-16). O desempenho por estrato faz parte dela.
- **3:** a verificação da orientação nos cabeçalhos DICOM (`ImageOrientationPatient`/`PatientPosition`, só leitura) está autorizada.
  **Resultado (2026-12-06):** nenhum dos 6.850 DICOM traz `ImageOrientationPatient` nem `PatientPosition`
  (anonimização). A lateralidade anatômica não é confirmável; a análise fala só em "metade esquerda/direita da imagem".

- **4:** "central" é uma faixa de 20% da largura no meio da imagem, mais as categorias do protocolo (B). Sem grade 3x3.
- **5:** a posição é descrita com treino+validação. A posição no teste só entra depois do 06.1-16, pelas CLIs de avaliação.
- **6:** o Grad-CAM fica como trabalho futuro, junto com a isquemia.
- **7:** as imagens com as duas lesões são só contadas. Declara-se que não há como separá-las, porque a máscara não é tipada.
- **8:** o IC principal é por pseudo-paciente e o IC por imagem entra como análise de sensibilidade, igual ao v2.

1. **Segmentação isquêmica exploratória:** o protocolo (8.2) a prevê com a U-Net; o escopo atual a exclui. A Fase 7 a
   descarta explicitamente (declarar como extensão) ou entra um plano com GPU depois?
2. **Prazo da onda 2:** a Fase 7 espera o 06.1-16 ou fecha só com as análises descritivas e deixa o desempenho por
   estrato para depois?
3. **Orientação anatômica:** posso verificar `ImageOrientationPatient`/`PatientPosition` nos DICOM (só cabeçalho)? Se
   não for confirmável, aceita falar só em "metade esquerda/direita da imagem"?
4. **Definição de "central"** (largura da faixa central: 10%? 20%?) e categorias de posição; prefere B (protocolo) ou
   grade 3x3 além dela?
5. **Máscaras de teste:** para a análise de posição, aceita usar só treino+validação como amostra descritiva (6.313 x 70%+15%),
   ou também quer a posição no teste (somente após 06.1-16, pelas CLIs de avaliação)?
6. **Grad-CAM (D)** da ResNet para isquemia: entra ou fica como trabalho futuro?
7. **Imagens com as duas lesões:** contar e tratar (protocolo pede explicitar) ou declarar impossível por falta de máscara tipada?
8. **Estatística:** IC por pseudo-paciente como principal e por imagem como sensibilidade (igual ao v2), ou outra ordem?

## Fontes

Primárias (lidas): `.planning/ROADMAP.md` (Phase 7), `.planning/REQUIREMENTS.md`, `06.1-CONTEXT.md`, `06.1-RODADA-*.md`,
`06.1-16-PLAN.md`, `02-dados/README.md`, `04-experimentos/README.md`, `avaliacao/registro_leituras.py`,
`avaliacao/bootstrap.py`, `avaliacao/mapa_pseudo_pacientes.py`, cabeçalhos de `splits/v2/*.csv`, protocolo docx
(seções 1, 5, 8.2, 9.3, 10). Nada lido de teste v2, predições ou resultados de teste v2. Sem fontes externas (Context7/web)
usadas: não há biblioteca nova.

**Metadados:** confiança em stack ALTA, arquitetura MEDIA, armadilhas MEDIA. Válido por ~30 dias ou até o 06.1-16 mudar o estado dos artefatos.
