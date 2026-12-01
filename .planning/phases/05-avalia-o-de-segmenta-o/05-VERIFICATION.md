---
phase: 05-avalia-o-de-segmenta-o
verified: 2026-12-01T00:00:00Z
status: passed
score: 4/4 critérios do ROADMAP verificados (17/17 verdades de must_haves dos três planos)
overrides_applied: 0
re_verification: nenhuma verificação anterior
gaps: []
deferred: []
human_verification: []
warnings_nao_bloqueantes:
  - id: WR-01
    resumo: "Trava de leitura única do teste só confere o índice (predicoes.csv / conversao_teste.csv), escrito por último"
  - id: WR-02
    resumo: "Máscara de referência carregada do cache não é conferida contra area_px do split nem quanto a ser binária"
  - id: IN-01
    resumo: "Convenção de HD95 atribuída ao 'nnU-Net' em resultados.json e no relatório, sem apoio verificável"
---

# Fase 5: Verificação de avaliação de segmentação

**Objetivo da fase:** Métricas do protocolo calculadas sobre o teste congelado para U-Net e nnU-Net, com ICs por bootstrap e relatório que declara as limitações.
**Verificado em:** 2026-12-01
**Status:** passed
**Re-verificação:** Não, verificação inicial

## Restrições honradas nesta verificação

O teste congelado já havia sido lido uma vez por modelo. Esta verificação **não** rodou inferência, `inferir_teste.py`, `converter_teste_nnunet.py`, `avaliar.py`, `nnUNetv2_predict` nem o exportador, e **não** leu imagem ou máscara do split de teste em `tcc-runs`. Foi estática (código, commits, `resultados.json|csv`, `RELATORIO-SEGMENTACAO.md`), mais testes unitários e a listagem de diretórios de predição (sem leitura de arquivo).

## Verdades observáveis

### Critérios de sucesso do ROADMAP (contrato)

| # | Verdade | Status | Evidência |
|---|---------|--------|-----------|
| 1 | Módulo de métricas calcula Dice por imagem positiva, FP em negativas, erro de área, HD95 e ASSD sobre pares máscara real/predita | VERIFICADO | `treinamento/metricas.py` (`dice_binario`, `componentes_do_dice`, `taxa_falso_positivo`, `erro_de_area_mm2`) e `avaliacao/distancias.py` (289 linhas: `hd95`, `assd`, `agregar_distancias`, EDT com `sampling` em mm). `avaliar.py` (819 linhas) consome as duas, sem segunda implementação. `resultados.json` traz as oito métricas por modelo, com valores reais. |
| 2 | ICs por bootstrap para todas as métricas principais | VERIFICADO | `avaliacao/bootstrap.py` (303 linhas): `ic_percentil`, `ic_percentil_pareado`, `ic_de_razao`, `ic_de_metrica`; 2000 réplicas, percentil, 95%, unidade = imagem, semente 42. Em `resultados.json`, todas as oito métricas de cada modelo (Dice médio, Dice agregado, FP, área predita nas negativas, erro de área com sinal e absoluto, HD95, ASSD) têm `ic` com `n_descartes = 0`. Há ainda oito diferenças pareadas (nnU-Net − U-Net) com IC. `resultados.csv` tem 28 linhas (2 × 10 + 8) mais cabeçalho. |
| 3 | Avaliação no teste congelado roda uma única vez por modelo, via script dedicado, com resultados em arquivo versionado | VERIFICADO (com ressalva WR-01) | Scripts dedicados em `avaliacao/` (`inferir_teste.py`, `converter_teste_nnunet.py`; `nnunet_trilha_b/` não contém literal `"teste"` nem lê o split). Trava `exigir_predicoes_ausentes` antes de `carregar_split_de_avaliacao`, sem opção `--forcar`, recusa de árvore suja (`exigir_arvore_limpa`), `test_segunda_execucao_e_barrada` e `test_nao_existe_forcar` verdes. Cada modelo tem um único diretório `predicoes/teste/`, cada um com 994 máscaras (contagem por `find`), zero `.npz`/`.pkl`/`*probab*` e sem diretório `probabilidade/`. `predicoes.json` de ambos: `probabilidade_gravada: false`, `n_imagens: 994`. `resultados.json`/`.csv` e o relatório estão no git (`1ae18b4`, não ignorados). `git status --porcelain` limpo. |
| 4 | Relatório consolidado compara U-Net vs. nnU-Net e declara explicitamente a ausência de IDs de pacientes | VERIFICADO | `RELATORIO-SEGMENTACAO.md` §3 (por modelo), §4 (comparação pareada), §5(c): "A base não tem `PatientID`, e o bootstrap por imagem subestima a largura do IC". Conferi **todos** os números das tabelas §3, §4 e a linha descritiva de Ischemia contra `resultados.json` programaticamente: coincidem (por exemplo, Dice 0,8313 / 0,8303; FP 0,0286 / 0,0196; HD95 7,92 N 159 / 8,14 N 158; erro de área pareado −25,63 [−38,20; −11,71]). A pesquisadora aprovou o checkpoint AVAL-05 do 05-03. |

### Verdades de must_haves dos planos

| Plano | Verdade | Status | Evidência |
|-------|---------|--------|-----------|
| 05-01 | 994 máscaras por modelo, chaveadas por `(grupo, id)` | VERIFICADO | 994 arquivos em cada `mascara/`; `avaliar.py` exige igualdade de conjuntos nos três lados e a área da máscara igual a `area_predita_px` do índice (`_carregar_modelo`). |
| 05-01 | Teste lido uma vez por modelo; segunda tentativa barrada por erro | VERIFICADO (WR-01) | Ver critério 3. A trava existe e é testada, mas só olha o índice (escrito por último). |
| 05-01 | Nenhum mapa de probabilidade do teste em disco | VERIFICADO | `find` por `*.npz`, `*.pkl`, `*probab*` nos dois diretórios de predição e em `fold_0/predicao_teste` não retornou nada; `predicao_teste/` contém só as 994 `.nii.gz` mais `dataset.json`, `plans.json` e `predict_from_raw_data_args.json`. `deve_gravar_probabilidade` exige `split == "validacao"`. |
| 05-01 | Proveniência por conjunto (commit, checkpoint, época, limiar, semente, device) | VERIFICADO | Bloco `predicoes.metadados` de cada modelo em `resultados.json` (U-Net: época 64, limiar 0,45, `cuda`, determinismo true; nnU-Net: época 250, argmax, `cuda:0`), com sha256 de `predicoes.csv` e `predicoes.json`. Ressalva: a semântica de `commit_git` difere entre os modelos (WR-06, não bloqueia). |
| 05-01 | Teste lido só com árvore limpa | VERIFICADO | `exigir_arvore_limpa` na CLI e no conversor, com `test_arvore_suja_e_recusada`. `arvore_suja_inferencia: false` no JSON da U-Net. |
| 05-01 | Conjunto `(grupo, id)` idêntico nos dois modelos e no split | VERIFICADO | Asserção em `parear_por_grupo_id`, exercida em `avaliar` (994 = 162 + 664 + 168 no JSON) e em `test_conjuntos_divergentes_levantam`. |
| 05-01 | Entrada do nnU-Net para o teste construída por `avaliacao/` | VERIFICADO | `converter_teste_nnunet.py` em `avaliacao/`. Os módulos de `nnunet_trilha_b/` só referenciam `split_interno.csv` pela configuração e pelo exportador parametrizado (que recusa `forcar` com `split=teste`). |
| 05-02 | HD95/ASSD com valores analíticos em mm | VERIFICADO | 13 testes em `test_distancias.py` verdes. |
| 05-02 | Convenção de agregação documentada e provada por bordas assimétricas | VERIFICADO | `CONVENCAO_HD95`/`CONVENCAO_ASSD` e a fixture `par_mascaras_bordas_assimetricas`. |
| 05-02 | Caso degenerado levanta `ValueError` | VERIFICADO | Testes de `distancias.py` verdes; `agregar_distancias` falha fechado. |
| 05-02 | N avaliado/excluído viaja com a distância | VERIFICADO | `ResultadoDistancia` carrega os N; `_entrada_distancia` os exige; `validar_esquema` os checa antes de gravar. No JSON, `hd95_mm` e `assd_mm` têm `n_avaliado`, `n_excluido`, `n_populacao`. |
| 05-02 | Diferença constante dá IC de largura zero | VERIFICADO | Teste de `test_bootstrap.py` verde. |
| 05-02 | Bootstrap pareado: um sorteio para os dois modelos, reprodutível | VERIFICADO | Um `default_rng(semente)` por chamada, com sorteio `(B, n)` compartilhado; testes verdes. |
| 05-03 | Dice, FP e erro de área dos dois modelos sobre as 994 imagens | VERIFICADO | `resultados.json` (`n_imagens: 994`). |
| 05-03 | Toda métrica com IC e comparação com IC pareado | VERIFICADO | Ver critério 2. |
| 05-03 | N efetivo junto de toda distância, em tabela e em texto | VERIFICADO | Relatório §3, §4 e §5(a). |
| 05-03 | Relatório declara ausência de PatientID e seu efeito na largura do IC | VERIFICADO | §5(c). |
| 05-03 | Nenhuma segunda implementação de métrica | VERIFICADO | `metricas.componentes_do_dice` é a fonte única; `dice_binario` e `dice_agregado` foram refatorados sobre ela, e `test_estimativa_agregada_bate_com_dice_agregado` e `test_dice_por_imagem_bate_com_dice_medio` seguram a igualdade. |

**Placar:** 4/4 critérios do ROADMAP; 17/17 verdades dos planos.

## Decisões do usuário honradas

- **D-68:** as 168 Ischemia entram só como linha descritiva (`descritivas_isquemia`); o denominador da AVAL-02 são as 664 Normal. Confere em `avaliar.py` (`separar_populacoes` por `classe`, nunca por `alvo_trilha_b`) e em `resultados.json`.
- **D-69:** ICs individuais de HD95/ASSD sobre o subconjunto de cada modelo (159 e 158); o pareado usa a interseção (158); o relatório declara os três N (§4).
- **D-70:** sem máscara de pad (`regiao_valida.mascara_aplicada: false`, 41 imagens: 5 Bleeding, 30 Normal, 6 Ischemia). Declarado no relatório §1.
- **Destino da exportação do nnU-Net** em `execucao-referencia` (desvio autorizado): `resultados.json` lê de `...\nnunet\execucao-referencia\predicoes\teste`.
- **Execução diurna de GPU curta** (autorizada): maior passo de 335 s, abaixo do limite de 1 h.

## Artefatos

| Artefato | Status | Detalhes |
|----------|--------|----------|
| `04-experimentos/avaliacao/distancias.py` | VERIFICADO | 289 linhas, importado por `avaliar.py`. |
| `04-experimentos/avaliacao/bootstrap.py` | VERIFICADO | 303 linhas, importado por `avaliar.py`. |
| `04-experimentos/avaliacao/avaliar.py` | VERIFICADO | 819 linhas, CLI com `principal`, grava JSON e CSV. |
| `04-experimentos/avaliacao/inferir_teste.py` | VERIFICADO | 316 linhas, sem `--forcar`, sem limiar, sem probabilidade. |
| `04-experimentos/avaliacao/converter_teste_nnunet.py` | VERIFICADO | 237 linhas. |
| `04-experimentos/nnunet_trilha_b/exportar_predicoes.py` | VERIFICADO | Parametrizado por split; recusa `forcar` com teste. |
| `04-experimentos/avaliacao/resultados/resultados.json` | VERIFICADO | Versionado, sem placeholder, valores reais. |
| `04-experimentos/avaliacao/resultados/resultados.csv` | VERIFICADO | 28 linhas de dados. |
| `04-experimentos/avaliacao/resultados/RELATORIO-SEGMENTACAO.md` | VERIFICADO | Números idênticos ao JSON. |

## Ligações-chave

| De | Para | Via | Status |
|----|------|-----|--------|
| `avaliar.py` | `metricas.py` | `dice_binario`, `componentes_do_dice`, `taxa_falso_positivo`, `erro_de_area_mm2` | LIGADO |
| `avaliar.py` | `distancias.py` | `agregar_distancias` | LIGADO |
| `avaliar.py` | `bootstrap.py` | `ic_percentil`, `ic_de_razao`, `ic_percentil_pareado`, `ic_de_metrica` | LIGADO |
| `avaliar.py` | `dados_avaliacao.py` | `carregar_split_de_avaliacao` | LIGADO |
| Relatório | `resultados.json` | números lidos do JSON e conferidos | LIGADO |

## Fluxo de dados (nível 4)

Os números do JSON saem de máscaras `.npy` reais (994 por modelo) e de referências do cache `preproc/v1`, não de valores fixos. Coerência externa: Dice médio de teste 0,8313 (U-Net) e 0,8303 (nnU-Net), contra 0,8487 e 0,836 na validação; FP da U-Net 0,0286 contra 0,0331 na validação. O orquestrador conferiu de forma independente FP e HD95. Os 4 excluídos de distância correspondem a predições vazias, que o relatório declara. Status: FLUINDO.

## Verificações comportamentais

| Comportamento | Comando | Resultado | Status |
|---------------|---------|-----------|--------|
| Testes dos módulos da fase | `source 01-ambiente/guarda_nnunet.sh && rtk bypass uv run pytest test_avaliar test_bootstrap test_distancias test_inferir_teste test_converter_teste_nnunet test_exportar_predicoes_nnunet test_metricas -q` | todos passam (sem falha); a suíte completa, rodada pelo orquestrador, deu exit 0 com ~507 passed / 1 skipped | PASSA |
| Sem probabilidade em disco | `find` por `*.npz`, `*.pkl`, `*probab*` nos diretórios de predição | vazio | PASSA |
| 994 máscaras por modelo | `find ... -type f \| wc -l` | 994 e 994 | PASSA |
| Árvore limpa | `git status --porcelain` | vazio | PASSA |

Sondas (`probe-*.sh`): nenhuma declarada nos planos. Etapa 7c não se aplica.

## Cobertura de requisitos

Os seis IDs dos frontmatters dos planos conferem com o `REQUIREMENTS.md`, e nenhum requisito mapeado à Fase 5 ficou sem plano (nenhum órfão).

| Requisito | Plano | Descrição | Status | Evidência |
|-----------|-------|-----------|--------|-----------|
| SEG-04b | 05-01 | Máscaras do teste congelado por entrada separada `avaliacao/` (D-22) | SATISFEITO | 994 + 994 máscaras, leitura única por modelo, sem probabilidade, pareamento provado. |
| AVAL-01 | 05-03 | Dice médio por imagem positiva por modelo | SATISFEITO | 162 Bleeding: 0,8313 e 0,8303, com IC. |
| AVAL-02 | 05-03 | FP em negativas e erro de área | SATISFEITO | 664 Normal: FP 0,0286 e 0,0196; erro de área com sinal e absoluto, com ICs. |
| AVAL-03 | 05-02 | HD95 e ASSD | SATISFEITO | `distancias.py` com convenção declarada; N 159/158 no JSON. |
| AVAL-04 | 05-02 | ICs por bootstrap para as métricas principais | SATISFEITO | `bootstrap.py` e ICs em todas as métricas, individuais e pareados. |
| AVAL-05 | 05-03 | Relatório declara a ausência de PatientID | SATISFEITO | Relatório §5(c), conferido pela pesquisadora. |

## Anti-padrões

`TBD`, `FIXME` e `XXX` não aparecem em nenhum arquivo modificado pela fase (portão de dívida: limpo). Nenhum `TODO`, `HACK` nem stub em `avaliacao/`. Nenhuma implementação vazia que alimente saída.

## Achados da revisão de código (05-REVIEW.md): 0 críticos, 8 warnings, 4 info

Nenhum altera um número publicado e nenhum bloqueia o objetivo. Os que merecem atenção antes de o artigo citar os números:

| ID | Risco | Decisão do verificador |
|----|-------|------------------------|
| WR-01 | A trava de leitura única só barra pelo índice, escrito por último. Uma interrupção no meio da leitura deixaria o teste parcialmente lido e a reexecução passaria. Confirmado no código (`inferir_teste.py`: `exigir_predicoes_ausentes` testa só `predicoes.csv`, gravado depois de `inferir()`). | NÃO bloqueia. Houve uma execução completa e contínua por modelo (994 máscaras e índice presentes, timestamps no 05-01-SUMMARY, árvore limpa), sem sinal de leitura parcial. Enfraquece o argumento de congelamento para o futuro. Corrigir com sentinela antes de qualquer reuso dessas CLIs (por exemplo, na Fase 6). |
| WR-02 | A referência carregada do cache não é conferida contra `area_px` nem quanto a ser binária. Não verificável sem ler as máscaras do teste (proibido). | NÃO bloqueia. Evidência indireta de sanidade: Dice e FP dentro da faixa da validação, e as populações são conferidas pelo `area_px` do CSV. Recomenda-se a conferência barata (soma da referência igual a `area_px`) como decisão da pesquisadora antes da Fase 7. Ela relê só máscaras, nunca imagens, mas ainda é leitura do split de teste, então exige autorização. |
| IN-01 | `CONVENCAO_HD95` e o relatório (§2) atribuem a convenção ao "nnU-Net", sem apoio. | NÃO bloqueia. Remover "nnU-Net" do relatório e da constante antes de o texto ir ao artigo. Alterar a constante muda o `resultados.json` e exigiria regerar (leitura só de máscaras congeladas). Uma correção só no relatório é editorial. |
| WR-03, WR-04, WR-05, WR-07, WR-08, IN-02..IN-04 | Guardas que falham aberto, conteção de caminho, lacunas de teste, CSV sem `n_pareado`/`n_avaliado_a/b`. | NÃO bloqueiam. O `n_pareado` e os N individuais estão no JSON e no relatório (§4). |
| WR-06 | Proveniência do nnU-Net (`tta_espelhamento`, `pos_processamento`, `commit_git`) por constante, e `commit_git` com sentido diferente entre os modelos. | NÃO bloqueia. O relatório descreve a execução real (comando registrado no 05-01-SUMMARY), mas o artefato versionado não observa isso. Registrar a linha de comando do `nnUNetv2_predict` antes de citar no artigo. |

## Verificação humana

Nenhum item pendente. O checkpoint humano da fase (AVAL-05, 05-03) já foi aprovado pela pesquisadora em 2026-12-01. Não há itens `<human-check>` deferidos nos PLANs.

## Resumo

O objetivo da fase foi atingido. As métricas do protocolo existem como código testado e como resultado versionado, calculado sobre as 994 imagens do teste congelado para os dois modelos. Cada métrica principal tem IC por bootstrap, com semente 42. A comparação pareada traz o N efetivo de HD95/ASSD em três formas (D-69). O relatório consolidado declara a ausência de PatientID e o efeito sobre a largura do IC. Os números do relatório coincidem com o JSON. A leitura do teste foi única por modelo, sem mapas de probabilidade em disco.

Os riscos residuais (WR-01, WR-02, IN-01, WR-06) são de robustez e de proveniência para o uso futuro no artigo, não gaps do objetivo desta fase.

---

_Verificado: 2026-12-01_
_Verificador: Claude (gsd-verifier)_
