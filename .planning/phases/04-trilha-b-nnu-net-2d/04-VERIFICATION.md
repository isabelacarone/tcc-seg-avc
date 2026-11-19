---
phase: 04-trilha-b-nnu-net-2d
verified: 2026-11-17T00:00:00Z
status: passed
reverified: 2026-11-19
score: 3/3 critérios do ROADMAP verificados (lacunas de 2026-11-17 fechadas pelos planos 04-04 a 04-09; ver 04-UAT.md)
previous_status: gaps_found
previous_score: 2/3
overrides_applied: 0
gaps:
  - truth: "Base convertida para o formato nnU-Net com script versionado e auditável (ROADMAP SC-1)"
    status: failed
    reason: "selecionar_casos aplica o filtro por classe (D-35) só ao treino; a validação entra inteira. As 171 imagens Ischemia (area_px > 0) da validação foram gravadas em labelsTr com a lesão isquêmica como label 1 (937.290 px, mediana ~26 HU contra ~52 HU das hemorragias). A conversão não é auditável como 'máscara de hemorragia', e a PROVENIENCIA.md afirma o contrário (CR-01)."
    artifacts:
      - path: "04-experimentos/nnunet_trilha_b/conversao.py"
        issue: "L172-177: de_validacao = registros_validacao sem filtro de classe; converter grava a máscara do cache como label de toda imagem"
      - path: "04-experimentos/configuracoes/nnunet/PROVENIENCIA.md"
        issue: "L71-75 afirma 'estatísticas vêm só de pixels de hemorragia'; falso para a rodada real"
      - path: ".planning/phases/04-trilha-b-nnu-net-2d/04-CONTEXT.md"
        issue: "D-58 (L166) repete a premissa 'SÓ de pixels de hemorragia'"
    missing:
      - "Em conversao.converter: se registro.classe != 'Bleeding', gravar label todo zero (coerente com D-35), em treino e validação"
      - "Teste novo: nenhum labelsTr de caso com classe != 'Bleeding' pode ter pixel 1 (unitário na fixture sintética + versão de artefato sobre a base real)"
      - "Reconverter a base real (exige --forcar com limpeza, ver WR-02)"
  - truth: "nnU-Net treina sobre os mesmos splits e produz predições comparáveis às da U-Net (objetivo da fase; ROADMAP SC-3 na parte 'comparáveis')"
    status: partial
    reason: "Split 1500/997 provado no log e as 997 predições existem no formato da U-Net (exportação e pareamento por (grupo,id) não são afetados). Porém o modelo treinado tem fingerprint/CTNormalization (clip [9, 88] HU, mean 47,5, std 20,06; D-58) estimado em parte sobre lesão isquêmica rotulada como hemorragia, e o Dice de sanidade 0,3925 do summary.json mede outra tarefa (171 isquêmicas com GT 'hemorragia'). A U-Net valida só em Bleeding + Normal (laco.py ~L408-423): assimetria não declarada. O modelo, a janela D-58 que vai para o artigo e a sanidade estão comprometidos."
    artifacts:
      - path: "04-experimentos/configuracoes/nnunet/dataset_fingerprint.json"
        issue: "Estatísticas contaminadas por pixels isquêmicos (p0,5 = 9 em vez de ~17 HU)"
      - path: "04-experimentos/configuracoes/nnunet/plans.json"
        issue: "Normalização derivada do fingerprint contaminado; patch/batch precisam ser reconfirmados após replanejar"
      - path: "C:/dev/uvv/tcc-runs/nnunet/results (fold_0, 250 épocas)"
        issue: "Modelo treinado sobre normalização e validação com rótulo errado; precisa ser retreinado"
    missing:
      - "Replanejar (nnUNetv2_plan_and_preprocess) após a reconversão, mantendo nnUNetPlans_6GB; confirmar patch_size/batch_size/profundidade inalterados (teto de 5,5 GB de VRAM) e, se mudarem, medir VRAM de novo (04-MEDICAO.md)"
      - "Retreinar 250 épocas, fold_0, com o splits_final.json 1500/997 inalterado"
      - "Reexportar as 997 predições (exportar_predicoes.py) e reexecutar os testes de artefato com --exigir-execucao"
      - "Atualizar plans.json, dataset_fingerprint.json e PROVENIENCIA.md versionados; corrigir o texto da D-58 e a justificativa da janela; reanotar o summary.json como sanidade com o novo Dice"
      - "Registrar no SUMMARY/MEDICAO a substituição da rodada contaminada (preservar a rodada antiga só como histórico, sem usá-la)"
  - truth: "Código de apoio robusto e auditável (avisos da revisão, a incorporar ao plano de fechamento onde barato)"
    status: partial
    reason: "Seis avisos de 04-REVIEW.md. Nenhum quebra sozinho um critério do ROADMAP, mas WR-02 é pré-requisito da reconversão e os demais endurecem a falha fechada (D-18) do exportador."
    artifacts:
      - path: "04-experimentos/nnunet_trilha_b/conversao.py"
        issue: "WR-01 (semente/CSV distintos entre conversao e splits), WR-02 (--forcar não limpa imagesTr/labelsTr), IN-06 (RNG global)"
      - path: "04-experimentos/nnunet_trilha_b/splits.py"
        issue: "WR-01: chama selecionar_casos sem semente/CSV da config"
      - path: "04-experimentos/nnunet_trilha_b/exportar_predicoes.py"
        issue: "WR-03 (época do checkpoint por ordenação lexicográfica e só o último log), WR-04 (rotula 'validacao' qualquer caso e não confere completude), WR-05 (checkpoint não verificado; semântica diferente da U-Net), IN-01, IN-02"
      - path: "04-experimentos/testes/test_exportar_predicoes_nnunet.py"
        issue: "WR-06: fixture com debug.json == log (250), não distingue os caminhos"
    missing:
      - "WR-02 (OBRIGATÓRIO, antes de reconverter): com --forcar, shutil.rmtree de imagesTr e labelsTr (molde de inferencia.exigir_predicoes_ausentes)"
      - "WR-01: derivar splits_final.json do conversao.csv gravado (fonte auditável) ou aceitar --config/--set e passar semente=config.semente"
      - "WR-04: exigir registro['split'] == split e conjunto exportado == case_ids com split 'validacao' no conversao.csv (falha fechada)"
      - "WR-03: extrair 'Epoch N' de todos os logs e usar max+1"
      - "WR-05: exigir (fold / NOME_CHECKPOINT).is_file() e gravar o caminho completo, simétrico à U-Net"
      - "WR-06: fixture com num_epochs diferente do log (ex.: 1000) + casos só-debug.json e dois logs de retomada"
      - "Opcionais baratos: IN-01 (torch_version do debug.json), IN-02 (probabilidade > 0.5 == máscara), IN-03, IN-04, IN-05"
---

> **Reverificação em 2026-11-19:** as lacunas abaixo (CR-01, comparabilidade, avisos da revisão) foram
> fechadas pelos planos 04-04 a 04-09: reconversão com label zero fora de Bleeding, replanejamento,
> retreino de 250 épocas pós-CR-01, reexportação das 997 predições e testes de artefato em modo estrito
> sem skips. A pesquisadora conferiu os três critérios do ROADMAP na UAT (`04-UAT.md`, 3/3). O texto
> abaixo é o registro histórico da verificação de 2026-11-17.


# Fase 4: Trilha B, nnU-Net 2D: Relatório de Verificação

**Objetivo da fase:** nnU-Net 2D (nnunetv2 oficial) treina sobre exatamente os mesmos splits versionados e produz predições comparáveis às da U-Net
**Verificado em:** 2026-11-17
**Status:** gaps_found
**Reverificação:** Não, verificação inicial

## Fatos aceitos do orquestrador (não rederivados)

- Suíte completa (`guarda_ambiente.sh && uv run pytest`): 0 falhas; 9 skips são os testes de artefato `--exigir-execucao`, que a execução do 04-03 rodou com zero skips.
- Checkpoint humano do 04-03 Task 4 aprovado pela pesquisadora em 2026-11-17 (commit c169dcd).
- CR-01 confirmado em disco pelo orquestrador (`Dataset501_AVCTC2D/labelsTr`: 171 Ischemia da validação com label 1).
- Decisão da pesquisadora (2026-11-17): corrigir a conversão (label todo zero para não-Bleeding, D-35), reconverter, replanejar, retreinar 250 épocas, reexportar e corrigir PROVENIENCIA.md e D-58.

## Verdades observáveis (critérios do ROADMAP)

| # | Verdade | Status | Evidência |
|---|---------|--------|-----------|
| 1 | Base convertida para o formato nnU-Net com script versionado e auditável | FALHOU (BLOCKER) | `conversao.py` L169-177: `de_validacao` sem filtro por classe. Script existe e é idempotente/versionado, mas o resultado grava lesão isquêmica como label 1 em 171 casos de validação; PROVENIENCIA.md L71-75 diz o oposto do que está em disco. Reconfirmado por leitura do código nesta verificação. |
| 2 | Splits do nnU-Net correspondem 1:1 aos CSVs versionados (sem re-split interno) | VERIFICADO | Logs de treino em `tcc-runs/nnunet/results` registram "This split has 1500 training and 997 validation cases" (3 execuções); `splits_final.json` com uma única entrada derivada do CSV; guarda D-22 (sem `imagesTs`, sem IDs de teste) coberta por testes. Ressalva WR-01: conversão e splits.py podem divergir se semente/CSV forem sobrescritos (risco latente, não ocorrido na rodada real). |
| 3 | Treino nnunetv2 completa em GPU local e predições de validação exportadas no mesmo formato da avaliação | PARCIAL | Treino de 250 épocas concluído na RTX 2060 e 997 predições exportadas com as 14 chaves da U-Net + extras (revisão confirmou máscara alinhada, Dice 0,847 nas 162 Bleeding, `prob > 0,5` reproduz a máscara em 997/997). Formato e pareamento: VERIFICADO. Mas o modelo exportado foi treinado com normalização contaminada (CR-01), então "comparáveis às da U-Net" não se sustenta até o retreino. |

**Pontuação:** 1 verificado, 1 parcial, 1 falhou, de 3 critérios.

## Artefatos obrigatórios

| Artefato | Esperado | Status | Detalhes |
|----------|----------|--------|----------|
| `01-ambiente/guarda_nnunet.sh` | guarda fail-closed | VERIFICADO | Existe e é usada; IN-05 (não limpa exportações anteriores) é menor |
| `04-experimentos/nnunet_trilha_b/conversao.py` | conversão idempotente | SUBSTANTIVO, COM DEFEITO | CR-01 e WR-02 |
| `04-experimentos/nnunet_trilha_b/splits.py` | `splits_final.json` do CSV | VERIFICADO com ressalva | WR-01 |
| `04-experimentos/nnunet_trilha_b/exportar_predicoes.py` | contrato da Phase 5 | VERIFICADO com ressalvas | WR-03, WR-04, WR-05 |
| `configuracoes/nnunet/plans.json`, `dataset_fingerprint.json` | citáveis (D-50, D-58) | OBSOLETOS | Derivam do dataset contaminado; refazer |
| `configuracoes/nnunet/PROVENIENCIA.md` | proveniência | TEXTO FALSO | Afirma "só pixels de hemorragia" |
| `04-MEDICAO.md` | VRAM/tempo medidos | VERIFICADO, a revalidar | Válido para o plano antigo; revalidar se patch/batch mudarem |
| Testes (`test_conversao/splits/exportar/artefatos_nnunet`) | provas dos critérios | SUBSTANTIVOS, COM LACUNA | Nenhum testa "label zero para não-Bleeding" (por isso CR-01 passou); WR-06 |

## Verificação de ligações-chave

| De | Para | Via | Status |
|----|------|-----|--------|
| conversao.py | treinamento/dados.py | `carregar_split` (guarda D-22) | LIGADO |
| conversao.py | treinamento/sementes.py | `fixar_sementes` | LIGADO (IN-06: reseta RNG global) |
| exportar_predicoes.py | treinamento/inferencia.py | `COLUNAS_PREDICOES`, layout | LIGADO |
| plans.json | nnUNetPlans_6GB.json | cópia versionada | LIGADO (a refazer) |
| teste de artefato | training_log | "1500 training and 997 validation" | LIGADO |

## Cobertura de requisitos

| Requisito | Plano | Descrição | Status | Evidência |
|-----------|-------|-----------|--------|-----------|
| SEG-03 | 04-01, 04-02, 04-03 (único ID declarado; presente no REQUIREMENTS.md L21 e na tabela L92; sem requisito órfão) | nnU-Net 2D via nnunetv2 sobre a base convertida, com os mesmos splits versionados | PARCIAL / NÃO FECHAR | Splits e framework atendidos; base convertida com rótulo incorreto e modelo treinado sobre ela. Manter SEG-03 aberto até o fechamento. |

## Anti-padrões

| Arquivo | Linha | Padrão | Severidade | Impacto |
|---------|-------|--------|------------|---------|
| conversao.py | 172-177 | validação sem filtro de classe | BLOCKER | CR-01 |
| PROVENIENCIA.md / 04-CONTEXT.md D-58 | 71-75 / 166 | afirmação factual falsa justificando a janela do artigo | BLOCKER | texto a corrigir |
| conversao.py | 197-207 | `--forcar` sem limpeza | WARNING | WR-02 |
| exportar_predicoes.py | 201-225, 386-451 | época/completude frágeis | WARNING | WR-03/04 |

TBD/FIXME/XXX nos arquivos do módulo: nenhum encontrado.

## Verificações comportamentais e sondas

Suíte completa aprovada (fato do orquestrador); execução dos testes de artefato com `--exigir-execucao` sem skips na rodada do 04-03. Não foram reexecutados aqui. Nenhum probe `probe-*.sh` declarado nesta fase. Estes testes passam sobre o dataset contaminado: eles provam o formato, não a correção do rótulo.

## Itens para verificação humana

Nenhum novo. O checkpoint humano do 04-03 já foi aprovado e será refeito (imagem `04-checkpoint-mascaras.png`) após a reconversão: conferir visualmente que as isquêmicas têm máscara vazia.

## Resumo das lacunas e ordem sugerida para `/gsd-plan-phase 4 --gaps`

Uma causa raiz (CR-01) derruba o critério 1 e a comparabilidade do critério 3. Ordem:

1. WR-02 (limpeza no `--forcar`) e a correção do label (zero para não-Bleeding) em `conversao.py`, com teste novo (unitário + artefato).
2. WR-01 (derivar `splits_final.json` do `conversao.csv`), pois a reconversão é a hora certa; IN-06 opcional (muda a amostra de Normal, aceitável porque há reconversão; se mudar, registrar).
3. Reconverter, replanejar, confirmar patch/batch sob `nnUNetPlans_6GB`; atualizar plans.json, fingerprint, PROVENIENCIA.md e D-58.
4. Retreinar 250 épocas (checkpoint de revisão com a pesquisadora antes de gastar a GPU, como no 04-02).
5. WR-03, WR-04, WR-05, WR-06 (+ IN-01, IN-02) no exportador e nos testes; reexportar 997 predições; reexecutar testes de artefato com `--exigir-execucao`.
6. Atualizar SEG-03 só após tudo isso.

---

_Verificado: 2026-11-17_
_Verificador: Claude (gsd-verifier)_
