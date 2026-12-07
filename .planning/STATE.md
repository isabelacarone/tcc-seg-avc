---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: executing
stopped_at: "06.1-16 concluído: teste v2 lido uma vez (8 leituras, tabelas em 03a3b72); 06.1-17 Task 1 feita (b603280), aguardando aprovação"
last_updated: "2026-12-07T20:55:25.881Z"
last_activity: 2026-12-07
progress:
  total_phases: 8
  completed_phases: 6
  total_plans: 54
  completed_plans: 47
  percent: 75
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-10)

**Core value:** Resultados de segmentação de hemorragia (Dice, HD95, ASSD, ICs por bootstrap) produzidos por um pipeline reprodutível com teste estritamente congelado
**Current focus:** Phase 06.1 — protocolo-v2-split-agrupado-por-pseudo-paciente

## Current Position

Phase: 06.1 (protocolo-v2-split-agrupado-por-pseudo-paciente) — EXECUTING
Plan: 17 of 18 — 06.1-16 CONCLUÍDO em 2026-12-07: teste v2 lido uma única vez (8 leituras, registro com 16 entradas, tabelas em `03a3b72`; U-Net Dice 0,785, nnU-Net 0,795; AUC binária 0,985); 06.1-17 Task 1 feita (`b603280`), aguardando a aprovação da pesquisadora (Task 2). 06.1-15 CONCLUÍDO em 2026-12-07 (`06.1-15-SUMMARY.md`): conferência independente dos cinco retreinos v2 aprovada (`06.1-RETREINO-V2.md`); U-Net v2 de 03/12 mantida (limiar 0,87), réplica de 06/12 só como evidência; tudo arquivado em D: com sha256; teste v2 não lido; próximo: 06.1-16, leitura única do teste v2. 06.1-14 CONCLUÍDO em 2026-12-06 (`06.1-14-SUMMARY.md`): os cinco retreinos v2 treinados e documentados (U-Net, três ResNets, nnU-Net 502 com Dice por imagem 0,8219 nas 142 hemorragias da validação v2; relatórios `06.1-RODADA-*`); container voicestudio parado nos dias de GPU; próximo: 06.1-15, conferência independente. Histórico do 06.1-14 — Task 3 EM PARTE (2026-12-03, 23:24): a pesquisadora aprovou rodar SÓ a U-Net v2 nesta noite, até 08:20. Disparo manual, não agendado: `tcc-runs/rodada-v2/rodada_v2_so_unet.sh` (fora do git; é a etapa `unet` de `rodada_v2.sh`, mesmo comando `execucao.py --config unet-base-v2.yaml --exigir-arvore-limpa`), commit 56bba6c, árvore limpa, saída em `tcc-runs/unet-base-v2-20261203-232414`, logs `rodada-v2/rodada-20261203-232403.log` e `unet-20261203-232403.log`. Terminou às 01:10 de 2026-12-04 com código 0: parada antecipada na época 41, melhor Dice de validação 0,8151 na época 26 (agregado 0,8737), 146,5 s/época, pico de VRAM no treino 3,76 GiB; limiar calibrado em 0,87 sobre 142 positivas de validação (v1: 0,45; curva plana, Dice médio 0,8143 em 0,45 e 0,8194 em 0,87). A tarefa de parada das 08:20 disparou sem nada para encerrar e foi removida. ResNets v2: a tarefa `TCC-RodadaV2-noite1` foi movida só no gatilho (Set-ScheduledTask, sem editar o .ps1) de 18:30 para 20:00 a pedido da pesquisadora e rodou em 2026-12-04 20:01:44 → 2026-12-05 02:33:56, commit f996c60, árvore limpa, as três com código 0 e parada antecipada (melhor AUC de validação v2: binária 0,9942 ép. 32, ternária 0,9905 ép. 25, subtipo 0,9938 ép. 26; limiares 0,10 / argmax / 0,30); relatório em `06.1-RODADA-RESNETS-V2-20261204.md` (fe07f80). nnU-Net 502: disparado em 2026-12-05 13:32:40 pela pesquisadora estar sem usar a máquina, com a opção nova `--fora-da-janela` do lançador (9390cad, testada), sem parada automática; ~10h (pior caso 11h21); se precisar da máquina, interromper no checkpoint mais próximo e retomar com `retomada --fora-da-janela`. Registro anterior do agendamento: ResNets v2 (binária → ternária → subtipo) agendadas em 2026-12-04 12:05 com aprovação da pesquisadora: `agendar_rodada_v2.ps1 -Data 2026-12-04 -APartirDe binaria` registrou `TCC-RodadaV2-noite1` (2026-12-04 18:30) e `TCC-RodadaV2-noite1-parar` (2026-12-05 08:00); a pesquisadora chega por volta das 23:00 e, se terminarem, decide sobre o nnU-Net 502 na madrugada. Faltam para fechar o 06.1-14: datas das ResNets (`agendar_rodada_v2.ps1 -Data <d> -APartirDe binaria`) e do nnU-Net 502, e o SUMMARY. Histórico anterior: PAUSADO na Task 3 em 2026-12-03 (Tasks 1 e 2 commitadas em f5b1a31, 09563b8, 9f96602: Dataset502 convertido, plano equivalente ao 501 salvo a janela de intensidade [16, 89] HU, lançadores fora do git; nada agendado, GPU não usada). A pesquisadora aprova as datas ao chegar em casa; retomar pela issue #11 (pausar Windows Update, conferir suspensão, SUMMARY antes das 18:30). (06.1-18 concluído em 2026-12-03, fora de ordem; 06.1-14, 06.1-15, 06.1-16 e 06.1-17 seguem pendentes: nnU-Net parametrizado para o Dataset502 por `--destino-versionado` em `splits.py`, `--dataset` no lançador noturno (padrão 501 travado, 502 em `rodada-noturna-502`) e `-Dataset` no agendador, e `exportar_predicoes.py` com `--config` obrigatório (D-92) gravando o split do treino em `predicoes.json`; nada do nnU-Net real tocado e nenhuma tarefa agendada; suíte 985 passed / 14 skipped; 06.1-13 concluído em 2026-12-03: `avaliar.py` e `avaliar_classificacao.py` aceitam `--pseudo-pacientes` e acrescentam o bloco `sensibilidade_por_pseudo_paciente` (IC que reamostra pseudo-pacientes estratificado pela classe do grupo, D-79) ao lado do IC por imagem, que não muda (D-67); sem o argumento a saída é a de antes; imagem sem pseudo-paciente é erro (T-06.1-48); leitor do CSV em `avaliacao/mapa_pseudo_pacientes.py`; suíte 958 passed / 14 skipped; próximo: 06.1-14; 06.1-12 concluído em 2026-12-03: quatro YAMLs v2 (`unet-base-v2`, `resnet50-binaria-v2`, `resnet50-ternaria-v2`, `resnet50-subtipo-v2`) que só diferem dos v1 em `nome_experimento`, `caminho_split_interno` e `caminho_exclusoes`, provado por teste (20 casos) e com os v1 intactos por sha256; o nnU-Net usa `unet-base-v2.yaml` via `--config`; suíte 927 passed / 14 skipped; próximo: 06.1-13; 06.1-11 concluído em 2026-12-03: split v2 gerado (4.293 pseudo-pacientes; treino 4.418 / validação 947 / teste 948, 307 com lesão), aceite D-75 sem falha, v1 intacto e CONGELADO em dea9620 (A PARTIR DESTE COMMIT O TESTE V2 ESTÁ CONGELADO — regerar o split invalida qualquer resultado v2); limitação aprovada: desvio por classe Ischemia/treino -2,70 imagens (meta <= 1); próximo: 06.1-12; 06.1-08 concluído em 2026-12-03: externo auditado contra o pool inteiro e D-85 aplicada sem escalada (84 pseudo-pacientes, 317 imagens e 165 lesões saem do pool, 7,49% das lesões; Bleeding perde 11,73% da própria classe, a declarar no artigo da Trilha B; External_Test segue com 200), `exclusoes.csv` v2 e `contaminacao_externa.json` (decisao_escalada = nao-aplicavel) versionados em `02-dados/splits/v2/`, v1 intacto, suíte 907 passed / 14 skipped; próximo: 06.1-11 (06.1-10 não executa, caminho B); 06.1-09 concluído em 2026-12-03: gerador do split v2 por pseudo-paciente (guloso qui-quadrado por tamanho decrescente, grupo inteiro de um lado, gate como pré-condição, v1 intocado) e validador de aceite D-75 independente do gerador (recálculo dos gêmeos dos pixels, zero r >= τ treino × val/teste e interno × externo, sha256 do v1), só código e testes sobre fixtures sintéticas, suíte 888 passed / 14 skipped; o split real é o 06.1-11; 06.1-08 (externo contra o pool inteiro) segue pendente e é independente do 09; 06.1-07 concluído em 2026-12-03: diagnóstico D-86 sem modelo, Dice das 162 positivas do teste v1 com e sem gêmeo no treino (r >= 0,95 e 0,98), U-Net e nnU-Net, reproduz 0,8313 e 0,8303; com gêmeo o Dice é 0,04 a 0,07 mais alto, análise secundária sem decidir nada do v2; próximo: 06.1-08. 06.1-06 concluído em 2026-12-03: julgamento às cegas dos 60 pares aplicado por código com as regras pré-registradas; gate D-71 passou, τ = 0,90 sem subir faixa (condição (a) 10/11 no limite; faixa [0,93; 0,95) não monotônica, ressalvas na aprovação), aprovado pela pesquisadora; `exigir-gate` sai 0 com 0.9: caminho B (06.1-10 não executa); próximo: 06.1-07. 06.1-05 concluído em 2026-12-02: ferramenta da auditoria visual às cegas (D-82) com as regras do gate (D-71), de τ (D-83) e do denominador sim+não (D-89) em código e testadas (89 testes); 60 pares reais montados (12 por faixa, semente 42, só treino/validação v1, nenhuma imagem repetida), com chave e PNGs fora do git em `tcc-runs/auditoria-cega-v2/`; pré-registro (semente, regras, sha256 das regras, da chave e dos PNGs) commitado em 91b5b8b antes de qualquer julgamento; o julgamento pela pesquisadora e a calibração são o 06.1-06. 06.1-04 concluído em 2026-12-02: as quatro CLIs que leem o teste/externo (`inferir_teste`, `converter_teste_nnunet`, `avaliar`, `avaliar_classificacao`) reservam a leitura no registro global antes de `carregar_split_de_avaliacao`, depois de recusar checkpoint de outro split (D-92); `--config` obrigatório e nenhum `CONFIGURACAO_PADRAO` em `avaliacao/`; `avaliar.py` não sobrescreve `resultados.json/.csv`; `converter_teste_nnunet` exige `--checkpoint`, confere o dataset contra o split (falha fechada) e recusa destino em qualquer `Dataset<NNN>_*`; o registro real em `tcc-runs` segue com as 8 reservas retroativas. 06.1-03 concluído em 2026-12-02: `grupos=` nas quatro funções do único `avaliacao/bootstrap.py` (D-79) — reamostra pseudo-pacientes com reposição, estratificado pela classe do grupo e validada como constante dentro dele; com `grupos=None` as 300 comparações contra o módulo anterior são idênticas bit a bit, e `ResultadoIC.n_grupos` é omitido do dicionário quando `None`; a ligação nas CLIs de avaliação é o 06.1-13. 06.1-02 concluído em 2026-12-02: registro global de leituras em `avaliacao/registro_leituras.py` — chave (sha256 do CSV, split, sha256 do checkpoint, etapa) por `O_CREAT|O_EXCL`, guarda D-92 e 8 reservas retroativas das leituras v1 semeadas em `tcc-runs/registro-leituras/`; a ligação nas quatro CLIs é o 06.1-04. 06.1-01 concluído em 2026-12-02: grafo de pseudo-pacientes versionado em `02-dados/splits/v2/` — 328 assinaturas, 3.852 arestas, 150 tocam o externo; 2.637 pares treino/val com a regra da D-84, não os 3.149 da pesquisa, que não exigiam mesma assinatura)
Phase 6 (branch feature/fase-06-..., já com a master da Phase 05 mergeada em 2026-12-01; o 05-02 que o 06-04 esperava está disponível): 06-01 concluido em 2026-11-18 (terceira janela D-65A WL 32/WW 8, variante A+B recusada, VRAM medida: bs 16 cabe); 06-02 concluido (infra de classificacao, smoke CPU verde); 06-03 concluido em 2026-11-30 (tres treinos de 18-19/11 conferidos de forma independente e aprovados: binaria AUC val 0,9932 ep 32, ternaria 0,9938 ep 29, subtipo 0,9979 ep 36; arvore suja so com o .docx, aceita); proximo: 06-04, que espera o 05-02 e a revisao do PLAN (pendencia de arvore limpa e precisao da calibracao)
Status: Ready to execute
        **Phase 05 CONCLUÍDA e verificada em 2026-12-01:** 4/4 critérios e 17/17
        verdades (`05-VERIFICATION.md`, status passed); revisão de código com 0
        críticos, 8 warnings e 4 infos, nenhum mudando número (`05-REVIEW.md`).
        Antes de citar no artigo: tirar "nnU-Net" da atribuição da convenção de
        HD95 (IN-01), registrar a linha de comando do `nnUNetv2_predict` (WR-06);
        antes de reusar as CLIs de teste: sentinela de leitura única (WR-01).
        A Phase 06 já tem trabalho em `feature/fase-06-trilha-a-classifica-o-resnet-50`.
        **05-03 concluído em 2026-12-01:** `avaliacao/avaliar.py` avaliou os dois
        modelos nas 994 do teste congelado uma vez (CPU, 19 s, semente 42, 2000
        reamostragens, árvore limpa). Dice médio por imagem (162 Bleeding):
        U-Net 0,8313 [0,8029; 0,8569], nnU-Net 0,8303 [0,7997; 0,8587]; FP
        (664 Normal) 0,0286 vs 0,0196; HD95 7,92 mm (N 159) vs 8,14 mm (N 158).
        Única diferença pareada com IC fora do zero: erro de área com sinal,
        −25,63 mm². Resultados em `04-experimentos/avaliacao/resultados/`
        (`resultados.json`, `resultados.csv`, `RELATORIO-SEGMENTACAO.md`).
        Conferência AVAL-05 aprovada pela pesquisadora. Suíte 507 passed / 1
        skipped. Detalhes em `05-03-SUMMARY.md`.
        **05-01 concluído em 2026-12-01:** teste congelado lido UMA vez por
        modelo, com árvore limpa. 994 máscaras para a U-Net
        (`unet-base-20261115-202130/predicoes/teste/`, época 64, limiar 0,45) e
        994 para o nnU-Net (`nnunet/execucao-referencia/predicoes/teste/`,
        checkpoint_final, época 250, argmax). Pareamento (grupo, id) idêntico
        e igual às 994 do split; nenhuma probabilidade de teste em disco.
        Arquivado em `D:\tcc-runs-arquivo\`. Suíte em 487 testes, 0 falhas.
        Detalhes e proveniência em `05-01-SUMMARY.md`. Para o 05-03, valem
        D-68, D-69 e D-70.
        **05-02 concluído em 2026-12-01:** `avaliacao/distancias.py` (HD95/ASSD,
        AVAL-03) e `avaliacao/bootstrap.py` (ICs, AVAL-04), suíte em 473 passed /
        14 skipped. **Região válida decidida (D-70):** nenhuma métrica mascara a
        faixa de pad; as 41 imagens do teste com região válida < 512 são declaradas.
        **O 04-02 mediu, e a usuária autorizou (`manter-250`).** Números na mão
        para o 04-03: plano `nnUNetPlans_6GB` (contrato — `-p` em todo comando,
        e `<trainer>__nnUNetPlans_6GB__2d` nos caminhos de `$nnUNet_results`),
        `patch_size [512, 512]`, `batch_size 8`; pico de VRAM do **treino**
        4.587 MiB e da **validação** 1.683 MiB contra o teto de 5.632 MiB;
        162,8 s/época → **≈ 11h21** para as 250 épocas. Operacionais já
        confirmados: `tcc-runs` fora do Defender, máquina sem uso e sem sono
        durante a rodada, 252 GiB livres em `C:`. **Ao fim do run, copiar os
        artefatos para `D:\tcc-runs-arquivo\`** — arquivamento no SSD externo
        é no fim, nunca ao vivo (D-12 intacta). Detalhes em `04-MEDICAO.md` e
        `04-02-SUMMARY.md`.
        **Phase 3 fechada em 2026-11-13.** Os 4 critérios do ROADMAP provados:
        treino fim a fim na RTX 2060 conferido pela pesquisadora (2 épocas,
        Dice de validação 0,5846, 750 positivas por época batendo com as 750
        `Bleeding` de treino, ~2,7 min/época → ~4h30 para as 100 épocas); laço
        com curvas, checkpoints fora do sync e parada antecipada; inferência
        determinística byte a byte em CPU e CUDA; e o smoke test de CPU
        (`test_smoke_cpu.py`), que roda o pipeline inteiro em 44 s sem GPU e
        sem a base, e **nunca pula**. Suíte em **308 testes**, 0 falhas.
        **Antes da rodada longa de 100 épocas, ler os pontos a observar no
        03-07-SUMMARY.md** — em especial: a margem de VRAM é de ~10% no pico da
        validação (4,96 GiB reservados contra os 6,00 GiB da placa), então a
        máquina não deve ser usada durante as ~4h30 de treino.
        Contexto anterior — Phase 3, planos 01 a 06: marcadores
        declarados sob `--strict-markers` e fixture `cache_sintetico` (8 pares
        64×64 no layout real `<raiz_saida>/preproc/<versao>`, composto pelo
        próprio `raiz_do_cache`), mais `flags_torch_restaurados`. Suíte em 189
        testes. Os planos 03-02 em diante já podem usar os três marcadores e o
        cache sintético sem depender do cache real de 5 GiB nem da GPU.
        Contexto anterior — Phase 02: o pré-processamento com reamostragem
        isotrópica (D-27) e derivação de máscara (D-25) implementados, com Dice
        1,0 contra as MASKS dos autores em 63 pares. O plano 02-04 fechou
        PREP-03: `02-dados/splits/exclusoes.csv` está commitado com 20
        duplicatas exatas (40 imagens) e 7 exclusões de Trilha B, geração
        idempotente byte a byte. `ConfiguracaoPreprocessamento` entrou no YAML
        versionado com espelho validado das constantes do protocolo, e a
        metade declarativa de PREP-06 está travada por teste. O plano 02-05
        materializou o cache (6.830 imagens, HU `int16` + máscara `uint8`,
        5,01 GiB em `tcc-runs/preproc/v1`) e aferiu a conversão HU na base
        inteira: 6.682 `ok`, 136 `indeterminado`, 12 com parênquima fora da
        tolerância e **zero** com o âncora de ar fora. No checkpoint a
        usuária decidiu **não excluir nenhuma** das 12 — `exclusoes.csv`
        segue com 27 linhas e zero `hu_implausivel`. O plano 02-06 **congelou
        a partição** (commit `6c8aa4b`, 2026-11-12, após conferência da
        usuária): `02-dados/splits/split_interno.csv` com 6.630 imagens
        (treino 4.639 / validação 997 / teste 994, das quais **330 com lesão
        anotada**), `split_externo.csv` com as 200 da External_Test intactas e
        `estratos.json` com as fronteiras dos tercis em mm². Maior desvio de
        proporção: 0,60 imagem. `validar_splits.py` passa nas 7 verificações,
        inclusive 6.830 `sha256_pixeldata` distintos na união dos dois CSVs. A
        guarda de D-22 está fechada: `treinamento/dados.py` não lê `teste`, e
        `avaliacao/dados_avaliacao.py` é o único ponto de entrada, com teste de
        AST contra o import inverso. Suíte em 184 testes.
        **A PARTIR DE `6c8aa4b` O TESTE ESTÁ CONGELADO** — regerar o split
        invalida comparações com qualquer resultado já produzido.
        Próximo passo: verificação da fase 3 (`/gsd-verify-work 3`) e PR da
        feature branch `feature/fase-03-trilha-b-u-net-de-referencia`.
Last activity: 2026-12-07

**Atenção na execução (Phase 2, histórico):** a fase teve 3 checkpoints humanos, todos antes de
fato irreversível — confirmação dos pacotes novos (02-01), decisão sobre candidatas a exclusão
por HU (02-05) e conferência da partição antes do congelamento (02-06).

**Phase 3:** 2 checkpoints humanos, ambos respondidos — formato das máscaras preditas (03-06,
aprovado com a probabilidade só na validação) e conferência da execução real na GPU (03-07,
aprovado após a medição dirigida do pico de VRAM).

Phase 01: COMPLETA e verificada (4/4 critérios, 58 testes, revisão de código aplicada)

Progress: [█████████░] 90%

## Performance Metrics

**Velocity:**

- Total plans completed: 19
- Average duration: -
- Total execution time: -

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| 03 | 7 | - | - |
| 05 | 3 | - | - |

**Recent Trend:**

- Last 5 plans: -
- Trend: -

*Updated after each plan completion*
| Phase 01 P01 | 30m | 4 tasks | 16 files |
| Phase 01 P02 | ~40 min | 4 tasks | 12 files |
| Phase 02 P01 | ~25 min | 3 tasks | 7 files |
| Phase 02 P02 | ~35 min | 3 tasks | 5 files |
| Phase 02 P05 | 75min | 2 tasks | 5 files |
| Phase 02 P06 | ~70min | 4 tasks | 12 files |
| Phase 03 P01 | ~25min | 3 tasks | 3 files |
| Phase 03 P02 | 20min | 2 tasks | 3 files |
| Phase 3 P3 | ~35min | 3 tasks | 2 files |
| Phase 03 P04 | ~30min | 3 tasks | 5 files |
| Phase 03 P05 | ~50min | 3 tasks | 5 files |
| Phase 3 P6 | ~65min | 3 tasks | 2 files |
| Phase 3 P7 | ~175min | 3 tasks | 3 files |
| Phase 04 P01 | ~55min | 3 tasks | 10 files |
| Phase 04 P02 | ~95min | 3 tasks | 6 files |
| Phase 04 P04 | ~15min | 3 tasks | 5 files |
| Phase 04 P05 | 25min | 2 tasks | 3 files |
| Phase 04 P06 | ~35min | 2 tasks | 5 files |
| Phase 04 P07 | 22min | 3 tasks | 9 files |
| Phase 05 P02 | ~70min | 2 tasks | 5 files |
| Phase 05 P01 | ~30min (Task 5) | 5 tasks | 7 files |
| Phase 05 P03 | 19 s de avaliação (Tasks 1-2 em 2026-12-01) | 3 tasks | 7 files |
| Phase 06.1 P01 | ~33min | 2 tasks | 5 files |
| Phase 06.1 P02 | ~20min | 2 tasks | 2 files |
| Phase 06.1 P03 | 25min | 2 tasks | 2 files |
| Phase 06.1 P04 | 38min | 2 tasks | 8 files |
| Phase 06.1 P05 | 27min | 3 tasks | 4 files |
| Phase 06.1 P07 | 45min | 2 tasks | 4 files |
| Phase 06.1 P09 | 2h | 2 tasks | 4 files |
| Phase 06.1 P08 | 60min | 3 tasks | 4 files |
| Phase 06.1 P11 | ~1h | 3 tasks | 5 files |
| Phase 06.1 P12 | 40min | 1 tasks | 5 files |
| Phase 06.1 P13 | 75min | 2 tasks | 6 files |
| Phase 06.1 P18 | 60min | 3 tasks | 8 files |

## Accumulated Context

### Roadmap Evolution

- Phase 06.1 inserted after Phase 6: Protocolo v2 (split agrupado por pseudo-paciente). A auditoria independente do 06-04, feita em 2026-12-01, achou vazamento entre pacientes: 193/994 imagens do teste têm gêmeo r>=0,95 no treino, com 0 erros nelas; 33/200 imagens externas têm gêmeo no treino, e 3 pares do mesmo paciente foram confirmados visualmente. A pesquisadora decidiu pelo caminho B (re-split agrupado e retreino com os mesmos YAMLs). Gate: se o critério de pseudo-paciente não for confiável, cair para o caminho A (manter o split e declarar a sensibilidade). Não reler o teste v1; tau calibrado só em treino/val. (URGENT)

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Init: nnU-Net via framework oficial (nnunetv2), não implementação própria
- Init: treino em GPU local; smoke tests em CPU
- Init: estrutura horizontal — splits congelados (Phase 2) antes de qualquer treino
- [02-01] D-29 executado: `pylibjpeg` 2.1.0, `pylibjpeg-libjpeg` 2.5.0 e `pylibjpeg-openjpeg` 2.6.0 pinados, com confirmação humana de legitimidade antes do install
- [02-01] Instalar apesar da **GPL v3.0** do `pylibjpeg-libjpeg` — decisão da usuária, informada da licença. Não obriga nada enquanto o código não é distribuído, mas o depósito público (CLAIM item 43, Phase 5) exige decisão antes de acontecer
- [02-05] Nenhuma das 12 candidatas a hu_implausivel e excluida — ancora de AR correto nas 12, sem concentracao em combinacao de (Intercept, BitsStored, PixelRepresentation), e o corte em 10 HU corta uma cauda continua; registrado como aprovada=nao
- [02-06] Particao congelada em 2026-11-12 (commit 6c8aa4b): 6.630 internas (treino 4.639 / validacao 997 / teste 994, 330 com lesao no teste) + 200 externas, 7 estratos, semente 42 em default_rng isolado. Regerar o split invalida comparacoes com qualquer resultado ja produzido
- [02-06] O tercil da External_Test e descritivo e sai das fronteiras das duas classes com lesao juntas: ela nao tem subtipo, e usar as fronteiras de uma classe especifica afirmaria o que o labels.csv nao diz
- [03-01] A fixture cache_sintetico compoe o caminho do cache chamando materializar.raiz_do_cache, nunca montando preproc/<versao> a mao — se o layout mudar, a fixture muda junto em vez de divergir em silencio da CLI
- [03-01] O cache sintetico tem 3 Bleeding + 1 Ischemia com lesao e 4 Normal (nao 4/4): a linha Ischemia com alvo_trilha_b=true e o dado sem o qual o teste da armadilha da D-35 no 03-03 passaria vazio
- [Phase 3]: 03-02: limiar_parada renomeado para limiar_validacao — o nome antigo exigia aviso em caixa alta dizendo o que ele nao era
- [Phase 3]: 03-02: D-39 com p_rotacao e p_escala separadas; composicao segue numa unica matriz afim e uma unica interpolacao (D-27)
- [Phase 3]: 03-02 (D-47): caminho do split com fonte unica em preprocessamento.caminho_split_interno; garantia contra o teste passa a ser a guarda de carregar_split, verificada por teste
- [Phase 3]: 03-03: multiplo_de_lado injetado no ConjuntoSegmentacao em vez de importado de modelo — planos paralelos da onda 2; quem amarra os dois lados e o laco (03-05)
- [Phase 3]: A ConvTranspose2d do decoder leva aos canais do atalho, nao aos da entrada: e o que reproduz os 20,61 M parametros medidos
- [Phase 3]: Na calibracao de limiar as negativas entram como diagnostico, nunca no criterio: se pesassem, o otimo migraria para o extremo da grade
- [Phase 3]: Laco de treino: limiar de validacao por epoca vem do YAML (treino.limiar_validacao); o limiar de inferencia so existe apos a calibracao e os .pth gravam limiar=None ate la
- [Phase 3]: 03-06: mapa de probabilidade float32 gravado APENAS no split validacao, nunca no teste — decidido pela pesquisadora no checkpoint de 2026-11-13. A probabilidade da validacao permite curva ROC/PR sem reinferir; a do teste seria o artefato que facilita garimpar outro limiar meses depois. Garantia por construcao em deve_gravar_probabilidade, com teste de disco
- [Phase 3]: 03-06: fixar_determinismo mora em inferencia.py e nao em sementes.py — a D-42 quer determinismo estrito so na inferencia e a D-15 quer o oposto no treino; mover a funcao ligaria determinismo no treino
- [Phase 3]: 03-07: o pico de VRAM da RTX 2060 vem da VALIDACAO em fp32 (avaliar roda fora do autocast), nao do passo de treino — a dobra de precisao mais que anula a economia do no_grad. Treino 3,76 GiB alocados / 4,12 reservados; validacao 4,57 / 4,96 contra os 6,00 GiB da placa. Envolver a validacao em autocast dobraria a margem MAS mudaria o Dice por epoca, que escolhe o melhor.pth: e protocolo, nao otimizacao, e por isso nao foi feito
- [Phase 3]: 03-07: a divergencia 3,76 vs 1,92 GiB previstos e falha da ESTIMATIVA (nao modelava as ativacoes guardadas para o backward), nao do codigo — parametros travados por teste em 20,61 M e pico reproduzivel ao MiB. Nenhuma acao depende da resposta, entao nao virou investigacao
- [Phase 3]: 03-07: limiar calibrado pousou na borda da grade (0,95) com taxa de FP 1,0 apos 2 epocas. Grade da D-44 NAO foi mexida. Criterio de quando vira problema: se apos o treino completo o limiar continuar na borda E a FP perto de 1,0, a grade esta estreita demais — discussao de protocolo, nao ajuste silencioso
- [04-01] O splits_final.json e a conversao compartilham UMA selecionar_casos: duas copias da regra produziriam um split que discorda do conteudo de imagesTr
- [04-01] Com uv 0.12.23 as duas formas resolvem os console scripts do nnU-Net; a canonica e uv run --group nnunet, que nao depende do uv nao podar grupos nao-default
- [04-01] O pacote chama-se nnunet_trilha_b: com pythonpath=04-experimentos, um pacote nosso chamado nnunet sombrearia o do nnU-Net v1 na sessao inteira
- [04-02] Checkpoint respondido: manter-250. A rodada longa vai com nnUNetTrainer_250epochs (D-53) — pico de treino medido em 4.587 MiB contra o teto de 5.632 (18,6% de margem) e validacao em so 1.683 MiB; replanejar-vram dispensado. Reduzir o orcamento derrubaria a razao de 2,6x atualizacoes que o artigo usa
- [04-02] O nome do plano e contrato: nnUNetPlans_6GB se propaga para o -p de todo comando do 04-03 e para os caminhos de nnUNet_results. Nao existe nnUNetPlans.json default de 8 GB no disco, de proposito
- [04-02] Janela HU efetiva do nnU-Net: clipe em [9, 88] HU lido do dataset_fingerprint.json (D-58). Mais estreita que a de parenquima porque o extrator amostra SO pixels de hemorragia — as 750 Normal contribuem com zero. Citar sempre com essa ressalva
- [04-02] Runs arquivados no SSD externo D: (D:\tcc-runs-arquivo) DEPOIS que cada run terminar, nunca espelhados ao vivo: o treino segue escrevendo no NVMe interno (D-12 intacta). Espelhar 11h ao vivo num disco externo arriscaria perder o run numa desconexao. Acao do 04-03
- [04-04] IN-06 nao aplicado de proposito: manter fixar_sementes em selecionar_casos preserva as 750 Normal sorteadas; a reconversao do 04-07 muda SO o label dos nao-Bleeding e o splits_final.json versionado fica byte a byte igual
- [04-04] CR-01 corrigido zerando o label de classe != Bleeding, com a validacao inteira (pareamento 997:997 com a U-Net); test_artefatos_conversao_nnunet.py, rodado so leitura contra o dataset atual, falha citando 171 Ischemia
- [Phase 04]: 04-05: exportador nnU-Net recusa caso de treino e validacao incompleta antes de gravar qualquer arquivo; epoca = maior Epoch de todos os training_log; versao_torch do debug.json; checkpoint com caminho completo
- [Phase 04]: 04-06: janela de GPU 18:30-08:00 imposta pelo lancador `rodada_noturna_nnunet.sh` (codigo 3 fora dela; TCC_AGORA_HHMM so com --simular); agendamento one-shot TCC-nnUNet-rodada/parar por `agendar_rodada_nnunet.ps1`, sem StartWhenAvailable e sem sobrescrita; nenhuma tarefa registrada ate a aprovacao do 04-08
- [Phase 04]: 04-08: rodada de 250 epocas pos-CR-01 agendada para 2026-11-17 18:30 (parada 2026-11-18 08:00), commit de codigo 03576e1; aprovacao repassada pelo orquestrador como "feito"; estimativa corrigida: pior caso (162,8 s/epoca) termina ~05:51
- [Phase 04]: 04-07: janela HU efetiva do nnU-Net após o CR-01 é [15, 89] HU (mean 51,4657, std 18,6759), lida do fingerprint novo; a [9, 88] HU é inválida
- [Phase 04]: 04-07: plano nnUNetPlans_6GB refeito com --clean é igual ao de 61a246b exceto intensidades; a medição de VRAM do 04-MEDICAO segue válida, sem remedição
- [Phase 05]: 05-01: pausado na Task 5 (Tasks 1-3 commitadas, fc5f16c..46ac479 e 919f009); autorização da leitura única do teste e D-68/D-69 já confirmadas pela usuária. A inferência no teste roda na janela de GPU de hoje, 2026-12-01 18:30; o teste congelado ainda NÃO foi lido. A leitura é recusada com árvore suja
- [Phase 05]: 05-02: HD95 = percentil 95 (linear) do vetor concatenado e ASSD = média das duas médias (medpy/nnU-Net), escolhidas por comparabilidade com a literatura e provadas por um par de bordas 8 vs. 40 px em que as convenções concorrentes divergem (9,0035 vs. 9,2195; 3,4174 vs. 4,6957)
- [Phase 05]: 05-02: agregar_distancias devolve n_avaliado, n_excluido e indices_avaliados (D-65 estrutural, e o alinhamento por imagem que o pareado da D-66 exige); levanta quando nenhum caso é avaliável
- [Phase 05]: 05-02: bootstrap com default_rng(semente) próprio por chamada e semente gravada no ResultadoIC; o pareado é o IC de b − a com um único vetor de índices; ic_de_metrica é a forma genérica que a Phase 6 (06-04) consome, idêntica a ic_percentil com np.mean
- [Phase 05]: D-70 (usuária, 2026-12-01, antes de qualquer métrica de teste): a predição na faixa de pad NÃO é zerada em nenhuma métrica (Dice, FP, erro de área, HD95, ASSD). Mantém a avaliação de teste igual à validação, à seleção do melhor.pth e à calibração do limiar, que rodaram sem máscara; predição na borda é erro real do modelo. O relatório do 05-03 declara as 41 imagens do teste com região válida < 512. O comentário de treinamento/geometria.py ("para mascarar HD95/ASSD") descreve uma possibilidade que a D-70 não usa
- [Phase 05]: 05-01 concluído: teste congelado lido uma única vez por modelo em 2026-12-01, com git status --porcelain vazio antes de cada passo; 994 máscaras por modelo, pareamento (grupo, id) idêntico, nenhuma probabilidade de teste em disco
- [Phase 05]: D-68 (usuária): as 168 Ischemia do teste entram como terceira linha DESCRITIVA da tabela de FP; o denominador da AVAL-02 segue nas 664 Normal
- [Phase 05]: D-69 (usuária): ICs individuais de HD95/ASSD no subconjunto avaliável de CADA modelo; o relatório declara os três N (U-Net, nnU-Net, comum do pareado)
- [Phase 05]: regra de GPU refinada (usuária, 2026-12-01): só jobs de GPU acima de 1h (treino) ficam na janela 18:30-08:00; inferências curtas podem rodar de dia
- [Phase 05]: predições de teste do nnU-Net exportadas em $TCC_EXECUCAO_NNUNET (nnunet/execucao-referencia), mesma raiz da validação, por autorização da usuária
- [Phase 05]: 05-03: avaliação do teste congelado executada uma vez (CPU, 19 s, semente 42, 2000 reamostragens, árvore limpa); números em `avaliacao/resultados/resultados.json`, fonte única do relatório e do artigo
- [Phase 05]: 05-03: `metricas.componentes_do_dice` é a fonte única de 2|P∩R| e |P|+|R|; dice_binario e dice_agregado refatorados sobre ela sem mudar nenhum número
- [Phase 05]: 05-03: IC pareado do Dice agregado por `bootstrap.ic_de_metrica` sobre os índices das imagens (mesmo sorteio para os dois modelos), porque `ic_percentil_pareado` só serve a diferença de médias
- [Phase 05]: 05-03: conferência AVAL-05 aprovada pela pesquisadora (N efetivo junto de toda distância; "não é evidência de superioridade"; bootstrap por imagem subestima a largura do IC sem PatientID)
- [Phase 06]: Caminho B: split v2 agrupado por pseudo-paciente e retreino dos 5 modelos com os mesmos YAMLs (Phase 06.1); números v1 do 06-04 viram análise secundária — Auditoria do 06-04 achou vazamento entre pacientes no split por imagem (193/994 do teste com gêmeo no treino, 0 erros nelas; externo também contaminado)
- [Phase 06.1]: 06.1-01: piso 0,90 fixo no grafo de pseudo-pacientes; componentes() recusa tau < 0,90 e arestas_candidatas devolve r arredondado a 6 casas (mesmo valor do CSV), sem nenhum tau escolhido
- [Phase 06.1]: 06.1-01: o 3.149 da pesquisa (pares treino/val r>=0,90) NAO exige mesma assinatura; com a regra da D-84 sao 2.637 (3.852 arestas no pool inteiro, 150 tocam o externo); 512 pares treino/val ficam fora so por assinatura diferente, 5 deles com r>=0,95
- [Phase 06.1]: 06.1-02: chave do registro de leituras é de CONTEÚDO (sha256 do CSV lido e do .pth), não o rótulo v1/v2 nem o caminho; reabrir uma leitura é apagar o arquivo do registro à mão, sem opção de forçar; reserva vazia ou ilegível conta como reserva
- [Phase 06.1]: 06.1-02: 8 leituras v1 semeadas em tcc-runs/registro-leituras (origem retroativa, sem ler o teste); sha256 dos 3 melhor.pth das ResNets batem com checkpoint_sha256 do 06-04; a CLI do registro não importa treinamento.configuracao (traria torch)
- [Phase 06.1-03]: grupos= entra no unico bootstrap.py (D-79) com o caminho por imagem congelado: 300 comparacoes contra o modulo anterior identicas bit a bit com grupos=None; estratificar_por sem grupos recusado nas tres funcoes de media/razao (D-74 so vale para grupos)
- [Phase 06.1-03]: n_grupos no ResultadoIC e omitido de como_dicionario() quando None, para o resultados.json v1 e as saidas sem grupos manterem as mesmas chaves; n continua sendo o numero de imagens
- [Phase 06.1]: [06.1-04] A reserva no registro global e o ultimo passo antes da leitura do teste; recusas de pre-condicao (guarda D-92, destino ocupado, checkpoint ausente) nao a consomem
- [Phase 06.1]: [06.1-04] avaliar.py consulta as duas chaves (U-Net e nnU-Net) antes de reservar qualquer uma e recusa os dois lados vindos do mesmo checkpoint
- [Phase 06.1]: [06.1-04] converter_teste_nnunet le o conversao.csv do dataset como texto com falha fechada, porque o teste AST do modulo proibe csv/DictReader; nnunet_trilha_b/conversao.py nao foi tocado
- [Phase 06.1]: [06.1-05] preregistro.json (commit 91b5b8b) fixa semente 42, regras D-71/D-83/D-89 (sha256_regras 08255cec...) e o sha256 da chave (ba5f31c0...); chave e PNGs ficam fora do git em TCC_RAIZ_SAIDA/auditoria-cega-v2; 06.1-06 confere que 91b5b8b e ancestral da calibracao
- [Phase 06.1]: [06.1-05] sha256_das_regras cobre tambem LIMITE_R_SEPARACAO e SUBIDAS_MAXIMAS_DE_FAIXA; tau so e preenchido quando o gate passa (gate falhou -> tau null); faixa so com 'nao sei' tem fracao None e nao separa na condicao (b)
- [Phase 06.1-06]: Gate D-71 passou, τ = 0,90 (sem subir faixa), aprovado em 2026-12-03; caminho B (06.1-10 não executa). Ressalvas: condição (a) 10/11 no limite; faixa [0,93; 0,95) não monotônica — Regras pré-registradas aplicadas por código sobre o julgamento às cegas
- [Phase 06.1]: [06.1-07] Diagnóstico D-86 ignora arestas para a External_Test; com gêmeo no treino o Dice v1 sobe 0,04 a 0,07, sem ser efeito isolado (análise secundária)
- [Phase 06.1]: [06.1-09] Alvo do guloso em imagens reais (proporção x total); validador reprova decisao_escalada fora de nao-aplicavel/aplicar/nao-aplicar, e nao-aplicar vira LIMITACAO
- [Phase 06.1-08]: D-85 aplicada sem escalada: 84 pseudo-pacientes, 317 imagens e 165 lesoes saem do pool (7,49% das lesoes, abaixo de 10%); Bleeding perde 11,73% da propria classe (126/1.074), a declarar no artigo da Trilha B; External_Test segue com 200 imagens; decisao_escalada = nao-aplicavel
- [Phase 06.1-11]: split v2 congelado em dea9620 (teste v2 congelado; regerar invalida resultados v2); limitacao aprovada: desvio por classe Ischemia/treino -2,70 imagens (meta <= 1, tolerancia sintetica 2), Normal +1,20/-1,10
- [Phase 06.1]: [06.1-12] nnU-Net sem YAML proprio: usa unet-base-v2.yaml via --config; sha256 dos YAMLs v1 fixado sobre conteudo LF
- [Phase 06.1-13]: Leitor do pseudo_pacientes.csv em modulo so de stdlib (avaliacao/mapa_pseudo_pacientes.py); IC por pseudo-paciente so como bloco de sensibilidade (D-79), IC principal por imagem intacto (D-67)
- [Phase 06.1]: [06.1-18] Recusa de sobrescrever o splits_final v1 compara com a constante CAMINHO_VERSIONADO_V1; split v2 sem --destino-raw cai no raw do Dataset502; rodada 502 em rodada-noturna-502; exportar_predicoes exige --config (D-92)

### Pending Todos

Lista viva em `.planning/todos/pending/` (`/gsd-capture --list`); desde 2026-11-30 o STATE não é atualizado a cada captura.
A `grade-declarativa-preprocessamento.md` que ainda aparece lá já foi resolvida na branch `feature/guarda-declarativa-preprocessamento` e sai quando ela for mergeada.

### Blockers/Concerns

- [RESOLVIDO 2026-12-01 pela D-70: sem máscara em nenhuma métrica] **[05-02] região válida < 512 no teste.** Contagem nas colunas de geometria do CSV de split: **41 imagens do teste** (34 da validação, 173 do treino) têm `linhas_validas` ou `colunas_validas` < 512, contra o `[ASSUMED]` do 05-RESEARCH §5 (todas 512). A borda das distâncias já é a mesma com ou sem pad (`border_value=0`). Fica em aberto se a predição na faixa de pad é zerada antes de Dice, taxa de FP, HD95 e ASSD: é pós-processamento só na avaliação, logo decisão de protocolo da usuária. **Decidir antes de ver qualquer métrica de teste.** Os módulos do 05-02 não dependem da resposta; quem aplica a máscara, se houver, é o 05-03. Detalhes em `05-02-SUMMARY.md`.
- [04-09] Arquivamento da rodada pós-CR-01 em D: **concluído em 2026-11-18** (adiado mais cedo no mesmo dia por SSD ausente): `D:\tcc-runs-arquivo\nnunet-250epocas-fold0-pos-cr01\`, 2003 arquivos conferidos por md5, 0 divergências; `INVALIDADO-CR01.txt` da rodada antiga já existia (04-07). Tabela no 04-MEDICAO.
- [Init] Duplicatas exatas na base (20 grupos) — tratadas na Phase 2 (PREP-03) antes do split
- [Phase 2] **CONTAMINAÇÃO DA BASE PÚBLICA: `Bleeding/12002.dcm` é byte a byte idêntico a `External_Test/15325.dcm` no PixelData** (descoberto 2026-11-11 por hash SHA-256 dos 6.850 DICOMs). O conjunto "External_Test" do Brain Stroke CT Dataset v3 **não é totalmente independente** do pool de treino. Tratamento: a cópia sai do treino (D-23). **Precisa constar na seção de tratamento de dados/limitações do artigo** — é propriedade da base pública e provavelmente afeta outros trabalhos que usaram o mesmo dataset sem deduplicar.
- [02-02 — INVESTIGADO E RESOLVIDO pelo orquestrador] `Normal/DICOM/14113.dcm` foi inicialmente registrado como candidato a exclusão por HU implausível (moda do parênquima 3,0 HU). **Não é.** Medição: mediana de tecido 145 HU, p75 857 HU, e apenas **3,8%** dos pixels na faixa de parênquima contra ~20% de uma fatia típica — é fatia dominada por **osso** (base de crânio ou vértice). O ar está em −969 HU, dentro da faixa, logo a **conversão está correta**; o que não se aplica é a medida. **Não excluir**: descartá-la seria jogar fora dado válido por limitação da heurística, a armadilha que o veredito `indeterminado` (D-30, plano 02-05) existe para evitar. O teste de âncoras passou a usar critério de aplicabilidade (≥5% de parênquima) em vez de cota de divergência, e a exigência dentro dessa condição voltou a ser integral — commit `e34c13c`
- [Phase 2] **A External_Test não tem subtipo.** Seu `labels.csv` é `image_id,Stroke` com valor **binário** — 130 negativas e 70 positivas —, então não se sabe se uma positiva é isquêmica ou hemorrágica (verificado no disco em 2026-11-12). **Consequência para o artigo:** a validação externa pode reportar desempenho global, mas **não por subtipo**. Isso precisa estar declarado nas limitações, e nenhuma tabela de resultados externos pode ser quebrada por Ischemia/Bleeding.
- [RESOLVIDO 2026-11-12 no plano 02-01] ~~**15 DICOMs não decodificam no ambiente atual** (`JPEG Lossless Process 14 SV1`; 14 em Ischemia, 1 na External_Test). A base inteira é comprimida e os outros 6.835 só funcionam porque o Pillow serve de plugin J2K por acaso, sem declaração. Tratamento: D-29 acrescenta `pylibjpeg` + 2 plugins ao ambiente pinado, como primeira tarefa da Phase 2.~~ Executado: os 15 decodificam e o teste `-k sintaxe` verifica todos eles. Pillow e pylibjpeg provaram equivalência bit a bit em 100 imagens, então o cache dos próximos planos não depende do plugin instalado.
- [02-02] **Open Question 4 fechada:** os 15 DICOM de `(intercepto 0, BitsStored 12, PixelRepresentation 1)` — os JPEG-LS P14 — convertem pela fórmula simples, 15/15 dentro da tolerância (ar −1001..−975 HU, parênquima 27..33 HU). **Nenhuma das 7 combinações da base exige tratamento especial.** Evidência em `04-experimentos/preprocessamento/afericao_hu_jpegls_p14.txt`
- [02-04] **D-26 remedido: as exclusões por `mascara_vazia` são 7, não 12, e nenhuma está em `Bleeding`.** Sob a derivação `OVERLAY − PNG` de D-25, nenhuma imagem de `Bleeding` tem `area_px == 0` — as 5 "com área ≈ 0" da auditoria antiga eram as de **cor atípica**, invisíveis ao método que casava canal vermelho e recuperadas por D-25. As 7 remanescentes são da `External_Test` (`Stroke = 1` sem anotação). Impacto: a população dos tercis do plano 02-06 ganha 5 imagens de `Bleeding`, e a limitação do artigo declara 7
- [02-04] **Critério de máscara vazia fixado em `area_px == 0`, estrito.** Área minúscula tem alvo e permanece na Trilha B; assim a regra concorda por construção com o `area_mm2 > 0` que o plano 02-06 usa para os tercis. A fronteira fica visível no artefato: a menor lesão anotada da base é `Bleeding/12817`, com 56 px
- [02-04] **Espelho validado** em vez de segunda fonte de verdade: `limiar_diferenca`, `hu_minimo` e `hu_maximo` continuam sendo constante de módulo, o YAML as declara para serem citáveis (CLAIM item 25), e um teste exige igualdade
- [02-04] `deduplicar.py` **preserva** as linhas `hu_implausivel` numa reexecução e recusa motivo desconhecido — sobrescrever desfaria em silêncio a decisão que a usuária toma no checkpoint do plano 02-05
- [02-02] A lacuna **2 canais (D-28) vs. 3 canais esperados pelo ResNet-50 pré-treinado** foi deliberadamente NÃO resolvida: acrescentar uma terceira janela seria mudança de protocolo disfarçada de implementação. É pendência da **Phase 6**; registrada na docstring de `montar_canais`
- [Phase 2] `RescaleIntercept` tem 4 valores distintos, incluindo **−8192 em 393 imagens** do grupo Normal, e `RescaleType` mistura `US`/`HU`/`H`; `BitsStored` varia 12/13/16 e `PixelRepresentation` 0/1. Conversão HU errada corrompe janelamento, treino e métricas **sem quebrar nada**. Delegado à pesquisa da Phase 2, que deve propor validação (ar ≈ −1000 HU, água ≈ 0 HU) como teste pytest.
- [RESOLVIDO 2026-11-11] ~~Projeto em pasta OneDrive~~ — o projeto foi movido para `C:\tcc`, fora de qualquer pasta sincronizada. Base copiada com integridade verificada pelo manifesto (zero divergências nos 16.324 arquivos). A cópia antiga em `OneDrive\Desktop\tcc` foi deletada em 2026-11-11, conferida antes (base byte a byte idêntica, árvore limpa, nenhum commit exclusivo). Confirmado por registro que a única raiz de sync é `C:\Users\<usuária>\OneDrive`, logo as raízes de escrita estão fora dela — isso fecha o checkpoint humano da Task 5 do plano 01-01.
- [RESOLVIDO 2026-11-11] ~~Único backup off-machine é o git~~ — backup de três pernas: máquina, GitHub privado e SSD externo via `01-ambiente/backup-ssd.ps1` (verificado contra o manifesto). **Risco residual aceito:** as três cópias ficam no mesmo local físico, então incêndio/roubo não estão cobertos; o GitHub é a única perna fora de casa e não contém a base. Mitigação: a base é redownloadável do Kaggle e o manifesto versionado prova a identidade bit a bit. **Hábito necessário:** `git push` ao fim de cada sessão — commit não enviado é trabalho sem cópia fora da máquina.
- [Init] Sem PatientID nos DICOMs — split por imagem; limitação declarada em todo relatório
- [Phase 1] **GPU de treino: RTX 2060, 6144 MiB (verificado por `nvidia-smi`, driver 610.88, Turing sm_75).** 6 GB de VRAM é restrição dura para as Phases 3 e 4: U-Net 2D em 512×512 exige batch pequeno + AMP, e o nnU-Net autoconfigura a partir da VRAM disponível. O schema YAML da Phase 1 já deve prever `batch_size` e `usar_amp` para a Phase 3 não precisar alterar artefato versionado e citável.
- [Phase 1 — RESOLVIDO] O `.venv` nasceria dentro do repositório (~3,4 GB; a wheel do torch cu130 sozinha tem 1,99 GB). Resolvido por `UV_PROJECT_ENVIRONMENT` → `C:\tcc-venv\venv-tcc` mais a guarda `01-ambiente/guarda_ambiente.sh`, que falha fechado. **Regra permanente:** todo comando `uv` roda como `source 01-ambiente/guarda_ambiente.sh && uv ...` na MESMA invocação de shell — estado de shell não persiste entre chamadas.
- [Phase 1] **Par torch/torchvision é frágil:** só `cu130` oferece par completo para cp312/win (`torch==2.14.1` + `torchvision==0.29.1`). Pinar com `==`, não `>=` — um `uv lock` posterior subiria para 2.15 e quebraria o par. Revalidar a tabela de índices se a fase não for executada em ~2 semanas.
- [RESOLVIDO 2026-11-15/16] ~~BLOQUEIO 04-03: o conteudo de C:\dev\uvv\tcc-runs foi perdido (cache da Phase 2, dataset nnU-Net raw/preprocessed, rodada de 1 epoca do 04-02 e a execucao de referencia da U-Net unet-base-20261114-193853).~~ Reconstruido com autorizacao da usuaria: cache (6.830 imagens), dataset nnU-Net (2.497 casos) e **plans.json identico byte a byte ao versionado** — o 04-02 segue valido e nada no artigo muda. U-Net de referencia **retreinada**: Dice 0,8487 (epoca 64 de 79) contra os 0,8432 perdidos, limiar 0,45, FP 0,0331; sao duas amostras do mesmo procedimento, porque a D-15 mantem o treino nao deterministico. Nova execucao em `tcc-runs/unet-base-20261115-202130/`. **Toda referencia a `unet-base-20261114-193853` esta morta**, inclusive no 04-03-PLAN.md e no 04-CONTEXT.md. Detalhes em `04-RECUPERACAO.md`.
- **BLOQUEIO 04-03 (2026-11-16): a rodada de 250 epocas MORREU na epoca 184**, as 07:24, com `exit=1` e **sem traceback** — o processo nao levantou excecao, foi encerrado. Nao ha `checkpoint_final.pth` nem `validation/`, entao as tarefas 2 e 3 do plano estao paradas. Estado no disco: `checkpoint_latest.pth` da **epoca 150** (salvo de 50 em 50) e `checkpoint_best.pth` (EMA 0,4313). GPU ociosa (0 MiB) e 13,2 GiB de RAM livres depois do fato, ou seja, **sem evidencia de exaustao de recurso agora**. Unica pista temporal: eventos `AppModel-State` as 07:22, dois minutos antes — compativel com a maquina ter sido usada durante a rodada, que e exatamente o que o 04-02 pediu para nao acontecer. **Decisao da usuaria necessaria**: retomar com `nnUNetv2_train ... --c` (parte da epoca 150, ~4h para as 100 restantes mais a validacao) ou investigar a causa antes. O plano 04-03 ja prevê a retomada por `--c` e manda registrar queda e retomada como proveniencia; o que nao se pode e relancar em silencio.

- **LACUNA FASE 4 (2026-11-17): CR-01 da revisao de codigo, confirmado em disco.** A conversao filtra por classe so o treino; as 171 `Ischemia` da validacao foram para `labelsTr` com a lesao isquemica como rotulo 1 (937.290 px, mediana 26 HU contra 52 HU nas `Bleeding`). O fingerprint e a normalizacao do nnU-Net (clipe [9, 88] HU da D-58) foram calculados em parte sobre isquemia, e o `PROVENIENCIA.md` afirma o contrario. Pesos, predicoes exportadas e teste congelado nao foram afetados no treino, mas a normalizacao sim. **Decisao da usuaria: corrigir e retreinar** — label zerado para nao-`Bleeding` (coerente com a D-35), reconverter, replanejar, retreinar 250 epocas e reexportar. Plano de fechamento via `/gsd-plan-phase 4 --gaps` a partir de `04-VERIFICATION.md`.

- **JANELA DE GPU (usuaria, 2026-11-17): treino so das 18:30 as 08:00 do dia seguinte.** Vale para o retreino do fechamento da lacuna da Fase 4 e deve entrar no plano do `/gsd-plan-phase 4 --gaps` como restricao. Preparacao (fix, testes, reconversao, replanejamento) durante o dia; o disparo e uma tarefa unica do Agendador do Windows as 18:30, criada so apos a aprovacao do plano. A ~141 s/epoca as 250 epocas levam ~10h (fim ~04:30 com a validacao), dentro da janela. Se a rodada nao terminar ate 08:00, parar e retomar com `--c` na noite seguinte, registrando como proveniencia; nunca comecar antes das 18:30. Pausar o Windows Update na noite da rodada (a queda da epoca 208 coincidiu com ele).

## Quick Tasks Completed

| Date | Slug | What | Commit |
|------|------|------|--------|
| 2026-11-11 | backup-ssd | Backup verificado para SSD versionado em `01-ambiente/backup-ssd.ps1` + estratégia de três pernas e evidência do sync no `AMBIENTE.md` | `a377afb` |
| 2026-11-30 | calibracao-declara-precisao | Calibração da Trilha A grava split, AMP/device e as duas acurácias (JSON e `melhor.pth`) | `c45809f`, `6876dc6` |
| 2026-11-30 | arvore-limpa-na-avaliacao | 06-04 exige árvore limpa, precisão da calibração e acurácia com regra; 05-01 exige árvore limpa (branch `feature/plano-05-01-arvore-limpa`) | `c5eab80`, `bc8d8cf` |
| 2026-11-30 | guarda-declarativa-preprocessamento | `ConfiguracaoPreprocessamento` recusa override de `limiar_diferenca`/`hu_minimo`/`hu_maximo` (branch `feature/guarda-declarativa-preprocessamento`) | `ef48232`, `fbdf8be`, `6ab1985` |
| 2026-11-30 | custo-gsd-capture | `/gsd-capture` lê só o workflow do modo e não abre o STATE; patch durável no `sync-gsd.ps1` (configuração global, fora do git) | — |

## Deferred Items

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| Contaminação da base | `External_Test/15325` é idêntico no `PixelData` a `Bleeding/12002`: o conjunto externo da base pública não é totalmente independente (D-23) | Obrigatório na seção de limitações do artigo | 02-04 |
| Variabilidade inter-anotação | 5 imagens duplicadas anotadas duas vezes, Dice entre anotações de 0,8365 a 0,9749 — teto empírico do Dice alcançável (D-30) | Obrigatório na discussão do artigo | 02-04 |
| Licenciamento | GPL v3.0 do `pylibjpeg-libjpeg` precisa de decisão antes do depósito público do código (CLAIM item 43) | Pendente para a Phase 5 | 02-01 |

## Session Continuity

Last session: 2026-12-07T20:55:25.863Z
Stopped at: 06.1-16 concluído: teste v2 lido uma vez (8 leituras, tabelas em 03a3b72); 06.1-17 Task 1 feita (b603280), aguardando aprovação
Resume file: None
