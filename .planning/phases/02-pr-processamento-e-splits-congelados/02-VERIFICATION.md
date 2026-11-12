---
phase: 02-pr-processamento-e-splits-congelados
verified: 2026-11-12T00:00:00Z
status: passed
score: 5/5 must-haves verified
overrides_applied: 0
---

# Fase 2: Pré-processamento e splits congelados - Relatório de verificação

**Objetivo:** base deduplicada, em HU com as janelas do protocolo, máscaras derivadas, splits 70/15/15 (semente 42) em CSVs versionados, teste congelado.
**Re-verificação:** não (verificação inicial)

## Verdades observáveis

| # | Verdade (critério do ROADMAP) | Status | Evidência |
|---|---|---|---|
| 1 | DICOM -> HU via RescaleSlope/Intercept + janelas 40/80 e 80/200 | VERIFICADO | `treinamento/imagem.py` (`converter_para_hu`, `aplicar_janela`, `montar_canais`). Janelas só vêm do YAML (`unet-base.yaml`: parênquima 40/80, ampla 80/200). `test_imagem.py` testa piso/centro/teto: 0/0,5/1 em 0, 40 e 80 HU (parênquima) e -20, 80 e 180 HU (ampla). `test_base_real.py` testa as âncoras físicas (ar e parênquima) e a decodificação de todas as sintaxes de transferência. |
| 2 | Lista de exclusão por hash de PixelData versionada e aplicada antes do split | VERIFICADO | `02-dados/splits/exclusoes.csv` está versionado (27 linhas de dados, 20 exclusões totais). `test_dedup.py` inclui `test_hash_e_do_pixel_data_e_nao_do_arquivo` e `test_exclusoes_reais_cobrem_20_grupos_e_40_imagens`. O validador confirma que 0 exclusões totais continuam nos CSVs. `test_splits.py::test_exclusoes_aplicadas_antes_dos_tercis` cobre a ordem. |
| 3 | Máscaras OVERLAY−PNG para Ischemia/Bleeding, overlays atípicos tratados, resize consistente | VERIFICADO | `treinamento/mascaras.py` e `geometria.py`. `test_mascaras.py` cobre limiar 1..63, descarte do canal alfa, underflow em uint8 e overlay idêntico ao PNG. `test_geometria.py` cobre imagem e máscara com o mesmo shape nos 5 shapes reais, máscara só com 0/1, imagem 512 inalterada e preenchimento com HU mínimo / zero. `test_base_real.py::test_dice_referencia...` dá Dice 1,0 nas 63 anotadas (medido pelo orquestrador). |
| 4 | CSVs de split estratificados (seed 42) commitados + script que valida estratificação e ausência de duplicatas | VERIFICADO | `split_interno.csv` (6.630), `split_externo.csv` (200) e `estratos.json` estão em git. Rodei `validar_splits.py` e deu RESULTADO: 7/7 verificações OK. A verificação 2 usa `Counter(r["sha256_pixeldata"])` sobre a união dos dois CSVs, ou seja, por conteúdo e não por id: 6.830 hashes distintos, 0 repetidos. A verificação 3 dá desvio máximo de 0,60 imagem. |
| 5 | Carga de treino recusa o teste por construção | VERIFICADO | `treinamento/dados.py::carregar_split` valida `split in {"treino","validacao"}` e levanta ValueError. Assinatura `(caminho_csv, split)`, sem flag nem default. `grep` não achou `environ` no módulo. O teste AST `test_nenhum_modulo_de_treinamento_importa_avaliacao` percorre todos os `treinamento/*.py` (Import e ImportFrom) e proíbe `avaliacao`. `avaliacao/dados_avaliacao.py` fica em pacote separado. |

**Pontos de ceticismo:**
- (1) e (5): confirmados. `test_nao_existe_parametro_que_libere_o_teste` trava a assinatura.
- (2): confirmado. Duplicata por `sha256_pixeldata`, não tautológica.
- (3): `test_base_real.py::test_regeneracao_dos_splits_reais_e_byte_identica` roda `gerar_splits` sobre o índice real e o `afericao_hu.csv` real e compara bytes com os CSVs commitados. `test_validar_splits_na_base_real` também usa os CSVs reais. Os testes têm skip se o cache faltar, mas aqui rodaram: 184 passed, sem skips. Há ainda um teste de fixture com LF explícito, para valer fora do Windows.
- (4): janelas implementadas e testadas, ver verdade 1.

## Execução
- `pytest` completo: **184 passed** em 54,7 s.
- `validar_splits.py` nos CSVs reais: 7/7 OK, rc=0.
- `git status` limpo; nenhum TBD/FIXME/XXX no código de `04-experimentos` (a única ocorrência é `\uXXXX` em docstring).

## Cobertura de requisitos

| Req | Status | Evidência |
|---|---|---|
| PREP-01 | SATISFEITO | verdade 1 |
| PREP-02 | SATISFEITO | verdade 1 |
| PREP-03 | SATISFEITO | verdade 2 |
| PREP-04 | SATISFEITO | verdade 3 |
| PREP-05 | SATISFEITO | verdade 4, regeneração byte a byte no real |
| PREP-06 | SATISFEITO | verdade 5 |

Nenhum requisito órfão: PREP-01..06 são os únicos mapeados para a Fase 2.

## Avisos (não bloqueiam)
- **WARNING (documentação):** a tabela de rastreabilidade em `.planning/REQUIREMENTS.md` (linha 78) ainda diz `PREP-06 | Parcial (02-04: ... falta o carregador em 02-06)`. O carregador existe e é testado, então o texto está desatualizado. A linha de PREP-05 diz só "Complete", sem o plano. Basta atualizar ao fechar a fase.

## Itens humanos
Nenhum pendente. A decisão de não excluir as 12 candidatas `parenquima_fora` já foi tomada pela usuária e está registrada.

## Resumo
Objetivo atingido. Todos os 5 critérios do ROADMAP foram demonstrados por execução, não pelos SUMMARY. A fase pode avançar para a Fase 3.

_Verificador: Claude (gsd-verifier)_
