"""Análises descritivas da Fase 7 (EXP-01, EXP-02; D-96, D-97).

Parte descritiva e exploratória: usa apenas as imagens de treino e validação do
split v2. Nenhum módulo deste pacote lê o teste congelado nem o externo, e isso é
verificado por teste (`test_analises_guarda_teste.py`), não por convenção: a
leitura passa por `treinamento.dados.carregar_split`, que recusa o teste por
construção (D-97).

A leitura do teste v2 pela análise exploratória de desempenho mora em
`avaliacao/`, na mesma separação que já existe entre `avaliacao/` e
`treinamento/` (D-22). As definições de posição e as tabelas estão pré-registradas
em `DEFINICAO-POSICAO.md`, commitado antes de qualquer código (D-96).
"""
