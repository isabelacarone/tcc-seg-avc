#!/usr/bin/env bash
# Guarda de pre-condicao do nnU-Net (Phase 4, D-05 e D-12).
#
# POR QUE ESTA GUARDA EXISTE
# --------------------------
# O nnU-Net nao recebe caminhos por argumento: ele le `nnUNet_raw`,
# `nnUNet_preprocessed` e `nnUNet_results` do AMBIENTE, e aborta ou — pior —
# escreve no lugar errado quando elas nao estao definidas. Como estado de shell
# nao persiste entre invocacoes (a mesma regra permanente que criou a
# `guarda_ambiente.sh`), toda invocacao de comando do nnU-Net precisa carregar
# esta guarda na MESMA invocacao de shell:
#
#     source 01-ambiente/guarda_nnunet.sh && uv run --group nnunet nnUNetv2_<comando> ...
#
# As tres raizes ficam sob `$TCC_RAIZ_SAIDA/nnunet/` (D-12): sao dezenas de GiB
# de NIfTI, blosc2 e checkpoints, que nao podem nascer dentro do repositorio
# nem dentro de pasta sincronizada.
#
# CONTRATO DE TERMINACAO
# ----------------------
# Identico ao da `guarda_ambiente.sh`, e pelo mesmo motivo: o corpo vive numa
# funcao, o encerramento usa `return` (nunca `exit`, que mataria o shell de
# quem fez `source`), nao ha `set -e` (vazaria para o shell chamador) e a falha
# e fechada — na duvida, nada e exportado.
#
# FALHA PROPAGADA, NAO ENGOLIDA
# -----------------------------
# Esta guarda faz `source` da guarda de base IRMA, resolvida pelo caminho deste
# arquivo e nunca pelo diretorio de trabalho. Se `TCC_RAIZ_SAIDA` nao resolver
# la, aqui tambem nada e exportado: exportar `nnUNet_raw` a partir de uma raiz
# que a guarda de base recusou seria contornar a D-12 por um caminho lateral.

_guarda_nnunet() {
    # IN-05: "na duvida, nada e exportado" passa a valer tambem para shells
    # em que a guarda ja rodou antes — sem isto, uma falha agora deixaria as
    # exportacoes da rodada anterior vivas e um comando seguinte as usaria.
    unset nnUNet_raw nnUNet_preprocessed nnUNet_results TCC_EXECUCAO_NNUNET nnUNet_n_proc_DA nnUNet_def_n_proc

    local aqui
    aqui="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1

    local guarda_base="$aqui/guarda_ambiente.sh"
    if [ ! -f "$guarda_base" ]; then
        echo "guarda_nnunet: guarda de base ausente; recebido $guarda_base" >&2
        return 1
    fi

    # shellcheck source=01-ambiente/guarda_ambiente.sh
    source "$guarda_base" || return 1

    if [ -z "$TCC_RAIZ_SAIDA" ]; then
        echo "guarda_nnunet: TCC_RAIZ_SAIDA vazia apos a guarda de base" >&2
        return 1
    fi

    local raiz_nnunet="$TCC_RAIZ_SAIDA/nnunet"

    export nnUNet_raw="$raiz_nnunet/raw"
    export nnUNet_preprocessed="$raiz_nnunet/preprocessed"
    export nnUNet_results="$raiz_nnunet/results"

    local diretorio
    for diretorio in "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"; do
        if ! mkdir -p "$diretorio"; then
            echo "guarda_nnunet: nao foi possivel criar $diretorio" >&2
            return 1
        fi
    done

    # Raiz da execucao de referencia desta fase. NOME FIXO, SEM CARIMBO DE
    # TEMPO, e isso e contrato: `test_artefatos_treino_nnunet.py` (plano 04-03)
    # acha a execucao real por esta variavel. Com um nome imprevisivel o teste
    # pularia sempre, e a suite ficaria verde por nao ter verificado nada.
    #
    # O diretorio NAO e criado aqui, de proposito: quem o cria e o plano 04-03,
    # e e a existencia dele que distingue "ainda nao treinou" de "treinou e os
    # testes pularam mesmo assim".
    export TCC_EXECUCAO_NNUNET="$raiz_nnunet/execucao-referencia"

    # ISTO NAO E AFINACAO, E GUARDA (P9/secao 8.2 da pesquisa da Phase 4).
    # `nnunetv2.utilities.default_n_proc_DA.get_allowed_n_proc_DA()` e uma
    # tabela de hostnames do DKFZ: qualquer maquina desconhecida — toda maquina
    # fora daquele cluster — cai no default de 12 workers `spawn`, cada um
    # recarregando o torch inteiro. Numa RTX 2060 com 6 GiB e um Windows sem
    # fork, isso sozinho trava a rodada. NAO "otimizar" este valor de volta.
    export nnUNet_n_proc_DA=4
    export nnUNet_def_n_proc=4

    echo "guarda_nnunet: nnUNet_raw=$nnUNet_raw"
    echo "guarda_nnunet: nnUNet_preprocessed=$nnUNet_preprocessed"
    echo "guarda_nnunet: nnUNet_results=$nnUNet_results"
    echo "guarda_nnunet: TCC_EXECUCAO_NNUNET=$TCC_EXECUCAO_NNUNET"
    echo "guarda_nnunet: nnUNet_n_proc_DA=$nnUNet_n_proc_DA"
    echo "guarda_nnunet: nnUNet_def_n_proc=$nnUNet_def_n_proc"
    return 0
}

_guarda_nnunet
