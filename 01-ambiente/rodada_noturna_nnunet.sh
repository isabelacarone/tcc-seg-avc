#!/usr/bin/env bash
# Lancador e parador da rodada noturna do nnU-Net (Phase 4, plano 04-06).
#
# USO
# ---
#     bash 01-ambiente/rodada_noturna_nnunet.sh {inicio|retomada|parar} [--simular] [--dataset <nome>] [--fora-da-janela]
#
# POR QUE ESTE SCRIPT EXISTE
# --------------------------
# Decisao da pesquisadora em 2026-11-17: o treino longo so pode ocupar a GPU
# das 18:30 as 08:00 do dia seguinte. A regra vive AQUI, no codigo que dispara
# o treino, e nao na disciplina de quem roda: fora da janela os modos `inicio`
# e `retomada` recusam com codigo 3, seja o disparo manual, seja uma tarefa do
# Agendador que atrasou. O modo `parar` (tarefa das 08:00) encerra a arvore de
# processos do treino se ele ainda estiver vivo e registra a parada no log.
#
# A rodada de 250 epocas leva ~10 h (141,7 s/epoca medidos no 04-03). Ela ja
# caiu uma vez na epoca 208 (16/11 23:10, junto com o Windows Update), e as
# retomadas com `--c` custaram 34 e 8 epocas refeitas: o checkpoint_latest.pth
# so e gravado a cada 50 epocas (save_every no debug.json).
#
# O COMANDO NAO SE EDITA
# ----------------------
# E o do 04-03, Tarefa 2, byte a byte:
#     nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz
# O 501 e o padrao. Para o protocolo v2 (Phase 06.1) o mesmo comando roda com
# `--dataset Dataset502_AVCTC2D`: o id de tres digitos do nome vira o primeiro
# argumento do nnUNetv2_train e a pasta da rodada passa a ser
# `rodada-noturna-502`, para que PID e logs do v2 nunca se misturem com os do v1:
#     nnUNetv2_train 502 2d 0 -tr nnUNetTrainer_250epochs -p nnUNetPlans_6GB --npz
# `-p nnUNetPlans_6GB` e o fold 0 sao contrato (F2/P2 da pesquisa): outro plano
# treina outra rede, e outro fold usa uma particao que nao e a congelada. A
# retomada so acrescenta `--c`. `test_rodada_noturna.py` trava esta string.
# Este script tambem nunca roda pos-processamento nem predicao (D-45).
#
# CODIGOS DE SAIDA
# ----------------
#   0 ok / simulado / nada a parar     4 estado de fold incoerente com o modo
#   1 uso invalido                      5 ja ha rodada em curso (PID vivo)
#   2 guarda ou uv falharam             6 TCC_AGORA_HHMM sem --simular
#   3 fora da janela de GPU             N codigo do proprio nnUNetv2_train
#
# CONTRATO DE TERMINACAO
# ----------------------
# Diferente das guardas, este script e EXECUTADO, nunca sourced: por isso pode
# usar `exit`. Continua sem `set -e`: cada falha e checada e explicada.
#
# HORA FALSA PARA TESTE
# ---------------------
# `TCC_AGORA_HHMM` substitui a hora do relogio SOMENTE junto de `--simular`.
# Definida sem `--simular`, o script sai com 6 antes de qualquer outra coisa:
# uma variavel de teste esquecida no ambiente nunca pode liberar uma rodada real.

uso() {
    echo "uso: rodada_noturna_nnunet.sh {inicio|retomada|parar} [--simular] [--dataset <nome>] [--fora-da-janela]" >&2
    exit 1
}

MODO="${1:-}"
SIMULAR=0
FORA_DA_JANELA=0
DATASET=Dataset501_AVCTC2D
case "$MODO" in
    inicio|retomada|parar) ;;
    *) uso ;;
esac
shift
# Opcoes em qualquer ordem; nada alem de --simular e --dataset <nome>.
while [ $# -gt 0 ]; do
    case "$1" in
        --simular) SIMULAR=1; shift ;;
        --dataset)
            [ $# -ge 2 ] || uso
            DATASET="$2"
            shift 2
            ;;
        --fora-da-janela) FORA_DA_JANELA=1; shift ;;
        *) uso ;;
    esac
done
# Um nome fora do formato nunca chega ao nnUNetv2_train (10 h de GPU).
if ! [[ "$DATASET" =~ ^Dataset[0-9]{3}_[A-Za-z0-9]+$ ]]; then
    echo "rodada_noturna: --dataset fora do formato Dataset<NNN>_<nome>; recebido '$DATASET'" >&2
    exit 1
fi
ID_DATASET="${DATASET:7:3}"

# 2. Hora falsa so com --simular — antes de tudo.
if [ -n "${TCC_AGORA_HHMM+definida}" ] && [ "$SIMULAR" -ne 1 ]; then
    echo "rodada_noturna: TCC_AGORA_HHMM só vale com --simular; recebido TCC_AGORA_HHMM=$TCC_AGORA_HHMM sem --simular" >&2
    exit 6
fi

# 1. Raiz do repositorio pelo caminho do script, nunca pelo cwd.
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
RAIZ_REPOSITORIO="$(cd "$AQUI/.." && pwd)" || exit 1
cd "$RAIZ_REPOSITORIO" || exit 1

agora_hhmm() {
    if [ "$SIMULAR" -eq 1 ] && [ -n "${TCC_AGORA_HHMM:-}" ]; then
        echo "$TCC_AGORA_HHMM"
    else
        date +%H%M
    fi
}

# Janela de GPU: permitido se HHMM >= 1830 ou HHMM < 0800.
if [ "$MODO" != "parar" ]; then
    HHMM="$(agora_hhmm)"
    if ! [[ "$HHMM" =~ ^([01][0-9]|2[0-3])[0-5][0-9]$ ]]; then
        echo "rodada_noturna: hora inválida (esperado HHMM); recebido $HHMM" >&2
        exit 1
    fi
    # 10# evita que "0759" seja lido como octal.
    if [ "$FORA_DA_JANELA" -eq 1 ]; then
        # Dispensa EXPLICITA e pontual da pesquisadora (2026-12-05): a janela deixa
        # de valer so para esta invocacao e fica registrada na saida e no log.
        echo "rodada_noturna: --fora-da-janela: janela de GPU dispensada pela pesquisadora (${HHMM:0:2}:${HHMM:2:2}); sem parada automatica as 08:00"
    elif ! [ $((10#$HHMM)) -ge 1830 ] && ! [ $((10#$HHMM)) -lt 800 ]; then
        echo "rodada_noturna: fora da janela de GPU. O treino só pode começar entre 18:30 e 08:00 do dia seguinte (decisão da pesquisadora, 2026-11-17); agora são ${HHMM:0:2}:${HHMM:2:2}" >&2
        exit 3
    fi
    [ "$FORA_DA_JANELA" -eq 1 ] || echo "rodada_noturna: janela de GPU ok (${HHMM:0:2}:${HHMM:2:2} dentro de 18:30-08:00)"
fi

# 3. Guarda do nnU-Net na mesma invocacao.
# shellcheck source=01-ambiente/guarda_nnunet.sh
if ! source "$AQUI/guarda_nnunet.sh"; then
    echo "rodada_noturna: guarda_nnunet.sh recusou o ambiente; nada foi executado" >&2
    exit 2
fi

# 4. Constantes do contrato.
TRAINER=nnUNetTrainer_250epochs
PLANO=nnUNetPlans_6GB
CONFIG=2d
FOLD=0
FOLD_DIR="$nnUNet_results/$DATASET/${TRAINER}__${PLANO}__${CONFIG}/fold_$FOLD"
if [ "$DATASET" = "Dataset501_AVCTC2D" ]; then
    DIR_RODADA="$TCC_RAIZ_SAIDA/nnunet/rodada-noturna"
else
    DIR_RODADA="$TCC_RAIZ_SAIDA/nnunet/rodada-noturna-$ID_DATASET"
fi
ARQ_PID="$DIR_RODADA/rodada.winpid"

if ! mkdir -p "$DIR_RODADA"; then
    echo "rodada_noturna: não foi possível criar $DIR_RODADA" >&2
    exit 2
fi

pid_vivo() {
    local pid="$1"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    if command -v tasklist >/dev/null 2>&1; then
        tasklist //FI "PID eq $pid" //NH 2>/dev/null | grep -qw "$pid"
    else
        kill -0 "$pid" 2>/dev/null
    fi
}

ultima_epoca() {
    local log_treino
    log_treino="$(ls -t "$FOLD_DIR"/training_log_*.txt 2>/dev/null | head -n 1)"
    if [ -z "$log_treino" ]; then
        echo "desconhecida (nenhum training_log em $FOLD_DIR)"
        return 0
    fi
    local linha
    linha="$(grep -F "Epoch " "$log_treino" | tail -n 1 | tr -d '\r')"
    echo "${linha:-desconhecida (nenhuma linha Epoch em $log_treino)}"
}

# 8. Parada das 08:00.
if [ "$MODO" = "parar" ]; then
    if [ ! -f "$ARQ_PID" ]; then
        echo "rodada_noturna: nada a parar (sem $ARQ_PID)"
        exit 0
    fi
    PID="$(tr -d '\r\n ' <"$ARQ_PID")"
    if ! [[ "$PID" =~ ^[0-9]+$ ]]; then
        echo "rodada_noturna: conteúdo inválido em $ARQ_PID; nada foi encerrado; recebido '$PID'" >&2
        exit 1
    fi
    LOG="$(ls -t "$DIR_RODADA"/rodada-*.log 2>/dev/null | head -n 1)"
    [ -n "$LOG" ] || LOG="$DIR_RODADA/rodada-parar-$(date +%Y%m%d-%H%M%S).log"
    if pid_vivo "$PID"; then
        if [ "$SIMULAR" -eq 1 ]; then
            echo "rodada_noturna: simulado; encerraria a árvore do PID $PID"
            exit 0
        fi
        taskkill //PID "$PID" //T //F
        situacao="árvore do PID $PID encerrada"
    else
        situacao="PID $PID já não estava vivo"
    fi
    echo "parada pela janela de GPU às $(date +%H:%M); $situacao; última época: $(ultima_epoca)" >>"$LOG"
    rm -f "$ARQ_PID"
    echo "rodada_noturna: $situacao; registrado em $LOG"
    exit 0
fi

# 5. Estado do fold coerente com o modo.
if [ "$MODO" = "inicio" ]; then
    if [ -e "$FOLD_DIR" ]; then
        echo "rodada_noturna: o fold já existe; o modo inicio nunca recomeça por cima de uma rodada parcial (use retomada); recebido $FOLD_DIR" >&2
        exit 4
    fi
else
    if [ -f "$FOLD_DIR/checkpoint_final.pth" ]; then
        echo "rodada_noturna: a rodada já terminou (existe $FOLD_DIR/checkpoint_final.pth); nada a retomar" >&2
        exit 4
    fi
    if [ ! -f "$FOLD_DIR/checkpoint_latest.pth" ]; then
        echo "rodada_noturna: retomada exige $FOLD_DIR/checkpoint_latest.pth, que não existe" >&2
        exit 4
    fi
fi

if [ -f "$ARQ_PID" ]; then
    PID_ANTIGO="$(tr -d '\r\n ' <"$ARQ_PID")"
    if pid_vivo "$PID_ANTIGO"; then
        echo "rodada_noturna: já há rodada em curso (PID $PID_ANTIGO em $ARQ_PID)" >&2
        exit 5
    fi
    echo "rodada_noturna: $ARQ_PID era de processo morto ($PID_ANTIGO); será substituído"
fi

# 6. Comando do contrato.
COMANDO=(uv run nnUNetv2_train "$ID_DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANO" --npz)
[ "$MODO" = "retomada" ] && COMANDO+=(--c)

if [ "$SIMULAR" -eq 1 ]; then
    echo "rodada_noturna: modo=$MODO (simulado; nada é executado)"
    echo "rodada_noturna: fold=$FOLD_DIR"
    echo "rodada_noturna: pid=$ARQ_PID"
    echo "comando: ${COMANDO[*]}"
    exit 0
fi

# 7. Rodada real.
LOG="$DIR_RODADA/rodada-$MODO-$(date +%Y%m%d-%H%M%S).log"
{
    echo "início: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "modo: $MODO"
    echo "commit: $(git rev-parse HEAD 2>&1)"
    echo "linhas de git status --porcelain: $(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    echo "comando: ${COMANDO[*]}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1)"
} >>"$LOG"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv ausente do PATH deste shell; nada foi executado" >>"$LOG"
    exit 2
fi

cat /proc/$$/winpid >"$ARQ_PID"

# Saida sem buffer: se a rodada morrer, o log mostra ate a ultima linha.
export PYTHONUNBUFFERED=1
"${COMANDO[@]}" >>"$LOG" 2>&1
CODIGO=$?

{
    echo "fim: código $CODIGO às $(date +%H:%M)"
    echo "última época: $(ultima_epoca)"
} >>"$LOG"
rm -f "$ARQ_PID"
exit "$CODIGO"
