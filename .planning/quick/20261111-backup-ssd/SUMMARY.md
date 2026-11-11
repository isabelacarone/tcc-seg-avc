---
quick_id: 261111-ou9
slug: backup-ssd
date: 2026-11-11
status: complete
commits:
  - a377afb
files_modified:
  - 01-ambiente/backup-ssd.ps1
  - 01-ambiente/AMBIENTE.md
---

# Summary: backup para SSD versionado e evidência do sync registrada

## Entregue

- `01-ambiente/backup-ssd.ps1` (199 linhas) — backup incremental e **verificado** para SSD
  externo: espelho `robocopy /MIR` da árvore inteira (inclui `.git` e a base gitignored),
  `git clone --mirror` separado do repositório, e verificação da base copiada contra o
  manifesto SHA-256. Sai ≠ 0 se a verificação falhar.
- `01-ambiente/AMBIENTE.md` — duas seções novas: a evidência de registro de que as raízes
  de escrita estão fora do sync, e a estratégia de backup de três pernas com o risco
  residual declarado.

## Execução real registrada

Primeiro backup completo em 2026-11-11, destino `D:\backup-tcc` (SanDisk Extreme SSD,
932 GB, USB): 16.752 arquivos, 1,553 GB, 62 commits no mirror, **2,4 min**. Verificação da
base no SSD contra o manifesto: 0 faltando, 0 sobrando, 0 divergente.

## Decisões

- **Marcador escrito antes da cópia, não depois.** A guarda que impede o `/MIR` de apagar
  dados alheios se baseia num marcador `.backup-tcc.json`. Escrevê-lo ao final parecia
  natural (prova de conclusão), mas uma execução interrompida deixa a pasta cheia e sem
  marcador, e o script se tranca para fora da pasta que ele mesmo criou — aconteceu na
  primeira rodada. O marcador responde "esta pasta é minha?", não "o último backup
  terminou?".
- **A base continua fora do git, por decisão da usuária.** Alternativas consideradas e
  recusadas: versionar os 1,5 GB (repo acima do 1 GB recomendado pelo GitHub, push fatiado
  pelo limite de 2 GB, clone lento para sempre, e desfazer exigiria reescrever histórico) e
  Git LFS (cota gratuita de 1 GB de armazenamento e banda/mês, que 1,5 GB já estoura). O
  SSD cobre a base; o manifesto garante que um redownload do Kaggle é a mesma base.
- **Nenhum `2>&1` em chamada de `git` dentro do script.** No Windows PowerShell 5.1 isso
  embrulha cada linha de stderr num `ErrorRecord` e aborta o script mesmo com o git
  retornando 0 — e o git escreve progresso normal em stderr. Está comentado no código para
  não ser "simplificado" de volta.

## Contexto que levou a isso

A usuária deletou a cópia do projeto em `OneDrive\Desktop\tcc` nesta sessão (conferida
antes: base byte a byte idêntica à de `C:\tcc`, árvore limpa, nenhum commit exclusivo) e
pediu todo o desenvolvimento local, com cópias na máquina, no GitHub e no SSD.
