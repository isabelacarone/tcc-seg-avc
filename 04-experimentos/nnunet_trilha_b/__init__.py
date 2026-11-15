"""Trilha B pelo framework oficial do nnU-Net (Phase 4, D-05).

POR QUE O PACOTE NÃO SE CHAMA `nnunet`
--------------------------------------
O pacote de nível superior do nnU-Net **v1** chama-se literalmente `nnunet`, e
`pythonpath = ["04-experimentos"]` no `pyproject.toml` coloca esta pasta à
frente no `sys.path`. Um pacote nosso chamado `nnunet` sombrearia o do
framework para a sessão inteira do pytest e para qualquer script do pipeline —
um `ImportError` no melhor caso, e no pior um módulo errado importado em
silêncio. O nome longo é a guarda; não encurtar.
"""
