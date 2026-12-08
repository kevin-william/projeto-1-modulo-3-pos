"""
Pacote de Execução em Lote, Avaliação Integrada LangSmith e Comparação de Corpora (Etapa 10 — t58, t48, t81, t82):
- `lote_preparo_indice_t58`: Execução real em lote (500 bulas em 20 batches de 25, modo real TypeSafe Jev
  com teto de segurança de 8 milhões de tokens) e publicação de índice vetorial derivado separado,
  contabilizando as 5.960 fontes do acervo e preservando os 4 índices FAISS legados intactos.
- `lote_extracao_verificacao_t48`: Extração e verificação NLI/coerência das relações documentadas
  nas bulas preparadas no lote, sem produto cartesiano de medicamentos.
- `avaliador_langsmith_custos_t81`: Avaliação de qualidade e trajetória nas duas pipelines com
  separação estrita de custos medidos vs. estimados por camada (Jev, embeddings, geração, verificação e caches).
- `comparacao_corpora_configuracoes_t82`: Comparação de configurações sem misturar o subconjunto comum
  (700 fontes legadas) com o subconjunto adicional (5.260 fontes), documentando economia e limites.
"""
