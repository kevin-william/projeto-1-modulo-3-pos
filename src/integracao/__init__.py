"""
Pacote de Integração (Etapa 09 — t70, t71, t72):
- `endpoints_pipelines`: Endpoints e Roteador HTTP/Serviço das Pipelines 1 e 2, integrando
  `create_agent`, `create_agent` e `estado explicito SQLite`.
- `tui_textual`: Formulário e acompanhamento assíncrono em Textual (com workers, cancelamento,
  fluxo guiado com memória e orientação para o item Streamlit da rubrica).
- `validacao_resiliencia_idempotencia`: Homologação de falhas (Jev, MiniMax, embeddings, JSON inválido),
  cancelamento, lote parcial, retomada após reinício e concorrência/idempotência antes do lote integral.
"""
