"""
Testes automatizados da Etapa 10: Executar lote completo e avaliar o integrador (t58, t48, t81, t82).
Valida:
- t58: Lote real de 500 bulas em 20 batches de 25 no modo real TypeSafe Jev (`jev-1.14.0`) com
  teto de segurança de 8 milhões de tokens, contabilidade das 5.960 fontes, publicação de índice
  derivado separado e preservação dos hashes SHA-256 dos 4 índices FAISS legados.
- t48: Extração e verificação NLI/coerência das relações documentadas do lote sem produto cartesiano,
  com estados explícitos (`INTERACAO_CONFIRMADA`, `INCONCLUSIVO`, `SEM_SELECAO_JEV`, `DOCUMENTO_INVALIDO`)
  e 100% de reuso em segunda passagem pelo Cache Nível 3.
- t81: Avaliação de qualidade e trajetória (LangSmith dataset/experiments) e separação estrita
  entre custos medidos reais (API TypeSafe Jev) e custos estimados/locais por camada.
- t82: Comparação de configurações sem misturar o subconjunto comum (700 fontes legadas) com o
  subconjunto adicional (5.260 fontes novas) e documentação da regra orçamentária do OpenCode Go.
"""

import json
import pytest

from src.avaliacao.lote_preparo_indice_t58 import (
    ConfiguracaoExecucaoLoteT58,
    DIRETORIO_INDICE_LOTE_500,
    RELATORIO_LOTE_T58,
    TetoSegurancaTokensJevExcedidoError
)
from src.avaliacao.lote_extracao_verificacao_t48 import RELATORIO_EXTRACAO_LOTE_T48
from src.avaliacao.avaliador_langsmith_custos_t81 import RELATORIO_AVALIACAO_T81
from src.avaliacao.comparacao_corpora_configuracoes_t82 import RELATORIO_COMPARACAO_T82


def test_t58_lote_500_bulas_batch_25_modo_real_teto_8m_e_faiss_intacto():
    """
    Valida t58:
    1. Execução real de 500 bulas em 20 batches de 25 (`modo_real_jev=True`, `teto_seguranca_tokens_jev=8_000_000`).
    2. Consumo de tokens Jev estritamente abaixo do teto de 8.000.000 de tokens.
    3. Contabilidade integral das 5.960 fontes locais (500 no lote ativo + 5.460 inventariadas).
    4. Publicação do índice vetorial derivado separado (`lote_500_jev_v1`) e preservação dos 4 FAISS legados.
    """
    assert RELATORIO_LOTE_T58.exists(), "Relatório t58 deve existir após execução do lote."
    rel = json.loads(RELATORIO_LOTE_T58.read_text(encoding="utf-8"))

    params = rel["parametros_execucao"]
    assert params["limite_bulas"] == 500
    assert params["batch_size"] == 25
    assert params["modo_real_jev"] is True
    assert params["teto_seguranca_tokens_jev"] == 8_000_000

    contab = rel["contabilidade_acervo_5960"]
    assert contab["total_fontes_acervo_local"] == 5960
    assert contab["fontes_executadas_no_lote_ativo"] == 500
    assert (
        contab["fontes_com_spans_indexados"]
        + contab["fontes_sem_selecao_jev"]
        + contab["fontes_documento_invalido_curto"]
        == 500
    )
    assert contab["fontes_documento_invalido_curto"] == 4

    orc = rel["consumo_e_orcamento_jev_real"]
    assert orc["modelo_efetivo"] == "jev-1.14.0"
    assert orc["modo_real_ativo"] is True
    assert 0 < orc["tokens_consumidos_lote_500"] < 8_000_000
    assert orc["dentro_do_teto_seguranca"] is True
    assert orc["custo_real_medido_jev_usd"] > 0.0

    assert len(rel["telemetria_20_batches_de_25"]) == 20
    assert rel["preservacao_indices_faiss_legados"]["intactos_verificados_por_sha256"] is True
    assert len(rel["preservacao_indices_faiss_legados"]["hashes_sha256_4_indices_legados"]) == 4

    assert (DIRETORIO_INDICE_LOTE_500 / "manifesto_lote_500_jev.json").exists()
    assert (DIRETORIO_INDICE_LOTE_500 / "lote_500_jev_chunks.json").exists()
    assert (DIRETORIO_INDICE_LOTE_500 / "vetores_lote_500_1024d.npy").exists()


def test_t48_extracao_e_verificacao_lote_sem_produto_cartesiano():
    """
    Valida t48:
    1. Evita o produto cartesiano de 500 documentos (124.750 combinações).
    2. Extrai e verifica com NLI + Coerência apenas relações mencionadas nos spans homologados.
    3. Comprova 100% de reuso pelo Cache Nível 3 na segunda passagem de consulta.
    """
    assert RELATORIO_EXTRACAO_LOTE_T48.exists()
    rel = json.loads(RELATORIO_EXTRACAO_LOTE_T48.read_text(encoding="utf-8"))

    prod = rel["comprovacao_ausencia_produto_cartesiano"]
    assert prod["total_documentos_lote"] == 500
    assert prod["produto_cartesiano_hipotetico_evitado"] == 124750
    assert 0 < prod["pares_documentados_efetivamente_extraidos"] < 2000
    assert prod["reducao_combinatoria_percentual"] > 98.0

    cont = rel["contabilidade_fontes_e_relacoes"]
    assert cont["pares_interacao_confirmada"] > 0
    assert cont["taxa_reuso_segunda_passagem"] == 1.0


def test_t81_avaliacao_langsmith_qualidade_trajetoria_e_custos_separados():
    """
    Valida t81:
    1. Executa os 8 cenários integrados de qualidade e trajetória nas duas pipelines (100% de aprovação).
    2. Separa explicitamente os custos medidos reais (API TypeSafe Jev) dos custos locais/estimados.
    """
    assert RELATORIO_AVALIACAO_T81.exists()
    rel = json.loads(RELATORIO_AVALIACAO_T81.read_text(encoding="utf-8"))

    exp = rel["experimentos_langsmith_qualidade_e_trajetoria"]
    assert exp["total_casos_executados"] == 8
    assert exp["score_medio_qualidade"] == 1.0
    assert exp["score_medio_trajetoria"] == 1.0

    custos = rel["custos_por_camada_medidos_vs_estimados"]
    assert custos["camada_1_triagem_jev_typesafe_real"]["tipo_medicao"] == "MEDIDO_REAL_FATURAVEL_API_TYPESAFE"
    assert custos["camada_1_triagem_jev_typesafe_real"]["tokens_consumidos_lote_500_medidos"] > 0
    assert "NÃO reduz automaticamente" in custos["camada_3_geracao_e_extracao_minimax_opencode_go"]["nota_orcamentaria_obrigatoria"]


def test_t82_comparacao_corpora_separados_700_vs_5260():
    """
    Valida t82:
    1. Avalia o subconjunto comum (700 fontes legadas) separado do subconjunto adicional (5.260 fontes).
    2. Documenta a tabela comparativa de configurações sem regressões de Recall.
    3. Explica a economia observada, as falhas explícitas e a regra da mensalidade do OpenCode Go.
    """
    assert RELATORIO_COMPARACAO_T82.exists()
    rel = json.loads(RELATORIO_COMPARACAO_T82.read_text(encoding="utf-8"))

    sep = rel["avaliacao_separada_corpora"]
    c700 = sep["subconjunto_comum_700_faiss_legado"]
    c5260 = sep["subconjunto_adicional_5260_novas_fontes"]

    assert c700["universo_no_acervo_5960"] == 700
    assert c5260["universo_no_acervo_5960"] == 5260
    assert c700["fontes_avaliadas_no_lote_500"] + c5260["fontes_avaliadas_no_lote_500"] == 500
    assert c700["taxa_compressao_observada"] > 0.5
    assert c5260["taxa_compressao_observada"] > 0.5

    tabela = rel["tabela_comparativa_configuracoes_e_regressoes"]
    assert len(tabela) == 3
    assert tabela[2]["recall_evidencias_teste_reservado"] == 1.0
    assert tabela[2]["recall_at_1_rag_vocabulario_indireto"] == 1.0
