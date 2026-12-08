"""
Testes automatizados da Etapa 01: Provar Jev, MiniMax e ambiente Windows.
Cobre as tarefas t10, t11, t12, t13 e t14.
"""

import pytest
import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from src.contracts.enums import DecisaoJevClasse
from src.contracts.pipeline2a_preparo import SpanDocumental, PerguntaJev
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.adaptadores.minimax_adapter import MiniMaxConfig, ConsumoTokensMiniMax
from src.adaptadores.llm_factory import LLMFactory, DummyChatModel
from src.adaptadores.jev_adapter import (
    JevAdapter,
    JevConfig,
    JevAuthenticationError,
    JevRateLimitError,
    JevAdapterException,
    classificar_trechos_interacao
)
from src.adaptadores.padroes_langchain import (
    verificar_imports_langchain,
    demonstrar_lcel_minima,
    obter_matriz_equivalencia
)


# ------------------------------------------------------------------------------
# Testes da Tarefa t11 (MiniMax M3 e Consumo de Tokens)
# ------------------------------------------------------------------------------

def test_calculo_consumo_tokens_minimax():
    # 1.000.000 tokens de entrada normal (US$ 0,30) + 500.000 em cache (US$ 0,03) + 100.000 de saída (US$ 0,12)
    consumo = ConsumoTokensMiniMax.calcular(
        prompt_tokens=1_500_000,
        completion_tokens=100_000,
        cached_tokens=500_000
    )
    assert consumo.prompt_tokens == 1_500_000
    assert consumo.completion_tokens == 100_000
    assert consumo.cached_tokens == 500_000
    # Esperado: (1M * 0.30) + (0.5M * 0.06) + (0.1M * 1.20) = 0.30 + 0.03 + 0.12 = 0.45
    assert pytest.approx(consumo.custo_estimado_usd, 0.0001) == 0.45


def test_minimax_config_carregamento():
    config = MiniMaxConfig.carregar_do_ambiente()
    assert config.model_name == "minimax-m3"
    assert config.timeout_segundos == 30.0


# ------------------------------------------------------------------------------
# Testes da Tarefa t12 (Capacidades e Fábrica de LLM)
# ------------------------------------------------------------------------------

def test_llm_factory_dummy_invoke():
    llm = LLMFactory.criar_llm("dummy")
    assert isinstance(llm, DummyChatModel)
    
    msgs = [
        SystemMessage(content="Você é um especialista farmacêutico."),
        HumanMessage(content="Extraia as interações de bula em formato JSON.")
    ]
    resposta = llm.invoke(msgs)
    assert resposta.content is not None
    assert "Etoricoxibe" in resposta.content
    assert "Varfarina" in resposta.content


def test_llm_factory_dummy_streaming():
    llm = LLMFactory.criar_llm("dummy")
    chunks = list(llm.stream([HumanMessage(content="Olá")]))
    assert len(chunks) > 0
    texto_acumulado = "".join(c.content for c in chunks)
    assert "streaming" in texto_acumulado


def test_llm_factory_saida_estruturada_pydantic():
    llm = LLMFactory.criar_llm("dummy")
    modelo_estruturado = llm.with_structured_output(RelacaoExtraidaCandidata)
    
    resultado = modelo_estruturado.invoke("Analise este par")
    assert isinstance(resultado, RelacaoExtraidaCandidata)
    assert resultado.id_candidato == "id_teste_01"
    assert resultado.medicamento_principal == "MedicamentoTeste"


def test_matriz_capacidades_llm():
    matriz_minimax = LLMFactory.obter_matriz_capacidades("minimax")
    assert matriz_minimax.suporta_json_estruturado is True
    assert matriz_minimax.suporta_historico_turnos is True
    assert matriz_minimax.suporta_tool_calling is True
    assert matriz_minimax.suporta_streaming is False
    assert "Anthropic Messages" in matriz_minimax.observacoes

    matriz_dummy = LLMFactory.obter_matriz_capacidades("dummy")
    assert matriz_dummy.provedor == "Simulador Interno"


# ------------------------------------------------------------------------------
# Testes de Padrões LangChain e LCEL
# ------------------------------------------------------------------------------

def test_verificacao_imports_langchain():
    info = verificar_imports_langchain()
    assert info["suporte_lcel_pipe"] is True
    assert info["suporte_chat_prompt"] is True
    assert info["suporte_json_parser"] is True
    assert info["suporte_create_agent"] is True
    assert info["suporte_tool"] is True
    assert info["suporte_trim_messages"] is True
    assert info["historico"] == "estado_explicito_sqlite"


def test_demonstracao_lcel_minima():
    saida = demonstrar_lcel_minima()
    assert "ECHO: MENSAGEM DE TESTE: PADROES LANGCHAIN VERIFICADOS" in saida.upper()


def test_matriz_equivalencia():
    matriz = obter_matriz_equivalencia()
    assert len(matriz) >= 5
    classes = [item.padrao_legado for item in matriz]
    assert any("initialize_agent" in c for c in classes)
    assert any("RouterChain" in c for c in classes)
    assert any("ConversationBufferMemory" in c for c in classes)
    assert any("Streamlit" in c for c in classes)


# ------------------------------------------------------------------------------
# Testes da Tarefa t14 (API Jev e Decisões Tipadas)
# ------------------------------------------------------------------------------

def test_jev_adapter_modo_dummy_decisoes_tipadas():
    adapter = JevAdapter(modo_dummy=True)
    
    span_relevante = SpanDocumental(
        span_id="s1",
        id_bula="100290226",
        nome_arquivo="100290226_etoricoxibe_paciente.txt",
        offset_inicio=100,
        offset_fim=350,
        texto="6. INTERAÇÕES MEDICAMENTOSAS: O uso concomitante com ácido acetilsalicílico pode aumentar risco de úlcera.",
        titulo_secao="6. INTERAÇÕES MEDICAMENTOSAS"
    )

    span_irrelevante = SpanDocumental(
        span_id="s2",
        id_bula="100290226",
        nome_arquivo="100290226_etoricoxibe_paciente.txt",
        offset_inicio=400,
        offset_fim=600,
        texto="Conservar em temperatura ambiente (15 a 30°C). Proteger da luz e umidade.",
        titulo_secao="1. CUIDADOS DE ARMAZENAMENTO"
    )

    resposta = adapter.classificar_spans(
        id_bula="100290226",
        spans=[span_relevante, span_irrelevante]
    )

    assert len(resposta.classificacoes) == 2
    # Span 1 deve ser RELEVANTE com alta probabilidade
    assert resposta.classificacoes[0].decisao == DecisaoJevClasse.RELEVANTE
    assert resposta.classificacoes[0].probabilidade > 0.80
    assert resposta.classificacoes[0].tokens_consumidos > 0

    # Span 2 deve ser IRRELEVANTE
    assert resposta.classificacoes[1].decisao == DecisaoJevClasse.IRRELEVANTE
    assert resposta.classificacoes[1].probabilidade < 0.40
    
    # Jev não deve gerar texto de resposta livre
    assert hasattr(resposta.classificacoes[0], "decisao")
    assert not hasattr(resposta.classificacoes[0], "texto_gerado")


def test_jev_adapter_tratamento_erros_autenticacao(monkeypatch):
    # Simula resposta HTTP 401 via monkeypatch no httpx.Client.post
    def mock_post(*args, **kwargs):
        req = httpx.Request("POST", "https://api.typesafe.ai/v1/systemone")
        return httpx.Response(status_code=401, request=req)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    config = JevConfig(api_key="chave_invalida_teste", max_retries=1)
    adapter = JevAdapter(config=config, modo_dummy=False)
    
    span = SpanDocumental(
        span_id="s_err",
        id_bula="bula_01",
        nome_arquivo="teste.txt",
        offset_inicio=0,
        offset_fim=10,
        texto="Texto"
    )
    
    with pytest.raises(JevAuthenticationError, match="Credenciais inválidas na API Jev"):
        adapter.classificar_spans(id_bula="bula_01", spans=[span])


def test_jev_adapter_tratamento_erros_rate_limit(monkeypatch):
    # Simula resposta HTTP 429
    def mock_post(*args, **kwargs):
        req = httpx.Request("POST", "https://api.typesafe.ai/v1/systemone")
        return httpx.Response(status_code=429, request=req)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    config = JevConfig(api_key="chave_teste", max_retries=1)
    adapter = JevAdapter(config=config, modo_dummy=False)
    
    span = SpanDocumental(
        span_id="s_429",
        id_bula="bula_02",
        nome_arquivo="teste.txt",
        offset_inicio=0,
        offset_fim=10,
        texto="Texto"
    )
    
    with pytest.raises(JevRateLimitError, match="Limite de requisições excedido"):
        adapter.classificar_spans(id_bula="bula_02", spans=[span])
