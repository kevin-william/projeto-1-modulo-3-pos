"""
Testes automatizados da Etapa 02: Construir contratos e a chain acadêmica mínima.
Cobre as tarefas t20, t21, t22 e t23.
"""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.contracts.enums import SeveridadeInteracao
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.adaptadores.llm_factory import LLMFactory
from src.analise.prompts import (
    CHAT_PROMPT_EXTRACAO,
    PROMPT_TEMPLATE_TEXTO_SIMPLES,
    PERGUNTAS_JEV_TRIAGEM,
    TRECHOS_CONTROLE_BULA
)
from src.analise.parsers import (
    ExtracaoInteracoesParser,
    ParsingRelacaoError
)
from src.analise.chains import (
    criar_chain_declarativa,
    criar_chain_imperativa,
    obter_justificativa_composicao
)
from src.analise.execucao_runnable import (
    executar_invoke,
    executar_batch,
    executar_stream_com_fronteira
)


# ------------------------------------------------------------------------------
# Testes da Tarefa t20 (Perguntas Jev e Templates de Extração)
# ------------------------------------------------------------------------------

def test_perguntas_jev_triagem_estruturadas():
    assert len(PERGUNTAS_JEV_TRIAGEM) >= 4
    ids = [p.pergunta_id for p in PERGUNTAS_JEV_TRIAGEM]
    assert "pertinencia_interacao" in ids
    assert "continuidade_fronteira" in ids
    assert "classe_farmacologica" in ids


def test_casos_controle_bula_desafios():
    assert "negacao_sem_interacao" in TRECHOS_CONTROLE_BULA
    assert "falta_de_estudos" in TRECHOS_CONTROLE_BULA
    assert "lista_multiplos_farmacos" in TRECHOS_CONTROLE_BULA
    
    caso_negacao = TRECHOS_CONTROLE_BULA["negacao_sem_interacao"]
    assert caso_negacao["esperado_interacao"] is False
    assert "não demonstrou efeitos" in caso_negacao["texto"]


def test_chat_prompt_formatacao():
    mensagens = CHAT_PROMPT_EXTRACAO.format_messages(
        medicamento_principal="Etoricoxibe",
        span_id="span_01",
        texto_trecho="Texto de teste da bula"
    )
    assert len(mensagens) == 2
    assert "PERSONA" in mensagens[0].content
    assert "Etoricoxibe" in mensagens[1].content


# ------------------------------------------------------------------------------
# Testes da Tarefa t21 (Parser com Reparo Determinístico Limitado)
# ------------------------------------------------------------------------------

def test_parser_sucesso_com_markdown_fences():
    parser = ExtracaoInteracoesParser()
    json_com_markdown = """```json
    {
        "id_candidato": "cand_01",
        "medicamento_principal": "Etoricoxibe",
        "medicamento_interagente": "Varfarina",
        "mencao_literal": "O uso de etoricoxibe com varfarina aumentou o tempo de protrombina.",
        "efeito_clinico": "Risco de sangramento aumentado.",
        "severidade_preliminar": "GRAVE",
        "span_origem_id": "span_01"
    }
    ```"""

    relacao = parser.parse(json_com_markdown)
    assert isinstance(relacao, RelacaoExtraidaCandidata)
    assert relacao.medicamento_principal == "Etoricoxibe"
    assert relacao.medicamento_interagente == "Varfarina"
    assert relacao.severidade_preliminar == SeveridadeInteracao.GRAVE


def test_parser_reparo_severidade_informal():
    parser = ExtracaoInteracoesParser()
    json_informal = """{
        "id_candidato": "cand_02",
        "medicamento_principal": "Medicamento A",
        "medicamento_interagente": "Medicamento B",
        "mencao_literal": "Interage moderadamente",
        "efeito_clinico": "Redução leve de eficácia",
        "severidade_preliminar": "moderada",
        "span_origem_id": "span_02"
    }"""
    relacao = parser.parse(json_informal)
    assert relacao.severidade_preliminar == SeveridadeInteracao.MODERADA


def test_parser_rejeita_json_invalido():
    parser = ExtracaoInteracoesParser()
    json_quebrado = "Este não é um JSON válido e deve falhar"
    with pytest.raises(ParsingRelacaoError, match="Falha ao decodificar JSON"):
        parser.parse(json_quebrado)


# ------------------------------------------------------------------------------
# Testes da Tarefa t22 (Chains Declarativa LCEL e Imperativa @chain)
# ------------------------------------------------------------------------------

def test_chain_declarativa_lcel():
    llm = LLMFactory.criar_llm("dummy")
    chain = criar_chain_declarativa(llm)
    
    entrada = {
        "medicamento_principal": "Etoricoxibe",
        "span_id": "span_lcel_01",
        "texto_trecho": "O uso com varfarina aumenta tempo de protrombina."
    }
    resultado = chain.invoke(entrada)
    assert isinstance(resultado, RelacaoExtraidaCandidata)
    assert resultado.medicamento_principal == "Etoricoxibe"


def test_chain_imperativa_chain():
    llm = LLMFactory.criar_llm("dummy")
    chain_imp = criar_chain_imperativa(llm)
    
    entrada = {
        "medicamento_principal": "Etoricoxibe",
        "span_id": "span_imp_01",
        "texto_trecho": "O uso com varfarina aumenta tempo de protrombina."
    }
    resultado = chain_imp.invoke(entrada)
    assert isinstance(resultado, RelacaoExtraidaCandidata)
    assert resultado.medicamento_principal == "Etoricoxibe"


def test_justificativa_tecnica_composicao():
    justificativa = obter_justificativa_composicao()
    assert "LCEL (DECLARATIVO) VS. @chain (IMPERATIVO)" in justificativa
    assert "LangSmith" in justificativa
    assert "COMPOSIÇÃO DECLARATIVA LCEL como padrão primário" in justificativa


# ------------------------------------------------------------------------------
# Testes da Tarefa t23 (Modos Runnable: Invoke, Batch e Stream)
# ------------------------------------------------------------------------------

def test_executar_invoke_medicao_latencia():
    llm = LLMFactory.criar_llm("dummy")
    chain = criar_chain_declarativa(llm)
    entrada = {
        "medicamento_principal": "Etoricoxibe",
        "span_id": "span_01",
        "texto_trecho": "Trecho de teste"
    }
    res = executar_invoke(chain, entrada)
    assert res["modo"] == "invoke"
    assert res["latencia_ms"] >= 0.0
    assert isinstance(res["resultado"], RelacaoExtraidaCandidata)


def test_executar_batch_concorrencia_limitada():
    llm = LLMFactory.criar_llm("dummy")
    chain = criar_chain_declarativa(llm)
    entradas = [
        {"medicamento_principal": "Med A", "span_id": f"s_{i}", "texto_trecho": f"Texto {i}"}
        for i in range(3)
    ]
    res = executar_batch(chain, entradas, max_concorrencia=2)
    assert res["modo"] == "batch"
    assert res["total_itens"] == 3
    assert res["max_concorrencia"] == 2
    assert len(res["resultados"]) == 3
    for r in res["resultados"]:
        assert isinstance(r, RelacaoExtraidaCandidata)


def test_executar_stream_com_fronteira():
    llm = LLMFactory.criar_llm("dummy")
    mensagens = [HumanMessage(content="Gere tokens")]
    chunks = list(executar_stream_com_fronteira(llm, mensagens))
    assert len(chunks) > 0
    texto_total = "".join(chunks)
    assert "streaming" in texto_total
