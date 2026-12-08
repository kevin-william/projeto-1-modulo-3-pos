"""
Comparação Formal de Orquestradores de Agentes e Justificativa Arquitetural do LangChain.

Compara objetivamente LangChain (LCEL / create_agent / LangGraph) com LlamaIndex
(Workflows / FunctionAgent) e CrewAI sob cinco critérios de engenharia:
1. Autonomia e controle do loop de raciocínio (ReAct / Tool Calling vs. fluxos determinísticos)
2. Abstração e composicionalidade (Runnables, LCEL, @chain, RunnableBranch)
3. Modularidade de ferramentas (Hardcoded, Semânticas, API Externa Jev, Text-to-Query SQLite)
4. Memória de curto/longo prazo e isolamento por sessão/usuário
5. Observabilidade, callbacks por item/versão e integração nativa ao LangSmith
"""

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class CriterioOrquestradorComparado(BaseModel):
    """Avaliação comparativa de um critério entre LangChain e orquestradores alternativos."""
    criterio: str
    langchain_avaliacao: str
    llamaindex_avaliacao: str
    crewai_avaliacao: str
    impacto_neste_projeto: str
    fontes_referencia: List[str]


class DecisaoOrquestradorProjeto(BaseModel):
    """Documento estruturado da decisão arquitetural da Tarefa t30."""
    orquestrador_escolhido: str = "LangChain (LCEL + create_agent / ReAct + Tool Calling)"
    orquestradores_comparados: List[str] = Field(
        default_factory=lambda: [
            "LangChain (1.x / LCEL / create_agent)",
            "LlamaIndex (Workflows / ReActAgent)",
            "CrewAI (Role-playing Multi-Agent)"
        ]
    )
    criterios: List[CriterioOrquestradorComparado]
    divisao_deterministico_vs_agentico: Dict[str, str]
    justificativa_consolidada: str


def obter_comparacao_orquestradores() -> DecisaoOrquestradorProjeto:
    """Comparacao arquitetural para este projeto; nao e benchmark entre frameworks."""
    fontes = ["https://docs.langchain.com/oss/python/langchain/agents",
              "https://docs.llamaindex.ai/en/stable/understanding/agent/",
              "https://docs.crewai.com/"]
    linhas = [
        ("1. Autonomia e controle", "create_agent com oito ciclos e orcamento temporal, ferramentas tipadas.",
         "Alternativa de agentes/workflows orientados a dados.", "Alternativa orientada a papeis e tarefas.",
         "Um integrador e suficiente; cadastro e cache permanecem deterministas."),
        ("2. Abstração e composicao", "Runnable, LCEL e @chain reutilizam a chain base do MVP.",
         "Exigiria adaptar a composicao existente para os seus workflows.", "Exigiria mapear o MVP para tarefas da sua orquestracao.",
         "Manter a composicao LCEL/Runnable existente tem prioridade sobre trocar de framework."),
        ("3. Modularidade", "@tool com Pydantic liga API, RAG e SQLite aos servicos existentes.",
         "A comparacao considera a necessidade de adaptar as ferramentas atuais.", "A comparacao considera a necessidade de adaptar as ferramentas atuais.",
         "O backend vincula usuario e fonte; o modelo decide chamadas, sem aprovar persistencia."),
        ("4. Memória e estado", "messages no SQLite, janela antes da inferencia e memoria vetorial separada.",
         "A troca de framework exigiria integrar a persistencia atual.", "A troca de framework exigiria integrar a persistencia atual.",
         "Nenhum framework elimina a necessidade de isolamento e migracao de dados."),
        ("5. Observabilidade", "Callbacks, AIMessage/ToolMessage e avaliadores locais/LangSmith.",
         "A troca exigiria adaptar os eventos e avaliadores existentes.", "A troca exigiria adaptar os eventos e avaliadores existentes.",
         "Avaliacao compara conteudo, trajetoria e eficiencia; nao se limita a logs de sucesso.")
    ]
    return DecisaoOrquestradorProjeto(
        criterios=[CriterioOrquestradorComparado(criterio=a, langchain_avaliacao=b,
                    llamaindex_avaliacao=c, crewai_avaliacao=d, impacto_neste_projeto=e,
                    fontes_referencia=fontes) for a,b,c,d,e in linhas],
        divisao_deterministico_vs_agentico={
            "deterministico": "Cadastro, identidade, cache, fontes e validacao de persistencia.",
            "agentico": "Selecao de ferramentas via create_agent e tool calling nativo.",
            "verificacao": "Parser, NLI e coerencia antes de reutilizar conclusoes."},
        justificativa_consolidada="LangChain preserva o MVP LCEL e a arquitetura moderna de agentes e estado explicito. A decisao e de adequacao ao projeto, nao uma alegacao de superioridade universal ou de compatibilidade nominal com classes legadas.")
