"""Verificacao dos padroes LangChain e Runnables utilizados pelo projeto."""
from typing import Any, Dict, List
from importlib.metadata import version
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.messages import trim_messages

class ItemMatrizEquivalencia(BaseModel):
    padrao_legado: str
    padrao_moderno: str
    modulo_origem: str
    status_compatibilidade: str
    justificativa: str

def obter_matriz_equivalencia() -> List[ItemMatrizEquivalencia]:
    linhas = [
        ("initialize_agent / ZERO_SHOT_REACT_DESCRIPTION", "create_agent + @tool", "langchain.agents", "Ciclo observado por AIMessage.tool_calls e ToolMessage."),
        ("RouterChain", "RunnableLambda | RunnableBranch / RunnableParallel", "langchain_core.runnables", "Roteamento por estado de cache."),
        ("ConversationBufferMemory", "messages + trim_messages + SQLite", "src.agente.execucao_moderna", "Historico explicito e janela antes da inferencia; nao e checkpointer."),
        ("create_openai_tools_agent / AgentExecutor / RunnableWithMessageHistory", "create_agent.invoke(messages) e processar_turno", "src.agente.execucao_moderna", "Backend persiste estado; MemorySaver permanece como alternativa documentada."),
        ("Interface Streamlit", "Textual com eventos observados", "textual", "Interface de terminal reativa com workers assincronos."),
    ]
    return [ItemMatrizEquivalencia(padrao_legado=a, padrao_moderno=b,
            modulo_origem=c, status_compatibilidade="IMPLEMENTADO",
            justificativa=d) for a,b,c,d in linhas]

def verificar_imports_langchain() -> Dict[str, Any]:
    return {"langchain": version("langchain"), "langchain_core": version("langchain-core"),
            "suporte_lcel_pipe": hasattr(RunnableLambda(lambda x:x), "__or__"),
            "suporte_chat_prompt": hasattr(ChatPromptTemplate, "from_messages"),
            "suporte_json_parser": hasattr(JsonOutputParser, "parse"),
            "suporte_create_agent": callable(create_agent), "suporte_tool": callable(tool),
            "suporte_trim_messages": callable(trim_messages), "historico": "estado_explicito_sqlite"}

def demonstrar_lcel_minima() -> str:
    prompt = PromptTemplate.from_template("Mensagem de teste: {texto}")
    return (prompt | RunnableLambda(lambda p:f"Echo: {p.text.upper()}") | StrOutputParser()).invoke(
        {"texto":"padroes langchain verificados"})
