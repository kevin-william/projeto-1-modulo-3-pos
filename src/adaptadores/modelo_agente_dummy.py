"""Modelo offline: usa o mesmo protocolo de tool calls do modelo remoto."""
import json
import re
import uuid
from typing import Any
from pydantic import Field
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult, ChatGeneration


class ChatModelIntegradorTools(BaseChatModel):
    model_name: str = "integrador-dummy-v5"
    bound_tools: list[Any] = Field(default_factory=list)
    plano: list[dict] = Field(default_factory=list)
    tipo_adaptador: str = "dummy"
    modo_dummy: bool = True

    @property
    def _llm_type(self):
        return "integrador-dummy-tool-calling"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.model_copy(update={"bound_tools": list(tools)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        inicio = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
        texto = str(messages[inicio].content) if inicio >= 0 else ""
        retornos = [m for m in messages[inicio+1:] if isinstance(m, ToolMessage)]
        nomes = {getattr(t, "name", "") for t in self.bound_tools}
        tarefa = None
        if self.plano:
            if len(retornos) < len(self.plano):
                tarefa = self.plano[len(retornos)]
                if retornos and retornos[-1].name == "consultar_analises":
                    if json.loads(retornos[-1].content).get("encontrado"):
                        tarefa = None
        elif not retornos:
            if any(t in texto.lower() for t in ("turno anterior", "quais eram", "meu nome")):
                anteriores = [str(m.content) for m in messages[:inicio] if isinstance(m, HumanMessage)]
                resposta = "Contexto anterior: " + (anteriores[-1] if anteriores else "sem historico")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=resposta))])
            if "sql" in texto.lower() or "lista" in texto.lower():
                tarefa = {"name": "consultar_sql_leitura", "args": {"solicitacao": texto, "usuario_id": "vinculado_backend"}}
            elif "jev" in texto.lower() or "triagem" in texto.lower():
                tarefa = {"name": "classificar_trechos_interacao", "args": {
                    "id_bula": "100290226_profissional", "span_id": "span_integrador_01", "texto_trecho": texto}}
            else:
                meds = re.findall(r"'([^']+)'", texto)
                tarefa = {"name": "consultar_analises", "args": {
                    "medicamento_a": meds[0] if len(meds) >= 2 else "Etoricoxibe",
                    "medicamento_b": meds[1] if len(meds) >= 2 else "Carbonato de Lítio"}}
        elif retornos[-1].name == "consultar_analises" and "recuperar_evidencias" in nomes:
            dados = json.loads(retornos[-1].content)
            if not dados.get("encontrado"):
                meds = re.findall(r"'([^']+)'", texto)
                tarefa = {"name": "recuperar_evidencias", "args": {
                    "medicamentos_lista_atual": meds[:2] if len(meds) >= 2 else ["Etoricoxibe", "Carbonato de Lítio"]}}
        if tarefa and (not nomes or tarefa["name"] in nomes):
            msg = AIMessage(content="", tool_calls=[{**tarefa, "id": "call_" + uuid.uuid4().hex, "type": "tool_call"}])
        else:
            msg = AIMessage(content=str(retornos[-1].content) if retornos else "Nenhuma ferramenta necessaria.")
        return ChatResult(generations=[ChatGeneration(message=msg)])
