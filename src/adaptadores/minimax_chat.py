"""Protocolo Anthropic Messages do MiniMax no Go, integrado ao LangChain."""
import json
import httpx
import uuid
from pydantic import SecretStr, Field
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool


class MiniMaxGoChat(BaseChatModel):
    model_name: str = "minimax-m3"
    base_url: str = "https://opencode.ai/inference/go/anthropic/v1"
    api_key: SecretStr
    max_tokens: int = 2048
    temperature: float = 0.1
    timeout: float = 60
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tipo_adaptador: str = "minimax"
    modo_dummy: bool = False

    @property
    def _llm_type(self):
        return "minimax-go-anthropic"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        schemas = [convert_to_openai_tool(t)["function"] for t in tools]
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=[{"name": t["name"], "description": t.get("description", ""),
                                 "input_schema": t["parameters"]} for t in schemas], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system, conversa = [], []
        for msg in messages:
            if msg.type == "system":
                system.append(str(msg.content))
                continue
            if msg.type == "tool":
                role = "user"
                content = [{"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": str(msg.content)}]
            else:
                role = "assistant" if msg.type == "ai" else "user"
                content = [{"type": "text", "text": str(msg.content)}] if msg.content else []
                for t in getattr(msg, "tool_calls", []):
                    content.append({"type": "tool_use", "id": t["id"], "name": t["name"], "input": t["args"]})
            if conversa and conversa[-1]["role"] == role:
                conversa[-1]["content"].extend(content)
            else:
                conversa.append({"role": role, "content": content})
        payload = {"model": self.model_name, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "messages": conversa, "system": "\n".join(system)}
        if kwargs.get("tools"):
            # LangChain 0.2 create_openai_tools_agent usa bind(tools=...) diretamente,
            # enquanto chamadas modernas usam bind_tools. Aceitar ambos os contratos.
            payload["tools"] = [
                {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                 "input_schema": t["function"]["parameters"]}
                if t.get("type") == "function" else t for t in kwargs["tools"]
            ]
        if stop:
            payload["stop_sequences"] = stop
        if kwargs.get("tool_choice"):
            escolha = kwargs["tool_choice"]
            payload["tool_choice"] = ({"type": "auto"} if escolha == "auto" else
                                      {"type": "any"} if escolha in ("any", "required") else
                                      {"type": "tool", "name": escolha} if isinstance(escolha, str) else escolha)
        from src.agente.execucao_moderna import conferir_prazo, PRAZO_EXECUCAO
        import time
        conferir_prazo()
        prazo = PRAZO_EXECUCAO.get()
        timeout = min(self.timeout, max(.01, prazo - time.monotonic())) if prazo else self.timeout
        # Nunca serializar headers, corpo de erro do provedor ou credenciais.
        try:
            response = httpx.post(self.base_url.rstrip("/") + "/messages", json=payload,
                headers={"x-api-key": self.api_key.get_secret_value(), "anthropic-version": "2023-06-01",
                         "x-opencode-session": self.session_id, "user-agent": "bulas-em-contexto/3.0"},
                timeout=timeout)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"MiniMax: falha de transporte ({type(exc).__name__}).") from None
        if response.status_code != 200:
            try:
                erro = response.json().get("error", {})
                tipo = erro.get("type", "sem_tipo")
                # Mensagens podem ecoar a entrada. Somente tipo curto do protocolo.
                tipo = "".join(c for c in str(tipo) if c.isalnum() or c in "_-")[:60]
            except Exception:
                tipo = "resposta_nao_json"
            raise RuntimeError(f"MiniMax: HTTP {response.status_code} ({tipo}); confira endpoint e schema.")
        data = response.json()
        if data.get("stop_reason") == "max_tokens":
            raise RuntimeError("MiniMax: resposta truncada pelo limite de saída.")
        tool_calls = [{"id": b["id"], "name": b["name"], "args": b["input"], "type": "tool_call"}
                      for b in data.get("content", []) if b.get("type") == "tool_use"]
        texto = "\n".join(b["text"] for b in data.get("content", []) if b.get("type") == "text")
        msg = AIMessage(content=texto, tool_calls=tool_calls,
                        response_metadata={"model": data.get("model"), "usage": data.get("usage", {}),
                                           "stop_reason": data.get("stop_reason")})
        return ChatResult(generations=[ChatGeneration(message=msg)])
