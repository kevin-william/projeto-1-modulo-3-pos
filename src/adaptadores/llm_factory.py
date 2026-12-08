"""
Fábrica de Modelos de Linguagem e Matriz de Capacidades.
Suporta MiniMax M3 (OpenCode Go), Modelo Local (Ollama/vLLM) e Modo Dummy Funcional.
Atende às tarefas t11, t12 e t13 da Etapa 01.
"""

import json
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Type, Union
from pydantic import BaseModel, Field, ConfigDict

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    SystemMessage
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration, ChatGenerationChunk
from langchain_core.runnables import Runnable, RunnableLambda

from langchain_openai import ChatOpenAI

from src.contracts.enums import SeveridadeInteracao, ClassificacaoNLI
from src.adaptadores.minimax_adapter import MiniMaxConfig, ConsumoTokensMiniMax


class ModeloOpenAICompativel(ChatOpenAI):
    tipo_adaptador: str = "local"
    modo_dummy: bool = False


class DummyChatModel(BaseChatModel):
    """
    Modelo de linguagem simulado ('dummy') para testes, CI e desenvolvimento offline.
    Permite validar pipelines, LCEL, JSON estruturado e streaming sem consumir APIs externas.
    """
    model_config = ConfigDict(protected_namespaces=())
    nome_modelo: str = "dummy-chat-model"
    total_tokens_gerados: int = 0
    tipo_adaptador: str = "dummy"
    modo_dummy: bool = True

    @property
    def _llm_type(self) -> str:
        return "dummy-chat"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        from src.adaptadores.modelo_agente_dummy import ChatModelIntegradorTools
        return ChatModelIntegradorTools().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any
    ) -> ChatResult:
        ultimo_texto = messages[-1].content if messages else ""
        
        # Resposta padrão inteligente baseada no conteúdo da entrada
        if "extraia" in str(ultimo_texto).lower() or "interação" in str(ultimo_texto).lower() or "json" in str(ultimo_texto).lower():
            conteudo = json.dumps({
                "id_candidato": "cand_01",
                "medicamento_principal": "Etoricoxibe",
                "medicamento_interagente": "Varfarina",
                "mencao_literal": "O uso de etoricoxibe com varfarina aumentou o tempo de protrombina.",
                "efeito_clinico": "Aumento do tempo de sangramento e risco hemorrágico.",
                "severidade_preliminar": "GRAVE",
                "span_origem_id": "span_teste_01"
            }, ensure_ascii=False)
        else:
            conteudo = "Resposta simulada do DummyChatModel para teste de conformidade de mensagens."

        generation = ChatGeneration(
            message=AIMessage(content=conteudo),
            generation_info={"prompt_tokens": 150, "completion_tokens": 50, "model": self.nome_modelo}
        )
        return ChatResult(generations=[generation])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        resposta = "Resposta simulada token a token para teste de streaming."
        palavras = resposta.split(" ")
        for p in palavras:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=p + " "))
            yield chunk

    def with_structured_output(
        self,
        schema: Union[Dict[str, Any], Type[BaseModel]],
        **kwargs: Any
    ) -> Runnable:
        """Suporte ao padrão de saída estruturada moderno do LangChain."""
        def extrair_estruturado(input_val: Any) -> Any:
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                # Se for Pydantic model
                campos = schema.model_fields.keys()
                dados_exemplo = {}
                for k in campos:
                    if "severidade" in k:
                        dados_exemplo[k] = SeveridadeInteracao.GRAVE
                    elif "classificacao" in k:
                        dados_exemplo[k] = ClassificacaoNLI.SUSTENTADA
                    elif "score" in k or "probabilidade" in k or "confianca" in k:
                        dados_exemplo[k] = 0.95
                    elif k.startswith("id_") or k.endswith("_id") or k == "id":
                        dados_exemplo[k] = "id_teste_01"
                    elif "medicamento" in k:
                        dados_exemplo[k] = "MedicamentoTeste"
                    else:
                        dados_exemplo[k] = "Texto simulado"
                return schema(**dados_exemplo)
            return {"resultado": "sucesso_estruturado"}

        return RunnableLambda(extrair_estruturado)


class MatrizCapacidadesLLM(BaseModel):
    """Matriz de conformidade e capacidades do modelo de linguagem (t12)."""
    model_config = ConfigDict(protected_namespaces=())
    nome_modelo: str
    provedor: str
    suporta_json_estruturado: bool = True
    suporta_historico_turnos: bool = True
    suporta_tool_calling: bool = True
    suporta_streaming: bool = True
    observacoes: str = ""


class LLMFactory:
    """Fábrica de criação de clientes LLM configurável por ambiente."""

    @staticmethod
    def criar_llm(
        tipo: Optional[str] = None,
        temperatura: float = 0.1,
        max_tokens: int = 2048,
        env: Optional[Mapping[str, str]] = None
    ) -> BaseChatModel:
        """
        Instancia o modelo conforme a configuração:
        - 'minimax': MiniMax M3 via OpenCode Go (OpenAI-compatible)
        - 'local': Modelo local (Ollama / vLLM / LM Studio)
        - 'dummy': Modelo simulado determinístico
        """
        if tipo is not None:
            if not isinstance(tipo, str) or not tipo.strip():
                raise ValueError("Argumento explícito para tipo de gerador LLM não pode ser vazio.")
            tipo_efetivo = tipo.strip().lower()
        else:
            from src.config import resolver_configuracao
            cfg = resolver_configuracao(env=env)
            tipo_efetivo = cfg.modo_gerador

        ambiente = env if env is not None else os.environ

        if tipo_efetivo == "minimax":
            config = MiniMaxConfig.carregar_do_ambiente(env=env)
            if not config.api_key:
                raise ValueError(
                    "Chave de API OPENCODE_GO_API_KEY ou MINIMAX_API_KEY não configurada. "
                    "Para testes locais ou CI, utilize MODEL_ADAPTER_TYPE=dummy."
                )
            if config.protocolo == "anthropic":
                from src.adaptadores.minimax_chat import MiniMaxGoChat
                return MiniMaxGoChat(model_name=config.model_name, base_url=config.base_url,
                                     api_key=config.api_key, max_tokens=max_tokens, temperature=temperatura)
            if config.protocolo != "openai":
                raise ValueError("OPENCODE_GO_PROTOCOL deve ser anthropic ou openai.")
            model = ModeloOpenAICompativel(
                model_name=config.model_name,
                openai_api_key=config.api_key,
                openai_api_base=config.base_url,
                temperature=temperatura,
                max_tokens=max_tokens,
                request_timeout=60, max_retries=1
            )
            model.tipo_adaptador = "minimax"
            model.modo_dummy = False
            return model

        elif tipo_efetivo == "local":
            base_url = (ambiente.get("LOCAL_LLM_BASE_URL") or "http://localhost:11434/v1").strip()
            api_key = (ambiente.get("LOCAL_LLM_API_KEY") or "ollama").strip()
            model_name = (ambiente.get("LOCAL_LLM_MODEL_NAME") or "qwen2.5:7b").strip()
            model = ModeloOpenAICompativel(
                model_name=model_name,
                openai_api_key=api_key,
                openai_api_base=base_url,
                temperature=temperatura,
                max_tokens=max_tokens
            )
            model.tipo_adaptador = "local"
            model.modo_dummy = False
            return model

        elif tipo_efetivo == "dummy":
            model = DummyChatModel(nome_modelo="dummy-minimax-m3")
            model.tipo_adaptador = "dummy"
            model.modo_dummy = True
            return model

        else:
            raise ValueError(
                f"Tipo de adaptador LLM desconhecido: '{tipo_efetivo}'. "
                "Opções suportadas: 'minimax', 'local', 'dummy'."
            )

    @staticmethod
    def obter_matriz_capacidades(tipo: str) -> MatrizCapacidadesLLM:
        """Retorna a matriz de capacidades do modelo para documentação e auditoria técnica."""
        if tipo == "minimax":
            return MatrizCapacidadesLLM(
                nome_modelo="minimax-m3",
                provedor="OpenCode Go / MiniMax",
                suporta_json_estruturado=True,
                suporta_historico_turnos=True,
                suporta_tool_calling=True,
                suporta_streaming=False,
                observacoes="Adaptador Anthropic Messages; invoke e tool calling. Sem streaming incremental neste adaptador. Uso Go registrado pelo provedor, sem inferir desconto na assinatura."
            )
        elif tipo == "local":
            return MatrizCapacidadesLLM(
                nome_modelo=os.getenv("LOCAL_LLM_MODEL_NAME", "qwen2.5:7b"),
                provedor="Ollama / vLLM local",
                suporta_json_estruturado=True,
                suporta_historico_turnos=True,
                suporta_tool_calling=True,
                suporta_streaming=True,
                observacoes="Execução offline sem custo de token, dependente do hardware local do Windows."
            )
        else:
            return MatrizCapacidadesLLM(
                nome_modelo="dummy-chat-model",
                provedor="Simulador Interno",
                suporta_json_estruturado=True,
                suporta_historico_turnos=True,
                suporta_tool_calling=True,
                suporta_streaming=True,
                observacoes="Execução determinística para validação de contratos, testes de unidade e CI/CD."
            )
