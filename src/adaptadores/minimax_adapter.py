"""
Adaptador de cliente para o modelo MiniMax M3 via OpenCode Go ou OpenAI-compatible API.
Atende às tarefas t11 e t12 da Etapa 01.
"""

import os
import time
from typing import Any, Dict, List, Mapping, Optional, Union
from pydantic import BaseModel, Field, ConfigDict

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration


class ConsumoTokensMiniMax(BaseModel):
    """Registro de uso de tokens e custo estimado na tarifa do OpenCode Go."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    custo_estimado_usd: float = 0.0

    @classmethod
    def calcular(cls, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0,
                 tarifa_entrada: float = 0.30, tarifa_cache: float = 0.06,
                 tarifa_saida: float = 1.20) -> "ConsumoTokensMiniMax":
        """
        Tarifa de referência OpenCode Go para MiniMax M3:
        - Entrada normal: US$ 0,30 / 1.000.000 tokens
        - Entrada em cache: US$ 0,06 / 1.000.000 tokens
        - Saída: US$ 1,20 / 1.000.000 tokens (referência Go <=512K; parâmetros configuráveis).
        O resultado é uma estimativa por tokens, não conferência de fatura.
        """
        tokens_normais_entrada = max(0, prompt_tokens - cached_tokens)
        custo_entrada_normal = (tokens_normais_entrada / 1_000_000.0) * tarifa_entrada
        custo_entrada_cache = (cached_tokens / 1_000_000.0) * tarifa_cache
        custo_saida = (completion_tokens / 1_000_000.0) * tarifa_saida
        custo_total = custo_entrada_normal + custo_entrada_cache + custo_saida

        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cached_tokens=cached_tokens,
            custo_estimado_usd=round(custo_total, 6)
        )


class MiniMaxConfig(BaseModel):
    """Configurações de conexão para o MiniMax M3."""
    model_config = ConfigDict(protected_namespaces=())
    api_key: Optional[str] = None
    base_url: str = "https://opencode.ai/inference/go/anthropic/v1"
    model_name: str = "minimax-m3"
    protocolo: str = "anthropic"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout_segundos: float = 30.0

    @classmethod
    def carregar_do_ambiente(cls, env: Optional[Mapping[str, str]] = None) -> "MiniMaxConfig":
        ambiente = env if env is not None else os.environ
        api_key = (ambiente.get("OPENCODE_GO_API_KEY") or ambiente.get("MINIMAX_API_KEY") or "").strip() or None
        base_url = (ambiente.get("OPENCODE_GO_BASE_URL") or "https://opencode.ai/inference/go/anthropic/v1").strip()
        model_name = (ambiente.get("OPENCODE_GO_MODEL") or "minimax-m3").strip()
        protocolo = (ambiente.get("OPENCODE_GO_PROTOCOL") or "anthropic").strip().lower()
        return cls(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            protocolo=protocolo
        )
