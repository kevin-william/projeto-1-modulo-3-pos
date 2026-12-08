"""
Demonstração dos Modos de Execução da Interface Runnable (t23).
Cobre invoke (chamada única), batch (lotes com controle de concorrência) e stream (token a token).
"""

import time
from typing import Any, Dict, Iterator, List, Optional
from langchain_core.runnables import Runnable, RunnableConfig

from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata


def executar_invoke(
    chain: Runnable,
    entrada: Dict[str, Any]
) -> Dict[str, Any]:
    """Executa uma chamada síncrona única (invoke) medindo latência."""
    inicio = time.perf_counter()
    resultado = chain.invoke(entrada)
    duracao_ms = (time.perf_counter() - inicio) * 1000

    return {
        "modo": "invoke",
        "entrada": entrada,
        "resultado": resultado,
        "latencia_ms": round(duracao_ms, 2)
    }


def executar_batch(
    chain: Runnable,
    entradas: List[Dict[str, Any]],
    max_concorrencia: int = 3
) -> Dict[str, Any]:
    """
    Executa o processamento em lote com concorrência limitada via max_concurrency.
    Evita exceder cotas de taxa (rate limits) e sobrecarregar o gateway de inferência.
    """
    config: RunnableConfig = {"max_concurrency": max_concorrencia}
    inicio = time.perf_counter()
    resultados = chain.batch(entradas, config=config)
    duracao_ms = (time.perf_counter() - inicio) * 1000

    return {
        "modo": "batch",
        "total_itens": len(entradas),
        "max_concorrencia": max_concorrencia,
        "resultados": resultados,
        "duracao_total_ms": round(duracao_ms, 2)
    }


def executar_stream_com_fronteira(
    modelo_llm: Any,
    prompt_formatado: Any
) -> Iterator[str]:
    """
    Executa o streaming token a token do modelo.
    REGRA DE SEGURANÇA CLÍNICA: Os fragmentos parciais são estritamente intermediários;
    nenhum fragmento preliminar de streaming é exibido ou gravado como interação verificada
    antes da validação completa do JSON pelo parser.
    """
    for chunk in modelo_llm.stream(prompt_formatado):
        conteudo = getattr(chunk, "content", str(chunk))
        if conteudo:
            yield conteudo
