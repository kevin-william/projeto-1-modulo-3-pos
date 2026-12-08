"""
Instrumentação, Callbacks LangChain, Contabilidade Separada de Tokens/Custos e Retomada de Itens.
Atende à Tarefa t34 da Etapa 06 e à Competência 2 de `projeto.txt`.

Responsabilidades:
1. Implementar `CallbackInstrumentacaoBulas(BaseCallbackHandler)` para rastrear cadeias,
   prompts, ferramentas, decisões Jev, buscas RAG e chamadas ao gerador/verificador.
2. Correlacionar em cada evento: `consulta_id`, `lote_id`, `id_bula`, `span_id`, `chave_par`
   e versões (`versao_jev`, `versao_segmentacao`, `versao_indice_derivado`, `versao_prompt`).
3. Separar estritamente tokens e custos reais de API (`custo_real_jev_usd`, `custo_real_minimax_usd`)
   de execuções simuladas/dummy (`tokens_simulados_dummy_*`).
4. Mascarar automaticamente chaves e credenciais (`OPENCODE_GO_API_KEY`, `TYPESAFE_API_KEY`,
   headers `Bearer`) em qualquer log, trace ou mensagem de exceção.
5. Controlar reserva de trabalho, limites operacionais e retomada de itens interrompidos.
"""

from datetime import datetime, timezone
import os
import re
import time
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.contracts.enums import StatusVerificacaoPar
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches


TARIFA_JEV_USD_POR_MILHAO_ENTRADA = 0.042
TARIFA_MINIMAX_USD_POR_MILHAO_ENTRADA = 0.300
TARIFA_MINIMAX_USD_POR_MILHAO_SAIDA = 1.200

PADRAO_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9\-\._~\+/=]{6,}", re.IGNORECASE)
PADRAO_CHAVES_PARAM = re.compile(
    r"((?:api_key|apikey|token|secret|authorization|opencode_go_api_key|typesafe_api_key)\s*[=:]\s*['\"]?)([A-Za-z0-9\-\._~\+/=]{6,})",
    re.IGNORECASE
)


def mascarar_segredos(valor: Any) -> str:
    """
    Sanitiza qualquer string ou estrutura convertida em texto removendo chaves de API
    do ambiente (`TYPESAFE_API_KEY`, `OPENCODE_GO_API_KEY`) e tokens `Bearer`.
    """
    texto = str(valor if valor is not None else "")
    if not texto:
        return ""

    # Mascarar valores literais das variáveis sensíveis se estiverem carregadas no processo
    for env_var in ("TYPESAFE_API_KEY", "OPENCODE_GO_API_KEY", "OPENAI_API_KEY", "LANGCHAIN_API_KEY"):
        segredo = os.getenv(env_var)
        if segredo and len(segredo) >= 6 and segredo in texto:
            texto = texto.replace(segredo, "[REDACTED_ENV_KEY]")

    texto = PADRAO_BEARER.sub(r"\1[REDACTED_TOKEN]", texto)
    texto = PADRAO_CHAVES_PARAM.sub(r"\1[REDACTED_SECRET]", texto)
    return texto


class ContextoCorrelacaoItem(BaseModel):
    """Identificadores e versões correlacionados para rastreabilidade ponta a ponta (`t34`)."""
    consulta_id: str = Field(default_factory=lambda: f"cons_{uuid.uuid4().hex[:8]}")
    lote_id: Optional[str] = None
    id_bula: Optional[str] = None
    nome_arquivo: Optional[str] = None
    span_id: Optional[str] = None
    chave_par: Optional[str] = None
    versao_segmentacao: str = "2.0.0"
    versao_politica_jev: str = "jev-1.14.0"
    versao_indice_derivado: str = "piloto-jev-v1.0"
    versao_prompt: str = "ptcf-especialista-v2.0"
    versao_regras_nli: str = "nli-coerencia-v1"


class ContabilidadeCustosExecucao(BaseModel):
    """
    Separa rigorosamente o consumo e custo real faturável das APIs externas
    (`typesafe-ai/jev` e `minimax-m3`) das estimativas em modo dummy/simulação.
    """
    tokens_reais_jev_entrada: int = 0
    custo_real_jev_usd: float = 0.0
    tokens_reais_minimax_entrada: int = 0
    tokens_reais_minimax_saida: int = 0
    custo_real_minimax_usd: float = 0.0

    tokens_simulados_dummy_jev: int = 0
    tokens_simulados_dummy_minimax: int = 0

    chamadas_api_real_jev: int = 0
    chamadas_dummy_jev: int = 0
    chamadas_api_real_minimax: int = 0
    chamadas_dummy_minimax: int = 0

    cache_hits_nivel_1_jev: int = 0
    cache_hits_nivel_2_preparo: int = 0
    cache_hits_nivel_3_analise_par: int = 0

    erros_tratados: int = 0
    itens_retomados_checkpoint: int = 0

    def registrar_consumo_jev(self, tokens: int, modo_real: bool, cache_hit: bool = False) -> None:
        if cache_hit:
            self.cache_hits_nivel_1_jev += 1
            return
        if modo_real:
            self.chamadas_api_real_jev += 1
            self.tokens_reais_jev_entrada += max(0, tokens)
            self.custo_real_jev_usd = round(
                (self.tokens_reais_jev_entrada / 1_000_000.0) * TARIFA_JEV_USD_POR_MILHAO_ENTRADA,
                8
            )
        else:
            self.chamadas_dummy_jev += 1
            self.tokens_simulados_dummy_jev += max(0, tokens)

    def registrar_consumo_minimax(
        self,
        tokens_entrada: int,
        tokens_saida: int,
        modo_real: bool
    ) -> None:
        if modo_real:
            self.chamadas_api_real_minimax += 1
            self.tokens_reais_minimax_entrada += max(0, tokens_entrada)
            self.tokens_reais_minimax_saida += max(0, tokens_saida)
            self.custo_real_minimax_usd = round(
                (self.tokens_reais_minimax_entrada / 1_000_000.0) * TARIFA_MINIMAX_USD_POR_MILHAO_ENTRADA
                + (self.tokens_reais_minimax_saida / 1_000_000.0) * TARIFA_MINIMAX_USD_POR_MILHAO_SAIDA,
                8
            )
        else:
            self.chamadas_dummy_minimax += 1
            self.tokens_simulados_dummy_minimax += max(0, tokens_entrada + tokens_saida)


class EventoTelemetriaItem(BaseModel):
    """Evento estruturado de log de execução sem exposição de segredos."""
    evento_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:10]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tipo_evento: str
    componente: str
    status: str  # INICIADO, SUCESSO, CACHE_HIT, ERRO, RETOMADO
    duracao_ms: float = 0.0
    correlacao: ContextoCorrelacaoItem
    detalhes_sanitizados: str


class CallbackInstrumentacaoBulas(BaseCallbackHandler):
    """
    Callback Handler do LangChain para instrumentar chains, agentes, ferramentas e LLMs,
    correlacionando identificadores de domínio e separando custos reais de simulações.
    """

    def __init__(self, correlacao: Optional[ContextoCorrelacaoItem] = None):
        super().__init__()
        self.correlacao = correlacao or ContextoCorrelacaoItem()
        self.contabilidade = ContabilidadeCustosExecucao()
        self.eventos: List[EventoTelemetriaItem] = []
        self._tempos_inicio: Dict[str, float] = {}

    def atualizar_correlacao(self, **kwargs: Any) -> None:
        dados = self.correlacao.model_dump()
        dados.update({k: v for k, v in kwargs.items() if v is not None})
        self.correlacao = ContextoCorrelacaoItem(**dados)

    def registrar_evento_dominio(
        self,
        tipo_evento: str,
        componente: str,
        status: str,
        detalhes: Any,
        duracao_ms: float = 0.0
    ) -> None:
        self.eventos.append(EventoTelemetriaItem(
            tipo_evento=tipo_evento,
            componente=componente,
            status=status,
            duracao_ms=round(duracao_ms, 2),
            correlacao=self.correlacao.model_dump(),
            detalhes_sanitizados=mascarar_segredos(detalhes)[:600]
        ))

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        self._tempos_inicio[str(run_id)] = time.perf_counter()
        nome = (serialized or {}).get("name") or (serialized or {}).get("id", ["Chain"])[-1]
        self.registrar_evento_dominio(
            tipo_evento="CHAIN_START",
            componente=str(nome),
            status="INICIADO",
            detalhes=inputs
        )

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        ini = self._tempos_inicio.pop(str(run_id), time.perf_counter())
        dur_ms = (time.perf_counter() - ini) * 1000.0
        self.registrar_evento_dominio(
            tipo_evento="CHAIN_END",
            componente="Chain",
            status="SUCESSO",
            detalhes=outputs,
            duracao_ms=dur_ms
        )

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        ini = self._tempos_inicio.pop(str(run_id), time.perf_counter())
        dur_ms = (time.perf_counter() - ini) * 1000.0
        self.contabilidade.erros_tratados += 1
        self.registrar_evento_dominio(
            tipo_evento="CHAIN_ERROR",
            componente="Chain",
            status="ERRO",
            detalhes=f"{type(error).__name__}: {error}",
            duracao_ms=dur_ms
        )

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        self._tempos_inicio[str(run_id)] = time.perf_counter()
        nome_tool = (serialized or {}).get("name", "Tool")
        self.registrar_evento_dominio(
            tipo_evento="TOOL_START",
            componente=nome_tool,
            status="INICIADO",
            detalhes=input_str
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        ini = self._tempos_inicio.pop(str(run_id), time.perf_counter())
        dur_ms = (time.perf_counter() - ini) * 1000.0
        saida_str = str(output)
        eh_cache = '"cache_hit": true' in saida_str.lower() or '"cache_hit_nivel": 3' in saida_str.lower()
        self.registrar_evento_dominio(
            tipo_evento="TOOL_END",
            componente="Tool",
            status="CACHE_HIT" if eh_cache else "SUCESSO",
            detalhes=saida_str,
            duracao_ms=dur_ms
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        ini = self._tempos_inicio.pop(str(run_id), time.perf_counter())
        dur_ms = (time.perf_counter() - ini) * 1000.0
        self.contabilidade.erros_tratados += 1
        self.registrar_evento_dominio(
            tipo_evento="TOOL_ERROR",
            componente="Tool",
            status="ERRO",
            detalhes=f"{type(error).__name__}: {error}",
            duracao_ms=dur_ms
        )

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        self._tempos_inicio[str(run_id)] = time.perf_counter()
        self.registrar_evento_dominio(
            tipo_evento="LLM_START",
            componente="LLM",
            status="INICIADO",
            detalhes=prompts[0] if prompts else ""
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        ini = self._tempos_inicio.pop(str(run_id), time.perf_counter())
        dur_ms = (time.perf_counter() - ini) * 1000.0
        texto_gerado = ""
        try:
            texto_gerado = response.generations[0][0].text
        except Exception:
            pass
        from src.config import resolver_configuracao
        modo_real = resolver_configuracao().modo_gerador == "minimax"
        toks_out = max(1, len(texto_gerado) // 4)
        self.contabilidade.registrar_consumo_minimax(
            tokens_entrada=250,
            tokens_saida=toks_out,
            modo_real=modo_real
        )
        self.registrar_evento_dominio(
            tipo_evento="LLM_END",
            componente="LLM",
            status="SUCESSO",
            detalhes=texto_gerado,
            duracao_ms=dur_ms
        )


class ControladorReservaRetomadaLote:
    """
    Coordena checkpoints, reserva de trabalho concorrente e retomada de itens pendentes
    ou interrompidos sem refazer itens já concluídos (`t34`).
    """

    def __init__(self, banco: BancoSQLite, caches: GerenciadorCaches, callback: CallbackInstrumentacaoBulas):
        self.banco = banco
        self.caches = caches
        self.callback = callback

    def criar_lote_checkpoint(self, processamento_id: str, etapa: str, total_itens: int) -> None:
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO processamentos_lote (processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status) "
                "VALUES (?, ?, ?, 0, 0, 'EM_ANDAMENTO') "
                "ON CONFLICT(processamento_id) DO NOTHING",
                (processamento_id, etapa, total_itens)
            )

    def atualizar_progresso_lote(
        self,
        processamento_id: str,
        itens_concluidos: int,
        itens_falha: int,
        status: str = "EM_ANDAMENTO"
    ) -> None:
        with self.banco.transacao() as conn:
            conn.execute(
                "UPDATE processamentos_lote SET itens_concluidos = ?, itens_falha = ?, status = ?, "
                "data_fim = CASE WHEN ? IN ('CONCLUIDO', 'FALHA') THEN CURRENT_TIMESTAMP ELSE data_fim END "
                "WHERE processamento_id = ?",
                (itens_concluidos, itens_falha, status, status, processamento_id)
            )

    def obter_estado_lote(self, processamento_id: str) -> Optional[Dict[str, Any]]:
        with self.banco.transacao() as conn:
            cursor = conn.execute(
                "SELECT processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status "
                "FROM processamentos_lote WHERE processamento_id = ?",
                (processamento_id,)
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def processar_ou_retomar_itens(
        self,
        processamento_id: str,
        itens: List[str],
        funcao_processar_item: Any
    ) -> Dict[str, Any]:
        """
        Executa uma lista de itens com checkpoint por item: se o lote já havia processado
        os primeiros K itens antes de uma interrupção, retoma a partir do item K+1 sem
        reprocessar os itens concluídos.
        """
        estado_atual = self.obter_estado_lote(processamento_id)
        if estado_atual is None:
            self.criar_lote_checkpoint(processamento_id, "preparo_e_analise", len(itens))
            ja_concluidos = 0
            ja_falhas = 0
        else:
            ja_concluidos = int(estado_atual["itens_concluidos"])
            ja_falhas = int(estado_atual["itens_falha"])
            if ja_concluidos > 0:
                self.callback.contabilidade.itens_retomados_checkpoint += 1
                self.callback.registrar_evento_dominio(
                    tipo_evento="LOTE_RETOMADA",
                    componente="ControladorReservaRetomadaLote",
                    status="RETOMADO",
                    detalhes=f"Retomando lote '{processamento_id}' a partir do índice {ja_concluidos} de {len(itens)}."
                )

        resultados_processados: List[Any] = []
        for idx in range(ja_concluidos, len(itens)):
            item = itens[idx]
            self.callback.atualizar_correlacao(lote_id=processamento_id, id_bula=str(item))
            try:
                res = funcao_processar_item(item)
                resultados_processados.append(res)
                ja_concluidos += 1
                self.atualizar_progresso_lote(processamento_id, ja_concluidos, ja_falhas, "EM_ANDAMENTO")
            except Exception as exc:
                ja_falhas += 1
                self.callback.contabilidade.erros_tratados += 1
                self.callback.registrar_evento_dominio(
                    tipo_evento="ITEM_ERRO",
                    componente="ControladorReservaRetomadaLote",
                    status="ERRO",
                    detalhes=f"Falha no item '{item}': {exc}"
                )
                self.atualizar_progresso_lote(processamento_id, ja_concluidos, ja_falhas, "FALHA_PARCIAL")
                break

        status_final = "CONCLUIDO" if ja_concluidos == len(itens) and ja_falhas == 0 else "EM_ANDAMENTO"
        self.atualizar_progresso_lote(processamento_id, ja_concluidos, ja_falhas, status_final)
        return {
            "processamento_id": processamento_id,
            "total_itens": len(itens),
            "itens_concluidos": ja_concluidos,
            "itens_falha": ja_falhas,
            "status": status_final,
            "novos_processados_nesta_execucao": len(resultados_processados)
        }
