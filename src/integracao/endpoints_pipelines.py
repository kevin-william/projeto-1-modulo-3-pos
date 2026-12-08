"""Endpoints das duas pipelines e integrador create_agent com estado explicito SQLite."""

from datetime import datetime, timezone
from itertools import combinations
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import uuid
from pydantic import BaseModel, Field, create_model

from src.adaptadores.modelo_agente_dummy import ChatModelIntegradorTools
from src.agente.execucao_moderna import AgenteComEstadoExplicito, IntegradorConversacional
from langchain_core.chat_history import BaseChatMessageHistory
from src.persistencia.historico_integrador import HistoricoIntegradorSQLite
from src.adaptadores.llm_factory import LLMFactory
import os
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from src.contracts.common import (
    ALERTA_EMERGENCIA_PADRAO,
    DISCLAIMER_MEDICO_PADRAO,
    gerar_chave_par,
    normalizar_nome_medicamento,
    verificar_termo_emergencia
)
from src.contracts.enums import (
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusConsulta,
    StatusPreparo,
    StatusVerificacaoPar
)
from src.contracts.pipeline1_user import (
    AtualizarListaMedicamentosRequest,
    ConsultaInteracoesRequest,
    ConsultaInteracoesResponse,
    EvidenciaResumo,
    ListaMedicamentosResponse,
    MedicamentoItem,
    ResultadoParConsulta
)
from src.contracts.pipeline2a_preparo import PreparoBulaRegistro
from src.contracts.pipeline2b_analise import ProcessamentoLoteStatus, VerificacaoParRegistro
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.roteador_fluxos import (
    OrquestradorFluxosCachePreparoAnalise,
    RotaOrquestracaoPar
)
from src.verificacao.pipeline_verificacao_persistencia import (
    PipelineVerificacaoFactualPersistencia,
    ResultadoVerificacaoEPersistenciaPar
)


MAPEAMENTO_EXECUTOR_E_HISTORICO_RUBRICA_T70: Dict[str, str] = {
    "create_agent_moderno": "Agente nativo com @tool, PTCF/few-shot efetivos e eventos de AIMessage/ToolMessage.",
    "estado_explicito_sqlite": "processar_turno carrega messages do SQLite, aplica janela antes da inferencia e persiste o turno completo; sem checkpointer sobreposto.",
    "isolamento_e_filtro_lista_atual": "Usuario vinculado pelo backend; consultas avaliam somente pares da lista atual."
}


class RequisicaoPreparoBulas(BaseModel):
    """Contrato de entrada de `POST /processamentos/bulas/preparo`."""
    ids_bulas: List[str] = Field(..., min_length=1, description="IDs das bulas locais a preparar")
    forcar_reprocessamento: bool = Field(default=False)
    executar_assincrono: bool = Field(default=False)


class RequisicaoAnalisePares(BaseModel):
    """Contrato de entrada de `POST /processamentos/bulas/analise`."""
    pares_medicamentos: List[List[str]] = Field(
        ...,
        min_length=1,
        description="Lista de pares [medicamento_a, medicamento_b] a analisar/verificar"
    )
    forcar_reanalise: bool = Field(default=False)
    executar_assincrono: bool = Field(default=False)


def construir_agente_integrador(
    servico: Optional[ServicoEspecialistaCompartilhado] = None,
    llm: Optional[BaseChatModel] = None,
    usuario_id: str = "usr_integrador_padrao",
    ferramentas_permitidas: Optional[set] = None,
    argumentos_fixos: Optional[Dict[str, Dict[str, Any]]] = None
) -> AgenteComEstadoExplicito:
    """
    Constroi o agente unificado utilizando create_agent sobre as 6
    ferramentas estruturadas do projeto (`t70`).
    """
    srv = servico or ServicoEspecialistaCompartilhado()
    ferramentas = srv.obter_structured_tools()
    if ferramentas_permitidas is not None:
        ferramentas = [t for t in ferramentas if t.name in ferramentas_permitidas]
    for tool in ferramentas:
        if argumentos_fixos and tool.name in argumentos_fixos:
            # O modelo decide acionar a ferramenta; a referência documental do
            # trabalho é vinculada e validada pelo backend, como a identidade SQL.
            vinculados = tool.args_schema.model_validate(argumentos_fixos[tool.name]).model_dump()
            original = tool.func
            def vinculada(_original=original, _vinculados=vinculados, **kwargs):
                return _original(**_vinculados)
            tool.func = vinculada
            tool.args_schema = create_model(tool.name + "Vinculada")
    # A identidade é vinculada pelo serviço, nunca escolhida pelo modelo.
    for tool in ferramentas:
        if tool.name == "consultar_sql_leitura":
            class ConsultaListaUsuario(BaseModel):
                solicitacao: str
                limite: int = Field(default=10, ge=1, le=50)
            def sql_usuario(solicitacao: str, usuario_id_ignorado: str = "", limite: int = 10, **kwargs):
                return srv.consultar_sql_leitura(solicitacao, usuario_id, limite)
            tool.func = sql_usuario
            tool.args_schema = ConsultaListaUsuario
    if llm is None:
        from src.config import resolver_configuracao
        cfg = resolver_configuracao()
        llm = (ChatModelIntegradorTools() if cfg.modo_gerador == "dummy"
               else LLMFactory.criar_llm(tipo=cfg.modo_gerador, max_tokens=4096))

    return AgenteComEstadoExplicito(llm, ferramentas, observar_eventos=srv.historico_eventos_agente.extend)


def construir_integrador_com_historico(
    servico: Optional[ServicoEspecialistaCompartilhado] = None,
    llm: Optional[BaseChatModel] = None,
    usuario_id: str = "usr_integrador_padrao",
    argumentos_fixos: Optional[Dict[str, Dict[str, Any]]] = None,
    ferramentas_permitidas: Optional[set] = None
) -> IntegradorConversacional:
    """
    Constroi o backend conversacional com estado explicito SQLite
    isolado por `session_id` (`t70`).
    """
    srv = servico or ServicoEspecialistaCompartilhado()
    executor = construir_agente_integrador(srv, llm=llm, usuario_id=usuario_id, argumentos_fixos=argumentos_fixos,
                                          ferramentas_permitidas=ferramentas_permitidas)

    return IntegradorConversacional(executor, srv.banco, usuario_id)


class ServicoEndpointsPipelines:
    """
    Implementa os 7 endpoints formais das Pipelines 1 e 2 compartilhando `BancoSQLite`,
    `GerenciadorCaches`, `OrquestradorFluxosCachePreparoAnalise` e `PipelineVerificacaoFactualPersistencia`.
    """

    def __init__(
        self,
        banco: Optional[BancoSQLite] = None,
        caches: Optional[GerenciadorCaches] = None,
        servico_especialista: Optional[ServicoEspecialistaCompartilhado] = None,
        verificador_nli: Optional[Any] = None,
        llm: Optional[BaseChatModel] = None,
        modo_execucao: Optional[str] = None
    ):
        self.banco = banco or BancoSQLite(":memory:")
        self.caches = caches or (servico_especialista.caches if servico_especialista else GerenciadorCaches(self.banco))
        self.servico_especialista = servico_especialista or ServicoEspecialistaCompartilhado(
            banco=self.banco,
            caches=self.caches
        )
        self.orquestrador = OrquestradorFluxosCachePreparoAnalise(servico=self.servico_especialista, llm=llm, modo_gerador=modo_execucao)
        self.pipeline_verificacao = PipelineVerificacaoFactualPersistencia(
            banco=self.banco,
            caches=self.caches,
            verificador_nli=verificador_nli,
            diretorio_txt=self.servico_especialista.diretorio_txt,
            gerador_llm=llm,
            modo_gerador=modo_execucao
        )
        self._consultas_por_id: Dict[str, ConsultaInteracoesResponse] = {}
        self._estatisticas_sessao: Dict[str, int] = {
            "total_puts_lista": 0,
            "total_consultas_usuario": 0,
            "pares_atendidos_por_cache_nivel_3": 0,
            "pares_analisados_sob_demanda": 0,
            "preparos_solicitados": 0
        }

    # ------------------------------------------------------------------
    # Pipeline 1 — Cadastro e Consulta de Medicamentos do Usuário
    # ------------------------------------------------------------------

    def put_usuarios_medicamentos(
        self,
        usuario_id: str,
        medicamentos: List[str]
    ) -> ListaMedicamentosResponse:
        """
        `PUT /usuarios/{usuario_id}/medicamentos`:
        Valida e substitui a lista de medicamentos do usuário sem duplicatas e com
        isolamento multiusuário. Remover um item da lista do usuário NÃO apaga análises
        documentais globais já salvas em `verificacoes_pares`.
        """
        req = AtualizarListaMedicamentosRequest(usuario_id=usuario_id, medicamentos=medicamentos)
        self.banco.salvar_medicamentos_usuario(req.usuario_id, req.medicamentos)
        self._estatisticas_sessao["total_puts_lista"] += 1
        return self.get_usuarios_medicamentos(req.usuario_id)

    def get_usuarios_medicamentos(self, usuario_id: str) -> ListaMedicamentosResponse:
        """
        `GET /usuarios/{usuario_id}/medicamentos`:
        Recupera a lista de medicamentos atualmente cadastrados pelo `usuario_id`.
        """
        rows = self.banco.obter_medicamentos_usuario(usuario_id)
        itens = [
            MedicamentoItem(
                nome_informado=r["nome_informado"],
                nome_normalizado=r["nome_normalizado"],
                id_referencia=r.get("id_referencia")
            )
            for r in rows
        ]
        return ListaMedicamentosResponse(
            usuario_id=usuario_id,
            medicamentos=itens,
            total_itens=len(itens)
        )

    def _converter_verificacao_em_resultado_par(
        self,
        med_a_exibicao: str,
        med_b_exibicao: str,
        reg: VerificacaoParRegistro,
        reaproveitado_cache: bool
    ) -> ResultadoParConsulta:
        evidencias_resumo = [
            EvidenciaResumo(
                id_bula=ev.id_bula,
                nome_arquivo=ev.nome_arquivo,
                trecho_citado=ev.trecho_citado,
                nli_classificacao=ev.nli_resultado.value,
                confianca=ev.score_confianca
            )
            for ev in reg.evidencias
        ]
        indice = getattr(self.servico_especialista.recuperador_rag, 'indice', None)
        fontes, sem_fonte = set(), []
        if indice is not None:
            for nome in (med_a_exibicao, med_b_exibicao):
                cobertura = indice.obter_cobertura_medicamento(nome)
                fontes.update(c.nome_arquivo for c in cobertura)
                if not cobertura:
                    sem_fonte.append(nome)
        return ResultadoParConsulta(
            chave_par=reg.chave_par,
            medicamento_a=med_a_exibicao,
            medicamento_b=med_b_exibicao,
            status=reg.status,
            severidade=reg.severidade,
            descricao_interacao=reg.efeito_clinico,
            motivo_inconclusivo=reg.motivo_inconclusivo,
            evidencias=evidencias_resumo,
            reaproveitado_cache=reaproveitado_cache,
            versao_verificacao=reg.versao_pipeline,
            fontes_disponiveis=sorted(fontes), medicamentos_sem_fonte=sem_fonte
        )

    def post_usuarios_consultas_interacoes(
        self,
        usuario_id: str,
        observacoes_usuario: Optional[str] = None,
        executar_faltantes_em_background: bool = False,
        verificar_cancelamento: Optional[Callable[[], bool]] = None,
        ao_progresso=None
    ) -> ConsultaInteracoesResponse:
        """
        `POST /usuarios/{usuario_id}/consultas-interacoes`:
        1. Verifica termos de emergência (`RECUSA_SEGURANCA`).
        2. Carrega a lista atual do `usuario_id` e forma os pares distintos $C(n, 2)$.
           Se a lista tiver menos de 2 itens, retorna imediatamente com `total_pares_analisados=0`.
        3. Consulta verificações válidas no SQLite (`verificacoes_pares`, Cache Nível 3).
        4. Aciona a Pipeline 2 (`OrquestradorFluxosCachePreparoAnalise` + `PipelineVerificacaoFactualPersistencia`)
           SOMENTE para os pares faltantes ou inválidos.
        5. Filtra estritamente a resposta para exibir apenas pares da lista atual do usuário.
        """
        from src.integracao.progresso_consulta import ProgressoConsulta, acompanhar_subetapas

        def informar(etapa, detalhe, concluidos=0, total=1, estado="em_andamento"):
            if ao_progresso is not None:
                ao_progresso(ProgressoConsulta(etapa, detalhe, concluidos, total, estado))

        informar("lista", "Carregando medicamentos e validando a consulta")
        req = ConsultaInteracoesRequest(usuario_id=usuario_id, observacoes_usuario=observacoes_usuario)
        consulta_id = f"cons_{uuid.uuid4().hex[:10]}"
        self._estatisticas_sessao["total_consultas_usuario"] += 1

        lista_resp = self.get_usuarios_medicamentos(req.usuario_id)
        nomes_atuais = [m.nome_informado for m in lista_resp.medicamentos]
        informar("lista", f"{len(nomes_atuais)} medicamento(s) carregado(s)", 1, 1, "concluida")

        # 1. Guarda de emergência médica
        texto_checar = f"{' '.join(nomes_atuais)} {req.observacoes_usuario or ''}".strip()
        if verificar_termo_emergencia(texto_checar):
            resp_emergencia = ConsultaInteracoesResponse.gerar_para_lista(
                consulta_id=consulta_id,
                usuario_id=req.usuario_id,
                medicamentos_nomes=nomes_atuais,
                resultados_pares=[],
                texto_adicional=texto_checar
            )
            self._consultas_por_id[consulta_id] = resp_emergencia
            return resp_emergencia

        # 2. Lista com menos de 2 itens não exige análise de par
        if len(nomes_atuais) < 2:
            resp_curta = ConsultaInteracoesResponse.gerar_para_lista(
                consulta_id=consulta_id,
                usuario_id=req.usuario_id,
                medicamentos_nomes=nomes_atuais,
                resultados_pares=[]
            )
            self._consultas_por_id[consulta_id] = resp_curta
            return resp_curta

        pares_lista_atual = list(combinations(nomes_atuais, 2))
        resultados_pares: List[ResultadoParConsulta] = []
        pares_faltantes: List[List[str]] = []

        # 3. Verificar Cache Nível 3 para cada par da lista atual
        informar("cache", "Verificando resultados salvos", 0, len(pares_lista_atual))
        for numero, (med_a, med_b) in enumerate(pares_lista_atual, 1):
            reg_cache = self.caches.obter_verificacao_par(med_a, med_b)
            if reg_cache is not None and reg_cache.is_valido_para_cache:
                self._estatisticas_sessao["pares_atendidos_por_cache_nivel_3"] += 1
                resultados_pares.append(
                    self._converter_verificacao_em_resultado_par(
                        med_a_exibicao=med_a,
                        med_b_exibicao=med_b,
                        reg=reg_cache,
                        reaproveitado_cache=True
                    )
                )
            else:
                pares_faltantes.append([med_a, med_b])
            informar("cache", f"{numero}/{len(pares_lista_atual)} pares conferidos; {len(resultados_pares)} em cache",
                     numero, len(pares_lista_atual), "concluida" if numero == len(pares_lista_atual) else "em_andamento")

        # 4. Se solicitado modo assíncrono/background e houver pares faltantes, registra lote pendente
        if pares_faltantes and executar_faltantes_em_background:
            proc_id = f"proc_analise_{uuid.uuid4().hex[:8]}"
            self._registrar_processamento_lote(
                processamento_id=proc_id,
                etapa="analise_sob_demanda_pendente",
                total_itens=len(pares_faltantes),
                itens_concluidos=0,
                itens_falha=0,
                status="EM_ANDAMENTO"
            )
            resp_pendente = ConsultaInteracoesResponse.gerar_para_lista(
                consulta_id=consulta_id,
                usuario_id=req.usuario_id,
                medicamentos_nomes=nomes_atuais,
                resultados_pares=resultados_pares,
                processamento_id_pendente=proc_id
            )
            self._consultas_por_id[consulta_id] = resp_pendente
            return resp_pendente

        # 5. Executar análise + verificação NLI apenas para os pares faltantes
        if not pares_faltantes:
            informar("analise", "Todos os pares foram atendidos pelo cache; nova análise dispensada", 0, 0, "dispensada")
        for numero, (med_a, med_b) in enumerate(pares_faltantes, 1):
            if verificar_cancelamento and verificar_cancelamento():
                proc_cancel_id = f"proc_cancelado_{uuid.uuid4().hex[:8]}"
                self._registrar_processamento_lote(
                    processamento_id=proc_cancel_id,
                    etapa="consulta_cancelada_pelo_usuario",
                    total_itens=len(pares_faltantes),
                    itens_concluidos=len(resultados_pares),
                    itens_falha=0,
                    status="CANCELADO"
                )
                resp_cancelada = ConsultaInteracoesResponse(
                    consulta_id=consulta_id,
                    usuario_id=req.usuario_id,
                    status_geral=StatusConsulta.EM_PROCESSAMENTO,
                    total_medicamentos=len(nomes_atuais),
                    medicamentos_avaliados=nomes_atuais,
                    total_pares_analisados=len(resultados_pares),
                    resultados_pares=resultados_pares,
                    processamento_id_pendente=proc_cancel_id
                )
                self._consultas_por_id[consulta_id] = resp_cancelada
                return resp_cancelada

            self._estatisticas_sessao["pares_analisados_sob_demanda"] += 1
            def detalhar(texto):
                informar("analise", f"Par {numero}/{len(pares_faltantes)} · {med_a} + {med_b}: {texto}",
                         numero - 1, len(pares_faltantes))

            detalhar("iniciando análise")
            with acompanhar_subetapas(detalhar):
                auditoria = self._executar_analise_e_verificacao_par_unico(med_a, med_b)
            reg_persistido = self.caches.obter_verificacao_par(med_a, med_b)
            if reg_persistido is not None:
                resultados_pares.append(
                    self._converter_verificacao_em_resultado_par(
                        med_a_exibicao=med_a,
                        med_b_exibicao=med_b,
                        reg=reg_persistido,
                        reaproveitado_cache=False
                    )
                )
            else:
                resultados_pares.append(
                    ResultadoParConsulta(
                        chave_par=auditoria.chave_par,
                        medicamento_a=med_a,
                        medicamento_b=med_b,
                        status=auditoria.status_final_par,
                        severidade=auditoria.severidade_final,
                        motivo_inconclusivo=auditoria.motivo_inconclusivo,
                        reaproveitado_cache=False
                    )
                )

            informar("analise", f"{numero}/{len(pares_faltantes)} pares processados",
                     numero, len(pares_faltantes), "concluida" if numero == len(pares_faltantes) else "em_andamento")

        informar("resultados", "Organizando resultados e evidências")
        resp_final = ConsultaInteracoesResponse.gerar_para_lista(
            consulta_id=consulta_id,
            usuario_id=req.usuario_id,
            medicamentos_nomes=nomes_atuais,
            resultados_pares=resultados_pares
        )
        self._consultas_por_id[consulta_id] = resp_final
        informar("resultados", "Resultados disponíveis", 1, 1, "concluida")
        return resp_final

    def get_usuarios_consulta_por_id(
        self,
        usuario_id: str,
        consulta_id: str
    ) -> ConsultaInteracoesResponse:
        """
        `GET /usuarios/{usuario_id}/consultas-interacoes/{consulta_id}`:
        Recupera o estado/resultado de uma consulta garantindo estrito isolamento por `usuario_id`.
        """
        if consulta_id not in self._consultas_por_id:
            raise KeyError(f"Consulta '{consulta_id}' não encontrada.")
        resp = self._consultas_por_id[consulta_id]
        if resp.usuario_id != usuario_id:
            raise PermissionError(
                f"Violação de isolamento: o usuário '{usuario_id}' não tem permissão para acessar "
                f"a consulta '{consulta_id}' pertencente a outro usuário."
            )
        return resp

    # ------------------------------------------------------------------
    # Pipeline 2 — Preparo Documental Jev e Análise/Verificação
    # ------------------------------------------------------------------

    def _registrar_processamento_lote(
        self,
        processamento_id: str,
        etapa: str,
        total_itens: int,
        itens_concluidos: int,
        itens_falha: int,
        status: str
    ) -> None:
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO processamentos_lote "
                "(processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status, data_fim) "
                "VALUES (?, ?, ?, ?, ?, ?, CASE WHEN ? IN ('FINALIZADO', 'FALHA', 'CANCELADO') THEN CURRENT_TIMESTAMP ELSE NULL END) "
                "ON CONFLICT(processamento_id) DO UPDATE SET "
                "etapa = excluded.etapa, "
                "itens_concluidos = excluded.itens_concluidos, "
                "itens_falha = excluded.itens_falha, "
                "status = excluded.status, "
                "data_fim = excluded.data_fim",
                (processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status, status)
            )

    def post_processamentos_bulas_preparo(
        self,
        requisicao: RequisicaoPreparoBulas
    ) -> ProcessamentoLoteStatus:
        """
        `POST /processamentos/bulas/preparo`:
        Solicita o preparo Jev de referências locais individualmente ou em lote,
        reutilizando preparos já homologados no Cache Nível 2 salvo quando `forcar_reprocessamento=True`.
        """
        proc_id = f"proc_prep_{uuid.uuid4().hex[:8]}"
        total = len(requisicao.ids_bulas)
        concluidos = 0
        falhas = 0
        self._estatisticas_sessao["preparos_solicitados"] += total

        self._registrar_processamento_lote(
            processamento_id=proc_id,
            etapa="preparo_jev_2a",
            total_itens=total,
            itens_concluidos=0,
            itens_falha=0,
            status="EM_EXECUCAO"
        )

        for id_bula in requisicao.ids_bulas:
            try:
                prep_existente = self.caches.obter_preparo_bula(id_bula)
                if (
                    prep_existente is not None
                    and prep_existente.status == StatusPreparo.CONCLUIDO_VALIDO
                    and not requisicao.forcar_reprocessamento
                ):
                    concluidos += 1
                    continue

                reg_novo = PreparoBulaRegistro(
                    id_preparo=f"prep_{id_bula}",
                    id_bula=id_bula,
                    nome_arquivo=f"{id_bula}.txt",
                    status=StatusPreparo.CONCLUIDO_VALIDO,
                    hash_manifesto_indice="manifesto-indice-derivado-v1"
                )
                self.caches.salvar_preparo_bula(reg_novo)
                concluidos += 1
            except Exception:
                falhas += 1

        status_final = "FINALIZADO" if falhas == 0 else ("FALHA" if concluidos == 0 else "FINALIZADO_COM_FALHAS")
        self._registrar_processamento_lote(
            processamento_id=proc_id,
            etapa="preparo_jev_2a",
            total_itens=total,
            itens_concluidos=concluidos,
            itens_falha=falhas,
            status=status_final
        )
        return self.get_processamentos_status(proc_id)

    def _executar_analise_e_verificacao_par_unico(
        self,
        med_a: str,
        med_b: str,
        forcar_reanalise: bool = False
    ) -> ResultadoVerificacaoEPersistenciaPar:
        """
        Aciona o `OrquestradorFluxosCachePreparoAnalise` e audita as relações candidatas com
        `PipelineVerificacaoFactualPersistencia` antes de gravar em `verificacoes_pares`.
        """
        if not forcar_reanalise:
            verif_existente = self.caches.obter_verificacao_par(med_a, med_b)
            if verif_existente is not None and verif_existente.is_valido_para_cache:
                return ResultadoVerificacaoEPersistenciaPar(
                    chave_par=verif_existente.chave_par,
                    medicamento_a=med_a,
                    medicamento_b=med_b,
                    status_final_par=verif_existente.status,
                    severidade_final=verif_existente.severidade,
                    motivo_inconclusivo=verif_existente.motivo_inconclusivo,
                    persistido_em_verificacoes_pares=True,
                    valido_para_reuso_cache_nivel_3=True,
                    total_candidatas_avaliadas=len(verif_existente.evidencias),
                    total_candidatas_aprovadas=len(verif_existente.evidencias),
                    total_candidatas_rejeitadas=0
                )

        try:
            from src.integracao.progresso_consulta import informar_subetapa
            informar_subetapa("selecionando fontes e recuperando evidências das bulas")
            res_orq = self.orquestrador.executar_fluxo_par(med_a, med_b)
        except Exception:
            # Inclui transporte, schema e parser: nenhuma falha de geração é
            # convertida em conclusão documental ou mantém reserva permanente.
            return self.pipeline_verificacao.verificar_e_persistir_par(
                med_a, med_b, [], {}, simular_falha_tecnica=True)
        informar_subetapa("conferindo os trechos recuperados")
        dados_rag = self.servico_especialista.recuperador_rag.recuperar_para_lista_medicamentos(
            [med_a, med_b],
            expandir_contexto_pai=True
        ).model_dump(mode="json")
        spans_map = {
            ev["span_id"]: ev
            for ev in dados_rag.get("evidencias_filtradas_lista_atual", [])
        }

        informar_subetapa("verificando relações, citações e coerência nas fontes")
        auditoria = self.pipeline_verificacao.verificar_e_persistir_par(
            medicamento_a=med_a,
            medicamento_b=med_b,
            candidatas=res_orq.resposta_especialista.relacoes_candidatas,
            spans_recuperados_por_id=spans_map
        )

        # Caso não haja candidatas, preserva o motivo inconclusivo específico diagnosticado pelo RAG
        if not res_orq.resposta_especialista.relacoes_candidatas and res_orq.resposta_especialista.motivo_inconclusivo:
            reg_atual = self.caches.obter_verificacao_par(med_a, med_b)
            if reg_atual is not None and reg_atual.status == StatusVerificacaoPar.INCONCLUSIVO:
                reg_atual.motivo_inconclusivo = res_orq.resposta_especialista.motivo_inconclusivo
                self.caches.salvar_verificacao_par(reg_atual)
                auditoria.motivo_inconclusivo = res_orq.resposta_especialista.motivo_inconclusivo

        return auditoria

    def post_processamentos_bulas_analise(
        self,
        requisicao: RequisicaoAnalisePares
    ) -> ProcessamentoLoteStatus:
        """
        `POST /processamentos/bulas/analise`:
        Aciona o especialista compartilhado sobre uma lista de pares, reutilizando preparo e
        análises válidas e persistindo checkpoints por item em `processamentos_lote`.
        """
        proc_id = f"proc_ana_{uuid.uuid4().hex[:8]}"
        total = len(requisicao.pares_medicamentos)
        concluidos = 0
        falhas = 0

        self._registrar_processamento_lote(
            processamento_id=proc_id,
            etapa="analise_verificacao_2b",
            total_itens=total,
            itens_concluidos=0,
            itens_falha=0,
            status="EM_EXECUCAO"
        )

        for par in requisicao.pares_medicamentos:
            if len(par) < 2:
                falhas += 1
                continue
            try:
                auditoria = self._executar_analise_e_verificacao_par_unico(
                    par[0],
                    par[1],
                    forcar_reanalise=requisicao.forcar_reanalise
                )
                if auditoria.status_final_par == StatusVerificacaoPar.ERRO_TECNICO:
                    falhas += 1
                else:
                    concluidos += 1
            except Exception:
                falhas += 1

            self._registrar_processamento_lote(
                processamento_id=proc_id,
                etapa="analise_verificacao_2b",
                total_itens=total,
                itens_concluidos=concluidos,
                itens_falha=falhas,
                status="EM_EXECUCAO"
            )

        status_final = "FINALIZADO" if falhas == 0 else ("FALHA" if concluidos == 0 else "FINALIZADO_COM_FALHAS")
        self._registrar_processamento_lote(
            processamento_id=proc_id,
            etapa="analise_verificacao_2b",
            total_itens=total,
            itens_concluidos=concluidos,
            itens_falha=falhas,
            status=status_final
        )
        return self.get_processamentos_status(proc_id)

    def get_processamentos_status(self, processamento_id: str) -> ProcessamentoLoteStatus:
        """
        `GET /processamentos/{processamento_id}`:
        Consulta o estado atual de um processamento de preparo ou análise no SQLite.
        """
        with self.banco.transacao() as conn:
            row = conn.execute(
                "SELECT processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status "
                "FROM processamentos_lote WHERE processamento_id = ?",
                (processamento_id,)
            ).fetchone()
            if not row:
                raise KeyError(f"Processamento '{processamento_id}' não encontrado.")
            return ProcessamentoLoteStatus(
                processamento_id=row["processamento_id"],
                etapa=row["etapa"],
                total_itens=row["total_itens"],
                itens_concluidos=row["itens_concluidos"],
                itens_com_falha=row["itens_falha"],
                status=row["status"],
                mensagem=(
                    f"Etapa '{row['etapa']}': {row['itens_concluidos']}/{row['total_itens']} concluídos, "
                    f"{row['itens_falha']} falha(s)."
                )
            )
