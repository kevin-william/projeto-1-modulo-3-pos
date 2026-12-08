"""
Testes automatizados da Etapa 09: Integrar endpoints, formulário e retomada (t70, t71, t72).
Valida:
- t70: Integração dos 7 endpoints das Pipelines 1 e 2, ramos de cache válido, análise faltante
  e preparo faltante, acompanhamento por ID com isolamento de usuário, e agente integrador com
  `create_openai_tools_agent`, `AgentExecutor` e `RunnableWithMessageHistory`.
- t71: Controlador do formulário Textual (`adicionar`, `corrigir`, `remover`, `salvar`, `consultar`
  com workers assíncronos), cancelamento cooperativo, retomada contextual e fluxo guiado com
  memória bloqueando consultas clínicas abertas + registro da orientação sobre Streamlit vs. Textual.
- t72: Validação de falhas por etapa (Jev, MiniMax, embeddings, JSON inválido), preservação de
  análise anterior válida, lote parcial com retomada após reinício e concorrência/idempotência.
"""

import asyncio
from pathlib import Path
import pytest

from src.contracts.enums import StatusConsulta, StatusPreparo, StatusVerificacaoPar
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.integracao.endpoints_pipelines import (
    MAPEAMENTO_EXECUTOR_E_HISTORICO_RUBRICA_T70,
    RequisicaoAnalisePares,
    RequisicaoPreparoBulas,
    ServicoEndpointsPipelines,
    construir_agente_integrador,
    construir_integrador_com_historico
)
from src.integracao.tui_textual import (
    ControladorFormularioTextual,
    JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT
)
from src.integracao.validacao_resiliencia_idempotencia import (
    ValidadorResilienciaIdempotenciaPreLote,
    executar_homologacao_etapa_09
)


def test_t70_endpoints_pipelines_1_e_2_e_isolamento(tmp_path: Path):
    """
    Valida t70:
    1. `PUT /usuarios/{id}/medicamentos` e `GET /usuarios/{id}/medicamentos` sem duplicatas.
    2. `POST /usuarios/{id}/consultas-interacoes` com 1 item (sem análise de par) e com >=2 itens.
    3. Reaproveitamento do Cache Nível 3 na segunda consulta e filtragem estrita pela lista atual.
    4. `GET /usuarios/{id}/consultas-interacoes/{consulta_id}` bloqueia acesso de outro usuário.
    5. `POST /processamentos/bulas/preparo`, `POST /processamentos/bulas/analise` e `GET /processamentos/{id}`.
    """
    banco = BancoSQLite(str(tmp_path / "t70_endpoints.db"))
    caches = GerenciadorCaches(banco)
    srv = ServicoEndpointsPipelines(banco=banco, caches=caches)

    # 1. Lista com 1 item -> retorna sem exigir análise de par
    lista_1 = srv.put_usuarios_medicamentos("usr_ana", ["Etoricoxibe", "etoricoxibe"])
    assert lista_1.total_itens == 1
    cons_1_item = srv.post_usuarios_consultas_interacoes("usr_ana")
    assert cons_1_item.status_geral == StatusConsulta.CONCLUIDA
    assert cons_1_item.total_pares_analisados == 0

    # 2. Lista com 2 itens -> analisa na 1ª consulta e reutiliza cache na 2ª
    srv.put_usuarios_medicamentos("usr_ana", ["Etoricoxibe", "Carbonato de Lítio"])
    cons_nova = srv.post_usuarios_consultas_interacoes("usr_ana")
    assert cons_nova.total_pares_analisados == 1
    assert cons_nova.resultados_pares[0].status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
    assert cons_nova.resultados_pares[0].reaproveitado_cache is False

    cons_cache = srv.post_usuarios_consultas_interacoes("usr_ana")
    assert cons_cache.resultados_pares[0].reaproveitado_cache is True

    # 3. Isolamento no acompanhamento por consulta_id
    recuperada = srv.get_usuarios_consulta_por_id("usr_ana", cons_nova.consulta_id)
    assert recuperada.consulta_id == cons_nova.consulta_id
    with pytest.raises(PermissionError):
        srv.get_usuarios_consulta_por_id("usr_invasor", cons_nova.consulta_id)

    # 4. Endpoints da Pipeline 2 (preparo e análise em lote com acompanhamento por ID)
    status_prep = srv.post_processamentos_bulas_preparo(
        RequisicaoPreparoBulas(ids_bulas=["100290226_profissional", "100330177_profissional"])
    )
    assert status_prep.status == "FINALIZADO"
    assert status_prep.itens_concluidos == 2

    status_ana = srv.post_processamentos_bulas_analise(
        RequisicaoAnalisePares(pares_medicamentos=[["Candesartana Cilexetila", "Captopril"]])
    )
    assert status_ana.status == "FINALIZADO"
    assert status_ana.itens_concluidos == 1


def test_t70_agente_integrador_openai_tools_e_runnable_with_message_history(tmp_path: Path):
    """
    Valida os requisitos nominais da rubrica mapeados à Tarefa t70:
    - `create_openai_tools_agent` + `AgentExecutor` integrando as categorias de ferramentas.
    - `RunnableWithMessageHistory` mantendo histórico isolado por `session_id`.
    """
    banco = BancoSQLite(str(tmp_path / "t70_agent.db"))
    srv = ServicoEndpointsPipelines(banco=banco)
    executor = construir_agente_integrador(srv.servico_especialista)
    assert executor is not None
    assert len(executor.tools) == 6

    integrador_hist = construir_integrador_com_historico(srv.servico_especialista)
    res_1 = integrador_hist.invoke(
        {"input": "Consulte a análise do par Etoricoxibe e Carbonato de Lítio"},
        config={"configurable": {"session_id": "sess_01"}}
    )
    assert "eventos_ferramentas" in res_1
    assert len(res_1["eventos_ferramentas"]) >= 1

    res_2 = integrador_hist.invoke(
        {"input": "Faça uma consulta SQL segura da lista atual"},
        config={"configurable": {"session_id": "sess_01"}}
    )
    assert len(res_2["eventos_ferramentas"]) >= 1
    assert "create_agent_moderno" in MAPEAMENTO_EXECUTOR_E_HISTORICO_RUBRICA_T70


def test_t71_formulario_textual_workers_cancelamento_e_fluxo_guiado(tmp_path: Path):
    """
    Valida t71:
    1. Ações do formulário (`adicionar`, `corrigir`, `remover`, `salvar`, `consultar` assíncrono).
    2. Cancelamento cooperativo de consulta em andamento e retomada de sessão do banco.
    3. Fluxo guiado com memória contextual e bloqueio de consultas clínicas abertas.
    4. Registro explícito da orientação sobre Textual vs. Streamlit da rubrica.
    """
    banco = BancoSQLite(str(tmp_path / "t71_tui.db"))
    endpoints = ServicoEndpointsPipelines(banco=banco)
    tui = ControladorFormularioTextual(usuario_id="usr_tui_01", endpoints=endpoints)

    tui.acao_adicionar_medicamento("Etoricoxibe")
    tui.acao_adicionar_medicamento("Litio Provisorio")
    tui.acao_adicionar_medicamento("TempRemover")
    tui.acao_corrigir_medicamento("Litio Provisorio", "Carbonato de Lítio")
    tui.acao_remover_medicamento("TempRemover")
    salva = tui.acao_salvar_lista()
    assert [m.nome_informado for m in salva.medicamentos] == ["Etoricoxibe", "Carbonato de Lítio"]

    # Execução assíncrona via worker
    resp_cons = asyncio.run(tui.acao_consultar_interacoes_async())
    assert resp_cons.status_geral == StatusConsulta.CONCLUIDA
    assert resp_cons.total_pares_analisados == 1
    painel = tui.renderizar_painel_textual()
    assert "Interação documentada" in painel

    # Cancelamento cooperativo antes da execução
    tui.acao_adicionar_medicamento("Candesartana Cilexetila")
    tui.acao_salvar_lista()
    tui.acao_cancelar_consulta()
    assert tui.obter_estado_visual().cancelamento_solicitado is True

    # Fluxo guiado com memória contextual vs bloqueio de consulta clínica aberta
    reg_guiado = tui.acao_interacao_guiada_contextual("Adicione Captopril na minha lista")
    assert reg_guiado["bloqueado_escopo"] == "false"
    assert "Captopril" in tui.itens_salvos

    reg_bloqueado = tui.acao_interacao_guiada_contextual("Qual remédio devo tomar para tratar dor forte?")
    assert reg_bloqueado["bloqueado_escopo"] == "true"
    assert reg_bloqueado["intencao"] == "BLOQUEIO_CONSULTA_CLINICA_ABERTA"

    # Retomada de sessão em nova instância da TUI conectada ao mesmo banco
    tui_retomada = ControladorFormularioTextual(usuario_id="usr_tui_01", endpoints=endpoints)
    assert "Captopril" in tui_retomada.itens_salvos
    assert "Textual" in JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT["interface_escolhida"]


def test_t72_resiliencia_falhas_concorrencia_e_retomada_pre_lote(tmp_path: Path):
    """
    Valida t72:
    1. Falha de triagem Jev nunca é ignorada silenciosamente (`StatusPreparo.FALHA_TECNICA`).
    2. Falha transitória do gerador preserva análises anteriores válidas e respeita seletor explícito.
    3. JSON inválido é reparado quando possível ou bloqueado como `ParsingRelacaoError`.
    4. Concorrência simétrica impede inferência duplicada (`RESERVADO` vs `AGUARDANDO_CONCORRENTE`).
    5. Lote parcial retoma apenas itens pendentes após reinício.
    """
    banco = BancoSQLite(str(tmp_path / "t72_resiliencia.db"))
    validador = ValidadorResilienciaIdempotenciaPreLote(banco=banco)

    res_jev = validador.testar_falha_triagem_jev_nao_silenciosa()
    assert res_jev["status_persistido"] == StatusPreparo.FALHA_TECNICA.value
    assert res_jev["ignorado_silenciosamente"] is False
    assert res_jev["valido_como_preparo_concluido"] is False

    res_minimax = validador.testar_falha_minimax_preservacao_analise_valida_e_seletor_explicito()
    assert res_minimax["troca_silenciosa_permitida"] is False
    assert res_minimax["analise_anterior_valida_preservada"] is True

    res_json = validador.testar_falha_embeddings_e_json_invalido()
    assert res_json["json_malformado_recuperavel_reparado"] is True
    assert res_json["json_irrecuperavel_bloqueado_como_erro_tecnico"] is True

    res_conc = validador.testar_concorrencia_idempotencia_e_retomada_lote_parcial(
        str(tmp_path / "t72_retomada.db")
    )
    assert res_conc["concorrencia_simetrica"]["inferencia_duplicada_bloqueada"] is True
    assert res_conc["lote_parcial_e_retomada_apos_reinicio"]["par_1_reaproveitado_apos_reinicio"] is True
    assert res_conc["lote_parcial_e_retomada_apos_reinicio"]["itens_concluidos_apos_retomada"] == 3

    relatorio = executar_homologacao_etapa_09(caminho_relatorio=None)
    assert relatorio["t72_resiliencia_falhas_concorrencia_e_retomada"]["servico_apto_para_lote_integral"] is True
