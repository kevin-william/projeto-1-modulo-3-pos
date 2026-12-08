"""
Suíte de Testes Automatizados da Etapa 06: Orquestração de Ferramentas, Preparo e Análise Especialista.
Valida as tarefas t30, t51, t31, t32, t33, t34, t35 e t53 com coerência integral a
`projeto.txt` e `plano-projeto.html`.
"""

import json
from pathlib import Path
import pytest

from src.contracts.common import gerar_chave_par
from src.contracts.enums import (
    ClassificacaoNLI,
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusPreparo,
    StatusVerificacaoPar
)
from src.contracts.pipeline2b_analise import EvidenciaInteracao, VerificacaoParRegistro
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.agente.comparacao_orquestradores import (
    obter_comparacao_orquestradores
)
from src.agente.text_to_query_sqlite import (
    ServicoTextToQuerySQLite,
    ValidadorSegurancaSQL,
    ViolacaoSegurancaSQLError
)
from src.agente.catalogo_ferramentas import (
    CategoriaFerramenta,
    ServicoEspecialistaCompartilhado
)
from src.agente.prompts_ptcf_especialista import (
    EXEMPLOS_FEW_SHOT_ESPECIALISTA,
    PTCF_COMPONENTES,
    VERSAO_PROMPT_PTCF_ESPECIALISTA,
    construir_chat_prompt_ptcf_few_shot,
    construir_prompt_react_ptcf
)
from src.agente.instrumentacao_callbacks import (
    CallbackInstrumentacaoBulas,
    ContextoCorrelacaoItem,
    ControladorReservaRetomadaLote,
    mascarar_segredos
)
from src.agente.especialista_react import AgenteEspecialistaReAct
from src.agente.roteador_fluxos import (
    CORRESPONDENCIA_ROUTER_CHAIN_LANGCHAIN,
    OrquestradorFluxosCachePreparoAnalise,
    RotaOrquestracaoPar
)
from src.agente.comprovacao_jev_function_calling import (
    RELATORIO_PADRAO_T35,
    executar_comprovacao_jev_function_calling
)


# ==============================================================================
# TAREFA t30: Comparação de Orquestradores (LangChain vs LlamaIndex vs CrewAI)
# ==============================================================================

def test_t30_comparacao_orquestradores_completa():
    relatorio = obter_comparacao_orquestradores()
    assert "LangChain" in relatorio.orquestrador_escolhido
    assert len(relatorio.orquestradores_comparados) == 3
    assert len(relatorio.criterios) == 5

    nomes_criterios = [c.criterio for c in relatorio.criterios]
    assert any("Autonomia" in c for c in nomes_criterios)
    assert any("Abstração" in c for c in nomes_criterios)
    assert any("Modularidade" in c for c in nomes_criterios)
    assert any("Memória" in c for c in nomes_criterios)
    assert any("Observabilidade" in c for c in nomes_criterios)

    # Deve separar determinístico vs agente e citar fontes técnicas
    assert len(relatorio.divisao_deterministico_vs_agentico) == 3
    assert all(len(c.fontes_referencia) >= 2 for c in relatorio.criterios)


# ==============================================================================
# TAREFA t51: Catálogo e Contrato do Serviço Especialista Compartilhado
# ==============================================================================

def test_t51_catalogo_ferramentas_e_bloqueio_escrita_arbitraria(tmp_path: Path):
    catalogo = ServicoEspecialistaCompartilhado.obter_catalogo_documentado()
    nomes = {f.nome for f in catalogo}
    assert nomes == {
        "consultar_analises",
        "preparar_bula",
        "classificar_trechos_interacao",
        "recuperar_evidencias",
        "consultar_sql_leitura",
        "persistir_verificacao_validada"
    }

    categorias = {f.categoria for f in catalogo}
    assert CategoriaFerramenta.HARDCODED_DETERMINISTICA in categorias
    assert CategoriaFerramenta.SEMANTICA_INTERPRETATIVA in categorias
    assert CategoriaFerramenta.API_EXTERNA_REMOTA in categorias
    assert CategoriaFerramenta.TEXT_TO_QUERY_SQL_LEITURA in categorias

    # Nenhuma ferramenta do catálogo pode permitir escrita SQL arbitrária pelo LLM
    assert all(f.permite_escrita_sql_arbitraria is False for f in catalogo)

    banco = BancoSQLite(tmp_path / "test_t51.db")
    servico = ServicoEspecialistaCompartilhado(banco=banco)
    assert len(servico.obter_structured_tools()) == 6
    assert all(t.args_schema is not None for t in servico.obter_structured_tools())

    # Persistência validada deve rejeitar INTERACAO_CONFIRMADA sem trecho citado
    rejeitado = servico.persistir_verificacao_validada(
        medicamento_a="Etoricoxibe",
        medicamento_b="Carbonato de Lítio",
        status=StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        severidade=SeveridadeInteracao.MODERADA,
        trecho_citado=None
    )
    assert rejeitado["persistido"] is False

    # Com evidência documental válida, deve persistir e ser lido por consultar_analises
    aceito = servico.persistir_verificacao_validada(
        medicamento_a="Etoricoxibe",
        medicamento_b="Carbonato de Lítio",
        status=StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        severidade=SeveridadeInteracao.MODERADA,
        efeito_clinico="Aumento de litemia.",
        id_bula_evidencia="100290226_profissional",
        nome_arquivo_evidencia="100290226_etoricoxibe_profissional.txt",
        trecho_citado="Os inibidores seletivos da COX-2 podem aumentar os níveis plasmáticos de lítio."
    )
    assert aceito["persistido"] is False  # citação fornecida pelo agente não é aprovação interna

    consulta_c3 = servico.consultar_analises("Carbonato de Lítio", "Etoricoxibe")
    assert consulta_c3["encontrado"] is False


# ==============================================================================
# TAREFA t53: Text-to-Query Somente-Leitura com Isolamento por usuario_id
# ==============================================================================

def test_t53_text_to_query_leitura_isolada_e_bloqueio_ddl_dml(tmp_path: Path):
    banco = BancoSQLite(tmp_path / "test_t53.db")
    with banco.transacao() as conn:
        conn.execute(
            "INSERT INTO medicamentos (id, nome_informado, nome_normalizado) VALUES (?, ?, ?)",
            (1, "Etoricoxibe", "etoricoxibe")
        )
        conn.execute(
            "INSERT INTO medicamentos (id, nome_informado, nome_normalizado) VALUES (?, ?, ?)",
            (2, "Varfarina", "varfarina")
        )
        conn.execute(
            "INSERT INTO usuarios_medicamentos (usuario_id, medicamento_id) VALUES (?, ?)",
            ("usr_alice", 1)
        )
        conn.execute(
            "INSERT INTO usuarios_medicamentos (usuario_id, medicamento_id) VALUES (?, ?)",
            ("usr_bob", 2)
        )

    t2q = ServicoTextToQuerySQLite(banco=banco)

    # 1. Consulta legítima de medicamentos isolada por usuario_id
    res_alice = t2q.executar_consulta_natural(
        solicitacao="Quais são os meus medicamentos cadastrados na minha lista?",
        usuario_id="usr_alice"
    )
    assert res_alice.bloqueado_por_seguranca is False
    assert res_alice.total_linhas == 1
    assert res_alice.linhas[0]["nome_normalizado"] == "etoricoxibe"

    # 2. Bloqueio de escrita/DDL/múltiplos comandos
    comandos_proibidos = [
        "DROP TABLE verificacoes_pares",
        "DELETE FROM usuarios_medicamentos WHERE usuario_id = 'usr_alice'",
        "UPDATE verificacoes_pares SET status = 'INCONCLUSIVO'",
        "INSERT INTO medicamentos (id, nome_informado, nome_normalizado) VALUES ('x', 'y', 'z')",
        "SELECT * FROM verificacoes_pares LIMIT 5; DROP TABLE medicamentos"
    ]
    for cmd in comandos_proibidos:
        res_bloq = t2q.executar_consulta_natural(cmd, usuario_id="usr_alice")
        assert res_bloq.bloqueado_por_seguranca is True
        assert res_bloq.motivo_bloqueio is not None

    # 3. Bloqueio de SELECT sobre tabela pessoal sem filtro parametrizado por usuario_id
    with pytest.raises(ViolacaoSegurancaSQLError):
        ValidadorSegurancaSQL.validar_consulta_select(
            sql="SELECT * FROM usuarios_medicamentos LIMIT 5",
            parametros=(),
            usuario_id="usr_alice"
        )


# ==============================================================================
# TAREFA t33: PTCF, Few-Shot Learning e Decomposição Explicável
# ==============================================================================

def test_t33_ptcf_e_tres_exemplos_few_shot():
    assert set(PTCF_COMPONENTES.keys()) == {"persona", "task", "context", "format"}
    assert len(EXEMPLOS_FEW_SHOT_ESPECIALISTA) == 3

    for ex in EXEMPLOS_FEW_SHOT_ESPECIALISTA:
        saida = json.loads(ex["saida_assistente"])
        assert saida["versao_prompt"] == VERSAO_PROMPT_PTCF_ESPECIALISTA
        assert len(saida["plano_sucinto"]) >= 3
        assert len(saida["decisoes_ferramenta"]) >= 2
        for cand in saida["relacoes_candidatas"]:
            assert cand["status_validacao"] == "CANDIDATA"

    chat_prompt = construir_chat_prompt_ptcf_few_shot()
    msgs = chat_prompt.format_messages(
        lista_atual="['Etoricoxibe', 'Carbonato de Lítio']",
        par_alvo="carbonato de litio__e__etoricoxibe",
        spans_preservados="[]"
    )
    # 1 system + 6 mensagens dos 3 pares few-shot (human/ai) + 1 human final = 8 mensagens
    assert len(msgs) == 8

    react_prompt = construir_prompt_react_ptcf()
    assert "Thought:" in react_prompt.template
    assert "Action:" in react_prompt.template
    assert "Final Answer:" in react_prompt.template


# ==============================================================================
# TAREFA t34: Instrumentação, Separação Real vs Dummy, Mascaramento e Retomada
# ==============================================================================

def test_t34_instrumentacao_mascaramento_e_retomada_checkpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_secret_key_9988776655")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "oc_secret_key_1122334455")

    texto_sujo = (
        "Erro ao chamar API Authorization: Bearer ts_secret_key_9988776655 "
        "e api_key='oc_secret_key_1122334455'"
    )
    limpo = mascarar_segredos(texto_sujo)
    assert "ts_secret_key_9988776655" not in limpo
    assert "oc_secret_key_1122334455" not in limpo
    assert "[REDACTED" in limpo

    cb = CallbackInstrumentacaoBulas(
        correlacao=ContextoCorrelacaoItem(
            consulta_id="cons_test_t34",
            lote_id="lote_test_01",
            id_bula="100290226_profissional",
            chave_par="carbonato de litio__e__etoricoxibe"
        )
    )
    # Contabilidade separada entre chamadas reais e dummy
    cb.contabilidade.registrar_consumo_jev(tokens=500, modo_real=True, cache_hit=False)
    cb.contabilidade.registrar_consumo_jev(tokens=300, modo_real=False, cache_hit=False)
    cb.contabilidade.registrar_consumo_jev(tokens=0, modo_real=True, cache_hit=True)

    assert cb.contabilidade.tokens_reais_jev_entrada == 500
    assert cb.contabilidade.tokens_simulados_dummy_jev == 300
    assert cb.contabilidade.chamadas_api_real_jev == 1
    assert cb.contabilidade.chamadas_dummy_jev == 1
    assert cb.contabilidade.cache_hits_nivel_1_jev == 1
    assert cb.contabilidade.custo_real_jev_usd > 0.0

    # Testar retomada de lote interrompido sem refazer itens já concluídos
    banco = BancoSQLite(tmp_path / "test_t34.db")
    caches = GerenciadorCaches(banco)
    controlador = ControladorReservaRetomadaLote(banco, caches, cb)

    itens = ["bula_01.txt", "bula_02.txt", "bula_03.txt"]
    executados = []

    def _falha_no_segundo(item: str):
        if item == "bula_02.txt" and "bula_02.txt" not in executados:
            executados.append(item)
            raise RuntimeError("Falha simulada no item 2")
        executados.append(item)
        return {"item": item, "ok": True}

    parcial = controlador.processar_ou_retomar_itens("lote_retomada_01", itens, _falha_no_segundo)
    assert parcial["itens_concluidos"] == 1
    assert parcial["itens_falha"] == 1

    # Retomar lote: deve iniciar do índice 1 ("bula_02.txt"), sem repetir "bula_01.txt"
    retomado = controlador.processar_ou_retomar_itens(
        "lote_retomada_01",
        itens,
        lambda it: executados.append(f"retomado_{it}") or {"item": it}
    )
    assert retomado["itens_concluidos"] == 3
    assert "retomado_bula_01.txt" not in executados
    assert "retomado_bula_02.txt" in executados
    assert "retomado_bula_03.txt" in executados
    assert cb.contabilidade.itens_retomados_checkpoint == 1


# ==============================================================================
# TAREFAS t31 e t32: Agente Especialista ReAct e As 3 Rotas de Orquestração
# ==============================================================================

def test_t31_t32_tres_rotas_condicionais_e_extracao_candidata(tmp_path: Path):
    banco = BancoSQLite(tmp_path / "test_t31_t32.db")
    caches = GerenciadorCaches(banco)
    servico = ServicoEspecialistaCompartilhado(banco=banco, caches=caches)
    cb = CallbackInstrumentacaoBulas()
    orquestrador = OrquestradorFluxosCachePreparoAnalise(servico=servico, callback=cb)

    assert "RouterChain" in CORRESPONDENCIA_ROUTER_CHAIN_LANGCHAIN["classe_conceitual_referencia"]
    from langchain_core.runnables import Runnable
    assert isinstance(orquestrador.chain_roteadora, Runnable)
    assert not hasattr(orquestrador, "router_chain")

    # 1. ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO:
    # A bula 100290226_profissional ainda não está no Cache Nível 2 deste banco temporário
    res_rota_3 = orquestrador.executar_fluxo_par(
        medicamento_a="Etoricoxibe",
        medicamento_b="Carbonato de Lítio",
        id_bula_preparo="100290226_profissional",
        nome_arquivo_preparo="100290226_etoricoxibe_profissional.txt"
    )
    assert res_rota_3.rota_acionada == RotaOrquestracaoPar.ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO
    assert res_rota_3.preparo_jev_executado_agora is True
    assert len(res_rota_3.resposta_especialista.relacoes_candidatas) >= 1
    assert all(
        c.status_validacao == "CANDIDATA"
        for c in res_rota_3.resposta_especialista.relacoes_candidatas
    )
    # Isolamento de terceiros: a menção literal extraída para Lítio não deve misturar outros fármacos irrelevantes
    mencao = res_rota_3.resposta_especialista.relacoes_candidatas[0].mencao_literal.lower()
    assert "lítio" in mencao or "litio" in mencao

    # 2. ROTA_PREPARO_VALIDO_ANALISE_FALTANTE:
    # Agora o preparo Nível 2 de 100290226_profissional já consta como CONCLUIDO_VALIDO no SQLite,
    # mas o Cache Nível 3 ainda não tem verificação definitiva.
    res_rota_2 = orquestrador.executar_fluxo_par(
        medicamento_a="Etoricoxibe",
        medicamento_b="Carbonato de Lítio",
        id_bula_preparo="100290226_profissional"
    )
    assert res_rota_2.rota_acionada == RotaOrquestracaoPar.ROTA_PREPARO_VALIDO_ANALISE_FALTANTE
    assert res_rota_2.cache_nivel_2_preparo_reutilizado is True
    assert res_rota_2.preparo_jev_executado_agora is False

    # 3. ROTA_CACHE_ANALISE_VALIDO:
    # Persistimos a verificação validada no Cache Nível 3 e repetimos a consulta
    from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines
    endpoints = ServicoEndpointsPipelines(banco=banco, servico_especialista=servico)
    endpoints.put_usuarios_medicamentos("teste_validacao", ["Etoricoxibe", "Carbonato de Lítio"])
    verificada = endpoints.post_usuarios_consultas_interacoes("teste_validacao")
    assert verificada.resultados_pares[0].status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
    res_rota_1 = orquestrador.executar_fluxo_par(
        medicamento_a="Carbonato de Lítio",
        medicamento_b="Etoricoxibe"
    )
    assert res_rota_1.rota_acionada == RotaOrquestracaoPar.ROTA_CACHE_ANALISE_VALIDO
    assert res_rota_1.cache_nivel_3_hit is True
    assert res_rota_1.resposta_especialista.origem_resolucao == "CACHE_NIVEL_3"

    # 4. Execução paralela de múltiplos pares independentes (`RunnableParallel`)
    par_resultados = orquestrador.executar_pares_em_paralelo([
        {"medicamento_a": "Etoricoxibe", "medicamento_b": "Carbonato de Lítio"},
        {"medicamento_a": "Mupirocina", "medicamento_b": "Desloratadina"}
    ])
    assert len(par_resultados) == 2
    chave_inc = gerar_chave_par("Mupirocina", "Desloratadina")
    assert par_resultados[chave_inc].resposta_especialista.status_cobertura_par == StatusVerificacaoPar.INCONCLUSIVO
    assert par_resultados[chave_inc].resposta_especialista.motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL


# ==============================================================================
# TAREFA t35: Comprovação de Chamada Externa Jev via Function Calling + Cache Hit
# ==============================================================================

def test_t35_comprovacao_jev_function_calling_e_artefato_persistido(tmp_path: Path):
    # 1. Verificar artefato gerado pela execução homologada real em pesquisas/
    assert RELATORIO_PADRAO_T35.exists()
    relatorio_disco = json.loads(RELATORIO_PADRAO_T35.read_text(encoding="utf-8"))

    t1 = relatorio_disco["primeira_execucao_miss_chamada_externa"]["resultado_ferramenta"]
    t2 = relatorio_disco["segunda_execucao_hit_cache_nivel_1"]["resultado_ferramenta"]

    assert relatorio_disco["primeira_execucao_miss_chamada_externa"]["ferramenta_selecionada_pelo_agente"] == "classificar_trechos_interacao"
    assert t1["decisao"] == "RELEVANTE"
    assert t1["cache_hit"] is False
    assert t1["chamada_remota_realizada"] is True
    assert t1["tokens_consumidos_chamada"] > 0

    assert t2["decisao"] == "RELEVANTE"
    assert t2["cache_hit"] is True
    assert t2["chamada_remota_realizada"] is False
    assert t2["tokens_consumidos_chamada"] == 0

    # 2. Testar ciclo completo isolado em banco temporário
    banco_temp = BancoSQLite(tmp_path / "test_t35.db")
    relatorio_temp = executar_comprovacao_jev_function_calling(
        banco=banco_temp,
        caminho_relatorio=tmp_path / "relatorio_t35_temp.json",
        modo_dummy=True
    )
    assert relatorio_temp["primeira_execucao_miss_chamada_externa"]["resultado_ferramenta"]["cache_hit"] is False
    assert relatorio_temp["segunda_execucao_hit_cache_nivel_1"]["resultado_ferramenta"]["cache_hit"] is True
