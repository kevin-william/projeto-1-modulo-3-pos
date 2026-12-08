"""Regressões dos impedimentos A1–A8, sem corpus externo ou credenciais."""
import json
from pathlib import Path
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.historico_integrador import HistoricoIntegradorSQLite
from src.demo import criar_endpoints_demo, DEMO_DIR
from src.integracao.endpoints_pipelines import ChatModelIntegradorTools, construir_integrador_com_historico
from src.contracts.enums import StatusVerificacaoPar, ClassificacaoNLI
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata, VerificacaoParRegistro
from src.verificacao.verificador_nli import VerificadorFactualNLI
from src.verificacao.pipeline_verificacao_persistencia import PipelineVerificacaoFactualPersistencia
from src.avaliacao.experimentos_integrador import qualidade, trajetoria, avaliar_integrador


@pytest.fixture(autouse=True)
def modos(monkeypatch):
    monkeypatch.setenv("MODEL_ADAPTER_TYPE", "dummy")
    monkeypatch.setenv("JEV_ADAPTER_TYPE", "dummy")
    monkeypatch.setenv("NLI_BACKEND", "dummy")


def test_escrita_inventada_e_status_fornecido_nao_promovem_cache():
    e = criar_endpoints_demo(BancoSQLite())
    res = e.servico_especialista.persistir_verificacao_validada(
        "Teste A", "Teste B", StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        nome_arquivo_evidencia="inexistente.txt", trecho_citado="Inventado.")
    assert res["persistido"] is False
    assert e.caches.obter_verificacao_par("Teste A", "Teste B") is None
    reg = VerificacaoParRegistro(chave_par="a__e__b", medicamento_a_norm="a", medicamento_b_norm="b",
                                status=StatusVerificacaoPar.INTERACAO_CONFIRMADA)
    assert not reg.is_valido_para_cache


def test_function_calling_nao_pode_alterar_trecho_vinculado():
    from src.integracao.endpoints_pipelines import construir_agente_integrador
    e = criar_endpoints_demo(BancoSQLite())
    argumentos = {"id_bula": "origem", "span_id": "original", "texto_trecho": "Lítio aumenta os níveis plasmáticos."}
    executor = construir_agente_integrador(e.servico_especialista,
        ferramentas_permitidas={"classificar_trechos_interacao"},
        argumentos_fixos={"classificar_trechos_interacao": argumentos})
    executor.invoke({"messages": [("human", "Faça triagem Jev")]})
    saida = e.servico_especialista.historico_invocacoes_ferramentas[-1]["saida"]
    assert saida["span_id"] == "original"
    assert saida["hash_contexto"] == e.caches.gerar_hash_contexto(argumentos["texto_trecho"])


@pytest.mark.parametrize("nome", ["../.env", "../../projeto.txt", ".env"])
def test_preparo_nao_le_arquivos_fora_do_acervo(nome):
    e = criar_endpoints_demo(BancoSQLite())
    with pytest.raises(ValueError, match="Fonte não autorizada"):
        e.servico_especialista.preparar_bula(nome)


def test_fonte_real_citacao_alterada_e_revalidacao():
    e = criar_endpoints_demo(BancoSQLite())
    e.put_usuarios_medicamentos("u", ["Etoricoxibe", "Carbonato de Lítio"])
    primeira = e.post_usuarios_consultas_interacoes("u").resultados_pares[0]
    assert primeira.status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
    assert primeira.evidencias
    segunda = e.post_usuarios_consultas_interacoes("u").resultados_pares[0]
    assert segunda.reaproveitado_cache
    p = e.pipeline_verificacao
    assert not p._fonte_autentica({"nome_arquivo": "../README.md", "texto": "x"}, "x")
    assert not p._fonte_autentica({"nome_arquivo": "000000001_etoricoxibe_profissional.txt", "texto": "Falso"}, "Falso")


def test_tool_antiga_nao_suprime_novo_turno():
    res = ChatModelIntegradorTools().invoke([
        HumanMessage(content="Cache"), AIMessage(content="", tool_calls=[{"id": "antiga", "name": "consultar_analises", "args": {}}]),
        ToolMessage(content="resultado antigo", tool_call_id="antiga"), AIMessage(content="Final"),
        HumanMessage(content="Agora consulte SQL")])
    assert res.tool_calls[0]["name"] == "consultar_sql_leitura"
    assert "resultado antigo" not in res.content


def test_historico_retoma_e_sql_usa_usuario_vinculado(tmp_path):
    path = str(tmp_path / "historico.db")
    e = criar_endpoints_demo(BancoSQLite(path))
    e.put_usuarios_medicamentos("alice", ["Etoricoxibe"])
    r = construir_integrador_com_historico(e.servico_especialista, usuario_id="alice")
    r.invoke({"input": "SQL da minha lista"}, config={"configurable": {"session_id": "s"}})
    hist = HistoricoIntegradorSQLite(BancoSQLite(path), "alice", "s")
    assert [m.type for m in hist.messages] == ["human", "ai", "tool", "ai"]
    assert not HistoricoIntegradorSQLite(BancoSQLite(path), "bob", "s").messages
    retomado = construir_integrador_com_historico(e.servico_especialista, usuario_id="alice")
    res = retomado.invoke({"input": "Consulte cache do par"}, config={"configurable": {"session_id": "s"}})
    assert res["eventos_ferramentas"][0]["ferramenta"] == "consultar_analises"
    assert len(hist.messages) == 10
    assert e.servico_especialista.historico_invocacoes_ferramentas[0]["entrada"]["usuario_id"] == "alice"


def test_cache_antigo_e_dummy_nao_valem_como_real(monkeypatch):
    e = criar_endpoints_demo(BancoSQLite())
    reg = VerificacaoParRegistro(chave_par="a__e__b", medicamento_a_norm="a", medicamento_b_norm="b",
                                  status=StatusVerificacaoPar.INCONCLUSIVO, versao_pipeline="2.0.0")
    e.caches.salvar_verificacao_par(reg)
    assert e.caches.obter_verificacao_par("a", "b") is None

    reg = reg.model_copy(update={"versao_pipeline": __import__('src.config', fromlist=['versao_analise']).versao_analise()})
    e.caches.salvar_verificacao_par(reg)
    monkeypatch.setenv("MODEL_ADAPTER_TYPE", "minimax")
    assert e.caches.obter_verificacao_par("a", "b") is None


def test_cache_invalida_quando_fonte_muda_e_preserva_modelo(tmp_path):
    e = criar_endpoints_demo(BancoSQLite())
    e.put_usuarios_medicamentos("u", ["Etoricoxibe", "Carbonato de Lítio"])
    e.post_usuarios_consultas_interacoes("u")
    reg = e.caches.obter_verificacao_par("Etoricoxibe", "Carbonato de Lítio")
    assert reg.versao_regras_nli.startswith("dummy-") and reg.evidencias[0].sha256_fonte
    fonte = DEMO_DIR / reg.evidencias[0].nome_arquivo
    copia = tmp_path / fonte.name
    copia.write_bytes(fonte.read_bytes())
    e.caches.diretorio_txt = tmp_path
    assert e.caches.obter_verificacao_par("Etoricoxibe", "Carbonato de Lítio") is not None
    copia.write_text("Conteúdo alterado", encoding="utf-8")
    assert e.caches.obter_verificacao_par("Etoricoxibe", "Carbonato de Lítio") is None


@pytest.mark.parametrize("label,classe", [("entailment", ClassificacaoNLI.SUSTENTADA),
    ("neutral", ClassificacaoNLI.NEUTRA), ("contradiction", ClassificacaoNLI.CONTRADITA)])
def test_backend_nli_usa_previsao_e_nao_inclui_citacao_na_hipotese(label, classe):
    entradas = []
    def inferir(premissa, hipotese):
        entradas.append((premissa, hipotese))
        return {k: (0.98 if k == label else 0.01) for k in ["entailment", "neutral", "contradiction"]}
    cand = RelacaoExtraidaCandidata(id_candidato="c", medicamento_principal="A", medicamento_interagente="B",
        mencao_literal="Citação que não pertence à hipótese.", efeito_clinico="A exposição aumenta.", span_origem_id="s")
    r = VerificadorFactualNLI(backend="transformers", inferencia=inferir).verificar_candidata(cand, cand.mencao_literal)
    assert r.verificacao.classificacao == classe
    assert entradas[0][1] == cand.efeito_clinico
    assert "@" in r.versao_modelo_nli


def test_erro_nli_nao_e_conclusao_cacheavel():
    e = criar_endpoints_demo(BancoSQLite())
    def falhar(*args):
        raise RuntimeError("modelo indisponível")
    p = PipelineVerificacaoFactualPersistencia(e.banco, verificador_nli=VerificadorFactualNLI(
        backend="transformers", inferencia=falhar), diretorio_txt=DEMO_DIR)
    cand = RelacaoExtraidaCandidata(id_candidato="c", medicamento_principal="etoricoxibe", medicamento_interagente="litio",
        mencao_literal="Texto", efeito_clinico="Aumento", span_origem_id="s")
    res = p.verificar_e_persistir_par("etoricoxibe", "litio", [cand], {})
    assert res.status_final_par == StatusVerificacaoPar.ERRO_TECNICO
    assert not res.valido_para_reuso_cache_nivel_3


def test_metricas_reprovam_saida_e_ordem_incorretas():
    assert qualidade({"verificacoes": {"fonte": False}}) == 0
    assert qualidade({"verificacoes": {}}) == 0
    assert trajetoria({"ferramentas_observadas": ["sql", "rag"]}, ["rag", "sql"]) == 0
    assert trajetoria({"ferramentas_observadas": ["rag"]}, []) == 0


def test_t81_preserva_reprovacao_medida_em_vez_de_constante(tmp_path, monkeypatch):
    from src.avaliacao import experimentos_integrador as exp
    from src.avaliacao.avaliador_langsmith_custos_t81 import AvaliadorLangSmithCustosT81
    monkeypatch.setattr(exp, "avaliar_integrador", lambda publicar: {
        "score_medio_qualidade": 0.0, "score_medio_trajetoria": 0.0, "total_casos_executados": 1})
    av = AvaliadorLangSmithCustosT81(relatorios_t58=[tmp_path / "ausente"],
        caminho_relatorio_t48=tmp_path / "ausente", caminho_saida=tmp_path / "avaliacao.json")
    r = av.gerar_relatorio_avaliacao_e_custos()
    assert r["experimentos_langsmith_qualidade_e_trajetoria"]["score_medio_qualidade"] == 0.0


def test_sem_chave_nao_declara_publicacao(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY"):
        avaliar_integrador(publicar=True)


def test_extrator_fixa_origem_e_rejeita_citacao_inventada():
    from src.analise.extrator_compartilhado import ExtratorCompartilhado
    class Modelo:
        def invoke(self, messages):
            base = {"id_candidato": "gerado", "medicamento_principal": "etoricoxibe",
                    "medicamento_interagente": "litio", "span_origem_id": "origem_inventada",
                    "efeito_clinico": "Aumento dos níveis", "mencao_literal": "O uso concomitante de etoricoxibe e lítio aumenta os níveis de lítio.", "status_validacao": "APROVADA"}
            return AIMessage(content=json.dumps({"relacoes": [base, {**base, "mencao_literal": "Citação falsa."}]}))
    e = ExtratorCompartilhado(Modelo())
    cs = e.extrair([{"span_id": "origem_confiavel", "texto": "O uso concomitante de etoricoxibe e lítio aumenta os níveis de lítio."}])
    assert len(cs) == 1 and cs[0].span_origem_id == "origem_confiavel"
    assert cs[0].status_validacao == "CANDIDATA"
    assert e.ultima_execucao["rejeicoes"][0]["motivo"] == "CITACAO_NAO_LITERAL"
    resolvidos = e.extrair([{"span_id": "origem_confiavel", "texto": "O uso concomitante de etoricoxibe e lítio aumenta os níveis de lítio."}],
                           par=["Etoricoxibe", "Carbonato de Lítio"])
    assert resolvidos[0].medicamento_interagente == "Carbonato de Lítio"


def test_formato_de_tools_do_langchain_legado_e_protocolo_minimax(monkeypatch):
    import httpx
    from src.adaptadores.minimax_chat import MiniMaxGoChat
    from src.integracao.endpoints_pipelines import construir_agente_integrador
    requests = []
    def post(url, **kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            content = [{"type": "tool_use", "id": "t1", "name": "consultar_analises",
                        "input": {"medicamento_a": "Etoricoxibe", "medicamento_b": "Lítio"}}]
        else:
            content = [{"type": "text", "text": "Sem resultado em cache."}]
        return httpx.Response(200, json={"content": content, "model": "minimax-m3", "stop_reason": "end_turn"})
    monkeypatch.setattr(httpx, "post", post)
    llm = MiniMaxGoChat(api_key="chave_ficticia")
    e = criar_endpoints_demo(BancoSQLite())
    agente = construir_agente_integrador(e.servico_especialista, llm=llm,
                ferramentas_permitidas={"consultar_analises"})
    r = agente.invoke({"messages": [("human", "Consulte o cache")]})
    assert r["eventos_ferramentas"][0]["ferramenta"] == "consultar_analises"
    assert requests[0]["json"]["tools"][0]["input_schema"]["type"] == "object"
    assert requests[0]["headers"]["x-opencode-session"] == requests[1]["headers"]["x-opencode-session"]
    assert any(b["type"] == "tool_result" for m in requests[1]["json"]["messages"] for b in m["content"])


def test_falha_de_parser_vira_erro_tecnico_sem_cache(monkeypatch):
    e = criar_endpoints_demo(BancoSQLite())
    def falhar(*args):
        raise ValueError("JSON inválido")
    monkeypatch.setattr(e.orquestrador, "executar_fluxo_par", falhar)
    res = e._executar_analise_e_verificacao_par_unico("Etoricoxibe", "Lítio")
    assert res.status_final_par == StatusVerificacaoPar.ERRO_TECNICO
    assert not res.valido_para_reuso_cache_nivel_3


def test_tool_argumento_ausente_permite_reparo_sem_executar_ou_ecoar_payload():
    e = criar_endpoints_demo(BancoSQLite())
    tool = next(t for t in e.servico_especialista.obter_structured_tools() if t.name == "consultar_analises")
    retorno = tool.invoke({"medicamento_a": "conteudo_nao_deve_ser_ecoado"})
    assert "ARGUMENTOS_INVALIDOS" in retorno and "medicamento_b" in retorno
    assert "conteudo_nao_deve_ser_ecoado" not in retorno
    assert not e.servico_especialista.historico_invocacoes_ferramentas
    assert not tool.invoke({"medicamento_a": "Etoricoxibe", "medicamento_b": "Lítio"})["encontrado"]


def test_minimax_truncado_nao_e_aceito_como_resposta_completa(monkeypatch):
    import httpx
    from langchain_core.messages import HumanMessage
    from src.adaptadores.minimax_chat import MiniMaxGoChat
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json={
        "stop_reason": "max_tokens", "content": [{"type": "text", "text": "conclusão parcial"}]}))
    with pytest.raises(RuntimeError, match="truncada"):
        MiniMaxGoChat(api_key="chave_ficticia").invoke([HumanMessage(content="teste")])


def test_comparacao_calcula_metricas_a_partir_das_contagens(tmp_path, monkeypatch):
    from src.avaliacao import comparacao_corpora_configuracoes_t82 as mod
    benchmark = tmp_path / "benchmark.json"
    rag = tmp_path / "rag.json"
    benchmark.write_text(json.dumps({"estrategias_avaliadas": [{"nome_estrategia": "teste",
        "total_evidencias_esperadas": 3, "evidencias_preservadas": 1,
        "caracteres_mantidos": 20, "caracteres_originais": 100, "atende_gate_qualidade": False}]}))
    rag.write_text(json.dumps({"metricas_antes_transformacao": {}, "metricas_depois_transformacao": {}}))
    monkeypatch.setattr(mod, "CAMINHO_BENCHMARK_JEV_ETAPA_04", benchmark)
    monkeypatch.setattr(mod, "CAMINHO_DIAGNOSTICO_RAG_ETAPA_05", rag)
    fonte = {"nome_arquivo": "exemplo.txt", "presente_no_faiss_legado": True, "status_cobertura": "COM_SPANS_INDEXADOS",
             "caracteres_originais": 100, "caracteres_indexados": 20, "total_spans_indexados": 1, "tokens_jev": 10}
    (tmp_path / "manifesto_lote_500_jev.json").write_text(json.dumps({"fontes_lote_500": [fonte],
        "indice_derivado_publicado": {"caracteres_originais_lote_500": 100, "caracteres_indexados_lote_500": 20, "total_chunks_indexados": 1},
        "consumo_e_orcamento_jev_real": {"tokens_consumidos_lote_500": 10, "custo_real_medido_jev_usd": 0.001}}))
    r = mod.ComparadorCorporaConfiguracoesT82(diretorios_lotes=[tmp_path], caminho_saida=tmp_path / "saida.json").gerar_comparacao_corpora_e_configuracoes()
    assert r["tabela_comparativa_configuracoes_e_regressoes"][0]["recall_evidencias_teste_reservado"] == 1/3
    assert r["total_fontes_lote"] == 1
    with pytest.raises(ValueError, match="duplicadas"):
        mod.ComparadorCorporaConfiguracoesT82(diretorios_lotes=[tmp_path, tmp_path])._carregar_manifesto_agregado()


@pytest.mark.asyncio
async def test_aplicacao_textual_interativa(tmp_path):
    from src.tui.app import BulasApp
    app = BulasApp(endpoints=criar_endpoints_demo(BancoSQLite(str(tmp_path / "tui.db"))))
    from textual.widgets import Input
    async with app.run_test(size=(120, 45)) as pilot:
        app.query_one("#medicamento", Input).value = "Etoricoxibe"
        await pilot.click("#adicionar")
        await pilot.pause(0.6)
        app.query_one("#medicamento", Input).value = "Carbonato de Lítio"
        await pilot.click("#adicionar")
        await pilot.pause(0.6)
        assert len(app.controle.itens_rascunho) == 2
        await pilot.click("#salvar")
        await pilot.click("#consultar")
        await app.workers.wait_for_complete()
        assert app.controle.ultima_consulta.resultados_pares[0].status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
        await pilot.pause(0.6)
        await pilot.click("#consultar")
        await app.workers.wait_for_complete()
        assert app.controle.ultima_consulta.resultados_pares[0].reaproveitado_cache
