"""Regressoes da arquitetura moderna de agentes com estado explicito SQLite e avaliacao semantica."""
import json
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.adaptadores.modelo_agente_dummy import ChatModelIntegradorTools
from src.agente.execucao_moderna import janela_mensagens, eventos_ferramentas, LimitesAgente, PRAZO_EXECUCAO, conferir_prazo
from src.agente.prompts_ptcf_especialista import VERSAO_PROMPT_PTCF_ESPECIALISTA
from src.avaliacao.experimentos_integrador import trajetoria
from src.demo import criar_endpoints_demo
from src.integracao.endpoints_pipelines import construir_agente_integrador, construir_integrador_com_historico
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.historico_integrador import HistoricoIntegradorSQLite


def test_sql_conteudo_ordem_identidade_e_protocolo(tmp_path):
    banco = BancoSQLite(str(tmp_path / "a.db"))
    e = criar_endpoints_demo(banco)
    e.put_usuarios_medicamentos("alice", ["Varfarina", "Etoricoxibe"])
    e.put_usuarios_medicamentos("bob", ["Captopril"])
    agente = construir_integrador_com_historico(e.servico_especialista, usuario_id="alice")
    r = agente.processar_turno("alice", "s", "Consulte os medicamentos da lista cadastrada")
    eventos = r["eventos_ferramentas"]
    assert len(eventos) == 1 and eventos[0]["ferramenta"] == "consultar_sql_leitura"
    assert [x["nome_informado"] for x in eventos[0]["saida"]["linhas"]] == ["Varfarina", "Etoricoxibe"]
    assert "usuarios_medicamentos" in eventos[0]["saida"]["tabelas_acessadas"]
    historico = HistoricoIntegradorSQLite(banco, "alice", "s").messages
    assert [m.type for m in historico] == ["human", "ai", "tool", "ai"]
    assert historico[1].tool_calls[0]["id"] == historico[2].tool_call_id
    assert not HistoricoIntegradorSQLite(banco, "bob", "s").messages
    assert not HistoricoIntegradorSQLite(banco, "alice", "outra").messages
    with pytest.raises(PermissionError):
        agente.processar_turno("bob", "s", "minha lista")
    # Reabrir banco e instancia: o modelo recebe o turno anterior persistido.
    retomado = construir_integrador_com_historico(criar_endpoints_demo(BancoSQLite(str(tmp_path / "a.db"))).servico_especialista, usuario_id="alice")
    r2 = retomado.processar_turno("alice", "s", "Quais eram os dados do turno anterior?")
    assert "lista cadastrada" in r2["output"]
    assert not r2["eventos_ferramentas"]
    assert len(HistoricoIntegradorSQLite(banco, "alice", "s").messages) == 6


def test_ptcf_fewshot_realmente_enviados_e_janela(tmp_path):
    recebidas = []
    class Espiao(ChatModelIntegradorTools):
        def _generate(self, messages, **kwargs):
            recebidas.append(messages)
            return super()._generate(messages, **kwargs)
    e = criar_endpoints_demo(BancoSQLite(str(tmp_path / "prompt.db")))
    a = construir_integrador_com_historico(e.servico_especialista, usuario_id="u", llm=Espiao())
    h = HistoricoIntegradorSQLite(e.banco, "u", "s")
    h.add_messages([m for i in range(12) for m in [HumanMessage(content=f"ANTIGO_{i}"), AIMessage(content="ok")]])
    a.processar_turno("u", "s", "SQL da minha lista")
    texto = "\n".join(str(m.content) for m in recebidas[0])
    assert VERSAO_PROMPT_PTCF_ESPECIALISTA in texto and "[PERSONA]" in texto
    assert "Cenário:" in texto and "ANTIGO_0" not in texto
    assert "SQL da minha lista" in texto


def test_janela_preserva_pares_de_ferramentas():
    mensagens = []
    for i in range(10):
        mensagens += [HumanMessage(content=str(i)), AIMessage(content="", tool_calls=[{
            "id":str(i), "name":"sql", "args":{}}]), ToolMessage(content="ok", tool_call_id=str(i)), AIMessage(content="fim")]
    janela = janela_mensagens(mensagens, max_turnos=2)
    assert len(janela) == 8
    assert len(eventos_ferramentas(janela)) == 2


def test_falha_nao_vira_resposta_nem_apaga_historico(tmp_path):
    class Falha(ChatModelIntegradorTools):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("falha simulada")
    e = criar_endpoints_demo(BancoSQLite(str(tmp_path / "falha.db")))
    h = HistoricoIntegradorSQLite(e.banco, "u", "s")
    h.add_messages([HumanMessage(content="antes"), AIMessage(content="resposta anterior")])
    a = construir_integrador_com_historico(e.servico_especialista, usuario_id="u", llm=Falha())
    with pytest.raises(RuntimeError):
        a.processar_turno("u", "s", "nova")
    assert len(h.messages) == 2
    with e.banco.transacao() as conn:
        assert conn.execute("SELECT tipo_erro FROM falhas_integrador").fetchone()[0] == "RuntimeError"


def test_limites_e_avaliacao_nao_aceitam_repeticao():
    observado = {"ferramentas_observadas": ["consultar_sql_leitura"] * 5}
    assert trajetoria(observado, ["consultar_sql_leitura"]) == 0
    assert trajetoria({"ferramentas_observadas": ["sql", "indevida"]}, ["sql"]) == 0
    assert trajetoria({"ferramentas_observadas": ["sql"]}, ["sql"]) == 1
    token = PRAZO_EXECUCAO.set(0)
    try:
        with pytest.raises(TimeoutError):
            conferir_prazo()
    finally:
        PRAZO_EXECUCAO.reset(token)
    with pytest.raises(RuntimeError):
        LimitesAgente().after_model({"messages": [HumanMessage(content="x")] + [AIMessage(content="", tool_calls=[{
            "id":str(i), "name":"sql", "args":{}}]) for i in range(9)]}, None)


def test_argumentos_invalidos_nao_executam_ferramenta():
    e = criar_endpoints_demo(BancoSQLite())
    t = next(t for t in e.servico_especialista.obter_structured_tools() if t.name == "consultar_analises")
    resposta = t.invoke({"medicamento_a":"dado_ficticio"})
    assert "ARGUMENTOS_INVALIDOS" in resposta
    assert not e.servico_especialista.historico_invocacoes_ferramentas


def test_trajetoria_inclui_erro_de_schema_e_reparo_observados():
    class Reparador(ChatModelIntegradorTools):
        def _generate(self, messages, **kwargs):
            from langchain_core.outputs import ChatResult, ChatGeneration
            inicio = max(i for i,m in enumerate(messages) if isinstance(m, HumanMessage))
            retornos = [m for m in messages[inicio+1:] if isinstance(m, ToolMessage)]
            if len(retornos) < 2:
                args = {} if not retornos else {"solicitacao":"minha lista"}
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[{
                    "id":f"t{len(retornos)}", "name":"consultar_sql_leitura", "args":args}]))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="concluido"))])
    e = criar_endpoints_demo(BancoSQLite())
    a = construir_agente_integrador(e.servico_especialista, llm=Reparador(), ferramentas_permitidas={"consultar_sql_leitura"})
    r = a.invoke({"messages":[("human","minha lista")]})
    eventos = e.servico_especialista.historico_eventos_agente
    assert [x["status"] for x in eventos] == ["error", "success"]
    assert len(e.servico_especialista.historico_invocacoes_ferramentas) == 1
    assert trajetoria({"ferramentas_observadas":[x["ferramenta"] for x in eventos], "eventos_ferramentas":eventos}, ["consultar_sql_leitura"]) == 1


def test_sql_bruto_do_modelo_e_interpretado_como_lista_sem_executar_sql_arbitrario():
    e = criar_endpoints_demo(BancoSQLite())
    e.put_usuarios_medicamentos("u", ["Varfarina", "Etoricoxibe"])
    r = e.servico_especialista.consultar_sql_leitura(
        "SELECT * FROM medicamentos WHERE usuario_id = :usuario_id ORDER BY nome", "u")
    assert "usuarios_medicamentos" in r["tabelas_acessadas"]
    assert [x["nome_informado"] for x in r["linhas"]] == ["Varfarina", "Etoricoxibe"]


def test_historico_legado_e_lido_e_migrado_sem_duplicar():
    from src.memoria.fluxo_guiado_memoria import HistoricoMensagensSQLiteUsuario
    b = BancoSQLite()
    b.salvar_memoria_usuario(id_memoria="legado", usuario_id="u", tipo_memoria="HISTORICO_SESSAO",
        chave="chat_history_s", valor=json.dumps([{"role":"human","content":"antes"},{"role":"ai","content":"ok"}]))
    h = HistoricoMensagensSQLiteUsuario(b, "u", "s")
    assert len(h.messages) == 2
    h.add_messages([HumanMessage(content="depois"), AIMessage(content="ok2")])
    assert len(h.messages) == 4
    h.add_messages([HumanMessage(content="fim"), AIMessage(content="ok3")])
    assert len(h.messages) == 6
    assert len(HistoricoIntegradorSQLite(b, "u", "s").messages) == 6
