"""
Suíte de Testes Automatizados da Etapa 07: Integrar Memória ao Fluxo Guiado do Usuário.
Valida as tarefas t40, t41, t43 e t44 com coerência integral a `projeto.txt` e `plano-projeto.html`.
"""

import json
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage

from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.memoria.arquitetura_coala_comparacao import (
    CamadaArmazenamentoSistema,
    TipoMemoriaCoALA,
    obter_estrategia_memoria_coala
)
from src.memoria.indice_memorias_usuario import (
    GerenciadorJanelaContextoMemoria,
    IndiceVetorialMemoriasUsuario
)
from src.memoria.fluxo_guiado_memoria import (
    AssistenteFluxoGuiadoMemoria,
    IntencaoFluxoGuiado
)
from src.memoria.validacao_cenarios_isolamento import (
    RELATORIO_PADRAO_T44,
    executar_validacao_tres_cenarios_memoria_isolamento
)


# ==============================================================================
# TAREFA t40: Taxonomia CoALA, Distinção de Cadastro/Caches e Comparação
# ==============================================================================

def test_t40_arquitetura_coala_distincao_e_comparacao():
    estrategia = obter_estrategia_memoria_coala()

    tipos = {s.tipo_coala for s in estrategia.subsistemas_coala}
    assert tipos == {
        TipoMemoriaCoALA.CURTO_PRAZO_WORKING,
        TipoMemoriaCoALA.LONGO_PRAZO_SEMANTICA,
        TipoMemoriaCoALA.LONGO_PRAZO_EPISODICA,
        TipoMemoriaCoALA.LONGO_PRAZO_PROCEDURAL
    }

    camadas = {d.camada for d in estrategia.distincoes_obrigatorias}
    assert camadas == {
        CamadaArmazenamentoSistema.MEMORIA_CONVERSACIONAL_USUARIO,
        CamadaArmazenamentoSistema.CADASTRO_TRANSACIONAL_LISTA,
        CamadaArmazenamentoSistema.CACHE_COMPUTACIONAL_GLOBAL
    }

    ferramentas = [c.ferramenta for c in estrategia.comparacao_ferramentas]
    assert len(ferramentas) == 3
    assert any("LangMem" in f for f in ferramentas)
    assert any("Mem0" in f for f in ferramentas)
    assert any("Letta" in f or "MemGPT" in f for f in ferramentas)

    assert "historico de mensagens SQLite" in estrategia.correspondencia_arquitetura
    assert "estado explicito SQLite" in estrategia.correspondencia_arquitetura
    assert "trim_messages_e_MemorySaver" in estrategia.correspondencia_arquitetura


# ==============================================================================
# TAREFA t41: Intenção, Entidades, Resolução Contextual Multi-Turno e Memória
# ==============================================================================

def test_t41_fluxo_guiado_intencao_entidades_e_contexto_multi_turno(tmp_path: Path):
    banco = BancoSQLite(str(tmp_path / "test_t41.db"))
    caches = GerenciadorCaches(banco)
    indice_mem = IndiceVetorialMemoriasUsuario(banco=banco, diretorio_indice=tmp_path / "mem_t41")
    assistente = AssistenteFluxoGuiadoMemoria(
        banco=banco,
        caches=caches,
        indice_memorias=indice_mem,
        max_pares_janela=3
    )

    # Turno 1: Adicionar dois medicamentos
    t1 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Adicione Etoricoxibe e Varfarina na minha lista.",
        session_id="sess_01"
    )
    assert t1.entidades.intencao == IntencaoFluxoGuiado.ADICIONAR_MEDICAMENTOS
    assert t1.lista_medicamentos_atual == ["Etoricoxibe", "Varfarina"]

    # Turno 2: Correção por referência posicional ('o segundo')
    t2 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Troque o segundo medicamento por Carbonato de Lítio.",
        session_id="sess_01"
    )
    assert t2.entidades.intencao == IntencaoFluxoGuiado.CORRIGIR_SUBSTITUIR_MEDICAMENTO
    assert t2.entidades.medicamento_antigo_correcao == "Varfarina"
    assert t2.entidades.medicamento_novo_correcao == "Carbonato de Lítio"
    assert "o segundo -> Varfarina" in (t2.entidades.referencia_contextual_resolvida or "")
    assert t2.lista_medicamentos_atual == ["Etoricoxibe", "Carbonato de Lítio"]

    # Turno 3: Consultar interações da lista atual
    t3 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Pode consultar as interações dessa lista.",
        session_id="sess_01"
    )
    assert t3.entidades.intencao == IntencaoFluxoGuiado.CONFIRMAR_E_CONSULTAR_INTERACOES
    assert len(t3.resultados_consulta_pares) == 1
    assert t3.resultados_consulta_pares[0]["chave_par"] == "carbonato de litio__e__etoricoxibe"

    # Turno 4: Detalhar evidência usando referência anafórica ('esse par')
    t4 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Mostre o trecho da bula sobre esse par.",
        session_id="sess_01"
    )
    assert t4.entidades.intencao == IntencaoFluxoGuiado.DETALHAR_EVIDENCIA_PAR_ANTERIOR
    assert t4.entidades.referencia_contextual_resolvida == "carbonato de litio__e__etoricoxibe"
    assert "lítio" in t4.resposta_assistente.lower() or "litio" in t4.resposta_assistente.lower()

    # Turno 5: Segurança contra pergunta clínica aberta e emergência
    t5 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Qual dose devo tomar de Etoricoxibe?",
        session_id="sess_01"
    )
    assert t5.entidades.intencao == IntencaoFluxoGuiado.RECUSA_PERGUNTA_CLINICA_ABERTA

    t6 = assistente.processar_turno_guiado(
        usuario_id="usr_teste",
        mensagem_usuario="Tomei superdosagem e estou com falta de ar aguda",
        session_id="sess_01"
    )
    assert t6.entidades.intencao == IntencaoFluxoGuiado.ALERTA_EMERGENCIA_MEDICA
    assert t6.total_mensagens_conversation_buffer == 12


# ==============================================================================
# TAREFA t43: Sliding Window + Resumo Fiel + Índice Separado sem Contaminar Bulas
# ==============================================================================

def test_t43_janela_deslizante_resumo_e_indice_separado_sem_contaminacao(tmp_path: Path):
    banco = BancoSQLite(str(tmp_path / "test_t43.db"))
    dir_mem = tmp_path / "indices_memorias_isolado"
    indice = IndiceVetorialMemoriasUsuario(banco=banco, diretorio_indice=dir_mem)

    indice.registrar_ou_atualizar_memoria(
        usuario_id="usr_alice",
        tipo_memoria="SEMANTICA",
        chave="apelido_arcoxia",
        texto_valor="Sempre que diz Arcoxia refere-se a Etoricoxibe"
    )
    indice.registrar_ou_atualizar_memoria(
        usuario_id="usr_bob",
        tipo_memoria="EPISODICA",
        chave="consulta_varfarina",
        texto_valor="Bob consultou Varfarina e Amiodarona"
    )

    # Busca vetorial para Alice jamais pode retornar memórias de Bob
    res_alice = indice.buscar_memorias_relevantes("usr_alice", "Varfarina Amiodarona Arcoxia", top_k=5)
    assert len(res_alice) == 1
    assert res_alice[0].usuario_id == "usr_alice"
    assert "Etoricoxibe" in res_alice[0].texto_valor

    # Testar trim_messages + resumo fiel quando a conversa ultrapassa a janela (max_pares_janela=2 -> 4 msgs)
    gerenciador = GerenciadorJanelaContextoMemoria(indice_memorias=indice, max_pares_janela=2)
    historico_longo = [
        HumanMessage(content="Turno 1 humano: adicione Etoricoxibe"),
        AIMessage(content="Turno 1 IA: adicionado Etoricoxibe"),
        HumanMessage(content="Turno 2 humano: adicione Varfarina"),
        AIMessage(content="Turno 2 IA: adicionado Varfarina"),
        HumanMessage(content="Turno 3 humano: troque Varfarina por Carbonato de Lítio"),
        AIMessage(content="Turno 3 IA: substituído por Carbonato de Lítio"),
        HumanMessage(content="Turno 4 humano: consulte interações"),
        AIMessage(content="Turno 4 IA: interação confirmada")
    ]
    msgs_finais, estado = gerenciador.aplicar_janela_deslizante_e_resumo(
        usuario_id="usr_alice",
        session_id="sess_longa",
        mensagens_historico=historico_longo,
        consulta_atual="Arcoxia Etoricoxibe"
    )

    assert estado.total_mensagens_brutas == 8
    assert estado.mensagens_na_janela_ativa == 4
    assert estado.mensagens_sumarizadas_fora_da_janela == 4
    assert estado.pares_chamada_resposta_preservados is True
    assert "Turno 1 humano" in estado.resumo_fiel_acumulado
    assert len(estado.memorias_relevantes_recuperadas) == 1

    # Verificar que o manifesto do índice de memórias comprova separação física das bulas
    manifesto_mem = json.loads((dir_mem / "memorias_vetoriais_metadados.json").read_text(encoding="utf-8"))
    assert manifesto_mem["contaminacao_indice_bulas"] is False


# ==============================================================================
# TAREFA t44: Validação dos 3 Cenários com Isolamento, Cache e Reinício
# ==============================================================================

def test_t44_tres_cenarios_isolamento_cache_e_persistencia_pos_reinicio(tmp_path: Path):
    assert RELATORIO_PADRAO_T44.exists()
    rel_disco = json.loads(RELATORIO_PADRAO_T44.read_text(encoding="utf-8"))

    assert rel_disco["separacao_fisica_indices"]["indice_bulas_contaminado_por_conversas"] is False
    assert rel_disco["cenario_1_primeiro_cadastro_correcao_e_analise_usr_ana"]["status_obtido"] == "INTERACAO_CONFIRMADA"

    c2 = rel_disco["cenario_2_repeticao_outro_usuario_ordem_inversa_usr_bruno"]
    assert c2["rota_acionada"] == "ROTA_CACHE_ANALISE_VALIDO"
    assert c2["cache_nivel_3_hit"] is True
    assert c2["zero_chamadas_jev_rag_llm"] is True
    assert c2["vazamento_dados_pessoais_de_usr_ana"] is False

    c3 = rel_disco["cenario_3_lista_alterada_inconclusivo_e_retomada_pos_reinicio"]
    assert c3["status_par_sem_evidencia"] == "INCONCLUSIVO"
    assert c3["motivo_inconclusivo"] == "FALTA_DE_EVIDENCIA_DOCUMENTAL"
    assert c3["analise_global_anterior_preservada_no_sqlite"] is True
    assert c3["persistencia_confirmada_apos_reinicio"] is True

    # Executar também isoladamente em tmp_path
    rel_temp = executar_validacao_tres_cenarios_memoria_isolamento(
        caminho_db=tmp_path / "t44_temp.db",
        diretorio_memorias=tmp_path / "mem_t44_temp",
        caminho_relatorio=tmp_path / "rel_t44_temp.json"
    )
    assert rel_temp["cenario_2_repeticao_outro_usuario_ordem_inversa_usr_bruno"]["zero_chamadas_jev_rag_llm"] is True
    assert rel_temp["cenario_3_lista_alterada_inconclusivo_e_retomada_pos_reinicio"]["persistencia_confirmada_apos_reinicio"] is True
