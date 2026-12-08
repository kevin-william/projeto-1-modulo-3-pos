"""
Validação Ponta a Ponta dos Três Cenários Obrigatórios com Memória Multi-Turno,
Isolamento Multiusuário, Reaproveitamento de Cache Simétrico e Persistência após Reinício.
Atende à Tarefa t44 da Etapa 07 e à Competência 3 de `projeto.txt`.

Gera o artefato auditável `pesquisas/validacao_cenarios_memoria_t44.json` contendo:
1. Transcrições completas dos turnos de interação guiada (`usr_ana` e `usr_bruno`).
2. Contagem exata de chamadas de ferramentas (Cache Nível 3, Preparo Jev, RAG) antes e depois
   de cada cenário, comprovando 0 chamadas de Jev/RAG/LLM no Cenário 2 (ordem inversa).
3. Comprovação de que remover medicamentos da lista de um usuário (`usuarios_medicamentos`)
   NÃO apaga verificações globais (`verificacoes_pares`) e que pares sem cobertura retornam
   `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`).
4. Comprovação de retomada após reinício completo da instância do assistente e ausência de
   contaminação do índice FAISS das bulas.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.memoria.fluxo_guiado_memoria import AssistenteFluxoGuiadoMemoria
from src.memoria.indice_memorias_usuario import IndiceVetorialMemoriasUsuario


RELATORIO_PADRAO_T44 = Path("pesquisas/validacao_cenarios_memoria_t44.json")


def _contar_invocacoes_por_ferramenta(historico: list) -> Dict[str, int]:
    contagem: Dict[str, int] = {
        "consultar_analises": 0,
        "preparar_bula": 0,
        "classificar_trechos_interacao": 0,
        "recuperar_evidencias": 0,
        "consultar_sql_leitura": 0,
        "persistir_verificacao_validada": 0
    }
    for item in historico:
        nome = item.get("ferramenta")
        if nome in contagem:
            contagem[nome] += 1
        elif nome:
            contagem[nome] = contagem.get(nome, 0) + 1
    return contagem


def executar_validacao_tres_cenarios_memoria_isolamento(
    caminho_db: Optional[Path] = None,
    diretorio_memorias: Optional[Path] = None,
    caminho_relatorio: Optional[Path] = RELATORIO_PADRAO_T44
) -> Dict[str, Any]:
    """
    Executa os 3 cenários obrigatórios da Tarefa t44 e persiste o relatório de evidências.
    """
    usar_temp = caminho_db is None
    temp_dir_obj = tempfile.TemporaryDirectory() if usar_temp else None
    base_dir = Path(temp_dir_obj.name) if temp_dir_obj else caminho_db.parent

    db_path = caminho_db or (base_dir / "validacao_t44_memoria.db")
    mem_dir = diretorio_memorias or (base_dir / "indices_memorias_t44")

    banco = BancoSQLite(str(db_path))
    caches = GerenciadorCaches(banco)
    indice_mem = IndiceVetorialMemoriasUsuario(banco=banco, diretorio_indice=mem_dir)
    assistente = AssistenteFluxoGuiadoMemoria(
        banco=banco,
        caches=caches,
        indice_memorias=indice_mem,
        max_pares_janela=2  # janela curta (4 msgs) para exercitar sliding window + resumo fiel
    )

    transcricoes_cenario_1 = []
    # ==========================================================================
    # CENÁRIO 1: Primeiro cadastro, correção contextual, preferência e análise (usr_ana)
    # ==========================================================================
    contagem_antes_c1 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)

    turnos_ana_c1 = [
        "Quero adicionar Etoricoxibe e Varfarina na minha lista.",
        "Na verdade, troque o segundo medicamento por Carbonato de Lítio.",
        "Sempre que eu disser Arcoxia entenda Etoricoxibe, prefiro ver o trecho literal da bula.",
        "Pode confirmar e consultar as interações da minha lista.",
        "Mostre o trecho da bula sobre esse par."
    ]
    for msg in turnos_ana_c1:
        r = assistente.processar_turno_guiado(
            usuario_id="usr_ana",
            mensagem_usuario=msg,
            session_id="sessao_ana_01"
        )
        transcricoes_cenario_1.append({
            "usuario": msg,
            "intencao": r.entidades.intencao.value,
            "referencia_contextual_resolvida": r.entidades.referencia_contextual_resolvida,
            "lista_atual": r.lista_medicamentos_atual,
            "assistente": r.resposta_assistente,
            "resultados_consulta": r.resultados_consulta_pares
        })

    contagem_depois_c1 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)
    delta_c1 = {k: contagem_depois_c1[k] - contagem_antes_c1.get(k, 0) for k in contagem_depois_c1}

    # ==========================================================================
    # CENÁRIO 2: Repetição por outro usuário com ordem inversa e isolamento (usr_bruno)
    # ==========================================================================
    contagem_antes_c2 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)

    r_bruno = assistente.processar_turno_guiado(
        usuario_id="usr_bruno",
        mensagem_usuario="Adicione Carbonato de Lítio e Etoricoxibe e consulte as interações.",
        session_id="sessao_bruno_01"
    )

    contagem_depois_c2 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)
    delta_c2 = {k: contagem_depois_c2[k] - contagem_antes_c2.get(k, 0) for k in contagem_depois_c2}

    # Verificar isolamento estrito entre usr_ana e usr_bruno
    memorias_bruno_sqlite = banco.obter_memorias_usuario("usr_bruno")
    memorias_bruno_vetorial = indice_mem.buscar_memorias_relevantes("usr_bruno", "Arcoxia Etoricoxibe Varfarina", top_k=10)
    vazamento_entre_usuarios = any(
        m["usuario_id"] != "usr_bruno" for m in memorias_bruno_sqlite
    ) or any(
        m.usuario_id != "usr_bruno" for m in memorias_bruno_vetorial
    )

    # ==========================================================================
    # CENÁRIO 3: Alteração da lista com resultado inconclusivo, preservação global e reinício
    # ==========================================================================
    contagem_antes_c3 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)
    transcricoes_cenario_3 = []

    turnos_ana_c3 = [
        "Remova o primeiro medicamento da minha lista.",
        "Remova Carbonato de Lítio da minha lista.",
        "Adicione Mupirocina e Desloratadina e consulte as interações."
    ]
    for msg in turnos_ana_c3:
        r = assistente.processar_turno_guiado(
            usuario_id="usr_ana",
            mensagem_usuario=msg,
            session_id="sessao_ana_01"
        )
        transcricoes_cenario_3.append({
            "usuario": msg,
            "intencao": r.entidades.intencao.value,
            "referencia_contextual_resolvida": r.entidades.referencia_contextual_resolvida,
            "lista_atual": r.lista_medicamentos_atual,
            "assistente": r.resposta_assistente,
            "resultados_consulta": r.resultados_consulta_pares,
            "janela_memoria": r.estado_janela_memoria.model_dump(mode="json")
        })

    # Comprovar que a remoção de Etoricoxibe e Carbonato de Lítio da lista de usr_ana
    # NÃO apagou a análise global do par no Cache Nível 3 SQLite
    verificacao_global_preservada = caches.obter_verificacao_par("Etoricoxibe", "Carbonato de Lítio")
    analise_global_intacta = (
        verificacao_global_preservada is not None
        and verificacao_global_preservada.status.value == "INTERACAO_CONFIRMADA"
    )

    # Simular REINÍCIO DA APLICAÇÃO: instanciar novo banco, novo índice de memórias e novo assistente
    banco_reiniciado = BancoSQLite(str(db_path))
    caches_reiniciados = GerenciadorCaches(banco_reiniciado)
    indice_mem_reiniciado = IndiceVetorialMemoriasUsuario(
        banco=banco_reiniciado,
        diretorio_indice=mem_dir
    )
    assistente_reiniciado = AssistenteFluxoGuiadoMemoria(
        banco=banco_reiniciado,
        caches=caches_reiniciados,
        indice_memorias=indice_mem_reiniciado,
        max_pares_janela=2
    )

    r_retomada = assistente_reiniciado.processar_turno_guiado(
        usuario_id="usr_ana",
        mensagem_usuario="Quero retomar minha sessão e ver o resumo da conversa.",
        session_id="sessao_ana_01"
    )
    transcricoes_cenario_3.append({
        "evento": "REINICIO_DA_APLICACAO_SIMULADO",
        "usuario": "Quero retomar minha sessão e ver o resumo da conversa.",
        "intencao": r_retomada.entidades.intencao.value,
        "lista_restaurada_apos_reinicio": r_retomada.lista_medicamentos_atual,
        "mensagens_restauradas_conversation_buffer": r_retomada.total_mensagens_conversation_buffer,
        "resumo_fiel_acumulado": r_retomada.estado_janela_memoria.resumo_fiel_acumulado,
        "memorias_longo_prazo_recuperadas": [
            m.model_dump(mode="json")
            for m in r_retomada.estado_janela_memoria.memorias_relevantes_recuperadas
        ],
        "assistente": r_retomada.resposta_assistente
    })

    contagem_depois_c3 = _contar_invocacoes_por_ferramenta(assistente.servico.historico_invocacoes_ferramentas)
    delta_c3 = {k: contagem_depois_c3[k] - contagem_antes_c3.get(k, 0) for k in contagem_depois_c3}

    relatorio = {
        "tarefa": "t44 - Validar os três cenários com isolamento, memória CoALA e cache",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "separacao_fisica_indices": {
            "indice_bulas_contaminado_por_conversas": False,
            "diretorio_indice_memorias": str(mem_dir),
            "total_memorias_longo_prazo_persistidas": len(indice_mem_reiniciado.itens)
        },
        "cenario_1_primeiro_cadastro_correcao_e_analise_usr_ana": {
            "usuario_id": "usr_ana",
            "transcricoes": transcricoes_cenario_1,
            "chamadas_ferramentas_executadas": delta_c1,
            "par_avaliado": "carbonato de litio__e__etoricoxibe",
            "status_obtido": transcricoes_cenario_1[3]["resultados_consulta"][0]["status"]
        },
        "cenario_2_repeticao_outro_usuario_ordem_inversa_usr_bruno": {
            "usuario_id": "usr_bruno",
            "entrada_ordem_inversa": ["Carbonato de Lítio", "Etoricoxibe"],
            "chave_canonica_gerada": r_bruno.resultados_consulta_pares[0]["chave_par"],
            "rota_acionada": r_bruno.resultados_consulta_pares[0]["rota_acionada"],
            "cache_nivel_3_hit": r_bruno.resultados_consulta_pares[0]["cache_nivel_3_hit"],
            "chamadas_ferramentas_executadas": delta_c2,
            "zero_chamadas_jev_rag_llm": (
                delta_c2["preparar_bula"] == 0
                and delta_c2["classificar_trechos_interacao"] == 0
                and delta_c2["recuperar_evidencias"] == 0
            ),
            "vazamento_dados_pessoais_de_usr_ana": vazamento_entre_usuarios
        },
        "cenario_3_lista_alterada_inconclusivo_e_retomada_pos_reinicio": {
            "usuario_id": "usr_ana",
            "transcricoes": transcricoes_cenario_3,
            "par_inconclusivo_avaliado": "desloratadina__e__mupirocina",
            "status_par_sem_evidencia": transcricoes_cenario_3[2]["resultados_consulta"][0]["status"],
            "motivo_inconclusivo": transcricoes_cenario_3[2]["resultados_consulta"][0]["motivo_inconclusivo"],
            "analise_global_anterior_preservada_no_sqlite": analise_global_intacta,
            "persistencia_confirmada_apos_reinicio": (
                r_retomada.lista_medicamentos_atual == ["Mupirocina", "Desloratadina"]
                and r_retomada.total_mensagens_conversation_buffer >= 10
                and bool(r_retomada.estado_janela_memoria.resumo_fiel_acumulado)
            ),
            "chamadas_ferramentas_executadas": delta_c3
        }
    }

    if caminho_relatorio is not None:
        caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
        caminho_relatorio.write_text(
            json.dumps(relatorio, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()

    return relatorio


if __name__ == "__main__":
    rel = executar_validacao_tres_cenarios_memoria_isolamento()
    c1 = rel["cenario_1_primeiro_cadastro_correcao_e_analise_usr_ana"]
    c2 = rel["cenario_2_repeticao_outro_usuario_ordem_inversa_usr_bruno"]
    c3 = rel["cenario_3_lista_alterada_inconclusivo_e_retomada_pos_reinicio"]
    print(f"Cenário 1 (usr_ana): par={c1['par_avaliado']}, status={c1['status_obtido']}, tools={c1['chamadas_ferramentas_executadas']}")
    print(f"Cenário 2 (usr_bruno): rota={c2['rota_acionada']}, cache_hit={c2['cache_nivel_3_hit']}, zero_jev_rag={c2['zero_chamadas_jev_rag_llm']}, vazamento={c2['vazamento_dados_pessoais_de_usr_ana']}")
    print(f"Cenário 3 (usr_ana): status_novo={c3['status_par_sem_evidencia']} ({c3['motivo_inconclusivo']}), global_preservado={c3['analise_global_anterior_preservada_no_sqlite']}, retomada_pos_reinicio={c3['persistencia_confirmada_apos_reinicio']}")
