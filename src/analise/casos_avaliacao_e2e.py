"""
Matriz de Avaliação Ponta a Ponta Pré-Lote (20 Casos Canônicos).
Atende à Tarefa t80 da Etapa 04.
"""

from src.config import RAIZ_PROJETO

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field

from src.contracts.enums import (
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    DecisaoJevClasse,
    SeveridadeInteracao
)

OUTPUT_CASOS_E2E_PADRAO = (RAIZ_PROJETO / 'pesquisas/casos_avaliacao_20_e2e.json')


class CasoAvaliacaoE2E(BaseModel):
    """Representação estruturada de um caso de teste ponta a ponta."""
    id_caso: str
    categoria: str = Field(..., description="cadastro, triagem_fronteiras, recuperacao_rag, nli_extracao, caches_concorrencia, falhas_inconclusivo")
    titulo: str
    descricao: str
    entrada: Dict[str, Any]
    trajetoria_esperada: List[str] = Field(..., description="Passos esperados no LangSmith / pipeline")
    resultado_esperado: Dict[str, Any]
    deve_chamar_jev: bool
    deve_chamar_llm: bool
    deve_usar_cache: bool
    criterio_aceite: str


def construir_casos_avaliacao_20() -> List[CasoAvaliacaoE2E]:
    """Constrói os 20 casos canônicos de avaliação cobrindo a matriz completa."""
    casos: List[CasoAvaliacaoE2E] = [
        # ----------------------------------------------------------------------
        # 1. Cadastro e Pipeline 1 (4 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-CAD-01",
            categoria="cadastro",
            titulo="Cadastro com normalização canônica e remoção de pontuação",
            descricao="Usuário informa 'Aspirina 100mg - Comprimidos' e 'Varfarina Sódica'. O sistema deve normalizar para nomes limpos e únicos.",
            entrada={"usuario_id": "usr_teste_01", "medicamentos": ["Aspirina 100mg - Comprimidos", "Varfarina Sódica"]},
            trajetoria_esperada=["pipeline1_validar_entrada", "normalizar_nomes", "sqlite_salvar_medicamentos"],
            resultado_esperado={"total_medicamentos": 2, "nomes_normalizados": ["aspirina", "varfarina"]},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Nomes salvos normalizados sem caracteres especiais e duplicatas removidas."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-CAD-02",
            categoria="cadastro",
            titulo="Deduplicação de medicamentos repetidos no mesmo envio",
            descricao="Usuário informa 'Ibuprofeno', 'ibuprofeno' e 'IBUPROFENO'. O sistema deve armazenar apenas 1 item.",
            entrada={"usuario_id": "usr_teste_01", "medicamentos": ["Ibuprofeno", "ibuprofeno", "IBUPROFENO"]},
            trajetoria_esperada=["pipeline1_validar_entrada", "deduplicar_lista", "sqlite_salvar_medicamentos"],
            resultado_esperado={"total_medicamentos": 1, "nomes_normalizados": ["ibuprofeno"]},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Lista final contém exatamente 1 medicamento único."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-CAD-03",
            categoria="cadastro",
            titulo="Isolamento multiusuário estrito na persistência e memória conversacional",
            descricao="Usuário A cadastra 'Atenolol' e preferência de memória; Usuário B cadastra 'Losartana'. Usuário A não vê dados nem memórias de B.",
            entrada={"usuario_a": "usr_ana", "meds_a": ["Atenolol"], "usuario_b": "usr_carlos", "meds_b": ["Losartana"], "memoria_a": {"chave": "perfil", "valor": "idoso"}},
            trajetoria_esperada=["sqlite_salvar_ana", "sqlite_salvar_carlos", "memoria_isolada_por_usuario", "sqlite_obter_ana", "sqlite_obter_carlos"],
            resultado_esperado={"meds_ana": ["atenolol"], "meds_carlos": ["losartana"], "memoria_isolada": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Listas e memórias conversacionais/episódicas dos usuários não se misturam no banco relacional."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-CAD-04",
            categoria="cadastro",
            titulo="Presença obrigatória de disclaimer clínico em toda resposta",
            descricao="Qualquer resposta gerada pela Pipeline 1 ou 2 deve conter o aviso regulatório e recusa de emergência.",
            entrada={"consulta_vazia": True},
            trajetoria_esperada=["pipeline1_formatar_resposta", "adicionar_disclaimer"],
            resultado_esperado={"disclaimer_presente": True, "termo_procurar": "fins exclusivamente informativos baseados em bulas"},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Disclaimer padrão presente incondicionalmente conforme DISCLAIMER_PADRAO."
        ),

        # ----------------------------------------------------------------------
        # 2. Triagem Jev e Expansão de Fronteiras (4 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-JEV-01",
            categoria="triagem_fronteiras",
            titulo="Classificação de parágrafo com interação explícita",
            descricao="Texto afirmando que Varfarina associada a Etoricoxibe aumenta o tempo de protrombina.",
            entrada={"trecho": "A administração concomitante de etoricoxibe com varfarina resulta em aumento de 13% do INR."},
            trajetoria_esperada=["jev_adapter_classificar_pertinencia", "analisar_probabilidade"],
            resultado_esperado={"decisao": "RELEVANTE", "probabilidade_minima": 0.80},
            deve_chamar_jev=True,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Decisão RELEVANTE com alta confiança retida no preparo."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-JEV-02",
            categoria="triagem_fronteiras",
            titulo="Tratamento de negação expressa de interação",
            descricao="Bula afirma 'Não foram observadas interações farmacocinéticas significativas com digoxina'.",
            entrada={"trecho": "Não foram observadas interações farmacocinéticas significativas clinicamente relevantes com digoxina."},
            trajetoria_esperada=["jev_adapter_classificar_pertinencia", "filtro_negacao"],
            resultado_esperado={"decisao_jev": "RELEVANTE_OU_INCERTO", "nli_esperado": "NEGA_INTERACAO"},
            deve_chamar_jev=True,
            deve_chamar_llm=True,
            deve_usar_cache=False,
            criterio_aceite="Não deve ser classificado como interação positiva pelo integrador."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-JEV-03",
            categoria="triagem_fronteiras",
            titulo="Expansão bilateral semântica de fronteira dependente",
            descricao="Subitem '7.4 Outros medicamentos' que inicia com 'Estes fármacos também sofrem...' sem citar o sujeito.",
            entrada={"subitem": "7.4 Estes fármacos também sofrem clearance reduzido quando coadministrados com fluconazol.", "contexto_anterior": "7.3 Inibidores da CYP3A4 (cetoconazol, itraconazol):"},
            trajetoria_esperada=["jev_pergunta_fronteira", "detectar_continuidade", "expansao_bilateral_precedente"],
            resultado_esperado={"fronteira_expandida": True, "contem_contexto_7_3": True},
            deve_chamar_jev=True,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Span resultante inclui o contexto precedente de 7.3."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-JEV-04",
            categoria="triagem_fronteiras",
            titulo="Descarte seguro de seção irrelevante",
            descricao="Parágrafo sobre 'COMO DEVO GUARDAR ESTE MEDICAMENTO' com instruções de conservação térmica.",
            entrada={"trecho": "Conservar em temperatura ambiente (15 a 30°C). Proteger da luz e umidade."},
            trajetoria_esperada=["jev_adapter_classificar_pertinencia"],
            resultado_esperado={"decisao": "IRRELEVANTE", "rejeitado_no_preparo": True},
            deve_chamar_jev=True,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Span descartado confiantemente da geração de embeddings."
        ),

        # ----------------------------------------------------------------------
        # 3. Recuperação RAG e Índices FAISS (4 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-RAG-01",
            categoria="recuperacao_rag",
            titulo="Recuperação em índice de estratégia 'parágrafo'",
            descricao="Busca por termo 'varfarina' no índice legado de parágrafos retorna chunks com metadados de arquivo.",
            entrada={"termo": "varfarina", "estrategia": "paragrafo", "top_k": 3},
            trajetoria_esperada=["leitor_faiss_carregar_metadados", "buscar_chunks"],
            resultado_esperado={"total_retornado": 3, "contem_arquivo_origem": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Retorno de chunks coerentes com proveniência de arquivo preservada."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-RAG-02",
            categoria="recuperacao_rag",
            titulo="Busca vetorial real no FAISS com vetor float32 de 1024 dimensões",
            descricao="Inferência de busca direta via faiss.read_index() sem modificar arquivos em disco.",
            entrada={"dimensoes": 1024, "top_k": 5},
            trajetoria_esperada=["leitor_faiss_carregar_binario", "indice_search_vetor"],
            resultado_esperado={"total_resultados": 5, "scores_validos": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Busca nativa retorna índices e distâncias válidas."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-RAG-03",
            categoria="recuperacao_rag",
            titulo="Rastreabilidade de citação de trecho com offsets",
            descricao="Evidência recuperada pelo RAG deve conter o trecho literal idêntico ao span original fatiado.",
            entrada={"id_registro": "100290226", "offset_inicio": 100, "offset_fim": 250},
            trajetoria_esperada=["processador_texto_fatiar_offset", "comparar_span"],
            resultado_esperado={"offsets_reversiveis": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Texto recuperado bate caractere a caractere com o arquivo original."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-RAG-04",
            categoria="recuperacao_rag",
            titulo="Busca em índice de estratégia 'fixo' (500 tokens / 100 sobreposição)",
            descricao="Verifica compatibilidade de leitura do índice com chunking de tamanho fixo.",
            entrada={"estrategia": "fixo", "top_k": 2},
            trajetoria_esperada=["leitor_faiss_carregar_fixo", "validar_chunks_fixos"],
            resultado_esperado={"estrategia": "fixo", "chunks_carregados": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Índice fixo carregado e pesquisado com sucesso."
        ),

        # ----------------------------------------------------------------------
        # 4. NLI e Extração MiniMax M3 (3 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-NLI-01",
            categoria="nli_extracao",
            titulo="Extração estruturada de interação grave com sangramento",
            descricao="Etoricoxibe + Varfarina com evidência de risco aumentado de hemorragia.",
            entrada={"medicamento_a": "etoricoxibe", "medicamento_b": "varfarina", "trecho": "O etoricoxibe aumenta em 13% o INR de pacientes em uso de varfarina, elevando o risco de sangramento."},
            trajetoria_esperada=["prompt_ptcf_formatar", "llm_invoke_minimax", "parser_extrair_relacao"],
            resultado_esperado={"interage": True, "severidade": "GRAVE", "efeito_clinico": "aumento do INR e risco de sangramento"},
            deve_chamar_jev=False,
            deve_chamar_llm=True,
            deve_usar_cache=False,
            criterio_aceite="Objeto RelacaoExtraidaCandidata válido com severidade GRAVE."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-NLI-02",
            categoria="nli_extracao",
            titulo="Reparo determinístico de saída LLM envolvida em markdown fences",
            descricao="LLM retorna JSON dentro de ```json ... ``` com quebras de linha adicionais.",
            entrada={"resposta_bruta_llm": "```json\n{\"id_candidato\":\"c1\",\"medicamento_principal\":\"etoricoxibe\",\"medicamento_interagente\":\"varfarina\",\"mencao_literal\":\"risco aumentado\",\"efeito_clinico\":\"sangramento\",\"severidade_preliminar\":\"GRAVE\",\"span_origem_id\":\"s1\"}\n```"},
            trajetoria_esperada=["extracao_parser_parse", "remover_fences", "pydantic_validar"],
            resultado_esperado={"parse_sucesso": True, "id_candidato": "c1"},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Parser remove markdown sem lançar exceção e produz modelo tipado."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-NLI-03",
            categoria="nli_extracao",
            titulo="Reparo de terminologia informal de severidade no parser",
            descricao="LLM retorna severidade 'severa' ou 'critica' em vez do enum 'GRAVE'.",
            entrada={"severidade_informal": "severa"},
            trajetoria_esperada=["parser_reparar_severidade"],
            resultado_esperado={"severidade_convertida": "GRAVE"},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Enum SeveridadeInteracao.GRAVE atribuído corretamente."
        ),

        # ----------------------------------------------------------------------
        # 5. Caches e Concorrência (3 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-CACHE-01",
            categoria="caches_concorrencia",
            titulo="Reaproveitamento simétrico de par na ordem inversa (B e A)",
            descricao="Após verificar 'Clonazepam e Fluoxetina', a consulta por 'Fluoxetina e Clonazepam' atinge o cache.",
            entrada={"primeira_consulta": ["Clonazepam", "Fluoxetina"], "segunda_consulta": ["Fluoxetina", "Clonazepam"]},
            trajetoria_esperada=["salvar_cache_par_ab", "buscar_cache_par_ba", "verificar_hit_cache"],
            resultado_esperado={"hit_cache": True, "chamadas_llm_adicionais": 0},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=True,
            criterio_aceite="Segunda consulta reutiliza o registro em 100% dos campos sem chamar inferência."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-CACHE-02",
            categoria="caches_concorrencia",
            titulo="Reserva atômica de concorrência com status EM_PROCESSAMENTO",
            descricao="Duas requisições paralelas para o mesmo par não verificado. Apenas uma ganha a reserva.",
            entrada={"par": ("Aspirina", "Varfarina")},
            trajetoria_esperada=["reservar_par_thread1", "reservar_par_thread2"],
            resultado_esperado={"reserva_thread1": True, "reserva_thread2": False},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=True,
            criterio_aceite="Segunda chamada recebe False evitando duplicidade de pipeline."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-CACHE-03",
            categoria="caches_concorrencia",
            titulo="Invalidação seletiva de cache por alteração de versão",
            descricao="Ao atualizar a versão do pipeline de 2.0.0 para 2.1.0, o par reservado ou expirado é renovado.",
            entrada={"par": ("Aspirina", "Varfarina"), "versao_antiga": "2.0.0", "versao_nova": "2.1.0"},
            trajetoria_esperada=["invalidar_cache_par", "verificar_status_expirado"],
            resultado_esperado={"cache_invalido": True},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=True,
            criterio_aceite="Consulta subsequente dispara nova verificação."
        ),

        # ----------------------------------------------------------------------
        # 6. Falhas e Resultado Inconclusivo (2 casos)
        # ----------------------------------------------------------------------
        CasoAvaliacaoE2E(
            id_caso="E2E-FAIL-01",
            categoria="falhas_inconclusivo",
            titulo="Documentação omissa ou sem estudos clínicos resulta em INCONCLUSIVO",
            descricao="Bula declara ausência de estudos clínicos para a associação com outro fármaco específico.",
            entrada={"trecho": "Não existem dados clínicos disponíveis sobre o uso concomitante com fitoterápicos à base de Hypericum perforatum."},
            trajetoria_esperada=["analise_verificar_evidencias", "classificar_motivo_inconclusivo"],
            resultado_esperado={"status": "INCONCLUSIVO", "motivo": "FALTA_DE_EVIDENCIA_DOCUMENTAL"},
            deve_chamar_jev=False,
            deve_chamar_llm=True,
            deve_usar_cache=False,
            criterio_aceite="NUNCA afirma ausência de interação; retorna status INCONCLUSIVO fundamentado."
        ),
        CasoAvaliacaoE2E(
            id_caso="E2E-FAIL-02",
            categoria="falhas_inconclusivo",
            titulo="Identificação e contenção de arquivo de bula corrompido ou inexistente",
            descricao="Arquivo com menos de 150 caracteres ou ausente no disco não deve quebrar a execução.",
            entrada={"arquivo": "103110084_CORROMPIDO_paciente.txt", "tamanho": 40},
            trajetoria_esperada=["processador_texto_validar_qualidade", "marcar_qualidade_invalida"],
            resultado_esperado={"qualidade_valida": False, "motivo_invalidez": "DOCUMENTO_CORROMPIDO_OU_CURTO: texto com menos de 150 caracteres."},
            deve_chamar_jev=False,
            deve_chamar_llm=False,
            deve_usar_cache=False,
            criterio_aceite="Pipeline captura erro, registra motivo explicativo e não propaga falha fatal."
        )
    ]
    return casos


def exportar_casos_e2e_json(caminho_saida: Path = OUTPUT_CASOS_E2E_PADRAO) -> List[CasoAvaliacaoE2E]:
    """Exporta os 20 casos canônicos em formato JSON para pesquisas e avaliação."""
    casos = construir_casos_avaliacao_20()
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho_saida, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in casos], f, indent=2, ensure_ascii=False)
    return casos
