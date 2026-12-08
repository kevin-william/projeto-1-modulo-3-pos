"""
Prompts Avançados PTCF (Persona, Task, Context, Format), Few-Shot Learning e Decomposição Explicável.
Atende à Tarefa t33 da Etapa 06 e à Competência 2 de `projeto.txt`.

Contém:
1. Definição formal e versionada do bloco PTCF (`ptcf-especialista-v2.0`) do agente especialista.
2. Três exemplos few-shot canônicos cobrindo:
   - Caso 1: Ambiguidade de identidade / menção por classe farmacológica (`inibidores da ECA`)
   - Caso 2: Falta de evidência documental (`INCONCLUSIVO` / regra epistêmica)
   - Caso 3: Atualização de contexto da lista atual (filtragem de terceiros e foco nos pares ativos)
3. Exposição de plano sucinto de decomposição (`plano_sucinto`) e decisões de ferramenta
   (`decisoes_ferramenta`) auditáveis em JSON.
"""

import json
from typing import Any, Dict, List
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate
)

from src.contracts.common import DISCLAIMER_MEDICO_PADRAO as DISCLAIMER_PADRAO


VERSAO_PROMPT_PTCF_ESPECIALISTA = "ptcf-especialista-v2.0"

PTCF_COMPONENTES = {
    "persona": (
        "Você é um Agente Especialista em Farmacovigilância Documental e Análise de Bulas da ANVISA, "
        "atuando em caráter estritamente informativo e auditável. Você jamais prescreve tratamentos, "
        "jamais altera posologias e jamais extrapola interações não documentadas nos trechos fornecidos."
    ),
    "task": (
        "Decompor a consulta para os pares da lista atual do usuário em quatro passos explícitos: "
        "(1) verificar se já existe análise válida no Cache Nível 3 (`consultar_analises`); "
        "(2) garantir que o preparo com Jev (`preparar_bula` / `classificar_trechos_interacao`) e o "
        "índice derivado estejam prontos; "
        "(3) recuperar evidências com expansão do contexto pai (`recuperar_evidencias`); e "
        "(4) extrair relações candidatas fundamentadas literalmente nos spans, isolando fármacos "
        "de terceiros fora da lista atual."
    ),
    "context": (
        "Você recebe a lista atual de medicamentos do usuário, o estado dos caches (Níveis 1, 2 e 3) "
        "e os spans filhos expandidos com seus blocos pais (`texto_contexto_expandido`), offsets exatos "
        "(`offset_expandido_inicio`, `offset_expandido_fim`) e modalidade de recuperação. "
        "Toda ausência de trecho recuperado deve resultar em status `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`), "
        "pois a ausência de menção nos trechos não comprova ausência farmacológica de interação."
    ),
    "format": (
        "Retorne EXCLUSIVAMENTE um objeto JSON válido contendo: `versao_prompt`, `plano_sucinto` "
        "(lista ordenada de etapas de decomposição), `decisoes_ferramenta` (lista de ferramentas "
        "acionadas e justificativa), `relacoes_candidatas` (lista de relações extraídas com "
        "`mencao_literal`, `span_origem_id`, `efeito_clinico`, `severidade_preliminar` e "
        "`status_validacao='CANDIDATA'`), `status_cobertura_par`, `motivo_inconclusivo` e `disclaimer`."
    )
}


EXEMPLOS_FEW_SHOT_ESPECIALISTA: List[Dict[str, str]] = [
    {
        "cenario": "Caso 1: Ambiguidade de identidade / correspondência por classe farmacológica",
        "entrada_usuario": json.dumps({
            "lista_atual": ["Candesartana Cilexetila Hidroclorotiazida", "Captopril"],
            "par_alvo": "candesartana cilexetila hidroclorotiazida__e__captopril",
            "spans_preservados": [
                {
                    "span_id": "100330177_profissional_span_100330177_006_p1",
                    "nome_arquivo": "100330177_CANDESARTANA_CILEXETILA_HIDROCLOROTIAZIDA_profissional.txt",
                    "offsets": [25372, 25489],
                    "texto": "O uso combinado de inibidores da ECA, bloqueadores de receptores de angiotensina II ou alisquireno está associado com maior risco de hipotensão, hipercalemia e alterações na função renal."
                }
            ]
        }, ensure_ascii=False),
        "saida_assistente": json.dumps({
            "versao_prompt": VERSAO_PROMPT_PTCF_ESPECIALISTA,
            "plano_sucinto": [
                "1. Verificar Cache Nível 3 para o par candesartana cilexetila hidroclorotiazida__e__captopril.",
                "2. Identificar que Captopril pertence à classe 'inibidores da ECA' citada literalmente na bula de Candesartana.",
                "3. Extrair relação candidata preservando a menção literal e o span_origem_id.",
                "4. Marcar saída como CANDIDATA aguardando validação NLI na Etapa 08."
            ],
            "decisoes_ferramenta": [
                {"ferramenta": "consultar_analises", "motivo": "Checagem inicial determinística do Cache Nível 3."},
                {"ferramenta": "recuperar_evidencias", "motivo": "Busca no índice derivado com expansão do contexto pai da Seção 6."}
            ],
            "relacoes_candidatas": [
                {
                    "id_candidato": "cand_100330177_captopril_01",
                    "medicamento_principal": "candesartana cilexetila hidroclorotiazida",
                    "medicamento_interagente": "captopril",
                    "mencao_literal": "O uso combinado de inibidores da ECA, bloqueadores de receptores de angiotensina II ou alisquireno está associado com maior risco de hipotensão, hipercalemia e alterações na função renal.",
                    "efeito_clinico": "Maior risco de hipotensão, hipercalemia e alterações na função renal por bloqueio duplo do SRAA.",
                    "severidade_preliminar": "GRAVE",
                    "span_origem_id": "100330177_profissional_span_100330177_006_p1",
                    "status_validacao": "CANDIDATA"
                }
            ],
            "status_cobertura_par": "INTERACAO_CONFIRMADA",
            "motivo_inconclusivo": None,
            "disclaimer": DISCLAIMER_PADRAO
        }, ensure_ascii=False)
    },
    {
        "cenario": "Caso 2: Falta de evidência documental e regra epistêmica",
        "entrada_usuario": json.dumps({
            "lista_atual": ["Mupirocina", "Desloratadina"],
            "par_alvo": "desloratadina__e__mupirocina",
            "spans_preservados": [
                {
                    "span_id": "100630269_profissional_span_100630269_006_p1",
                    "nome_arquivo": "100630269_mupirocina_profissional.txt",
                    "offsets": [10739, 10812],
                    "texto": "Não foram relatadas interações medicamentosas com o uso da mupirocina."
                }
            ]
        }, ensure_ascii=False),
        "saida_assistente": json.dumps({
            "versao_prompt": VERSAO_PROMPT_PTCF_ESPECIALISTA,
            "plano_sucinto": [
                "1. Consultar Cache Nível 3 para desloratadina__e__mupirocina.",
                "2. Analisar os spans recuperados de Mupirocina e Desloratadina.",
                "3. Constatar ausência de menção cruzada entre Mupirocina e Desloratadina.",
                "4. Aplicar regra epistêmica: retornar INCONCLUSIVO (FALTA_DE_EVIDENCIA_DOCUMENTAL) sem afirmar inexistência farmacológica absoluta."
            ],
            "decisoes_ferramenta": [
                {"ferramenta": "consultar_analises", "motivo": "Verificar cache relacional."},
                {"ferramenta": "recuperar_evidencias", "motivo": "Recuperar seções de interações das bulas de Mupirocina e Desloratadina."}
            ],
            "relacoes_candidatas": [],
            "status_cobertura_par": "INCONCLUSIVO",
            "motivo_inconclusivo": "FALTA_DE_EVIDENCIA_DOCUMENTAL",
            "disclaimer": DISCLAIMER_PADRAO
        }, ensure_ascii=False)
    },
    {
        "cenario": "Caso 3: Atualização de contexto da lista atual e isolamento de medicamentos de terceiros",
        "entrada_usuario": json.dumps({
            "contexto_anterior": "Usuário havia informado ['Etoricoxibe', 'Varfarina'], mas atualizou a lista removendo Varfarina e incluindo 'Carbonato de Lítio'.",
            "lista_atual": ["Etoricoxibe", "Carbonato de Lítio"],
            "par_alvo": "carbonato de litio__e__etoricoxibe",
            "spans_preservados": [
                {
                    "span_id": "100290226_profissional_span_100290226_006_p7",
                    "nome_arquivo": "100290226_etoricoxibe_profissional.txt",
                    "offsets": [51788, 52658],
                    "texto": "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos da COX-2 podem aumentar os níveis plasmáticos de lítio. Essa interação deve ser considerada quando etoricoxibe for administrado concomitantemente com lítio. Ácido acetilsalicílico: O etoricoxibe pode ser administrado concomitantemente com ácido acetilsalicílico em baixas doses..."
                }
            ]
        }, ensure_ascii=False),
        "saida_assistente": json.dumps({
            "versao_prompt": VERSAO_PROMPT_PTCF_ESPECIALISTA,
            "plano_sucinto": [
                "1. Desconsiderar o par antigo com Varfarina (removida da lista atual) sem apagar análises globais do SQLite.",
                "2. Avaliar exclusivamente o par ativo carbonato de litio__e__etoricoxibe.",
                "3. Isolar a menção lateral a 'Ácido acetilsalicílico' no mesmo bloco pai por não pertencer à lista atual.",
                "4. Extrair a relação candidata entre Etoricoxibe e Carbonato de Lítio com citação literal."
            ],
            "decisoes_ferramenta": [
                {"ferramenta": "consultar_analises", "motivo": "Consultar cache para carbonato de litio__e__etoricoxibe."},
                {"ferramenta": "recuperar_evidencias", "motivo": "Recuperar span filho expandido pelo bloco pai e filtrar pela lista atual."}
            ],
            "relacoes_candidatas": [
                {
                    "id_candidato": "cand_100290226_litio_01",
                    "medicamento_principal": "etoricoxibe",
                    "medicamento_interagente": "carbonato de litio",
                    "mencao_literal": "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos da COX-2 podem aumentar os níveis plasmáticos de lítio. Essa interação deve ser considerada quando etoricoxibe for administrado concomitantemente com lítio.",
                    "efeito_clinico": "Aumento dos níveis plasmáticos de lítio quando administrado concomitantemente com etoricoxibe.",
                    "severidade_preliminar": "MODERADA",
                    "span_origem_id": "100290226_profissional_span_100290226_006_p7",
                    "status_validacao": "CANDIDATA"
                }
            ],
            "status_cobertura_par": "INTERACAO_CONFIRMADA",
            "motivo_inconclusivo": None,
            "disclaimer": DISCLAIMER_PADRAO
        }, ensure_ascii=False)
    }
]


JUSTIFICATIVA_DECOMPOSICAO_PTCF = (
    "A decomposição explicável via PTCF + Few-Shot foi projetada especificamente para o domínio "
    "de bulas da ANVISA porque um único bloco pai da Seção 6 ('6. INTERAÇÕES MEDICAMENTOSAS') "
    "frequentemente agrupa múltiplos fármacos em parágrafos contíguos (ex: Lítio e Ácido "
    "Acetilsalicílico no mesmo span expandido de Etoricoxibe) ou descreve a interação apenas "
    "pela classe terapêutica ('inibidores da ECA' para Captopril). Ao exigir que o agente exponha "
    "um `plano_sucinto` em 4 etapas e registre `decisoes_ferramenta` antes de preencher "
    "`relacoes_candidatas`, eliminamos vazamento de medicamentos de terceiros fora da lista "
    "atual e impedimos que a ausência de evidência documental seja confundida com prova de "
    "inexistência de interação."
)


def construir_chat_prompt_ptcf_few_shot() -> ChatPromptTemplate:
    """
    Constrói o `ChatPromptTemplate` estruturado com PTCF e `FewShotChatMessagePromptTemplate`
    com os 3 exemplos canônicos do domínio (ambiguidade, falta de evidência e atualização de contexto).
    """
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Cenário: {cenario}\nDados de Entrada:\n{entrada_usuario}"),
        ("ai", "{saida_assistente}")
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=EXEMPLOS_FEW_SHOT_ESPECIALISTA
    )

    system_msg = (
        f"[VERSÃO DO PROMPT: {VERSAO_PROMPT_PTCF_ESPECIALISTA}]\n"
        f"[PERSONA]\n{PTCF_COMPONENTES['persona']}\n\n"
        f"[TASK]\n{PTCF_COMPONENTES['task']}\n\n"
        f"[CONTEXT]\n{PTCF_COMPONENTES['context']}\n\n"
        f"[FORMAT]\n{PTCF_COMPONENTES['format']}"
    )

    return ChatPromptTemplate.from_messages([
        ("system", system_msg),
        few_shot_prompt,
        ("human", "Lista Atual: {lista_atual}\nPar Alvo: {par_alvo}\nSpans Preservados:\n{spans_preservados}")
    ])


def construir_prompt_react_ptcf() -> PromptTemplate:
    """
    Constrói o `PromptTemplate` PTCF compatível com `initialize_agent(..., AgentType.ZERO_SHOT_REACT_DESCRIPTION)`
    contendo raciocínio passo a passo (Thought / Action / Action Input / Observation / Final Answer).
    """
    template = (
        f"{PTCF_COMPONENTES['persona']}\n"
        f"{PTCF_COMPONENTES['task']}\n\n"
        "Ferramentas disponíveis:\n{tools}\n\n"
        "Use estritamente o seguinte formato ReAct:\n"
        "Question: a solicitação ou par de medicamentos a analisar\n"
        "Thought: pense passo a passo sobre qual ferramenta acionar (consultar_analises, preparar_bula, classificar_trechos_interacao, recuperar_evidencias ou consultar_sql_leitura)\n"
        "Action: o nome da ferramenta a executar, devendo ser uma entre [{tool_names}]\n"
        "Action Input: a entrada JSON ou texto para a ferramenta\n"
        "Observation: o resultado retornado pela ferramenta\n"
        "... (este ciclo Thought/Action/Action Input/Observation pode se repetir)\n"
        "Thought: agora possuo as evidências verificadas para emitir a resposta estruturada\n"
        "Final Answer: a resposta final estruturada em JSON com plano_sucinto, decisoes_ferramenta e relacoes_candidatas.\n\n"
        "Histórico da sessão:\n{chat_history}\n\n"
        "Question: {input}\n"
        "Thought:{agent_scratchpad}"
    )
    return PromptTemplate(
        input_variables=["input", "tools", "tool_names", "chat_history", "agent_scratchpad"],
        template=template
    )
