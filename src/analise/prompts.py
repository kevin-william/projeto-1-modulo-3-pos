"""
Definição de Templates de Prompt e Perguntas Tipadas para a Etapa 02 (t20).
Separação formal entre a triagem tipada da API Jev e os prompts generativos do MiniMax M3.
"""

from typing import List, Dict, Any
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)

from src.contracts.pipeline2a_preparo import PerguntaJev


# ==============================================================================
# 1. PERGUNTAS TIPADAS JEV (Typesafe-AI)
# ==============================================================================

PERGUNTAS_JEV_TRIAGEM: List[PerguntaJev] = [
    PerguntaJev(
        pergunta_id="pertinencia_interacao",
        texto_pergunta="Este trecho descreve interações com outros medicamentos, substâncias ou alimentos?",
        tipo_pergunta="pertinencia"
    ),
    PerguntaJev(
        pergunta_id="continuidade_fronteira",
        texto_pergunta="Este trecho parece incompleto ou depende de frases do início ou fim do bloco para ser compreendido?",
        tipo_pergunta="continuidade"
    ),
    PerguntaJev(
        pergunta_id="classe_farmacologica",
        texto_pergunta="O trecho menciona uma classe de fármacos (ex: anticoagulantes, anti-inflamatórios) em vez de um remédio específico?",
        tipo_pergunta="pertinencia"
    ),
    PerguntaJev(
        pergunta_id="mecanismo_e_gravidade",
        texto_pergunta="O trecho cita consequências clínicas adversas como aumento de sangramento, toxicidade ou diminuição de efeito?",
        tipo_pergunta="pertinencia"
    )
]

# Casos controlados de teste com desafios de linguagem de bulas
TRECHOS_CONTROLE_BULA: Dict[str, Dict[str, Any]] = {
    "negacao_sem_interacao": {
        "texto": "Em estudos clínicos específicos com etoricoxibe, o uso concomitante com antiácidos não demonstrou efeitos clinicamente relevantes na farmacocinética do fármaco.",
        "tipo_desafio": "negacao",
        "esperado_interacao": False,
        "motivo": "Negação explícita de relevância clínica"
    },
    "falta_de_estudos": {
        "texto": "Não foram realizados estudos de interação farmacocinética adequados e bem controlados entre este medicamento e fitoterápicos ou suplementos alimentares.",
        "tipo_desafio": "falta_de_estudos",
        "esperado_interacao": False,
        "motivo": "Inconclusivo por ausência de evidência documentada"
    },
    "lista_multiplos_farmacos": {
        "texto": "A administração conjunta com indutores potentes do metabolismo como rifampicina, carbamazepina, fenitoína e fenobarbital reduz a concentração plasmática do princípio ativo em até 65%.",
        "tipo_desafio": "lista_farma",
        "esperado_interacao": True,
        "interagentes_citados": ["rifampicina", "carbamazepina", "fenitoína", "fenobarbital"]
    },
    "referencia_contexto_anterior": {
        "texto": "Nestes casos descritos no item anterior, recomenda-se monitoramento cuidadoso da INR durante os primeiros dias e ajuste posológico conforme prescrição médica.",
        "tipo_desafio": "contexto_anterior",
        "esperado_interacao": True,
        "depende_fronteira": True
    }
}


# ==============================================================================
# 2. TEMPLATES GENERATIVOS MINIMAX M3 (PromptTemplate e ChatPromptTemplate)
# ==============================================================================

# Framework PTCF: Persona, Task, Context, Format
SYSTEM_PROMPT_PTCF = (
    "PERSONA: Você é um Agente Especialista Farmacêutico encarregado da auditoria e extração "
    "estruturada de interações medicamentosas a partir de bulas oficiais.\n\n"
    "TASK: Analise o trecho fornecido da bula e extraia rigorosamente as relações de interação "
    "entre o medicamento principal da bula e quaisquer outros medicamentos, substâncias ou classes citadas.\n\n"
    "CONTEXT: Você recebe um recorte documental (span) com offsets preservados. Baseie-se estritamente nas "
    "frases literais da evidência. Nunca deduza interações não mencionadas no texto. Se o texto declarar que "
    "'não há estudos' ou 'não foram observadas alterações', NÃO classifique como interação positiva.\n\n"
    "FORMAT: Responda obrigatoriamente e exclusivamente em formato JSON compatível com o esquema RelacaoExtraidaCandidata, "
    "sem blocos conversacionais ou markdown ao redor."
)

HUMAN_PROMPT_EXTRAIR = (
    "Medicamento em análise: {medicamento_principal}\n"
    "Identificador do Span: {span_id}\n"
    "Trecho da Bula:\n\"\"\"\n{texto_trecho}\n\"\"\"\n\n"
    "Extraia a relação encontrada ou informe que não há interação comprovada no trecho no formato JSON especificado."
)

# ChatPromptTemplate moderno
CHAT_PROMPT_EXTRACAO = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT_PTCF),
    ("human", HUMAN_PROMPT_EXTRAIR)
])

# PromptTemplate de texto simples para chamadas monolíticas / legadas
PROMPT_TEMPLATE_TEXTO_SIMPLES = PromptTemplate(
    input_variables=["medicamento_principal", "span_id", "texto_trecho"],
    template=(
        SYSTEM_PROMPT_PTCF + "\n\n" + HUMAN_PROMPT_EXTRAIR
    )
)
