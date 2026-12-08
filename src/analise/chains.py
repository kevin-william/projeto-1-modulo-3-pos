"""
Composição de Chains nos estilos Declarativo (LCEL) e Imperativo (@chain).
Atende à Tarefa t22 da Etapa 02.
"""

from typing import Any, Dict, Optional
from langchain_core.runnables import chain, Runnable
from langchain_core.language_models.chat_models import BaseChatModel

from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.adaptadores.llm_factory import LLMFactory
from src.analise.prompts import CHAT_PROMPT_EXTRACAO
from src.analise.parsers import ExtracaoInteracoesParser, ParsingRelacaoError


# ==============================================================================
# 1. COMPOSIÇÃO DECLARATIVA (LCEL - OPERADOR PIPE)
# ==============================================================================

def criar_chain_declarativa(llm: Optional[BaseChatModel] = None) -> Runnable:
    """
    Composição declarativa moderna via LangChain Expression Language (LCEL):
    prompt | modelo | parser
    """
    modelo = llm or LLMFactory.criar_llm()
    parser = ExtracaoInteracoesParser()
    return CHAT_PROMPT_EXTRACAO | modelo | parser


# ==============================================================================
# 2. COMPOSIÇÃO IMPERATIVA (@chain FUNCTION)
# ==============================================================================

def criar_chain_imperativa(llm: Optional[BaseChatModel] = None) -> Runnable:
    """
    Cria a chain imperativa decorada com @chain, permitindo controle fino
    sobre pré-processamento de spans, inspeção de tokens e tratamento customizado de erros.
    """
    modelo = llm or LLMFactory.criar_llm()
    parser = ExtracaoInteracoesParser()

    @chain
    def extracao_imperativa(inputs: Dict[str, Any]) -> RelacaoExtraidaCandidata:
        # 1. Validação imperativa pré-voo
        medicamento = inputs.get("medicamento_principal")
        trecho = inputs.get("texto_trecho")
        span_id = inputs.get("span_id", "span_desconhecido")

        if not medicamento or not trecho:
            raise ValueError("Campos 'medicamento_principal' e 'texto_trecho' são obrigatórios.")

        # 2. Formatação explícita de mensagens
        mensagens = CHAT_PROMPT_EXTRACAO.format_messages(
            medicamento_principal=medicamento,
            span_id=span_id,
            texto_trecho=trecho
        )

        # 3. Invocação do modelo
        resposta_llm = modelo.invoke(mensagens)
        conteudo_texto = resposta_llm.content

        # 4. Parsing e tratamento determinístico de falha
        try:
            return parser.parse(conteudo_texto)
        except ParsingRelacaoError as e:
            # Em modo imperativo, podemos capturar e relançar ou registrar detalhe técnico
            raise

    return extracao_imperativa


# ==============================================================================
# 3. JUSTIFICATIVA TÉCNICA FORMAL DA ESCOLHA DE COMPOSIÇÃO
# ==============================================================================

JUSTIFICATIVA_TECNICA_COMPOSICAO = """
JUSTIFICATIVA TÉCNICA: LCEL (DECLARATIVO) VS. @chain (IMPERATIVO)

1. Composição Declarativa (LCEL - Operator Pipe |):
   - Vantagens:
     * Otimização automática de concorrência e batching pela runtime do LangChain.
     * Suporte transparente a streaming token a token sem boilerplates.
     * Rastreamento nativo e uniforme das etapas no LangSmith (PromptValue -> ChatGeneration -> ParsedOutput).
   - Limitações:
     * Raciocínio condicional ou tratamento de erros altamente customizado requer operadores
       específicos (RunnableBranch, fallbacks).

2. Composição Imperativa (@chain):
   - Vantagens:
     * Controle total do fluxo de execução em Python puro (if/else, loops, try/except).
     * Facilidade para inspecionar, logar ou enriquecer metadados no meio da cadeia.
   - Limitações:
     * Streaming e batching dependem de implementação cuidadosa dos generators pelo desenvolvedor.

3. Decisão de Engenharia Adotada no Projeto:
   - Adota-se a COMPOSIÇÃO DECLARATIVA LCEL como padrão primário para as chains de extração
     e consulta RAG devido à sua previsibilidade, suporte nativo a streaming/batching e clareza
     no rastreamento LangSmith exigido na disciplina.
   - A composição imperativa (@chain) é reservada para as fronteiras de orquestração híbrida,
     como a coordenação entre triagem Jev, checagem de cache relacional no SQLite e controle
     de transações.
"""

def obter_justificativa_composicao() -> str:
    """Retorna o texto da justificativa técnica de engenharia."""
    return JUSTIFICATIVA_TECNICA_COMPOSICAO.strip()
