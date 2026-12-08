"""
Arquitetura Cognitiva de Memória (Taxonomia CoALA), Distinção em Relação a Cadastro/Caches
e Comparação de Ferramentas Especializadas (LangMem, Mem0 e Letta/MemGPT).
Atende à Tarefa t40 da Etapa 07 e à Competência 3 de `projeto.txt`.

Responsabilidades:
1. Definir formalmente Memória de Curto Prazo (Working Memory) e Memória de Longo Prazo
   (Semântica, Episódica e Procedural) segundo Sumers et al. (2023) - CoALA.
2. Separar conceitual e fisicamente:
   - Memória conversacional/episódica/semântica do usuário (`memorias_conversacionais` +
     índice vetorial exclusivo de memórias);
   - Cadastro transacional da lista atual (`medicamentos` + `usuarios_medicamentos`);
   - Caches documentais e computacionais globais (Nível 1 `classificacoes_jev`,
     Nível 2 `preparos_bulas`/FAISS derivado, Nível 3 `verificacoes_pares`).
3. Comparar objetivamente LangMem, Mem0 e Letta (MemGPT) por arquitetura, persistência,
   custo de chamadas LLM extras e isolamento multiusuário, justificando a solução adotada.
"""

from enum import Enum
from typing import Dict, List
from pydantic import BaseModel, Field


class TipoMemoriaCoALA(str, Enum):
    """Tipos de memória da arquitetura cognitiva CoALA (Sumers et al., 2023)."""
    CURTO_PRAZO_WORKING = "CURTO_PRAZO_WORKING"
    LONGO_PRAZO_SEMANTICA = "LONGO_PRAZO_SEMANTICA"
    LONGO_PRAZO_EPISODICA = "LONGO_PRAZO_EPISODICA"
    LONGO_PRAZO_PROCEDURAL = "LONGO_PRAZO_PROCEDURAL"


class CamadaArmazenamentoSistema(str, Enum):
    """Separação estrita entre memória conversacional, estado cadastral e caches globais (`t40`)."""
    MEMORIA_CONVERSACIONAL_USUARIO = "MEMORIA_CONVERSACIONAL_USUARIO"
    CADASTRO_TRANSACIONAL_LISTA = "CADASTRO_TRANSACIONAL_LISTA"
    CACHE_COMPUTACIONAL_GLOBAL = "CACHE_COMPUTACIONAL_GLOBAL"


class EspecificacaoSubsistemasMemoria(BaseModel):
    """Definição detalhada de cada subsistema de memória CoALA no domínio de bulas."""
    tipo_coala: TipoMemoriaCoALA
    horizonte: str
    escopo_isolamento: str
    estrutura_armazenamento: str
    exemplos_no_dominio: List[str]
    politica_atualizacao_e_retencao: str


class DistincaoMemoriaCadastroCache(BaseModel):
    """Evita confundir estado de formulário ou cache documental com memória conversacional (`t40`)."""
    camada: CamadaArmazenamentoSistema
    tabelas_ou_arquivos: List[str]
    escopo: str
    papel_arquitetural: str
    por_que_nao_confundir: str


class ComparacaoFerramentaMemoria(BaseModel):
    """Avaliação comparativa de soluções especializadas de memória para agentes."""
    ferramenta: str
    arquitetura_central: str
    armazenamento_padrao: str
    custo_latencia_llm_extra: str
    isolamento_multiusuario_local: str
    adequacao_ao_projeto: str
    fontes_referencia: List[str]


class EstrategiaMemoriaCoALAProjeto(BaseModel):
    """Documento consolidado da Tarefa t40 (Etapa 07)."""
    subsistemas_coala: List[EspecificacaoSubsistemasMemoria]
    distincoes_obrigatorias: List[DistincaoMemoriaCadastroCache]
    comparacao_ferramentas: List[ComparacaoFerramentaMemoria]
    solucao_adotada: str
    justificativa_tecnica: str
    correspondencia_arquitetura: Dict[str, str]


def obter_estrategia_memoria_coala() -> EstrategiaMemoriaCoALAProjeto:
    """
    Retorna a especificação completa da arquitetura de memória CoALA, a distinção formal
    entre memória, cadastro e caches, e a comparação entre LangMem, Mem0 e Letta/MemGPT (`t40`).
    """
    subsistemas = [
        EspecificacaoSubsistemasMemoria(
            tipo_coala=TipoMemoriaCoALA.CURTO_PRAZO_WORKING,
            horizonte="Curto Prazo (Sessão Ativa / Janela de Contexto Imediata)",
            escopo_isolamento="Isolado por `(usuario_id, session_id)` em memória de trabalho",
            estrutura_armazenamento=(
                "`historico de mensagens SQLite` + `estado explicito SQLite` com janela deslizante "
                "(`sliding window` / `trim_messages`) preservando os últimos K turnos íntegros "
                "e resumo estruturado dos turnos anteriores."
            ),
            exemplos_no_dominio=[
                "Resolução de referência anafórica/posicional no fluxo guiado ('troque o segundo medicamento por Carbonato de Lítio').",
                "Estado de confirmação pendente antes de disparar consulta ('Você confirmou Etoricoxibe e Carbonato de Lítio; deseja consultar agora?').",
                "Último par inspecionado na sessão ('Mostre o trecho exato da bula para esse par')."
            ],
            politica_atualizacao_e_retencao=(
                "Atualizada a cada turno de interação guiada. Quando o histórico ultrapassa o limite "
                "da janela (`max_mensagens_janela=6`), os turnos antigos são compactados em resumo "
                "fiel determinístico sem quebrar pares de chamada/resposta."
            )
        ),
        EspecificacaoSubsistemasMemoria(
            tipo_coala=TipoMemoriaCoALA.LONGO_PRAZO_SEMANTICA,
            horizonte="Longo Prazo (Fatos e Preferências do Usuário entre Sessões)",
            escopo_isolamento="Estritamente isolado por `usuario_id`",
            estrutura_armazenamento=(
                "Tabela SQLite `memorias_conversacionais` (`tipo_memoria='SEMANTICA'`) + "
                "índice vetorial exclusivo de memórias (`data/indices_memorias/`)."
            ),
            exemplos_no_dominio=[
                "Mapeamentos recorrentes aprendidos na interação do usuário (ex.: usuário sempre se refere a 'Arcoxia' querendo dizer 'Etoricoxibe').",
                "Preferência de apresentação no fluxo guiado (ex.: 'preferencia_detalhe=exibir_trecho_literal_secao_6').",
                "Observações informativas declaradas pelo usuário na sessão guiada."
            ],
            politica_atualizacao_e_retencao=(
                "Upsert determinístico por `(usuario_id, 'SEMANTICA', chave)` no SQLite e indexação "
                "no espaço vetorial próprio de memórias, nunca no índice FAISS das bulas."
            )
        ),
        EspecificacaoSubsistemasMemoria(
            tipo_coala=TipoMemoriaCoALA.LONGO_PRAZO_EPISODICA,
            horizonte="Longo Prazo (Histórico de Episódios e Consultas Anteriores do Usuário)",
            escopo_isolamento="Estritamente isolado por `usuario_id`",
            estrutura_armazenamento=(
                "Tabela SQLite `memorias_conversacionais` (`tipo_memoria='EPISODICA'`) + "
                "índice vetorial exclusivo de memórias (`data/indices_memorias/`)."
            ),
            exemplos_no_dominio=[
                "Episódio de consulta realizada: lista consultada, pares avaliados, alertas confirmados ou inconclusivos e timestamp.",
                "Episódio de alteração de lista: registro de que o usuário substituiu Varfarina por Carbonato de Lítio na sessão anterior.",
                "Retomada contextual após reinício da aplicação ('Na sua última sessão você consultou Etoricoxibe + Carbonato de Lítio')."
            ],
            politica_atualizacao_e_retencao=(
                "Append/Upsert por episódio concluído no fluxo guiado; recuperável por similaridade "
                "vetorial filtrada por `usuario_id` e por leitura SQL parametrizada."
            )
        ),
        EspecificacaoSubsistemasMemoria(
            tipo_coala=TipoMemoriaCoALA.LONGO_PRAZO_PROCEDURAL,
            horizonte="Longo Prazo (Regras Operacionais e Procedimentos do Agente)",
            escopo_isolamento="Global e imutável por usuário (código/prompts versionados)",
            estrutura_armazenamento=(
                "Código-fonte versionado: `prompts_ptcf_especialista.py` (`ptcf-especialista-v2.0`), "
                "regras de desambiguação, catálogo de ferramentas (`catalogo_ferramentas.py`) e "
                "regras epistêmicas (`INCONCLUSIVO` quando falta evidência)."
            ),
            exemplos_no_dominio=[
                "Procedimento de 4 passos PTCF (Cache Nível 3 -> Preparo Jev -> RAG com bloco pai -> Extração CANDIDATA).",
                "Bloqueio imediato de perguntas clínicas abertas de prescrição/posologia ou emergências médicas."
            ],
            politica_atualizacao_e_retencao=(
                "Versionada explicitamente via constantes de protocolo (`versao_prompt`, `versao_segmentacao`, "
                "`versao_politica_jev`). Nunca é alterada por inputs de usuários."
            )
        )
    ]

    distincoes = [
        DistincaoMemoriaCadastroCache(
            camada=CamadaArmazenamentoSistema.MEMORIA_CONVERSACIONAL_USUARIO,
            tabelas_ou_arquivos=[
                "SQLite: `memorias_conversacionais` (tipos: `CURTO_PRAZO_RESUMO`, `SEMANTICA`, `EPISODICA`)",
                "Índice Vetorial Exclusivo: `data/indices_memorias/memorias_usuarios.json`"
            ],
            escopo="Pessoal e isolado por `usuario_id` (e `session_id` no curto prazo)",
            papel_arquitetural=(
                "Sustentar continuidade multi-turno no fluxo guiado (intenção, entidades, "
                "correção anafórica, preferências e retomada de episódios passados)."
            ),
            por_que_nao_confundir=(
                "É a única camada que representa memória conversacional/cognitiva do agente sobre "
                "a interação com aquele usuário específico."
            )
        ),
        DistincaoMemoriaCadastroCache(
            camada=CamadaArmazenamentoSistema.CADASTRO_TRANSACIONAL_LISTA,
            tabelas_ou_arquivos=[
                "SQLite: `medicamentos` e `usuarios_medicamentos`"
            ],
            escopo="Transacional por `usuario_id` (vínculos atuais da lista ativa)",
            papel_arquitetural=(
                "Armazenar os medicamentos atualmente marcados na lista do usuário para formar os "
                "pares canônicos da Pipeline 1."
            ),
            por_que_nao_confundir=(
                "Um CRUD de formulário isoladamente não comprova memória conversacional multi-turno; "
                "por outro lado, remover um vínculo de `usuarios_medicamentos` altera apenas a lista "
                "atual sem apagar a memória episódica de consultas passadas nem o cache global."
            )
        ),
        DistincaoMemoriaCadastroCache(
            camada=CamadaArmazenamentoSistema.CACHE_COMPUTACIONAL_GLOBAL,
            tabelas_ou_arquivos=[
                "SQLite Nível 1: `classificacoes_jev`",
                "SQLite Nível 2: `preparos_bulas`, `spans_bulas` e `data/indices_derivados/`",
                "SQLite Nível 3: `verificacoes_pares` e `evidencias_interacoes`"
            ],
            escopo="Global (compartilhado entre todos os usuários e lotes por chave canônica/hash)",
            papel_arquitetural=(
                "Evitar recomputação de chamadas externas Jev, embeddings e extrações/verificações "
                "documentais sobre as mesmas bulas da ANVISA."
            ),
            por_que_nao_confundir=(
                "Cache de análise de par (`verificacoes_pares`) e cache Jev (`classificacoes_jev`) "
                "não contêm dados pessoais nem histórico de diálogo; são fatos documentais das bulas "
                "reaproveitáveis entre quaisquer usuários."
            )
        )
    ]

    comparacao = [
        ComparacaoFerramentaMemoria(
            ferramenta="LangMem (LangChain Memory SDK)",
            arquitetura_central=(
                "Extração assíncrona ou em background de fatos semânticos, episódicos e procedurais "
                "a partir de threads do LangGraph/LangChain via chamadas adicionais ao LLM."
            ),
            armazenamento_padrao="InMemoryStore / PostgresStore (BaseStore do LangGraph) com busca vetorial.",
            custo_latencia_llm_extra=(
                "Alto para cada atualização: invoca um LLM extrator/consolidador de perfil a cada turno "
                "ou fim de sessão, consumindo cota extra de tokens."
            ),
            isolamento_multiusuario_local=(
                "Baseado em namespaces hierárquicos (`('memories', user_id)`), mas requer infraestrutura "
                "separada do schema SQLite transacional já existente no projeto."
            ),
            adequacao_ao_projeto=(
                "Excelente referência conceitual CoALA (inspirou nossa divisão em `SEMANTICA`, "
                "`EPISODICA` e `PROCEDURAL`), porém substituir nosso SQLite local por `LangMem` "
                "multiplicaria chamadas ao MiniMax M3 apenas para extrair entidades simples de formulário."
            ),
            fontes_referencia=[
                "LangMem SDK Documentation (langchain-ai.github.io/langmem/)",
                "Sumers et al. (2023) - Cognitive Architectures for Language Agents (CoALA)"
            ]
        ),
        ComparacaoFerramentaMemoria(
            ferramenta="Mem0 (Memory Layer for Personalized AI)",
            arquitetura_central=(
                "Camada híbrida que combina banco vetorial, grafo de conhecimento opcional e "
                "resumo por LLM para extrair/atualizar/invalidar fatos de usuário (`add`, `search`, `update`)."
            ),
            armazenamento_padrao="Qdrant / Chroma + banco de grafos ou serviço gerenciado em nuvem.",
            custo_latencia_llm_extra=(
                "Médio-Alto: cada operação `memory.add()` executa inferência LLM para deduplicar e "
                "resolver conflitos entre fatos antigos e novos."
            ),
            isolamento_multiusuario_local=(
                "Suporta filtro por `user_id`, `agent_id` e `run_id`, mas introduz dependências "
                "externas pesadas (Qdrant/Chroma) redundantes com o FAISS + SQLite já homologados."
            ),
            adequacao_ao_projeto=(
                "Adequado para assistentes abertos de propósito geral, mas excessivo para um fluxo "
                "guiado farmacêutico onde a precisão determinística dos nomes de medicamentos e "
                "o orçamento estrito de tokens são prioritários."
            ),
            fontes_referencia=[
                "Mem0 Official Documentation (docs.mem0.ai/overview)"
            ]
        ),
        ComparacaoFerramentaMemoria(
            ferramenta="Letta / MemGPT (OS-inspired Virtual Context Management)",
            arquitetura_central=(
                "Trata o LLM como um sistema operacional com hierarquia de memória paginada "
                "(`Core Memory` no prompt + `Recall Memory` + `Archival Memory`), onde o próprio "
                "agente chama funções (`core_memory_replace`, `archival_memory_search`) para paginar contexto."
            ),
            armazenamento_padrao="Servidor próprio Letta com PostgreSQL / SQLite + armazenamento vetorial.",
            custo_latencia_llm_extra=(
                "Muito Alto: cada paginação de memória exige loops adicionais de tool-calling "
                "pelo próprio LLM antes mesmo de consultar as ferramentas de negócio."
            ),
            isolamento_multiusuario_local=(
                "Isolamento por estado de agente (`agent_state`), exigindo instanciar/gerenciar "
                "estados completos de servidor Letta por usuário."
            ),
            adequacao_ao_projeto=(
                "Desproporcional para o escopo local em Windows/TUI Textual e incompatível com a "
                "arquitetura de estado explícito adotada (`historico de mensagens SQLite` e `estado explicito SQLite`)."
            ),
            fontes_referencia=[
                "Packer et al. (2023) - MemGPT: Towards LLMs as Operating Systems (arXiv:2310.08560)",
                "Letta Documentation (docs.letta.com)"
            ]
        )
    ]

    correspondencia = {
        "historico de mensagens SQLite": (
            "O backend carrega o historico por usuario e sessao antes da inferencia; "
            "turnos completos ficam persistidos sem buffers duplicados."
        ),
        "estado explicito SQLite": (
            "processar_turno envia messages ao create_agent e persiste explicitamente a conclusao, "
            "incluindo chamadas de ferramentas e resultados; falhas ficam em tabela separada."
        ),
        "trim_messages_e_MemorySaver": (
            "A janela deslizante (`aplicar_janela_deslizante_e_resumo`) aplica `trim_messages` "
            "do `langchain_core.messages` preservando o par humano/IA e sumarizando os turnos excedentes, "
            "enquanto o SQLite e a fonte do estado explicito; MemorySaver permanece como alternativa documentada."
        )
    }

    return EstrategiaMemoriaCoALAProjeto(
        subsistemas_coala=subsistemas,
        distincoes_obrigatorias=distincoes,
        comparacao_ferramentas=comparacao,
        solucao_adotada=(
            "Arquitetura Híbrida CoALA em SQLite (`memorias_conversacionais`) + Índice Vetorial "
            "Exclusivo de Memórias (`IndiceVetorialMemoriasUsuario` em `data/indices_memorias/`) + "
            "`historico de mensagens SQLite` / `estado explicito SQLite` com Sliding Window (`trim_messages`) "
            "e Sumarização Fiel Determinística."
        ),
        justificativa_tecnica=(
            "Optamos por implementar a camada de memória de curto e longo prazo diretamente sobre "
            "nosso SQLite transacional (`memorias_conversacionais`) combinada a um índice vetorial "
            "exclusivo de memórias (1024d, separado fisicamente dos índices FAISS de bulas) e aos "
            "primitivos do LangChain (`historico de mensagens SQLite`, `estado explicito SQLite` e "
            "`trim_messages`) por quatro razões técnicas: (1) custo zero de tokens extras para "
            "indexar e recuperar episódios/preferências; (2) isolamento multiusuário transacional "
            "garantido pela chave única `(usuario_id, tipo_memoria, chave)`; (3) impossibilidade "
            "física de contaminar o índice vetorial das bulas da ANVISA com conversas de usuários; e "
            "(4) aderência aos padrões modernos de memória e estado explícito do LangChain."
        ),
        correspondencia_arquitetura=correspondencia
    )
