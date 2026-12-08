"""Relatorio tecnico separado das evidencias historicas; nenhuma inferencia remota."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

from scripts.relatorio_word import RelatorioWord

ROOT = Path(__file__).resolve().parents[1]


def main():
    def ler(nome):
        return json.loads((ROOT / nome).read_text(encoding="utf-8"))
    suite = ET.parse(ROOT / "pesquisas/testes_v5.xml").getroot().find("testsuite")
    real = ler("pesquisas/avaliacao_v5_real.json")
    aval = real["avaliacao"]
    local = ler("pesquisas/avaliacao_v5_local.json")
    relatorio = RelatorioWord(
        "Kevin William Alves Rodrigues", "5.0", "05/11/2026",
        "Relatório técnico de agentes cognitivos com LangChain",
    )
    texto, pagina, tabela = relatorio.texto, relatorio.secao, relatorio.tabela
    pagina("Resumo executivo")
    texto("O sistema permite cadastrar medicamentos e consultar possíveis interações documentadas em bulas públicas. O problema exige rastreabilidade de fontes, tratamento de negações e distinção entre ausência de evidência e evidência de ausência. O resultado é informativo e depende da cobertura documental.")
    texto("Esta revisão adota create_agent, ferramentas @tool e mensagens no estado mantido pelo backend no SQLite. A compatibilidade atual foi validada em ambiente isolado; serviços de domínio, Textual, Jev, MiniMax, FAISS e NLI foram preservados.")
    tabela([["Verificação atual", "Resultado observado"],
        ["Suíte automatizada", f"{suite.attrib['tests']} testes; {suite.attrib['failures']} falhas; {suite.attrib['errors']} erros; {suite.attrib['skipped']} ignorados"],
        ["Avaliação real local", f"{aval['total_casos_executados']} cenários; qualidade {aval['score_medio_qualidade']:.3f}; trajetória {aval['score_medio_trajetoria']:.3f}"],
        ["Avaliação dummy", f"{local['total_casos_executados']} cenários; qualidade {local['score_medio_qualidade']:.3f}; trajetória {local['score_medio_trajetoria']:.3f}"]])
    texto("Evidências anteriores 4.3/4.4 são históricas e não homologam esta versão. O conjunto de oito cenários é limitado; suas notas não medem eficácia clínica nem cobertura de todos os pares do acervo.")

    pagina("1. Arquitetura e evolução por fase")
    tabela([["Componente", "Decisão técnica e justificativa"],
        ["MVP LCEL", "PromptTemplate/ChatPromptTemplate, parser JSON/Pydantic, LCEL e @chain. LCEL compõe etapas reutilizáveis; o estilo imperativo demonstra validação e controle explícitos. Notebook usa dummy identificado."],
        ["Ferramentas", "create_agent e @tool com esquemas tipados. O modelo decide ferramentas; fontes, usuário e permissões são vinculados pelo backend. PTCF e três exemplos few-shot chegam ao modelo."],
        ["Memória", "Backend mantém messages no SQLite. trim_messages reduz o contexto antes da inferência e preserva pares de ferramentas. Busca vetorial recupera memórias relevantes separadas do FAISS de bulas."],
        ["RAG e SQL", "FAISS e expansão contextual preservados. SQL é SELECT parametrizado, com isolamento e ordem de cadastro. Roteamento de caches usa RunnableBranch/Parallel."],
        ["Verificação", "Parser, NLI e coerência/fonte/direção precedem aprovação e cache. O gerador produz candidatas, não fatos homologados."],
        ["Integração", "Uma fábrica de agente compartilha serviços entre TUI e scripts. Eventos vêm de AIMessage.tool_calls e ToolMessage; não dependem de intermediate_steps."]])
    texto("A arquitetura é híbrida: controle determinístico para fontes, cache, cadastro e segurança; deliberação do modelo para seleção de ferramentas. O planejamento de consultas é decomposto em cache, preparo quando necessário, recuperação, extração e verificação. Não se alega autonomia irrestrita.")
    texto("LangChain foi mantido por composição Runnable/LCEL, ferramentas tipadas e integração com o ecossistema de avaliação. As comparações com LlamaIndex/CrewAI e LangMem/Mem0/Letta permanecem disponíveis nos módulos de comparação.")

    pagina("2. Estado, ferramentas e confiabilidade")
    texto("O serviço processar_turno(usuario_id, session_id, mensagem) carrega mensagens da sessão, aplica janela, consulta memórias relevantes, invoca agent.invoke({messages: historico}) e grava o novo turno completo. O SQLite mantém a verdade do estado. Falhas são registradas por tipo em tabela separada, sem produzir uma resposta final fictícia.")
    texto("Históricos antigos continuam legíveis. Novas gravações preservam IDs de tool calls e resultados; não duplicam o turno em buffers paralelos. O foco contextual é separado por sessão. Memórias semânticas representam preferências/apelidos; episódicas registram consultas; procedurais estão nos prompts e regras versionados. Cadastro e caches têm funções próprias.")
    texto("A alternativa MemorySaver/thread_id é documentada, mas não adicionada ao fluxo principal. Sobrepor checkpointer e histórico explícito criaria duas fontes de estado. A documentação atual usa também o nome InMemorySaver.")
    tabela([["Ferramenta", "Tipo e responsabilidade"],
        ["consultar_analises", "Hardcoded: consultar cache de análise validada."],
        ["preparar_bula", "Hardcoded/orquestração: reutilizar ou executar preparo Jev."],
        ["classificar_trechos_interacao", "API externa: TypeSafe Jev; recibos e cache separados de chamadas novas."],
        ["recuperar_evidencias", "Semântica: busca FAISS e expansão de contexto documental."],
        ["consultar_sql_leitura", "Text-to-query: pergunta natural para consulta parametrizada vinculada ao usuário."],
        ["persistir_verificacao_validada", "Escrita direta por ferramenta é bloqueada; aprovação exige pipeline interna."]])
    texto("Argumentos inválidos são rejeitados antes da operação, com nomes dos campos e sem ecoar payload. O MiniMax mantém Anthropic Messages; bind_tools usa o protocolo atual. O orçamento é de oito ciclos de ferramentas e 120 segundos, verificado entre etapas e nos timeouts remotos. Não há troca silenciosa para dummy.")

    pagina("3. Avaliação atual e análise crítica")
    texto("Os critérios foram fortalecidos: presença de uma ferramenta não basta. SQL deve devolver a tabela, os medicamentos e a ordem corretos. A trajetória exige ferramentas permitidas e ordem necessária; rejeita extras e repetições, admitindo uma recuperação registrada após erro e com argumentos corrigidos. A eficiência é registrada separadamente.")
    tabela([["Cenário", "Qualidade / trajetória / eficiência"]] + [[c["id_caso"], f"{c['qualidade_score']:.2f} / {c['trajetoria_score']:.2f} / {c['eficiencia_score']:.2f}"] for c in aval["casos"]])
    texto("A primeira execução real da migração obteve 0,875 em qualidade e trajetória. Detectou SQL bruto interpretado como consulta de verificações e análise de nomes fictícios encerrada sem RAG. A interpretação SQL e a exigência de evidência observada foram corrigidas antes da nova execução.")
    reprovados = [c["id_caso"] for c in aval["casos"] if c["qualidade_score"] < 1 or c["trajetoria_score"] < 1]
    if reprovados:
        texto("Na última execução, não atenderam a todos os critérios: " + ", ".join(reprovados) +
              ". No cenário de cache, os critérios de status documental esperado, evidência e reuso falharam; houve novas chamadas de análise. A política de aprovação e os limiares não foram relaxados para elevar a nota.")
    texto("A execução real usa MiniMax, Jev API e NLI transformers com o par público Azitromicina/Fluconazol, usuários fictícios e banco separado. Guardrails e parte da memória são determinísticos. A API externa é comprovada por recibo, distinguindo cache de chamada remota; os JSONs preservam a proveniência.")
    texto("Esta revisão entrega avaliação local estruturada. O experimento remoto 4.4 permanece histórico; não é apresentado como avaliação da revisão 5.0.")

    pagina("4. Reprodução, testes e evidências")
    texto("Instalação limpa foi realizada em ambiente virtual isolado usando requirements.lock.txt, requirements-nli.lock.txt e requirements-entrega.txt. pip check verifica compatibilidade. O runtime é Python 3.12 no Windows; versões de LangChain, core, LangGraph, LangSmith e Pydantic estão fixadas nos arquivos de dependências.")
    texto("Os testes cobrem equivalência de chains, validação de argumentos, protocolo MiniMax, isolamento, reinício, histórico legado, janela antes da inferência, PTCF/few-shot efetivos, cache, NLI e regressões SQL/avaliação. A suíte Textual tem timeout e captura sys; o asyncio exige socketpair local no Windows.")
    texto("O notebook executa oito células de código: MVP, agente, memória e avaliação dummy. As células são executadas sequencialmente no mesmo namespace pelo script de reprodução. O pacote é extraído em pasta nova e confere integridade, demo offline, notebook e seleção portátil de testes.")
    tabela([["Artefato", "Uso"], ["pesquisas/testes_v5.xml", "Contadores e resultados da suíte atual."],
        ["avaliacao_v5_real.json / local.json", "Critérios, ferramentas e resultados reais/dummy separados."],
        ["Prova do integrador multiturno", "SQL e RAG no mesmo turno e continuidade real."],
        ["reproducao_v5.json", "Resultados do pacote extraído e hash correspondente."]])
    texto("O preparo histórico abrange 800 fontes, 4.174 spans e 7.608 recibos. A migração não reconstruiu esse lote nem os quatro índices legados. Isso preserva custo e proveniência, sem declarar que todos os pares do acervo foram analisados.")

    pagina("5. Limitações e referências")
    texto("As avaliações têm amostras pequenas e critérios programáticos. O NLI pode manter candidatas inconclusivas; cobertura por classes e mecanismos exige gabarito específico. A extração de intenção guiada continua lexical. Não há garantia de streaming incremental MiniMax, validação clínica, cobertura universal nem implantação pública.")
    texto("O backend mantém contratos de cadastro, consulta e processamento. A assinatura de análise 5.0.0 impede reusar automaticamente verificações anteriores como se fossem desta versão. Os arquivos de fontes e bancos pessoais não são alterados pela migração; o pacote exclui credenciais, conversas e pesos NLI.")
    for t in ["LangChain Agents: https://docs.langchain.com/oss/python/langchain/agents",
              "LangChain Tools: https://docs.langchain.com/oss/python/langchain/tools",
              "Migração v1: https://docs.langchain.com/oss/python/migrate/langchain-v1",
              "TypeSafe: https://docs.typesafe.ai/api/system-one",
              "NLI: https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"]: texto(t)
    destino = ROOT / "output/pdf/kevin_rodrigues_ai-agents_langchain-agents.pdf"
    relatorio.salvar(destino)


if __name__ == "__main__":
    main()
