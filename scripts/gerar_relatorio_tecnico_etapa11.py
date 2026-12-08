"""Relatório PDF a partir das evidências locais, sem credenciais ou corpo do .env."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape
from scripts.relatorio_word import RelatorioWord

ROOT=Path(__file__).resolve().parents[1]


def ler(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def numero(n):return f'{n:,}'.replace(',','.')


def main():
    import sys
    if '--historico' not in sys.argv:
        from scripts.gerar_relatorio_v5 import main as gerar_atual
        return gerar_atual()
    parser=argparse.ArgumentParser();parser.add_argument('--autor',default='Kevin William Alves Rodrigues')
    parser.add_argument('--adequacao', action='store_true', help='Inclui evidências e limites da revisão 4.4')
    parser.add_argument('--historico', action='store_true', help='Reconstrói somente o relatório histórico')
    args=parser.parse_args()
    revisao = '4.4 - adequação' if args.adequacao else '4.3'
    lote=ler('data/validacao_v4/lote_integral_v43/ultimo_lote.json');pasta=ROOT / lote['pasta']
    resumo=json.loads((pasta/'resumo.json').read_text(encoding='utf-8'))
    homologacao=ler('data/validacao_v4/homologacao_lote_integral_v43.json')
    qualidade=ler('data/validacao_v4/qualidade_documental/qualidade.json')
    prova=ler('pesquisas/prova_fluxo_real_v43_langsmith.json')
    reservado=ler('data/validacao_v4/reservado/resultado.json');confirmatorio=ler('data/validacao_v4/confirmatorio/resultado.json')
    relatorio = RelatorioWord(
        args.autor, revisao + " (histórico)",
        "04/11/2026" if args.adequacao else "02/11/2026",
        "Relatório técnico de agentes cognitivos\nLangChain, Jev, memória e verificação documental",
    )
    texto = relatorio.texto_formatado
    pagina, tabela, sub, codigo = relatorio.secao, relatorio.tabela, relatorio.subtitulo, relatorio.codigo
    pagina('Resumo executivo')
    if args.adequacao:
        texto('<b>Escopo das evidências:</b> as seções 1 a 6 preservam o histórico de preparo/avaliação 4.3. A seção 6A registra a revisão 4.4 e prevalece para os testes e a avaliação atual. Resultados antigos não homologam automaticamente mudanças posteriores.')
    texto('O projeto permite cadastrar medicamentos e consultar relações documentadas em bulas públicas. A arquitetura combina controle determinístico de fontes/cache com ferramentas agênticas, classificação externa, recuperação vetorial e verificação factual. O resultado apresentado é informativo e depende da cobertura documental disponível.')
    tabela([['Resultado observado','Evidência'],['800 fontes contabilizadas',f"{resumo['com_spans']} com spans; {resumo['sem_selecao']} sem seleção; {resumo['invalidas']} inválidas"],
        ['Jev real no lote',f"{numero(resumo['respostas_nativas'])} respostas nativas; {numero(resumo['tokens_nativos'])} tokens"],
        ['Integridade',f"{numero(resumo['chunks'])} spans conferidos; nenhuma divergência de fonte/offset"],
        ['Reaproveitamento','Dez preparos reabertos com zero chamadas remotas'],['Conjunto confirmatório','16/16 classificações corretas após congelar os rótulos']])
    texto('A contabilização das 800 fontes corresponde ao preparo e à indexação. Não significa que todas as interações possíveis entre os medicamentos foram extraídas e verificadas. A avaliação de respostas usa conjuntos controlados e uma prova real de ponta a ponta.')
    pagina('1. Problema e arquitetura')
    texto('Bulas extensas, variações de OCR, nomes comerciais, sais, listas e negações dificultam a recuperação de evidências. O objetivo é preservar a rastreabilidade do texto e impedir que uma hipótese gerada seja apresentada como fato sem auditoria.')
    tabela([['Pipeline lógica','Responsabilidade'],['1 - Cadastro e consulta','TUI Textual, usuário vinculado no backend, lista atual de medicamentos, consulta de cache e histórico SQLite.'],
        ['2A - Preparo documental','Validação da fonte, janelas literais sobrepostas, triagem Jev antes dos embeddings, manifesto e índice separado.'],
        ['2B - Análise verificada','RAG filtrado pelo par, extração MiniMax estruturada, NLI local, coerência/fonte/direção e persistência auditada.']])
    sub('Ordem de execução')
    codigo('Cadastro -> cache de par -> RAG -> extração candidata -> NLI + coerência + fonte -> persistência')
    codigo('Corpus -> fonte íntegra -> janela candidata -> Jev real -> janela retida -> vetor -> FAISS')
    texto('Os chamados endpoints são métodos de serviço Python; o projeto não declara um servidor HTTP implantado. O agente usa ferramentas e histórico, enquanto a persistência de fatos verificados permanece sob controle do backend.')
    sub('Componentes e versões')
    texto('Python 3.12; dependências fixadas nos arquivos requirements.lock.txt e requirements-nli.lock.txt. MiniMax M3 é acessado pelo protocolo Anthropic Messages do OpenCode Go; Jev usa POST /v1/systemone e modelo jev-1.14.0. O NLI é MoritzLaurer/mDeBERTa-v3-base-mnli-xnli, revisão 8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c, com limiar de sustentação 0,75.')
    texto('O espaço vetorial é feature-hashing-bulas-1024d-v1, normalizado e consultado com FAISS IndexFlatIP. Não são embeddings BGE. A recuperação combina transformação de consulta, contexto pai e complemento lexical limitado às fontes do par.')
    pagina('2. Evolução acadêmica e decisões')
    tabela([['Fase/competência','Implementação e justificativa'],['Chain executável','Contratos Pydantic; PromptTemplate/ChatPromptTemplate; parser JSON; composições @chain e LCEL; invoke, batch e stream demonstrados no MVP sintético.'],
        ['Agente e ferramentas','ReAct/function calling, catálogo tipado, prompts PTCF, exemplos e plano sintético. O agente escolhe ferramentas; identificadores sensíveis e origem são vinculados pelo backend.'],
        ['Memória','Histórico de conversa por usuário/sessão em SQLite; cadastro persistente e memória documental. A autorização do usuário SQL é fixa no serviço, evitando alteração de identidade pelo modelo.'],
        ['Verificação de respostas','NLI multiclasse local, autenticidade da fonte, citação literal, cobertura do par, restrições e direção. Candidata e evidência auditada têm estados distintos.'],
        ['Agente integrador e avaliação','Interface Textual, AgentExecutor e RunnableWithMessageHistory, callbacks, métricas de qualidade e sequência de ferramentas, avaliação local e LangSmith.']])
    sub('Limites de interface')
    texto('O modelo real recebe e devolve mensagens completas. A demonstração de streaming do notebook é sintética e identificada como dummy; o adaptador MiniMax não declara streaming incremental. O notebook executado foi reproduzido célula a célula em namespace Python compartilhado, não em uma sessão Jupyter.')
    sub('Configuração e segurança operacional')
    texto('A resolução central usa os modos reais como padrão; dummy exige configuração explícita. Chaves ficam no .env do backend e não constam dos artefatos entregues. A demo isolada e os testes usam dummy explicitamente. Chamadas reais foram limitadas a textos públicos e usuários fictícios.')
    pagina('3. Preparo integral e caches')
    texto('O refinamento antigo produziria 145.739 blocos, muitos deles linhas curtas de OCR. O lote foi qualificado com janelas literais de até 3.500 caracteres, sobreposição de 1.000 e sinais estruturais de associação. As 15 citações esperadas foram retidas nas dez fontes de qualificação.')
    texto('Uma janela excluída por regra estrutural não é registrada como resposta Jev. Cada decisão enviada ao classificador exige o modelo solicitado, resposta para a pergunta e uso nativo. Decisões retidas são RELEVANTE ou INCERTO; os originais permanecem disponíveis à leitura ampliada.')
    tabela([['Cache','Identidade e controle'],['Nível 1 - Jev','Texto exato, pergunta integral, política, endpoint, modelo e modo. Namespace v4 real/dummy separado; recibo nativo obrigatório para origem api.'],
        ['Nível 2 - Preparo','Arquivo, conteúdo e parâmetros. Resultado completo por documento; paciente e profissional não compartilham preparo só por registro.'],
        ['Nível 3 - Par','Par canônico, versão do pipeline, fonte e auditoria. Falhas técnicas não se tornam verificação reutilizável.']])
    texto('A execução usou grupos de até 25 fontes e até oito trabalhadores. Um bloqueio transitório de substituição de checkpoint no Windows interrompeu uma rodada; o estado foi recuperado a partir dos resultados por arquivo e do cache. Gravação atômica recebeu tentativas limitadas. O índice histórico e os originais foram preservados por comparação de hashes.')
    texto('Das 85 fontes historicamente sem seleção, 82 passaram a ter spans e três continuaram sem seleção. Outras 16 fontes anteriormente indexadas ficaram sem seleção na política atual. Nenhuma ausência de trecho é tomada como prova de ausência de interação.')
    sub('Fontes inválidas mantidas visíveis')
    for nome in ['100470331_alopurinol_profissional.txt','103110084_FUROSEMIDA_paciente.txt','103110084_FUROSEMIDA_profissional.txt','164000001_ACESYL_profissional.txt']:relatorio.texto(nome, 'Referência técnica')
    pagina('4. Avaliação documental')
    texto('O gabarito contém 24 classificações, 20 casos de extração e 25 controles NLI. A revisão foi documental, realizada pelo assistente e separada das predições; não foi revisão clínica externa nem cega. As hipóteses esperadas não foram enviadas ao gerador de extração.')
    tabela([['Medição controlada','Resultado'],['Classificação no desenvolvimento','24/24 corretas'],['Retenção de trechos pertinentes','17/17 retidos'],['Recuperação literal no índice de 800','14/15 citações - 93,3%'],['Precisão e recall de extração','15/15 candidatas sustentadas; 15/15 relações esperadas'],['NLI controlado','25/25 hipóteses classificadas corretamente'],['Extração + verificação/persistência','14/15 relações confirmadas; zero falsas confirmações nos cinco negativos']])
    texto(f"O reservado original teve {reservado['acuracia']*100:.2f}% de acerto e reteve todos os trechos pertinentes, mas apresentou três falsos positivos de classe. A política foi corrigida para distinguir referências, estudos e advertências isoladas de interações. Esse conjunto passou a ser diagnóstico, sem ser apresentado como nova validação cega.")
    texto(f"Uma nova amostra confirmatória de 16 fontes fora das 40 anteriores foi selecionada de forma determinística. Os rótulos foram congelados antes das predições; ela atingiu {confirmatorio['acuracia']*100:.0f}% de acerto e retenção de 100% dos trechos pertinentes. O escopo desse teste é classificação/retencão, não uma nova avaliação independente de todas as camadas.")
    texto('A versão inicial do NLI misturava efeitos de medicamentos vizinhos em tabelas e aprovava uma hipótese invertida. A janela foi limitada por citação, parágrafo e subseção, com preservação de anáforas e títulos. Hipóteses nominais ganharam forma frasal sem copiar a citação para a hipótese. OCR só admite reancoragem de espaços, preservando o texto original.')
    pagina('5. Execução real e LangSmith')
    pares=prova['primeira']['resultados_pares'];repetidos=prova['segunda']['resultados_pares']
    tabela([['Prova Etoricoxibe/Lítio','Resultado observado'],['Primeira consulta',pares[0]['status']],['Evidências auditadas',len(pares[0]['evidencias'])],['Segunda consulta em cache',str(repetidos[0]['reaproveitado_cache'])],['Jev remoto com recibo',str(bool(prova['jev'].get('chamada_remota_realizada') and prova['jev'].get('recibo')))]])
    feedback=prova.get('langsmith',{}).get('feedback',[])
    for f in feedback:texto('LangSmith - '+escape(f['key'])+': '+str(f['score'])+' no caso real limitado.')
    texto('A avaliação confere a resposta, evidências e backend NLI, além da ordem das ferramentas e do reaproveitamento na repetição. Um escore 1,0 neste experimento representa um único caso; não estima a qualidade das 800 fontes.')
    link=prova.get('langsmith',{}).get('url','')
    relatorio.texto_formatado('Experimento real histórico da revisão 4.3:<br/>'+escape(link),'Referência técnica')
    relatorio.texto_formatado('Experimento sintético de oito casos: projeto b451b3c0-45fd-4200-9a21-3b802e5b016b. Seus resultados demonstram roteamento e contratos em dummy, não acurácia clínica real.','Referência técnica')
    sub('Consumo e reaproveitamento')
    texto(f"O lote registrou {numero(resumo['tokens_nativos'])} tokens de entrada/saída em {numero(resumo['respostas_nativas'])} respostas Jev. Essa medida vem do uso nativo; não é uma estimativa por caracteres. O reaproveitamento documental testado não realizou novas chamadas. Os números não foram convertidos em cobrança financeira.")
    texto('A conciliação do painel TypeSafe foi dispensada pelo usuário; posteriormente ele informou que os requests passaram a aparecer. Isso foi registrado como informação do usuário, sem fabricar uma conciliação por evento. O PDF não expõe chaves ou identificadores de usuários reais.')
    pagina('6. Reprodução e demonstração')
    texto('A raiz do repositório contém dependências fixadas, .env.example e comandos Windows. O .env local seleciona o índice integral homologado. Para reproduzir o corpus real são necessários os TXT configurados e as credenciais pessoais; a demo sintética dispensa corpus e APIs.')
    for c in [r'.venv-repro\Scripts\python.exe -m src.demo',r'.venv-repro\Scripts\python.exe -m scripts.reproduzir_notebook_etapa11',r'.venv-repro\Scripts\python.exe -m src.avaliacao.lote_integral_v43 status',r'.venv-repro\Scripts\python.exe -m scripts.homologar_lote_integral_v43',r'.venv-repro\Scripts\python.exe -m scripts.demonstrar_etapa11']:
        codigo(c)
    texto('Os comandos de status/homologação são locais. O comando processar só retoma documentos pendentes; não apaga o corpus anterior. O comando de demonstração cria banco separado e usa modos reais; chamadas pagas ocorrem ao interagir com o agente.')
    sub('Roteiro do vídeo pessoal')
    texto('Mostrar tela e webcam, identificar o projeto, cadastrar Etoricoxibe e Carbonato de Lítio na TUI, consultar as evidências e pedir ao agente a classificação do trecho público vinculado. Mostrar a chamada externa e seu recibo. Fazer uma pergunta de continuidade sobre a lista cadastrada, repetir a consulta e mostrar o reaproveitamento. Encerrar com limitações e o experimento LangSmith.')
    texto('O código e o roteiro estão preparados. A gravação com a imagem do aluno, revisão audiovisual, upload no Drive institucional, permissões e submissão são etapas pessoais ainda não executadas por esta automação. Este relatório não apresenta um vídeo inexistente ou comprovante de entrega.')
    if args.adequacao:
        import xml.etree.ElementTree as ET
        atual=ler('pesquisas/avaliacao_adequacao_real.json')['avaliacao']
        suite=ET.parse(ROOT/'pesquisas/testes_adequacao_final.xml').getroot().find('testsuite')
        pagina('6A. Adequação e validação da revisão 4.4')
        tabela([['Verificação atual','Resultado'],['Suíte em .venv-repro',f"{suite.attrib['tests']} testes; {suite.attrib['failures']} falhas; {suite.attrib['errors']} erros; {suite.attrib['skipped']} ignorados"],
                ['Avaliação real no LangSmith',f"{atual['total_casos_executados']} cenários; qualidade {atual['score_medio_qualidade']:.2f}; trajetória {atual['score_medio_trajetoria']:.2f}"],
                ['Correção de posição','Lista exibida e fluxo guiado usam a mesma ordem salva no SQLite.'],
                ['Segurança lexical','Casos de sintomas, negação e menção documental; precedência sobre recusa clínica. Não é diagnóstico.'],
                ['Interface','Persistência conferida reabrindo o banco; foco retorna ao campo; histórico distingue etapas reais, dispensadas e falhas.']])
        texto('A falha hermética original dependia de python-dotenv instalado no perfil do usuário, herdado por .venv com system-site-packages. O ambiente .venv-repro possui dependências próprias e o teste hermético passou sem injetar site-packages. O script executar-testes.ps1 desabilita user-site e usa temporários locais. As depreciações restantes provêm principalmente da integração legada do LangChain, preservada para a rubrica.')
        tabela([['Cenário real','Qualidade / trajetória']]+[[c['id_caso'],f"{c['qualidade_score']:.0f} / {c['trajetoria_score']:.0f}"] for c in atual['casos']])
        relatorio.texto_formatado('Experimento da revisão 4.4:<br/>'+escape(atual['langsmith']['experimento_url']),'Referência técnica')
        texto('Os escores medem critérios definidos nos oito casos. Memória e guardrails são determinísticos; não exigem chamada remota em cada turno. A avaliação não estima acurácia clínica geral, não representa todos os pares do acervo e não comprova cobertura completa por classes/mecanismos. O relatório de fontes dos 15 pares é revisão nominal bilateral independente das predições; não é um gabarito clínico completo.')
        pares_atuais=ler('pesquisas/prova_15_pares_adequacao.json')
        contagens={}
        for item in pares_atuais['pares']:
            status=item.get('resultado',{}).get('status', 'FALHA')
            contagens[status]=contagens.get(status,0)+1
        sub('Validação real dos 15 pares da auditoria')
        texto('Resultados finais: '+escape('; '.join(f'{n} {s}' for s,n in sorted(contagens.items())))+'. As tentativas anteriores com falha técnica foram preservadas. Foram identificadas truncagem de saída do MiniMax e chamada com argumento obrigatório ausente; o orçamento de saída e o tratamento reparável dos argumentos foram ajustados, sem relaxar o NLI. O controle nominal restrito tem 15 casos, mas não constitui validação clínica ou cobertura de relações por classes.')
        multi=ler('pesquisas/prova_integrador_multiturno_adequacao.json')
        texto('No mesmo executor real, a prova adicional combinou SQL e RAG no primeiro turno e recuperou os dois medicamentos no turno seguinte: '+escape(str(multi['verificacoes']))+'. Foram usados nomes e fontes públicas de Azitromicina/Fluconazol e banco fictício.')
        texto('Um experimento intermediário obteve qualidade 0,875 e trajetória 1,00: o reconhecedor guiado não identificava Metotrexato sem aspas. Os seis nomes do acervo auditado foram incluídos no catálogo nominal e uma regressão passou a verificar a substituição após reabrir o banco, com isolamento de outro usuário. O experimento reprovado foi preservado. O reconhecedor continua lexical e outros nomes fora do catálogo podem exigir aspas.')
        texto('A suíte de desenvolvimento usa também o acervo e os índices históricos locais. A reprodução do pacote confere uma seleção portátil explícita, pois os quatro índices legados completos não são distribuídos no pacote das 800 fontes. Reutilizar dependências de .venv-repro não equivale a instalar do zero em outra máquina.')
        sub('Memória CoALA e exigências nominais')
        texto('Curto prazo: ConversationBufferMemory e histórico por sessão. Semântica: preferências/apelidos. Episódica: consultas e alterações anteriores. Procedural: prompts, catálogo de ferramentas e regras versionados no código. Cadastro e caches são estruturas distintas da memória conversacional. A comparação de LangMem, Mem0 e Letta está documentada na etapa 07.')
        texto('O projeto mantém create_agent com ferramentas @tool, estado explícito no SQLite e roteamento LCEL (RunnableBranch/RunnableParallel). A TUI Textual é a interface de terminal adotada.')
        texto('Pendências pessoais: gravação com tela/webcam, revisão do vídeo, upload institucional, confirmação do prazo na plataforma e submissão. O enunciado local informa 09/11/2026 às 23:59; referências a 13/11 nos registros antigos não comprovam prorrogação.')
    pagina('7. Limitações, referências e uso de IA')
    texto('O acervo reprocessado é uma amostra de 800 fontes, não o universo de medicamentos. Dezenove fontes não tiveram spans selecionados e quatro são inválidas. O complemento lexical mantém acesso à fonte, mas não elimina falhas de recuperação. A citação esperada de candesartana/alisquireno não foi recuperada no benchmark literal.')
    texto('Na verificação conjunta, uma candidata sobre omeprazol/atazanavir permaneceu inconclusiva por confiança insuficiente do NLI. O limiar 0,75 foi mantido. A avaliação por camadas e a verificação de candidatas não equivalem à avaliação clínica do aplicativo em toda situação de uso. As relações possíveis entre todos os medicamentos não foram processadas por produto cartesiano.')
    texto('As dependências LangChain/Pydantic legadas ainda emitem avisos de depreciação. A aplicação é local, sem declaração de servidor público implantado. O preparo em janelas é uma política de engenharia versionada e requer reavaliação quando o corpus ou os critérios mudarem.')
    sub('Fontes técnicas verificadas em 02/11/2026')
    refs=[('TypeSafe - System One','https://docs.typesafe.ai/api/system-one'),('LangSmith - Evaluation','https://docs.langchain.com/langsmith/evaluation'),('Model card mDeBERTa NLI','https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'),('Textual - Guide','https://textual.textualize.io/guide/')]
    for titulo,url in refs:relatorio.texto_formatado(escape(titulo)+'<br/>'+escape(url),'Referência técnica')
    texto('As fontes técnicas sustentam o protocolo de classificação, a metodologia de datasets/evaluators, a identificação do modelo NLI e a interface. Os resultados quantitativos deste relatório provêm dos JSONs, recibos, manifestos e testes locais do projeto, não dessas páginas.')
    sub('Assistência de IA')
    texto('Foi utilizada assistência de IA para análise de código, implementação de correções, construção de testes, revisão documental, execução de experimentos e redação deste relatório. As afirmações de execução se apoiam em artefatos observados. A revisão acadêmica final e a defesa permanecem sob responsabilidade do autor identificado.')
    sufixo = "v44" if args.adequacao else "v43"
    destino = ROOT / f"output/pdf/kevin_rodrigues_ai-agents_langchain-agents_{sufixo}_historico.pdf"
    relatorio.salvar(destino)


if __name__=='__main__':main()
