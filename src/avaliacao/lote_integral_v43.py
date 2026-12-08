"""Qualificação e lote real de 800 fontes em banco/índice separados, com retomada por arquivo."""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx
from src.avaliacao.validacao_fluxo_v4 import PASTA, PERGUNTA, ler, salvar, sha, hash_objeto, avaliar_liberacao, JevAdapterComOrcamento
from src.config import TXT_BULAS_DIR, FAISS_LEGADO_DIR
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.preparo.preparo_documental_janelas_v4 import PreparoDocumentalJanelasV4 as Preparo


def contexto():
    inventario=ler(PASTA/'inventario_800.json')
    adapter=JevAdapterComOrcamento()
    if adapter.modo_dummy:raise ValueError('Lote exige Jev real.')
    namespace=adapter.namespace_cache([PERGUNTA])
    pasta=PASTA/'lote_integral_v43'/hash_objeto({'inventario':inventario,'namespace':namespace,'preparo':Preparo.VERSAO})[:20]
    pasta.mkdir(parents=True,exist_ok=True)
    estado=ler(pasta/'checkpoint.json') if (pasta/'checkpoint.json').exists() else {}
    return inventario,namespace,pasta,estado


def registrar_jsonl(caminho,linhas):
    with caminho.open('a',encoding='utf-8') as f:
        for linha in linhas:f.write(json.dumps(linha,ensure_ascii=False)+'\n')


def executar_fontes(fontes,pasta,estado,workers=8):
    banco=BancoSQLite(pasta/'lote.db');local=threading.local();clientes=[];lock=threading.Lock()
    def preparar(fonte):
        if not hasattr(local,'adapter'):
            cliente=httpx.Client(timeout=20)
            local.adapter=JevAdapterComOrcamento(cliente_http=cliente,limite_tokens=1_000_000,limite_tentativas=1500)
            with lock:clientes.append(cliente)
        adapter=local.adapter
        inicio_r,inicio_t=len(adapter.recibos_remotos),len(adapter.eventos_http)
        arquivo=TXT_BULAS_DIR/fonte['nome_arquivo']
        saida={'nome_arquivo':fonte['nome_arquivo'],'sha256_fonte':fonte['sha256_fonte']}
        try:
            if arquivo.name!=fonte['nome_arquivo'] or sha(arquivo)!=fonte['sha256_fonte']:raise ValueError('Fonte ausente ou alterada')
            r=Preparo(adapter,GerenciadorCaches(banco,TXT_BULAS_DIR)).executar_preparo(arquivo)
            relativo='fontes/'+hash_objeto(fonte['nome_arquivo'])[:24]+'.json'
            salvar(pasta/relativo,r.model_dump(mode='json'))
            saida.update(status=r.status.value,arquivo_resultado=relativo,janelas=r.total_blocos_iniciais,spans=r.total_spans_aprovados,detalhes=r.detalhes)
        except Exception as exc:saida.update(status='ERRO_TECNICO_RETOMAVEL',tipo_erro=type(exc).__name__)
        return saida,list(adapter.recibos_remotos[inicio_r:]),list(adapter.eventos_http[inicio_t:])
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for futuro in as_completed([pool.submit(preparar,f) for f in fontes]):
                r,recibos,tentativas=futuro.result()
                r['tentativas_documento']=estado.get(r['nome_arquivo'],{}).get('tentativas_documento',0)+1
                estado[r['nome_arquivo']]=r
                registrar_jsonl(pasta/'recibos_nativos.jsonl',recibos)
                registrar_jsonl(pasta/'tentativas_http.jsonl',tentativas)
                salvar(pasta/'checkpoint.json',estado)
                print(f"{len(estado)}/800 {r['nome_arquivo']}: {r['status']} / {r.get('spans',0)} spans",flush=True)
    finally:
        for c in clientes:c.close()
    return estado


def qualificar():
    inventario,namespace,pasta,estado=contexto()
    gold=ler(PASTA/'gabarito_documental.json');base={c['id']:c for c in gold['classificacao']}
    nomes={base[e['caso_base']]['nome_arquivo'] for e in gold['extracao'] if e['relacao_esperada']}
    executar_fontes([f for f in inventario['fontes'] if f['nome_arquivo'] in nomes and f['nome_arquivo'] not in estado],pasta,estado,workers=4)
    casos=[]
    for e in gold['extracao']:
        if not e['relacao_esperada']:continue
        nome=base[e['caso_base']]['nome_arquivo'];reg=estado[nome]
        r=ler(pasta/reg['arquivo_resultado']) if reg.get('arquivo_resultado') else {}
        citacao=' '.join(e['citacao'].split())
        casos.append({'id':e['id'],'nome_arquivo':nome,'preservada':any(citacao in ' '.join(s['texto'].split()) for s in r.get('spans_finais',[]))})
    resumo={'preparo':Preparo.VERSAO,'namespace':namespace,'casos':casos,'recall_retencao_literal':sum(c['preservada'] for c in casos)/len(casos),'fontes_qualificadas':len(nomes)}
    resumo['aprovado']=resumo['recall_retencao_literal']>=.9 and all(estado[n]['status']=='CONCLUIDO_VALIDO' for n in nomes)
    salvar(pasta/'qualificacao_janelas.json',resumo);print({k:v for k,v in resumo.items() if k!='casos'},flush=True)
    return resumo


def processar():
    inventario,namespace,pasta,estado=contexto()
    # Arquivos de resultado são gravados antes do checkpoint. Recuperá-los também
    # cobre interrupções entre essas duas operações sem repetir chamadas pagas.
    fontes_por_nome={f['nome_arquivo']:f for f in inventario['fontes']}
    for arquivo in (pasta/'fontes').glob('*.json'):
        r=ler(arquivo);nome=r['nome_arquivo']
        if nome not in fontes_por_nome:raise ValueError('Resultado fora do inventário.')
        if nome not in estado or estado[nome]['status']=='ERRO_TECNICO_RETOMAVEL':
            estado[nome]={'nome_arquivo':nome,'sha256_fonte':fontes_por_nome[nome]['sha256_fonte'],
                'status':r['status'],'arquivo_resultado':arquivo.relative_to(pasta).as_posix(),
                'janelas':r['total_blocos_iniciais'],'spans':r['total_spans_aprovados'],'detalhes':r['detalhes'],
                'tentativas_documento':estado.get(nome,{}).get('tentativas_documento',0),'recuperado_arquivo_documental':True}
    salvar(pasta/'checkpoint.json',estado)
    confirmatorio=ler(PASTA/'confirmatorio/resultado.json');qualificacao=ler(pasta/'qualificacao_janelas.json')
    if not confirmatorio['aprovado'] or confirmatorio['namespace']!=namespace or not qualificacao['aprovado']:raise ValueError('Qualificação confirmatória e documental não aprovada para a política atual.')
    piloto=ler(PASTA/'piloto_politica6/relatorio.json');qualidade=ler(PASTA/'qualidade_documental/qualidade.json')
    qualidade['sha256_piloto']=hash_objeto(piloto);qualidade['acuracia_classificacao']=piloto['acuracia_classificacao']
    if not avaliar_liberacao(piloto,{},qualidade)['liberado']:raise ValueError('Critérios do piloto não atingidos.')
    salvar(pasta/'liberacao.json',{'confirmatorio':confirmatorio,'qualificacao':qualificacao,'qualidade':qualidade})
    hashes={p.name:sha(p) for p in FAISS_LEGADO_DIR.glob('*.faiss')}
    if not (pasta/'preservacao_legado_antes.json').exists():salvar(pasta/'preservacao_legado_antes.json',hashes)
    rodada=0
    while True:
        pendentes=[f for f in inventario['fontes'] if estado.get(f['nome_arquivo'],{}).get('status') not in ('CONCLUIDO_VALIDO','FALHA_TECNICA')]
        if not pendentes:break
        if any(estado.get(f['nome_arquivo'],{}).get('tentativas_documento',0)>=4 for f in pendentes):raise RuntimeError('Falha persistente após quatro rodadas; diagnosticar antes de continuar.')
        rodada+=1;print(f'RODADA {rodada}: {len(pendentes)} fontes pendentes; máximo 25.',flush=True)
        executar_fontes(pendentes[:25],pasta,estado)
        if any(estado.get(f['nome_arquivo'],{}).get('status')=='ERRO_TECNICO_RETOMAVEL' for f in pendentes[:25]):time.sleep(5)
    apos={p.name:sha(p) for p in FAISS_LEGADO_DIR.glob('*.faiss')};salvar(pasta/'preservacao_legado_depois.json',apos)
    if ler(pasta/'preservacao_legado_antes.json')!=apos:raise ValueError('Índices legados alterados externamente.')
    print('800 fontes contabilizadas; construir índice separado.',flush=True)
    indexar()


def indexar():
    from src.preparo.processador_texto import ProcessadorTextoBula
    from src.preparo.indice_derivado_piloto import GeradorEmbeddingsBula,ChunkIndiceDerivado,RegistroCoberturaFonte,ManifestoIndiceDerivado,StatusCoberturaFonte
    from src.contracts.common import normalizar_nome_medicamento
    import faiss
    inventario,namespace,pasta,estado=contexto()
    if len(estado)!=len(inventario['fontes']):raise ValueError('Acervo incompleto.')
    chunks=[];coberturas=[]
    for fonte in inventario['fontes']:
        nome=fonte['nome_arquivo'];item=estado[nome];arquivo=TXT_BULAS_DIR/nome
        if item['status'] not in ('CONCLUIDO_VALIDO','FALHA_TECNICA') or sha(arquivo)!=fonte['sha256_fonte']:raise ValueError('Fonte alterada ou com erro pendente.')
        doc=ProcessadorTextoBula.processar_texto(arquivo);r=ler(pasta/item['arquivo_resultado']);spans=r['spans_finais']
        status=StatusCoberturaFonte.DOCUMENTO_INVALIDO if item['status']=='FALHA_TECNICA' else (StatusCoberturaFonte.COM_SPANS_INDEXADOS if spans else StatusCoberturaFonte.SEM_SELECAO_JEV)
        comum=dict(id_bula=doc.metadata.id_registro or arquivo.stem,nome_arquivo=nome,medicamento=doc.metadata.nome_medicamento_inferido,
            medicamento_normalizado=normalizar_nome_medicamento(doc.metadata.nome_medicamento_inferido),tipo_bula=doc.metadata.tipo_bula,
            conjunto_piloto='lote_integral_v43',presente_no_faiss_legado=fonte['legado'],sha256_fonte=fonte['sha256_fonte'],
            versao_segmentacao=Preparo.VERSAO,versao_politica_jev=namespace)
        coberturas.append(RegistroCoberturaFonte(**comum,status_cobertura=status,total_blocos_originais=r['total_blocos_iniciais'],
            total_spans_indexados=len(spans),caracteres_originais=len(doc.texto_original),caracteres_indexados=int(len(doc.texto_original)*(1-r['taxa_compressao_texto'])) if spans else 0,
            taxa_compressao_texto=r['taxa_compressao_texto'],caminho_revisao_ou_consulta_ampliada=str(arquivo)))
        for s in spans:
            if s['texto']!=doc.texto_original[s['offset_inicio']:s['offset_fim']]:raise ValueError('Span não literal.')
            campos=dict(comum,id_bula=s['id_bula'])
            chunks.append(ChunkIndiceDerivado(**campos,posicao_faiss=len(chunks),span_id=s['span_id'],offset_inicio=s['offset_inicio'],offset_fim=s['offset_fim'],
                texto=s['texto'],titulo_secao=s['titulo_secao'],offset_pai_inicio=s['offset_inicio'],offset_pai_fim=s['offset_fim'],texto_bloco_pai=s['texto'],versao_indice_derivado='lote-integral-v4.3'))
    diretorio=pasta/'indice';diretorio.mkdir(exist_ok=True);indice=faiss.IndexFlatIP(GeradorEmbeddingsBula.DIMENSAO)
    for ini in range(0,len(chunks),250):
        indice.add(GeradorEmbeddingsBula.gerar_matriz_vetores([c.texto for c in chunks[ini:ini+250]]));print(f'VETORES {min(ini+250,len(chunks))}/{len(chunks)}',flush=True)
    faiss.write_index(indice,str(diretorio/'piloto_jev.faiss'));salvar(diretorio/'piloto_jev_chunks.json',{'chunks':[c.model_dump(mode='json') for c in chunks]})
    originais=sum(c.caracteres_originais for c in coberturas);preservados=sum(c.caracteres_indexados for c in coberturas)
    man=ManifestoIndiceDerivado(versao_indice_derivado='lote-integral-v4.3',versao_segmentacao=Preparo.VERSAO,versao_politica_jev=namespace,
        total_fontes_piloto=len(coberturas),fontes_com_spans_indexados=sum(c.total_spans_indexados>0 for c in coberturas),
        fontes_sem_selecao_jev=sum(c.status_cobertura==StatusCoberturaFonte.SEM_SELECAO_JEV for c in coberturas),fontes_invalidas_ou_ausentes=sum(c.status_cobertura==StatusCoberturaFonte.DOCUMENTO_INVALIDO for c in coberturas),
        total_chunks_indexados=len(chunks),chunks_subset_comum_700=sum(c.presente_no_faiss_legado for c in chunks),chunks_subset_adicional_5260=sum(not c.presente_no_faiss_legado for c in chunks),
        caracteres_originais_totais=originais,caracteres_indexados_totais=preservados,taxa_compressao_global=1-preservados/max(1,originais),
        hash_manifesto=hash_objeto([c.model_dump(mode='json') for c in coberturas]),indices_legados_preservados=True,fontes=coberturas)
    salvar(diretorio/'manifesto_cobertura.json',man.model_dump(mode='json'))
    recibos={r['id_local']:r for r in (json.loads(l) for l in (pasta/'recibos_nativos.jsonl').read_text(encoding='utf-8').splitlines())}
    with BancoSQLite(pasta/'lote.db').transacao() as conn:
        for row in conn.execute('SELECT item_json FROM classificacoes_jev_v4 WHERE namespace=?',(namespace,)):
            recibo=json.loads(row[0]).get('recibo')
            if recibo:recibos.setdefault(recibo['id_local'],recibo)
    salvar(pasta/'recibos_consolidados.json',list(recibos.values()))
    resumo={'fontes':len(coberturas),'com_spans':man.fontes_com_spans_indexados,'sem_selecao':man.fontes_sem_selecao_jev,'invalidas':man.fontes_invalidas_ou_ausentes,
        'chunks':len(chunks),'respostas_nativas':len(recibos),'tokens_nativos':sum(r['input_tokens']+r['output_tokens'] for r in recibos.values()),
        'indice':str(diretorio),'namespace':namespace,'preservacao_legado':True,'sha256_indice':sha(diretorio/'piloto_jev.faiss')}
    salvar(pasta/'resumo.json',resumo);salvar(PASTA/'lote_integral_v43/ultimo_lote.json',{'pasta':str(pasta),'indice':str(diretorio)});print(resumo,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('acao',choices=['qualificar','processar','indexar','status']);args=parser.parse_args()
    if args.acao=='qualificar':qualificar()
    elif args.acao=='processar':processar()
    elif args.acao=='indexar':indexar()
    else:
        _,_,pasta,estado=contexto();print({'pasta':str(pasta),'fontes':len(estado),'validas':sum(v['status']=='CONCLUIDO_VALIDO' for v in estado.values())})


if __name__=='__main__':main()
