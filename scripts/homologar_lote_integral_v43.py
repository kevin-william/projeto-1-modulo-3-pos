"""Confere todas as fontes/spans, recibos e índices; mede RAG e retomada no acervo consolidado."""
import json
from collections import Counter
from src.avaliacao.validacao_fluxo_v4 import PASTA, PERGUNTA, ler, salvar, sha
from src.avaliacao.lote_integral_v43 import contexto
from src.preparo.indice_derivado_piloto import IndiceDerivadoPiloto
from src.preparo.preparo_documental_janelas_v4 import PreparoDocumentalJanelasV4
from src.analise.recuperador_contextual import RecuperadorEvidenciasContextuais
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.adaptadores.jev_adapter import JevAdapter
from src.config import TXT_BULAS_DIR, FAISS_LEGADO_DIR


def main():
    inventario,namespace,pasta,estado=contexto()
    indice=IndiceDerivadoPiloto(diretorio_indice=pasta/'indice',diretorio_txt=TXT_BULAS_DIR)
    indice.carregar()
    divergencias=[];spans_conferidos=0
    for f in inventario['fontes']:
        p=TXT_BULAS_DIR/f['nome_arquivo']
        if sha(p)!=f['sha256_fonte']:divergencias.append({'fonte':p.name,'motivo':'SHA256_ALTERADO'})
    for c in indice.chunks:
        t=(TXT_BULAS_DIR/c.nome_arquivo).read_text(encoding='utf-8',errors='replace')
        if t[c.offset_inicio:c.offset_fim]!=c.texto:divergencias.append({'span':c.span_id,'motivo':'OFFSET_NAO_LITERAL'})
        spans_conferidos+=1
    banco=BancoSQLite(pasta/'lote.db');caches=GerenciadorCaches(banco,TXT_BULAS_DIR)
    modos=Counter();sem_recibo=0
    with banco.transacao() as conn:
        for r in conn.execute('SELECT item_json FROM classificacoes_jev_v4 WHERE namespace=?',(namespace,)):
            item=json.loads(r[0]);modos[item.get('modo_execucao')]+=1
            if not item.get('recibo'):sem_recibo+=1
    chamadas=[]
    adapter=JevAdapter(modo_dummy=False)
    def bloquear(*a,**kw):
        chamadas.append(True)
        raise AssertionError('A retomada não deve classificar novamente.')
    adapter.classificar_span=bloquear
    cache_preparos=[]
    for f in [f for f in inventario['fontes'] if estado[f['nome_arquivo']]['status']=='CONCLUIDO_VALIDO'][:10]:
        r=PreparoDocumentalJanelasV4(adapter,caches).executar_preparo(TXT_BULAS_DIR/f['nome_arquivo'])
        cache_preparos.append({'fonte':f['nome_arquivo'],'spans':len(r.spans_finais)})
    gold=ler(PASTA/'gabarito_documental.json');base={c['id']:c for c in gold['classificacao']}
    recuperador=RecuperadorEvidenciasContextuais(indice_derivado=indice,diretorio_txt=TXT_BULAS_DIR)
    rag=[]
    for e in gold['extracao']:
        if not e['relacao_esperada']:continue
        c=base[e['caso_base']]
        r=recuperador.recuperar_para_lista_medicamentos([e['medicamento_principal'],e['medicamento_interagente']])
        hit=any(ev.nome_arquivo==c['nome_arquivo'] and ' '.join(e['citacao'].split()) in ' '.join(ev.texto_contexto_expandido.split()) for ev in r.evidencias_filtradas_lista_atual)
        rag.append({'id':e['id'],'encontrado':hit,'fontes':[ev.nome_arquivo for ev in r.evidencias_filtradas_lista_atual]})
    recuperadas=sum(c['encontrado'] for c in rag)
    hashes_atuais={p.name:sha(p) for p in FAISS_LEGADO_DIR.glob('*.faiss')}
    legado_preservado=hashes_atuais==ler(pasta/'preservacao_legado_antes.json')
    cobertura_antiga={f['nome_arquivo']:f['cobertura_historica'] for f in inventario['fontes']}
    revisao_85=[{'fonte':c.nome_arquivo,'status_atual':c.status_cobertura.value,'spans':c.total_spans_indexados} for c in indice.manifesto.fontes if cobertura_antiga[c.nome_arquivo]=='SEM_SELECAO_JEV']
    resumo={'fontes_conferidas':len(inventario['fontes']),'spans_conferidos':spans_conferidos,
        'divergencias':divergencias,'modo_classificacoes':dict(modos),'classificacoes_sem_recibo':sem_recibo,
        'cache_preparo_testado':len(cache_preparos),'chamadas_remotas_na_retomada':len(chamadas),
        'recall_rag':recuperadas/len(rag),'rag_citacoes_encontradas':recuperadas,'rag_total':len(rag),'rag':rag,
        'legado_preservado':legado_preservado,'revisao_fontes_antes_sem_selecao':revisao_85,
        'indice':str(pasta/'indice'),'sha256_manifesto':sha(pasta/'indice/manifesto_cobertura.json')}
    resumo['aprovado']=len(estado)==800 and not divergencias and not sem_recibo and set(modos)=={'api'} and legado_preservado and not chamadas and resumo['recall_rag']>=.9
    salvar(pasta/'homologacao.json',resumo);salvar(PASTA/'homologacao_lote_integral_v43.json',resumo)
    print({k:v for k,v in resumo.items() if k not in ('rag','revisao_fontes_antes_sem_selecao')})
    if not resumo['aprovado']:raise SystemExit('Diagnosticar divergências antes de promover o índice.')


if __name__=='__main__':main()
