"""Preparo em janelas literais sobrepostas; adequado ao lote sem uma chamada por linha OCR.

Somente decisões com recibo Jev v4 podem aprovar janelas. Filtros estruturais não são
apresentados como respostas remotas e o original continua disponível à leitura ampliada.
"""
import hashlib
import re
from pathlib import Path
from src.contracts.enums import StatusPreparo
from src.contracts.pipeline2a_preparo import SpanDocumental
from src.preparo.pipeline_preparo_jev import ResultadoPreparoBula
from src.preparo.processador_texto import ProcessadorTextoBula
from src.avaliacao.validacao_fluxo_v4 import PERGUNTA, hash_objeto


class PreparoDocumentalJanelasV4:
    VERSAO = "preparo-janelas-literais-v4.3"
    TAMANHO = 3500
    SOBREPOSICAO = 1000
    SINAIS = re.compile(r"intera[çc]|concomitant|simult[âa]ne|associa[çc]|coadministra|"
        r"outros medicamentos|uso conjunto|juntamente|potencializ|inibid|indutor|metabol|"
        r"cyp\s*\d|(?:aument|reduz|diminui).{0,100}(?:concentra|n[íi]veis|absor[çc]|efeito|efic[áa]cia)",re.I|re.S)

    def __init__(self, jev_adapter, caches):
        self.jev_adapter = jev_adapter
        self.caches = caches

    @classmethod
    def janelas(cls, doc):
        texto=doc.texto_original
        secoes_interacao=[(s.offset_inicio,s.offset_fim) for s in doc.secoes if re.search(r"intera[çc]",s.titulo,re.I)]
        saida=[]
        ini=0
        while ini < len(texto):
            fim=min(len(texto),ini+cls.TAMANHO)
            if fim<len(texto):
                quebra=texto.rfind('\n',ini+cls.TAMANHO//2,fim)
                if quebra>ini: fim=quebra+1
            trecho=texto[ini:fim]
            if cls.SINAIS.search(trecho) or any(a<fim and b>ini for a,b in secoes_interacao):
                saida.append((ini,fim))
            if fim==len(texto):break
            novo=max(ini+1,fim-cls.SOBREPOSICAO)
            quebra=texto.rfind('\n',max(ini+1,novo-150),novo)
            ini=quebra+1 if quebra>=0 else novo
        return saida

    def executar_preparo(self,caminho_arquivo):
        caminho=Path(caminho_arquivo)
        doc=ProcessadorTextoBula.processar_texto(caminho)
        identidade=hash_objeto({'nome':caminho.name,'sha256_bytes':hashlib.sha256(caminho.read_bytes()).hexdigest(),
            'politica':self.VERSAO,'tamanho':self.TAMANHO,'sobreposicao':self.SOBREPOSICAO,
            'jev':self.jev_adapter.namespace_cache([PERGUNTA])})
        with self.caches.banco.transacao() as conn:
            row=conn.execute('SELECT resultado_json FROM preparos_documentos_v4 WHERE chave=?',(identidade,)).fetchone()
        if row:return ResultadoPreparoBula.model_validate_json(row[0])
        if not doc.eh_valido:
            return ResultadoPreparoBula(id_bula=doc.metadata.id_registro,nome_arquivo=caminho.name,
                status=StatusPreparo.FALHA_TECNICA,total_blocos_iniciais=0,total_spans_aprovados=0,
                total_spans_descartados=0,spans_finais=[],taxa_compressao_texto=0,decisoes_jev=[],detalhes=doc.motivo_invalidez)
        aprovados=[]
        decisoes=[]
        janelas=self.janelas(doc)
        namespace=self.jev_adapter.namespace_cache([PERGUNTA])
        for ini,fim in janelas:
            texto=doc.texto_original[ini:fim]
            span=SpanDocumental(span_id='jv43_'+hash_objeto([identidade,ini,fim])[:24],
                id_bula=doc.metadata.id_registro or caminho.stem,nome_arquivo=caminho.name,
                offset_inicio=ini,offset_fim=fim,texto=texto,titulo_secao='Janela documental literal sobreposta')
            h=self.caches.gerar_hash_contexto(texto)
            decisao=self.caches.obter_classificacao_jev(h,PERGUNTA.pergunta_id,namespace)
            if decisao is None:
                decisao=self.jev_adapter.classificar_span(span,PERGUNTA)
                self.caches.salvar_classificacao_jev(decisao,span.id_bula,h,PERGUNTA.pergunta_id,namespace)
            decisao=decisao.model_copy(update={'span_id':span.span_id})
            decisoes.append(decisao)
            if decisao.decisao.value in ('RELEVANTE','INCERTO'):aprovados.append(span)
        intervalos=[]
        for sp in aprovados:
            if intervalos and sp.offset_inicio<=intervalos[-1][1]:intervalos[-1]=(intervalos[-1][0],max(intervalos[-1][1],sp.offset_fim))
            else:intervalos.append((sp.offset_inicio,sp.offset_fim))
        preservados=sum(b-a for a,b in intervalos)
        resultado=ResultadoPreparoBula(id_bula=doc.metadata.id_registro or caminho.stem,nome_arquivo=caminho.name,
            status=StatusPreparo.CONCLUIDO_VALIDO,total_blocos_iniciais=len(janelas),total_spans_aprovados=len(aprovados),
            total_spans_descartados=len(janelas)-len(aprovados),spans_finais=aprovados,
            taxa_compressao_texto=1-preservados/max(1,len(doc.texto_original)),decisoes_jev=decisoes,
            detalhes=self.VERSAO+'; janelas sem sinais excluídas por regra estrutural, não classificadas remotamente; fonte preservada.')
        with self.caches.banco.transacao() as conn:
            conn.execute('INSERT OR REPLACE INTO preparos_documentos_v4 VALUES (?,?,?)',
                (identidade,caminho.name,resultado.model_dump_json()))
        return resultado
