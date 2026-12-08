"""
Pipeline 2A: Preparação Documental com Jev, Refinamento e Expansão Bilateral de Fronteiras.
Atende à Tarefa t56 da Etapa 04.
"""

import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from pydantic import BaseModel, Field

from src.contracts.enums import (
    DecisaoJevClasse,
    StatusPreparo,
    TipoBula
)
from src.contracts.pipeline2a_preparo import (
    BulaFonteMetadata,
    SpanDocumental,
    ClassificacaoJevItem,
    PreparoBulaRegistro,
    PerguntaJev
)
from src.adaptadores.jev_adapter import JevAdapter
from src.preparo.processador_texto import ProcessadorTextoBula, DocumentoBulaProcessado
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.analise.prompts import PERGUNTAS_JEV_TRIAGEM


class ConfiguracaoPreparoJev(BaseModel):
    """Parâmetros calibráveis da Pipeline 2A de preparo documental."""
    versao_segmentacao: str = "2.0.0"
    versao_politica_jev: str = "1.14.0"
    limiar_relevancia: float = Field(default=0.70, ge=0.0, le=1.0)
    limiar_incerteza: float = Field(default=0.35, ge=0.0, le=1.0)
    teto_tokens_bloco_pai: int = Field(default=1200, ge=100)
    max_tamanho_bloco_refinamento: int = Field(default=800, description="Caracteres máximos antes de quebrar em parágrafos")
    expandir_fronteira_bilateral: bool = True


class ResultadoPreparoBula(BaseModel):
    """Resultado consolidado do preparo de uma bula após triagem e expansão."""
    id_bula: str
    nome_arquivo: str
    status: StatusPreparo
    total_blocos_iniciais: int
    total_spans_aprovados: int
    total_spans_descartados: int
    spans_finais: List[SpanDocumental]
    taxa_compressao_texto: float
    decisoes_jev: List[ClassificacaoJevItem]
    detalhes: Optional[str] = None


class PipelinePreparoJev:
    """Orquestrador da Pipeline 2A: estrutura -> Jev -> refinamento -> expansão -> cache."""

    def __init__(
        self,
        config: Optional[ConfiguracaoPreparoJev] = None,
        jev_adapter: Optional[JevAdapter] = None,
        caches: Optional[GerenciadorCaches] = None
    ):
        self.config = config or ConfiguracaoPreparoJev()
        self.jev_adapter = jev_adapter or JevAdapter()
        self.caches = caches

    def _dividir_em_paragrafos(self, span: SpanDocumental) -> List[SpanDocumental]:
        """Refina blocos longos dividindo-os por quebras de parágrafo preservando offsets exatos."""
        texto = span.texto
        if len(texto) <= self.config.max_tamanho_bloco_refinamento:
            return [span]

        sub_spans: List[SpanDocumental] = []
        import re
        paragrafos_candidatos = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9\-\•\*\d]\w{2,}|\d+\.)", texto) if p.strip()]
        if len(paragrafos_candidatos) <= 1:
            linhas = [l.strip() for l in texto.split("\n") if l.strip()]
            paragrafos_candidatos = []
            bloco_atual = []
            tam_acum = 0
            for l in linhas:
                bloco_atual.append(l)
                tam_acum += len(l)
                if tam_acum >= self.config.max_tamanho_bloco_refinamento // 2:
                    paragrafos_candidatos.append("\n".join(bloco_atual))
                    bloco_atual = []
                    tam_acum = 0
            if bloco_atual:
                paragrafos_candidatos.append("\n".join(bloco_atual))

        cursor = 0
        for idx, p in enumerate(paragrafos_candidatos):
            pos_inicio_relativa = texto.find(p, cursor)
            if pos_inicio_relativa == -1:
                pos_inicio_relativa = cursor
            pos_fim_relativa = pos_inicio_relativa + len(p)
            cursor = pos_fim_relativa

            sub_spans.append(SpanDocumental(
                span_id=f"{span.span_id}_p{idx+1}",
                id_bula=span.id_bula,
                nome_arquivo=span.nome_arquivo,
                offset_inicio=span.offset_inicio + pos_inicio_relativa,
                offset_fim=span.offset_inicio + pos_fim_relativa,
                texto=p,
                bloco_pai=span.span_id,
                titulo_secao=span.titulo_secao
            ))

        return sub_spans if sub_spans else [span]

    def _expandir_fronteiras(
        self,
        span: SpanDocumental,
        texto_completo: str,
        todos_spans: List[SpanDocumental],
        indice_atual: int
    ) -> SpanDocumental:
        """
        Expansão bilateral semântica:
        Anexa o contexto precedente (esquerda) e sucedente (direita) se houver sinalização
        de dependência ou incerteza, parando em nova seção ou no teto de tokens.
        """
        if not self.config.expandir_fronteira_bilateral:
            return span

        novo_inicio = span.offset_inicio
        novo_fim = span.offset_fim
        contexto_esq = None
        contexto_dir = None

        # 1. Expandir à esquerda (contexto precedente imediato, ex: 7.3 antes de 7.4)
        if indice_atual > 0:
            span_anterior = todos_spans[indice_atual - 1]
            # Se for da mesma seção ou seção conexa
            if span_anterior.titulo_secao == span.titulo_secao or "6." in (span_anterior.titulo_secao or ""):
                novo_inicio = span_anterior.offset_inicio
                contexto_esq = span_anterior.texto

        # 2. Expandir à direita (contexto sucedente imediato)
        if indice_atual < len(todos_spans) - 1:
            span_posterior = todos_spans[indice_atual + 1]
            if span_posterior.titulo_secao == span.titulo_secao:
                novo_fim = span_posterior.offset_fim
                contexto_dir = span_posterior.texto

        # Checar se não ultrapassa teto de tokens estimado (aprox. 4 chars por token)
        texto_expandido = texto_completo[novo_inicio:novo_fim]
        if len(texto_expandido) // 4 > self.config.teto_tokens_bloco_pai:
            # Se exceder, mantém o span original para respeitar o orçamento
            return span

        return SpanDocumental(
            span_id=span.span_id,
            id_bula=span.id_bula,
            nome_arquivo=span.nome_arquivo,
            offset_inicio=novo_inicio,
            offset_fim=novo_fim,
            texto=texto_expandido,
            bloco_pai=span.bloco_pai,
            titulo_secao=span.titulo_secao,
            contexto_esquerda=contexto_esq,
            contexto_direita=contexto_dir
        )

    def _chave_documental(self, doc):
        identidade = (doc.metadata.nome_arquivo + "\0" + doc.texto_original + "\0"
                      + self.config.model_dump_json() + self.jev_adapter.namespace_cache([]))
        return hashlib.sha256(identidade.encode()).hexdigest()

    def obter_preparo_atual(self, caminho_arquivo):
        if not self.caches:
            return None
        doc = ProcessadorTextoBula.processar_texto(caminho_arquivo)
        with self.caches.banco.transacao() as conn:
            row = conn.execute("SELECT resultado_json FROM preparos_documentos_v4 WHERE chave=?",
                               (self._chave_documental(doc),)).fetchone()
        return ResultadoPreparoBula.model_validate_json(row[0]) if row else None

    def executar_preparo(
        self,
        caminho_arquivo: Path,
        conteudo_original: Optional[str] = None
    ) -> ResultadoPreparoBula:
        """
        Executa a pipeline de preparo completa para um documento de bula:
        1. Processa seções e valida qualidade
        2. Consulta cache de preparo (se disponível)
        3. Refina blocos longos
        4. Classifica com Jev (pertinência e fronteiras)
        5. Retém RELEVANTE e INCERTO; expande fronteiras bilateralmente
        6. Persiste spans e atualiza caches
        """
        # 1. Processar texto da fonte
        doc = ProcessadorTextoBula.processar_texto(caminho_arquivo, conteudo_original=conteudo_original)
        id_bula = doc.metadata.id_registro
        nome_arquivo = doc.metadata.nome_arquivo

        if not doc.eh_valido:
            return ResultadoPreparoBula(
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                status=StatusPreparo.FALHA_TECNICA,
                total_blocos_iniciais=0,
                total_spans_aprovados=0,
                total_spans_descartados=0,
                spans_finais=[],
                taxa_compressao_texto=0.0,
                decisoes_jev=[],
                detalhes=doc.motivo_invalidez
            )

        if self.caches:
            with self.caches.banco.transacao() as conn:
                row = conn.execute("SELECT resultado_json FROM preparos_documentos_v4 WHERE chave=?",
                                   (self._chave_documental(doc),)).fetchone()
            if row:
                resultado = ResultadoPreparoBula.model_validate_json(row[0])
                resultado.detalhes = "Recuperado do cache documental v4 com fonte e configuração verificadas."
                return resultado

        # 3. Refinamento inicial: quebrar seções longas em blocos menores
        blocos_iniciais: List[SpanDocumental] = []
        for s in doc.spans:
            sub = self._dividir_em_paragrafos(s)
            blocos_iniciais.extend(sub)

        # 4. Classificação com Jev
        spans_candidatos: List[Tuple[SpanDocumental, ClassificacaoJevItem, int]] = []
        decisoes_todas: List[ClassificacaoJevItem] = []
        descartados_count = 0

        # Perguntas canônicas
        p_pertinencia = PerguntaJev(
            pergunta_id="pertinencia_interacao",
            texto_pergunta="Este trecho relata interação com medicamentos, substâncias ou alimentos?",
            tipo_pergunta="pertinencia"
        )
        p_fronteira = PerguntaJev(
            pergunta_id="continuidade_fronteira",
            texto_pergunta="Este trecho necessita de contexto adjacente para compreensão?",
            tipo_pergunta="fronteira"
        )

        for idx, bloco in enumerate(blocos_iniciais):
            # Prioridade estrutural: Se o bloco pertence à seção 6 (Interações),
            # o Jev classifica e a política protege a retenção
            eh_secao_interacao = "intera" in (bloco.titulo_secao or "").lower()

            # Verificar cache Jev
            decisao_item = None
            if self.caches:
                hash_ctx = self.caches.gerar_hash_contexto(bloco.texto)
                decisao_item = self.caches.obter_classificacao_jev(
                    hash_contexto=hash_ctx,
                    pergunta_id=p_pertinencia.pergunta_id,
                    versao_jev=self.jev_adapter.namespace_cache([p_pertinencia])
                )

            if decisao_item is None:
                decisao_item = self.jev_adapter.classificar_span(
                    span=bloco,
                    pergunta=p_pertinencia,
                    versao_jev=self.jev_adapter.namespace_cache([p_pertinencia])
                )
                if self.caches:
                    hash_ctx = self.caches.gerar_hash_contexto(bloco.texto)
                    self.caches.salvar_classificacao_jev(
                        classificacao=decisao_item,
                        id_bula=id_bula,
                        hash_contexto=hash_ctx,
                        pergunta_id=p_pertinencia.pergunta_id,
                        versao_jev=self.jev_adapter.namespace_cache([p_pertinencia])
                    )

            decisoes_todas.append(decisao_item)

            # Regra de retenção: Conservar RELEVANTE ou INCERTO (ou se for seção de interações explícita)
            if decisao_item.decisao in (DecisaoJevClasse.RELEVANTE, DecisaoJevClasse.INCERTO) or (eh_secao_interacao and decisao_item.probabilidade >= self.config.limiar_incerteza):
                spans_candidatos.append((bloco, decisao_item, idx))
            else:
                descartados_count += 1

        # 5. Expansão Bilateral de Fronteiras nos spans aprovados
        spans_finais: List[SpanDocumental] = []
        for bloco, decisao, idx in spans_candidatos:
            precisa_fronteira = (
                decisao.decisao == DecisaoJevClasse.INCERTO
                or "7." in (bloco.titulo_secao or "")
            )
            if not precisa_fronteira:
                decisao_front = self.jev_adapter.classificar_span(
                    span=bloco,
                    pergunta=p_fronteira,
                    versao_jev=self.jev_adapter.namespace_cache([p_pertinencia])
                )
                if decisao_front.decisao in (DecisaoJevClasse.RELEVANTE, DecisaoJevClasse.INCERTO):
                    precisa_fronteira = True

            if precisa_fronteira:
                span_expandido = self._expandir_fronteiras(
                    span=bloco,
                    texto_completo=doc.texto_original,
                    todos_spans=blocos_iniciais,
                    indice_atual=idx
                )
                spans_finais.append(span_expandido)
            else:
                spans_finais.append(bloco)

        # 6. Calcular taxa de compressão unindo intervalos sobrepostos para não duplicar contagem
        intervalos = sorted((s.offset_inicio, s.offset_fim) for s in spans_finais)
        intervalos_unidos: List[Tuple[int, int]] = []
        for ini, fim in intervalos:
            if not intervalos_unidos or ini > intervalos_unidos[-1][1]:
                intervalos_unidos.append((ini, fim))
            else:
                intervalos_unidos[-1] = (intervalos_unidos[-1][0], max(intervalos_unidos[-1][1], fim))
        caracteres_finais = sum(fim - ini for ini, fim in intervalos_unidos)
        caracteres_iniciais = len(doc.texto_original) if len(doc.texto_original) > 0 else 1
        taxa_compressao = max(0.0, 1.0 - (caracteres_finais / caracteres_iniciais))

        # 7. O resultado completo será persistido por documento e versão no cache v4.
        # Tabelas legadas agrupam paciente/profissional por registro; preservá-las sem sobrescrever.

        resultado = ResultadoPreparoBula(
            id_bula=id_bula,
            nome_arquivo=nome_arquivo,
            status=StatusPreparo.CONCLUIDO_VALIDO,
            total_blocos_iniciais=len(blocos_iniciais),
            total_spans_aprovados=len(spans_finais),
            total_spans_descartados=descartados_count,
            spans_finais=spans_finais,
            taxa_compressao_texto=round(taxa_compressao, 3),
            decisoes_jev=decisoes_todas,
            detalhes="Preparo com Jev e expansão bilateral concluído com sucesso."
        )

        if self.caches:
            with self.caches.banco.transacao() as conn:
                conn.execute("INSERT OR REPLACE INTO preparos_documentos_v4 VALUES (?, ?, ?)",
                             (self._chave_documental(doc), nome_arquivo, resultado.model_dump_json()))
        return resultado
