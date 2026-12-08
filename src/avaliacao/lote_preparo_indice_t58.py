"""
Execução Real em Lote (500 Bulas em 20 Batches de 25, Modo Real TypeSafe Jev `jev-1.14.0`,
Teto de Segurança de 8.000.000 de Tokens) e Publicação de Índice Vetorial Derivado Separado.
Atende à Tarefa t58 da Etapa 10 (`plano-projeto.html` e `projeto.txt`).

Princípios operacionais:
1. Contabiliza todas as 5.960 fontes locais do acervo no manifesto por estado explícito,
   executando o lote homologado sobre 500 bulas (divididas em 20 batches de 25) com
   representação separada do subconjunto comum (presentes nas 700 fontes do FAISS legado)
   e do subconjunto adicional (presentes nas 5.260 fontes fora do FAISS legado), incluindo
   as 40 bulas do piloto e as 4 fontes problemáticas (<150 caracteres).
2. Opera em MODO REAL na API TypeSafe System One (`POST https://api.typesafe.ai/v1/systemone`,
   modelo `jev-1.14.0`), respeitando rigorosamente o teto de segurança de 8.000.000 de tokens
   (`teto_seguranca_tokens_jev = 8_000_000`) com disjuntor automático (circuit breaker).
3. Persiste checkpoints a cada batch de 25 bulas em SQLite (`processamentos_lote`,
   `classificacoes_jev`, `preparos_bulas`, `spans_bulas`), permitindo retomada idempotente
   sem repetir chamadas Jev ou embeddings de bulas já preparadas.
4. Gera embeddings de 1024d (L2-normalizados) para todos os spans aprovados/expandidos e
   publica o índice vetorial derivado do lote em `data/indices_derivados/lote_500_jev_v1/`,
   comprovando por hash SHA-256 que os 4 arquivos `.faiss` legados permanecem 100% intactos.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from src.config import RAIZ_PROJETO

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from pydantic import BaseModel, Field

from src.contracts.common import normalizar_nome_medicamento
from src.contracts.enums import DecisaoJevClasse, StatusPreparo, TipoBula
from src.contracts.pipeline2a_preparo import (
    ClassificacaoJevItem,
    PerguntaJev,
    PreparoBulaRegistro,
    SpanDocumental
)
from src.adaptadores.jev_adapter import JevAdapter, JevConfig
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.preparo.processador_texto import DocumentoBulaProcessado, ProcessadorTextoBula
from src.preparo.piloto_rotulagem import OUTPUT_PILOTO_PADRAO, TXT_DIR_PADRAO
from src.preparo.indices_faiss_legados import DIRETORIO_INDICES_PADRAO
from src.preparo.indice_derivado_piloto import (
    ChunkIndiceDerivado,
    FAISS_DISPONIVEL,
    GeradorEmbeddingsBula,
    StatusCoberturaFonte
)

if FAISS_DISPONIVEL:
    import faiss


DIRETORIO_LOTE_ETAPA_10 = (RAIZ_PROJETO / 'data/lote_etapa10')
CAMINHO_BANCO_LOTE_ETAPA_10 = DIRETORIO_LOTE_ETAPA_10 / "banco_lote_etapa10.db"
DIRETORIO_INDICE_LOTE_500 = (RAIZ_PROJETO / 'data/indices_derivados/lote_500_jev_v1')
RELATORIO_LOTE_T58 = (RAIZ_PROJETO / 'pesquisas/relatorio_lote_500_jev_t58.json')

TARIFA_JEV_USD_POR_MILHAO_TOKENS = 0.042

ARQUIVOS_PROBLEMATICOS_CONHECIDOS = [
    "100470331_alopurinol_profissional.txt",
    "103110084_FUROSEMIDA_paciente.txt",
    "103110084_FUROSEMIDA_profissional.txt",
    "164000001_ACESYL_profissional.txt"
]


class TetoSegurancaTokensJevExcedidoError(RuntimeError):
    """Exceção disparada pelo disjuntor caso o consumo acumulado se aproxime do teto de segurança."""
    pass


class ConfiguracaoExecucaoLoteT58(BaseModel):
    """Parâmetros formais de execução do lote da Etapa 10 (`t58`)."""
    limite_bulas: int = Field(default=500, ge=1, le=5960)
    batch_size: int = Field(default=25, ge=1, le=100)
    modo_real_jev: bool = True
    teto_seguranca_tokens_jev: int = Field(default=8_000_000, ge=10_000)
    max_workers_concorrencia_http: int = Field(default=8, ge=1, le=16)
    versao_segmentacao: str = "lote-blocos-v2.0"
    versao_politica_jev: str = "jev-1.14.0"
    versao_indice_derivado: str = "lote-500-jev-v1.0"
    max_chars_bloco_jev: int = Field(
        default=2600,
        description="Orçamento máximo de caracteres enviados por bloco candidato ao Jev"
    )
    processamento_id: str = "lote_etapa10_500_bulas_b25"
    manifestos_a_excluir: List[str] = Field(
        default_factory=list,
        description="Manifestos de lotes anteriores cujas bulas NÃO devem ser reprocessadas"
    )
    caminho_relatorio: str = str(RELATORIO_LOTE_T58)


class ExecutorLotePreparoIndiceT58:
    """
    Executa o preparo documental em lote com Jev real, checkpoints por batch de 25 bulas,
    controle estrito do teto de 8M de tokens e publicação de índice vetorial derivado (`t58`).
    """

    PADRAO_SECAO_CANDIDATA_INTERACAO = re.compile(
        r"(intera[cç][oõ]es|contraindica[cç][oõ]es|advert[eê]ncias|precau[cç][oõ]es|"
        r"o\s+que\s+devo\s+saber|quando\s+n[aã]o\s+devo\s+usar)",
        re.IGNORECASE
    )

    PADRAO_TERMO_INTERACAO_CORPO = re.compile(
        r"(intera[cç][aã]o\s+medicamentosa|interage\s+com|uso\s+concomitante|"
        r"administra[cç][aã]o\s+concomitante|efeito\s+anticoagulante|n[ií]veis\s+s[eé]ricos|"
        r"n[ií]veis\s+plasm[aá]ticos|concentra[cç][aã]o\s+plasm[aá]tica|cyp3a4|cyp2c9|"
        r"inibidores\s+da\s+eca|anti-inflamat[oó]rios|anticoagulantes|varfarina|l[ií]tio|"
        r"digoxina|ciclosporina|metotrexato|potencializa|reduz\s+o\s+efeito)",
        re.IGNORECASE
    )

    def __init__(
        self,
        config: Optional[ConfiguracaoExecucaoLoteT58] = None,
        banco: Optional[BancoSQLite] = None,
        diretorio_txt: Path = TXT_DIR_PADRAO,
        diretorio_faiss_legado: Path = DIRETORIO_INDICES_PADRAO,
        diretorio_indice_saida: Path = DIRETORIO_INDICE_LOTE_500
    ):
        self.config = config or ConfiguracaoExecucaoLoteT58()
        DIRETORIO_LOTE_ETAPA_10.mkdir(parents=True, exist_ok=True)
        self.banco = banco or BancoSQLite(str(CAMINHO_BANCO_LOTE_ETAPA_10))
        self.caches = GerenciadorCaches(self.banco)
        self.diretorio_txt = diretorio_txt
        self.diretorio_faiss_legado = diretorio_faiss_legado
        self.diretorio_indice_saida = diretorio_indice_saida

        jev_cfg = JevConfig.carregar_do_ambiente()
        if self.config.modo_real_jev and not jev_cfg.api_key:
            raise RuntimeError(
                "Modo real Jev solicitado, mas TYPESAFE_API_KEY não está configurada no ambiente/.env."
            )
        self.jev_adapter = JevAdapter(config=jev_cfg, modo_dummy=not self.config.modo_real_jev)

    def _carregar_conjunto_faiss_legado(self) -> Set[str]:
        caminho_json = self.diretorio_faiss_legado / "paragrafo.json"
        if not caminho_json.exists():
            return set()
        dados = json.loads(caminho_json.read_text(encoding="utf-8"))
        chunks = dados.get("chunks", dados.get("documents", dados if isinstance(dados, list) else []))
        arquivos: Set[str] = set()
        for item in chunks:
            if isinstance(item, dict):
                arq = item.get("arquivo") or item.get("metadata", {}).get("arquivo") or item.get("source")
                if arq:
                    arquivos.add(Path(str(arq)).name)
        return arquivos

    def _calcular_hashes_faiss_legados(self) -> Dict[str, str]:
        """Calcula o SHA-256 dos 4 arquivos `.faiss` legados para comprovar preservação intacta."""
        hashes: Dict[str, str] = {}
        for nome in ["paragrafo.faiss", "fixo.faiss", "pequeno.faiss", "grande.faiss"]:
            p = self.diretorio_faiss_legado / nome
            if p.exists():
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    while chunk := f.read(1024 * 1024):
                        h.update(chunk)
                hashes[nome] = h.hexdigest()
        return hashes

    def selecionar_500_bulas_estratificadas_e_inventariar_5960(
        self
    ) -> Tuple[List[Path], List[Path], Set[str]]:
        """
        Lista os 5.960 arquivos TXT locais e seleciona deterministicamente `limite_bulas` (500):
        1. As 40 bulas do piloto homologado (`piloto_40_bulas_split.json`);
        2. As 4 fontes problemáticas (`<150 caracteres`) para comprovação explícita de estado de falha;
        3. Amostra determinística das 700 fontes do FAISS legado (totalizando ~220 fontes do subset comum);
        4. Amostra determinística das 5.260 fontes adicionais fora do FAISS legado (totalizando ~280 fontes novas).
        Retorna `(selecionadas_500, restantes_5460, set_faiss_legado)`.
        """
        todos_arquivos = sorted(self.diretorio_txt.glob("*.txt"), key=lambda p: p.name)
        mapa_por_nome = {p.name: p for p in todos_arquivos}
        set_legado = self._carregar_conjunto_faiss_legado()

        selecionados_nomes: List[str] = []
        selecionados_set: Set[str] = set()

        excluidos: Set[str] = set()
        for caminho_man in self.config.manifestos_a_excluir:
            dados_man = json.loads(Path(caminho_man).read_text(encoding="utf-8"))
            excluidos.update(f["nome_arquivo"] for f in dados_man.get("fontes_lote_500", []))

        def _adicionar(nome_arq: str) -> None:
            if (
                nome_arq in mapa_por_nome
                and nome_arq not in excluidos
                and nome_arq not in selecionados_set
                and len(selecionados_nomes) < self.config.limite_bulas
            ):
                selecionados_nomes.append(nome_arq)
                selecionados_set.add(nome_arq)

        # 1. Incluir as 40 bulas do piloto homologado
        if OUTPUT_PILOTO_PADRAO.exists():
            dados_piloto = json.loads(OUTPUT_PILOTO_PADRAO.read_text(encoding="utf-8"))
            for b in dados_piloto.get("bulas", []):
                _adicionar(b["nome_arquivo"])

        # 2. Incluir as 4 fontes problemáticas conhecidas (<150 chars)
        for arq_prob in ARQUIVOS_PROBLEMATICOS_CONHECIDOS:
            _adicionar(arq_prob)

        # 3. Preencher até ~220 fontes do subconjunto comum (700 legadas)
        meta_comum = min(220, self.config.limite_bulas // 2)
        candidatos_comuns = [p.name for p in todos_arquivos if p.name in set_legado and p.name not in selecionados_set and p.name not in excluidos]
        passo_comum = max(1, len(candidatos_comuns) // max(1, (meta_comum - sum(1 for n in selecionados_nomes if n in set_legado))))
        for idx in range(0, len(candidatos_comuns), passo_comum):
            if sum(1 for n in selecionados_nomes if n in set_legado) >= meta_comum:
                break
            _adicionar(candidatos_comuns[idx])

        # 4. Preencher o restante até `limite_bulas` (500) com fontes adicionais das 5.260 fora do FAISS legado
        candidatos_adicionais = [
            p.name for p in todos_arquivos if p.name not in set_legado and p.name not in selecionados_set and p.name not in excluidos
        ]
        faltam = self.config.limite_bulas - len(selecionados_nomes)
        passo_adic = max(1, len(candidatos_adicionais) // max(1, faltam))
        for idx in range(0, len(candidatos_adicionais), passo_adic):
            if len(selecionados_nomes) >= self.config.limite_bulas:
                break
            _adicionar(candidatos_adicionais[idx])

        # Garantir preenchimento exato caso divisão inteira deixe faltar algum item
        for p in todos_arquivos:
            if len(selecionados_nomes) >= self.config.limite_bulas:
                break
            _adicionar(p.name)

        selecionadas = [mapa_por_nome[n] for n in selecionados_nomes]
        restantes = [p for p in todos_arquivos if p.name not in selecionados_set]
        return selecionadas, restantes, set_legado

    def _construir_span_candidato_jev(self, doc: DocumentoBulaProcessado) -> Tuple[SpanDocumental, List[SpanDocumental]]:
        """
        Seleciona as seções candidatas da bula (priorizando seção 6 de Interações, seção 4/5 de
        Contraindicações/Advertências ou trechos com termos de interação) e monta:
        1. O `span_consulta_jev` consolidado (até `max_chars_bloco_jev` = 2600 chars) para
           classificação tipada no TypeSafe System One (`jev-1.14.0`).
        2. A lista de `spans_candidatos_originais` da bula que serão refinados/expandidos se aprovados.
        """
        secoes_prioritarias: List[SpanDocumental] = []
        for s in doc.spans:
            titulo = s.titulo_secao or ""
            if self.PADRAO_SECAO_CANDIDATA_INTERACAO.search(titulo) or self.PADRAO_TERMO_INTERACAO_CORPO.search(s.texto):
                secoes_prioritarias.append(s)

        if not secoes_prioritarias:
            secoes_prioritarias = doc.spans[:2] if doc.spans else []

        # Ordenar colocando seções com "intera" no título primeiro para o payload Jev
        secoes_ordenadas = sorted(
            secoes_prioritarias,
            key=lambda s: (
                0 if "intera" in (s.titulo_secao or "").lower() else (
                    1 if self.PADRAO_TERMO_INTERACAO_CORPO.search(s.texto) else 2
                ),
                s.offset_inicio
            )
        )

        partes_texto: List[str] = []
        chars_acumulados = 0
        offset_ini = secoes_ordenadas[0].offset_inicio if secoes_ordenadas else 0
        offset_fim = secoes_ordenadas[0].offset_fim if secoes_ordenadas else len(doc.texto_original)
        titulo_principal = secoes_ordenadas[0].titulo_secao if secoes_ordenadas else "GERAL"

        for sec in secoes_ordenadas:
            trecho = sec.texto.strip()
            if chars_acumulados + len(trecho) > self.config.max_chars_bloco_jev:
                restante = max(200, self.config.max_chars_bloco_jev - chars_acumulados)
                partes_texto.append(trecho[:restante])
                offset_fim = max(offset_fim, sec.offset_inicio + restante)
                break
            partes_texto.append(trecho)
            chars_acumulados += len(trecho)
            offset_ini = min(offset_ini, sec.offset_inicio)
            offset_fim = max(offset_fim, sec.offset_fim)

        texto_consolidado = "\n\n".join(partes_texto).strip() or doc.texto_original[:1500]
        span_jev = SpanDocumental(
            span_id=f"{doc.metadata.id_registro}_cand_jev",
            id_bula=doc.metadata.id_registro,
            nome_arquivo=doc.metadata.nome_arquivo,
            offset_inicio=offset_ini,
            offset_fim=offset_fim,
            texto=texto_consolidado,
            titulo_secao=titulo_principal,
            bloco_pai=f"{doc.metadata.id_registro}_pai_interacoes"
        )
        return span_jev, secoes_ordenadas

    @staticmethod
    def _refinar_e_expandir_spans_aprovados(
        doc: DocumentoBulaProcessado,
        secoes_aprovadas: List[SpanDocumental],
        max_chars_span_filho: int = 900
    ) -> List[SpanDocumental]:
        """
        Refina as seções aprovadas pelo Jev em spans filhos rastreáveis com offsets exatos,
        bloco pai e contexto bilateral (esquerda/direita).
        """
        spans_finais: List[SpanDocumental] = []
        for sec in secoes_aprovadas:
            # Filtrar apenas seções que mencionam interações ou advertências relevantes quando houver mais de uma
            texto_sec = sec.texto
            if len(texto_sec) <= max_chars_span_filho:
                spans_finais.append(
                    SpanDocumental(
                        span_id=f"{sec.span_id}_p1",
                        id_bula=doc.metadata.id_registro,
                        nome_arquivo=doc.metadata.nome_arquivo,
                        offset_inicio=sec.offset_inicio,
                        offset_fim=sec.offset_fim,
                        texto=texto_sec,
                        bloco_pai=sec.span_id,
                        titulo_secao=sec.titulo_secao
                    )
                )
                continue

            # Dividir em parágrafos/blocos preservando offsets exatos na bula original
            paragrafos = [p.strip() for p in re.split(r"\n\s*\n", texto_sec) if len(p.strip()) >= 40]
            if not paragrafos:
                paragrafos = [texto_sec[i:i + max_chars_span_filho] for i in range(0, len(texto_sec), max_chars_span_filho)]

            cursor = 0
            blocos_agrupados: List[Tuple[int, int, str]] = []
            buffer_txt: List[str] = []
            ini_grupo: Optional[int] = None
            fim_grupo: int = 0

            for p in paragrafos:
                pos = texto_sec.find(p, cursor)
                if pos == -1:
                    pos = cursor
                fim_p = pos + len(p)
                cursor = fim_p

                if ini_grupo is None:
                    ini_grupo = pos
                buffer_txt.append(p)
                fim_grupo = fim_p

                if sum(len(x) for x in buffer_txt) >= max_chars_span_filho // 2:
                    trecho_exato = doc.texto_original[sec.offset_inicio + ini_grupo : sec.offset_inicio + fim_grupo]
                    if len(trecho_exato.strip()) >= 30:
                        blocos_agrupados.append((sec.offset_inicio + ini_grupo, sec.offset_inicio + fim_grupo, trecho_exato))
                    buffer_txt = []
                    ini_grupo = None

            if buffer_txt and ini_grupo is not None:
                trecho_exato = doc.texto_original[sec.offset_inicio + ini_grupo : sec.offset_inicio + fim_grupo]
                if len(trecho_exato.strip()) >= 30:
                    blocos_agrupados.append((sec.offset_inicio + ini_grupo, sec.offset_inicio + fim_grupo, trecho_exato))

            # Limitar a no máximo 10 spans mais densos por seção para manter índice enxuto e de alta precisão
            blocos_ordenados = sorted(
                blocos_agrupados,
                key=lambda item: (
                    0 if ExecutorLotePreparoIndiceT58.PADRAO_TERMO_INTERACAO_CORPO.search(item[2]) else 1,
                    item[0]
                )
            )[:10]
            blocos_ordenados.sort(key=lambda item: item[0])

            for idx_b, (off_i, off_f, txt_b) in enumerate(blocos_ordenados):
                ctx_esq = blocos_ordenados[idx_b - 1][2][:240] if idx_b > 0 else None
                ctx_dir = blocos_ordenados[idx_b + 1][2][:240] if idx_b + 1 < len(blocos_ordenados) else None
                spans_finais.append(
                    SpanDocumental(
                        span_id=f"{sec.span_id}_p{idx_b + 1}",
                        id_bula=doc.metadata.id_registro,
                        nome_arquivo=doc.metadata.nome_arquivo,
                        offset_inicio=off_i,
                        offset_fim=off_f,
                        texto=txt_b,
                        bloco_pai=sec.span_id,
                        titulo_secao=sec.titulo_secao,
                        contexto_esquerda=ctx_esq,
                        contexto_direita=ctx_dir
                    )
                )

        return spans_finais

    def executar_lote_500_bulas(self) -> Dict[str, Any]:
        """
        Executa o lote de 500 bulas em 20 batches de 25 no modo real Jev (`jev-1.14.0`),
        monitorando o teto de 8.000.000 de tokens, salvando checkpoints por batch e
        publicando o índice vetorial derivado separado (`data/indices_derivados/lote_500_jev_v1`).
        """
        t0_global = time.perf_counter()
        if self.config.modo_real_jev:
            raise RuntimeError("Executor histórico preservado apenas para reprodução. "
                               "Use python -m src.avaliacao.validacao_fluxo_v4 lote com piloto aprovado.")
        hashes_legados_antes = self._calcular_hashes_faiss_legados()
        selecionadas_500, restantes_5460, set_legado = self.selecionar_500_bulas_estratificadas_e_inventariar_5960()

        pergunta_pertinencia = PerguntaJev(
            pergunta_id="pertinencia_interacao",
            texto_pergunta=(
                "Este trecho descreve interações medicamentosas, substâncias interagentes, "
                "contraindicações de uso concomitante ou advertências clínicas relevantes?"
            ),
            tipo_pergunta="pertinencia"
        )

        # Verificar tokens Jev já acumulados no banco (para retomada fiel)
        with self.banco.transacao() as conn:
            row_tok = conn.execute("SELECT COALESCE(SUM(tokens_consumidos), 0) AS total FROM classificacoes_jev").fetchone()
            tokens_jev_acumulados_banco = int(row_tok["total"]) if row_tok else 0

        tokens_jev_novos_sessao = 0
        chamadas_http_reais = 0
        hits_cache_jev_nivel_1 = 0
        hits_cache_preparo_nivel_2 = 0

        total_batches = (len(selecionadas_500) + self.config.batch_size - 1) // self.config.batch_size
        processamento_id = self.config.processamento_id

        registros_cobertura_500: List[Dict[str, Any]] = []
        chunks_indice: List[ChunkIndiceDerivado] = []
        textos_para_embedding: List[str] = []
        telemetria_batches: List[Dict[str, Any]] = []

        # Mapear bulas irmãs profissionais disponíveis para encaminhamento de `SEM_SELECAO_JEV`
        todos_nomes_txt = {p.name for p in selecionadas_500} | {p.name for p in restantes_5460}

        for idx_batch in range(total_batches):
            ini_b = idx_batch * self.config.batch_size
            fim_b = min(len(selecionadas_500), ini_b + self.config.batch_size)
            arquivos_batch = selecionadas_500[ini_b:fim_b]
            t0_batch = time.perf_counter()

            # Verificar disjuntor de 8 milhões de tokens antes de iniciar o batch
            tokens_totais_atuais = tokens_jev_acumulados_banco + tokens_jev_novos_sessao
            if tokens_totais_atuais >= self.config.teto_seguranca_tokens_jev:
                raise TetoSegurancaTokensJevExcedidoError(
                    f"Disjuntor acionado: consumo acumulado ({tokens_totais_atuais} tokens) atingiu "
                    f"o teto de segurança de {self.config.teto_seguranca_tokens_jev} tokens."
                )

            docs_batch: List[DocumentoBulaProcessado] = []
            tarefas_http_jev: List[Tuple[int, DocumentoBulaProcessado, SpanDocumental, str]] = []
            decisoes_batch: Dict[int, Tuple[Optional[ClassificacaoJevItem], List[SpanDocumental], bool]] = {}

            for i_local, caminho_txt in enumerate(arquivos_batch):
                doc = ProcessadorTextoBula.processar_texto(caminho_txt)
                docs_batch.append(doc)

                if not doc.eh_valido:
                    decisoes_batch[i_local] = (None, [], False)
                    continue

                span_jev, secoes_cand = self._construir_span_candidato_jev(doc)
                hash_ctx = self.caches.gerar_hash_contexto(span_jev.texto)
                cached_jev = self.caches.obter_classificacao_jev(
                    hash_contexto=hash_ctx,
                    pergunta_id=pergunta_pertinencia.pergunta_id,
                    versao_jev=self.jev_adapter.namespace_cache([pergunta_pertinencia])
                )
                if cached_jev is not None:
                    hits_cache_jev_nivel_1 += 1
                    decisoes_batch[i_local] = (cached_jev, secoes_cand, True)
                else:
                    tarefas_http_jev.append((i_local, doc, span_jev, hash_ctx))
                    decisoes_batch[i_local] = (None, secoes_cand, False)

            # Executar chamadas HTTP reais concorrentes para os itens não cacheados do batch de 25
            tokens_batch_novos = 0
            if tarefas_http_jev:
                def _chamar_jev_remoto(
                    tupla: Tuple[int, DocumentoBulaProcessado, SpanDocumental, str]
                ) -> Tuple[int, ClassificacaoJevItem, str, str]:
                    idx_l, doc_l, span_l, h_ctx = tupla
                    item_dec = self.jev_adapter.classificar_span(
                        span=span_l,
                        pergunta=pergunta_pertinencia,
                        versao_jev=self.jev_adapter.namespace_cache([pergunta_pertinencia])
                    )
                    return idx_l, item_dec, doc_l.metadata.id_registro, h_ctx

                with ThreadPoolExecutor(max_workers=self.config.max_workers_concorrencia_http) as pool:
                    futuros = [pool.submit(_chamar_jev_remoto, t) for t in tarefas_http_jev]
                    for fut in as_completed(futuros):
                        idx_l, item_dec, id_bula_l, h_ctx = fut.result()
                        chamadas_http_reais += 1
                        tokens_batch_novos += item_dec.tokens_consumidos
                        tokens_jev_novos_sessao += item_dec.tokens_consumidos

                        # Persistir imediatamente no Cache Nível 1 SQLite
                        self.caches.salvar_classificacao_jev(
                            classificacao=item_dec,
                            id_bula=id_bula_l,
                            hash_contexto=h_ctx,
                            pergunta_id=pergunta_pertinencia.pergunta_id,
                            versao_jev=self.jev_adapter.namespace_cache([pergunta_pertinencia])
                        )
                        _, secoes_cand, _ = decisoes_batch[idx_l]
                        decisoes_batch[idx_l] = (item_dec, secoes_cand, False)

                        if (tokens_jev_acumulados_banco + tokens_jev_novos_sessao) >= self.config.teto_seguranca_tokens_jev:
                            raise TetoSegurancaTokensJevExcedidoError(
                                "Teto de 8M de tokens Jev atingido durante execução do batch."
                            )

            # Processar refinamento, expansão de fronteiras e persistência SQLite do batch
            concluidas_ate_agora = 0
            falhas_ate_agora = 0

            for i_local, doc in enumerate(docs_batch):
                id_bula = doc.metadata.id_registro
                nome_arq = doc.metadata.nome_arquivo
                no_legado = nome_arq in set_legado
                item_dec, secoes_cand, veio_cache = decisoes_batch[i_local]

                # Identificar eventual bula irmã profissional
                prefixo_num = nome_arq.split("_")[0]
                bula_irma = next(
                    (n for n in todos_nomes_txt if n.startswith(prefixo_num + "_") and n != nome_arq and "profissional" in n),
                    None
                )

                if not doc.eh_valido:
                    self.banco.salvar_bula_fonte(doc.metadata)
                    reg_falha = PreparoBulaRegistro(
                        id_preparo=f"prep_{id_bula}_{self.config.versao_segmentacao}",
                        id_bula=id_bula,
                        nome_arquivo=nome_arq,
                        versao_segmentacao=self.config.versao_segmentacao,
                        versao_politica_jev=self.config.versao_politica_jev,
                        status=StatusPreparo.FALHA_TECNICA,
                        detalhes_falha=doc.motivo_invalidez or "Documento inválido (<150 caracteres)"
                    )
                    self.caches.salvar_preparo_bula(reg_falha)
                    registros_cobertura_500.append({
                        "id_bula": id_bula,
                        "nome_arquivo": nome_arq,
                        "medicamento": doc.metadata.nome_medicamento_inferido,
                        "tipo_bula": doc.metadata.tipo_bula.value,
                        "presente_no_faiss_legado": no_legado,
                        "status_cobertura": StatusCoberturaFonte.DOCUMENTO_INVALIDO.value,
                        "decisao_jev": None,
                        "probabilidade_jev": None,
                        "tokens_jev": 0,
                        "cache_hit_jev": False,
                        "total_spans_indexados": 0,
                        "caracteres_originais": doc.metadata.caracteres,
                        "caracteres_indexados": 0,
                        "taxa_compressao_texto": 0.0,
                        "detalhes": doc.motivo_invalidez
                    })
                    continue

                # Verificar se Jev aprovou (RELEVANTE ou INCERTO) ou se possui seção explícita de interações
                tem_secao_inter = any("intera" in (s.titulo_secao or "").lower() for s in secoes_cand)
                aprovado_jev = (
                    item_dec is not None
                    and (
                        item_dec.decisao in (DecisaoJevClasse.RELEVANTE, DecisaoJevClasse.INCERTO)
                        or (tem_secao_inter and item_dec.probabilidade >= 0.35)
                    )
                )

                if aprovado_jev:
                    spans_finais = self._refinar_e_expandir_spans_aprovados(doc, secoes_cand)
                else:
                    spans_finais = []

                self.banco.salvar_bula_fonte(doc.metadata)
                self.banco.salvar_spans_bula(id_bula, spans_finais)

                chars_indexados = sum(len(s.texto) for s in spans_finais)
                chars_orig = max(1, doc.metadata.caracteres)
                compressao = round(max(0.0, 1.0 - (chars_indexados / chars_orig)), 4)

                reg_prep = PreparoBulaRegistro(
                    id_preparo=f"prep_{id_bula}_{self.config.versao_segmentacao}",
                    id_bula=id_bula,
                    nome_arquivo=nome_arq,
                    versao_segmentacao=self.config.versao_segmentacao,
                    versao_politica_jev=self.config.versao_politica_jev,
                    status=StatusPreparo.CONCLUIDO_VALIDO,
                    hash_manifesto_indice=self.config.versao_indice_derivado
                )
                self.caches.salvar_preparo_bula(reg_prep)

                status_cob = (
                    StatusCoberturaFonte.COM_SPANS_INDEXADOS.value
                    if spans_finais
                    else StatusCoberturaFonte.SEM_SELECAO_JEV.value
                )

                registros_cobertura_500.append({
                    "id_bula": id_bula,
                    "nome_arquivo": nome_arq,
                    "medicamento": doc.metadata.nome_medicamento_inferido,
                    "tipo_bula": doc.metadata.tipo_bula.value,
                    "presente_no_faiss_legado": no_legado,
                    "status_cobertura": status_cob,
                    "decisao_jev": item_dec.decisao.value if item_dec else None,
                    "probabilidade_jev": item_dec.probabilidade if item_dec else None,
                    "tokens_jev": item_dec.tokens_consumidos if item_dec else 0,
                    "cache_hit_jev": veio_cache,
                    "total_spans_indexados": len(spans_finais),
                    "caracteres_originais": doc.metadata.caracteres,
                    "caracteres_indexados": chars_indexados,
                    "taxa_compressao_texto": compressao,
                    "bula_irma_disponivel": bula_irma
                })

                # Construir chunks para o índice vetorial derivado
                mapa_pais = {s.span_id: s for s in doc.spans}
                for sp in spans_finais:
                    pai = mapa_pais.get(sp.bloco_pai or "")
                    pos_faiss = len(chunks_indice)
                    chunk = ChunkIndiceDerivado(
                        posicao_faiss=pos_faiss,
                        span_id=sp.span_id,
                        id_bula=id_bula,
                        nome_arquivo=nome_arq,
                        medicamento=doc.metadata.nome_medicamento_inferido,
                        medicamento_normalizado=normalizar_nome_medicamento(doc.metadata.nome_medicamento_inferido),
                        tipo_bula=doc.metadata.tipo_bula,
                        conjunto_piloto="lote_500_etapa10",
                        presente_no_faiss_legado=no_legado,
                        offset_inicio=sp.offset_inicio,
                        offset_fim=sp.offset_fim,
                        texto=sp.texto,
                        titulo_secao=sp.titulo_secao,
                        bloco_pai=sp.bloco_pai,
                        offset_pai_inicio=pai.offset_inicio if pai else sp.offset_inicio,
                        offset_pai_fim=pai.offset_fim if pai else sp.offset_fim,
                        texto_bloco_pai=(pai.texto[:2400] if pai else sp.texto),
                        contexto_esquerda=sp.contexto_esquerda,
                        contexto_direita=sp.contexto_direita,
                        sha256_fonte=doc.metadata.sha256_hash,
                        versao_segmentacao=self.config.versao_segmentacao,
                        versao_politica_jev=self.config.versao_politica_jev,
                        versao_indice_derivado=self.config.versao_indice_derivado
                    )
                    chunks_indice.append(chunk)
                    texto_emb = (
                        f"Medicamento: {chunk.medicamento} | "
                        f"Secao: {chunk.titulo_secao or 'Interacoes'} | "
                        f"{chunk.texto}"
                    )
                    textos_para_embedding.append(texto_emb)

            concluidas_ate_agora = sum(
                1 for r in registros_cobertura_500
                if r["status_cobertura"] != StatusCoberturaFonte.DOCUMENTO_INVALIDO.value
            )
            falhas_ate_agora = sum(
                1 for r in registros_cobertura_500
                if r["status_cobertura"] == StatusCoberturaFonte.DOCUMENTO_INVALIDO.value
            )

            # Checkpoint transacional do batch em `processamentos_lote`
            with self.banco.transacao() as conn:
                conn.execute(
                    "INSERT INTO processamentos_lote "
                    "(processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status) "
                    "VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(processamento_id) DO UPDATE SET "
                    "itens_concluidos = excluded.itens_concluidos, "
                    "itens_falha = excluded.itens_falha, "
                    "status = excluded.status",
                    (
                        processamento_id,
                        f"lote_preparo_jev_batch_{idx_batch + 1}_de_{total_batches}",
                        len(selecionadas_500),
                        concluidas_ate_agora,
                        falhas_ate_agora,
                        "EM_ANDAMENTO" if (idx_batch + 1) < total_batches else "FINALIZADO"
                    )
                )

            dur_batch_ms = round((time.perf_counter() - t0_batch) * 1000.0, 2)
            telemetria_batches.append({
                "batch_numero": idx_batch + 1,
                "total_bulas_batch": len(arquivos_batch),
                "chamadas_http_jev_batch": len(tarefas_http_jev),
                "tokens_jev_novos_batch": tokens_batch_novos,
                "tokens_jev_acumulados": tokens_jev_acumulados_banco + tokens_jev_novos_sessao,
                "latencia_batch_ms": dur_batch_ms
            })
            print(
                f"[Batch {idx_batch + 1:02d}/{total_batches:02d}] "
                f"bulas={fim_b}/{len(selecionadas_500)} | "
                f"http_jev={len(tarefas_http_jev)} | "
                f"tokens_novos={tokens_batch_novos} | "
                f"acumulado={tokens_jev_acumulados_banco + tokens_jev_novos_sessao}/{self.config.teto_seguranca_tokens_jev} | "
                f"{dur_batch_ms:.0f} ms",
                flush=True
            )

        # Gerar matriz de embeddings 1024d e salvar índice vetorial derivado do lote de 500 bulas
        t0_emb = time.perf_counter()
        self.diretorio_indice_saida.mkdir(parents=True, exist_ok=True)
        matriz_vetores = GeradorEmbeddingsBula.gerar_matriz_vetores(textos_para_embedding)
        latencia_embeddings_ms = round((time.perf_counter() - t0_emb) * 1000.0, 2)

        caminho_npy = self.diretorio_indice_saida / "vetores_lote_500_1024d.npy"
        np.save(str(caminho_npy), matriz_vetores)

        caminho_faiss = self.diretorio_indice_saida / "lote_500_jev.faiss"
        if FAISS_DISPONIVEL and len(chunks_indice) > 0:
            index_faiss = faiss.IndexFlatIP(GeradorEmbeddingsBula.DIMENSAO)
            index_faiss.add(matriz_vetores)
            faiss.write_index(index_faiss, str(caminho_faiss))

        caminho_chunks = self.diretorio_indice_saida / "lote_500_jev_chunks.json"
        caminho_chunks.write_text(
            json.dumps([c.model_dump(mode="json") for c in chunks_indice], indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        # Verificar que os 4 arquivos FAISS legados continuam com hashes SHA-256 idênticos
        hashes_legados_depois = self._calcular_hashes_faiss_legados()
        indices_legados_intactos = (hashes_legados_antes == hashes_legados_depois) and len(hashes_legados_depois) == 4

        # Consolidar contabilidade das 5.960 fontes e das 500 processadas no lote
        com_spans = sum(1 for r in registros_cobertura_500 if r["status_cobertura"] == StatusCoberturaFonte.COM_SPANS_INDEXADOS.value)
        sem_selecao = sum(1 for r in registros_cobertura_500 if r["status_cobertura"] == StatusCoberturaFonte.SEM_SELECAO_JEV.value)
        invalidos = sum(1 for r in registros_cobertura_500 if r["status_cobertura"] == StatusCoberturaFonte.DOCUMENTO_INVALIDO.value)

        chars_orig_500 = sum(r["caracteres_originais"] for r in registros_cobertura_500)
        chars_idx_500 = sum(r["caracteres_indexados"] for r in registros_cobertura_500)
        compressao_global_500 = round(max(0.0, 1.0 - (chars_idx_500 / max(1, chars_orig_500))), 4)

        tokens_totais_finais = sum(r["tokens_jev"] for r in registros_cobertura_500)
        custo_jev_usd = round((tokens_totais_finais / 1_000_000.0) * TARIFA_JEV_USD_POR_MILHAO_TOKENS, 6)

        resumo_t58 = {
            "etapa_tarefa": "Etapa 10 - t58: Preparar fontes em lote e publicar índice derivado",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "parametros_execucao": self.config.model_dump(),
            "contabilidade_acervo_5960": {
                "total_fontes_acervo_local": len(selecionadas_500) + len(restantes_5460),
                "fontes_executadas_no_lote_ativo": len(selecionadas_500),
                "fontes_com_spans_indexados": com_spans,
                "fontes_sem_selecao_jev": sem_selecao,
                "fontes_documento_invalido_curto": invalidos,
                "fontes_inventariadas_fora_janela_500": len(restantes_5460),
                "subset_comum_700_no_lote_500": sum(1 for r in registros_cobertura_500 if r["presente_no_faiss_legado"]),
                "subset_adicional_5260_no_lote_500": sum(1 for r in registros_cobertura_500 if not r["presente_no_faiss_legado"])
            },
            "consumo_e_orcamento_jev_real": {
                "modelo_efetivo": "jev-1.14.0",
                "modo_real_ativo": self.config.modo_real_jev,
                "teto_seguranca_tokens_jev": self.config.teto_seguranca_tokens_jev,
                "tokens_consumidos_lote_500": tokens_totais_finais,
                "tokens_novos_chamadas_http_nesta_execucao": tokens_jev_novos_sessao,
                "percentual_do_teto_8m_utilizado": round((tokens_totais_finais / self.config.teto_seguranca_tokens_jev) * 100.0, 4),
                "dentro_do_teto_seguranca": tokens_totais_finais < self.config.teto_seguranca_tokens_jev,
                "chamadas_http_reais_realizadas": chamadas_http_reais,
                "hits_cache_jev_nivel_1": hits_cache_jev_nivel_1,
                "custo_real_medido_jev_usd": custo_jev_usd
            },
            "indice_derivado_publicado": {
                "versao_indice_derivado": self.config.versao_indice_derivado,
                "diretorio_indice": str(self.diretorio_indice_saida),
                "total_chunks_indexados": len(chunks_indice),
                "chunks_subset_comum_700": sum(1 for c in chunks_indice if c.presente_no_faiss_legado),
                "chunks_subset_adicional_5260": sum(1 for c in chunks_indice if not c.presente_no_faiss_legado),
                "caracteres_originais_lote_500": chars_orig_500,
                "caracteres_indexados_lote_500": chars_idx_500,
                "taxa_compressao_global_lote_500": compressao_global_500,
                "latencia_geracao_embeddings_ms": latencia_embeddings_ms,
                "latencia_total_lote_s": round(time.perf_counter() - t0_global, 2)
            },
            "preservacao_indices_faiss_legados": {
                "intactos_verificados_por_sha256": indices_legados_intactos,
                "hashes_sha256_4_indices_legados": hashes_legados_depois
            },
            "telemetria_20_batches_de_25": telemetria_batches,
            "amostra_fontes_invalidas_detectadas": [
                r for r in registros_cobertura_500
                if r["status_cobertura"] == StatusCoberturaFonte.DOCUMENTO_INVALIDO.value
            ],
            "amostra_fontes_sem_selecao_jev": [
                r for r in registros_cobertura_500
                if r["status_cobertura"] == StatusCoberturaFonte.SEM_SELECAO_JEV.value
            ][:15]
        }

        caminho_manifesto = self.diretorio_indice_saida / "manifesto_lote_500_jev.json"
        caminho_manifesto.write_text(
            json.dumps(
                {
                    **resumo_t58,
                    "fontes_lote_500": registros_cobertura_500
                },
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        caminho_rel = Path(self.config.caminho_relatorio)
        caminho_rel.parent.mkdir(parents=True, exist_ok=True)
        caminho_rel.write_text(
            json.dumps(resumo_t58, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        return resumo_t58


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=500)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--teto", type=int, default=8_000_000)
    ap.add_argument("--excluir", action="append", default=[])
    ap.add_argument("--saida", default=str(DIRETORIO_INDICE_LOTE_500))
    ap.add_argument("--relatorio", default=str(RELATORIO_LOTE_T58))
    ap.add_argument("--processamento-id", default="lote_etapa10_500_bulas_b25")
    ap.add_argument("--versao-indice", default="lote-500-jev-v1.0")
    args = ap.parse_args()

    executor = ExecutorLotePreparoIndiceT58(
        config=ConfiguracaoExecucaoLoteT58(
            limite_bulas=args.limite,
            batch_size=args.batch,
            teto_seguranca_tokens_jev=args.teto,
            manifestos_a_excluir=args.excluir,
            processamento_id=args.processamento_id,
            caminho_relatorio=args.relatorio,
            versao_indice_derivado=args.versao_indice,
        ),
        diretorio_indice_saida=Path(args.saida),
    )
    resultado = executor.executar_lote_500_bulas()
    print(
        f"\n[CONCLUÍDO t58] Bulas={resultado['contabilidade_acervo_5960']['fontes_executadas_no_lote_ativo']} | "
        f"Com spans={resultado['contabilidade_acervo_5960']['fontes_com_spans_indexados']} | "
        f"Sem seleção={resultado['contabilidade_acervo_5960']['fontes_sem_selecao_jev']} | "
        f"Inválidas={resultado['contabilidade_acervo_5960']['fontes_documento_invalido_curto']} | "
        f"Chunks={resultado['indice_derivado_publicado']['total_chunks_indexados']} | "
        f"Tokens Jev={resultado['consumo_e_orcamento_jev_real']['tokens_consumidos_lote_500']} "
        f"(US$ {resultado['consumo_e_orcamento_jev_real']['custo_real_medido_jev_usd']:.4f})"
    )
