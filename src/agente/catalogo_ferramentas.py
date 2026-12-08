"""
Catálogo de Ferramentas e Contrato do Serviço Especialista Compartilhado.
Atende à Tarefa t51 da Etapa 06 e à Competência 4 de `projeto.txt`.

Documenta e implementa as 6 ferramentas do serviço especialista compartilhado entre o
processamento em lote e a consulta sob demanda:
1. `consultar_analises`: Ferramenta Hardcoded / Determinística (Cache Nível 3 SQLite)
2. `preparar_bula`: Ferramenta Hardcoded / Orquestração Pipeline 2A (Cache Nível 2 + Jev)
3. `classificar_trechos_interacao`: Ferramenta de API Externa Remota (`typesafe-ai/jev`, Cache Nível 1)
4. `recuperar_evidencias`: Ferramenta Semântica / RAG Contextual (Índice FAISS derivado + Expansão Pai)
5. `consultar_sql_leitura`: Ferramenta Text-to-Query Somente-Leitura (SELECT restrito por schema/usuário)
6. `persistir_verificacao_validada`: Ferramenta Hardcoded de Persistência de Domínio Validada
   (impede qualquer escrita SQL arbitrária pelo modelo).
"""

from enum import Enum
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from langchain_core.tools import StructuredTool, Tool, ToolException
from langchain.tools import tool

from src.contracts.enums import (
    DecisaoJevClasse,
    StatusVerificacaoPar,
    SeveridadeInteracao,
    ClassificacaoNLI,
    MotivoInconclusivo
)
from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.pipeline2a_preparo import SpanDocumental, PerguntaJev
from src.contracts.pipeline2b_analise import VerificacaoParRegistro, EvidenciaInteracao
from src.adaptadores.jev_adapter import JevAdapter, JevAdapterException
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.preparo.piloto_rotulagem import TXT_DIR_PADRAO
from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
from src.preparo.indice_derivado_piloto import IndiceDerivadoPiloto
from src.analise.recuperador_contextual import RecuperadorEvidenciasContextuais
from src.agente.text_to_query_sqlite import ServicoTextToQuerySQLite


class CategoriaFerramenta(str, Enum):
    """Classificação taxonômica das ferramentas exigida pela Competência 4 (`t51`)."""
    HARDCODED_DETERMINISTICA = "HARDCODED_DETERMINISTICA"
    SEMANTICA_INTERPRETATIVA = "SEMANTICA_INTERPRETATIVA"
    API_EXTERNA_REMOTA = "API_EXTERNA_REMOTA"
    TEXT_TO_QUERY_SQL_LEITURA = "TEXT_TO_QUERY_SQL_LEITURA"


# ==============================================================================
# SCHEMAS PYDANTIC DE ENTRADA DAS FERRAMENTAS
# ==============================================================================

class ConsultarAnalisesInput(BaseModel):
    """Parâmetros para consulta de verificação válida de par no Cache Nível 3."""
    medicamento_a: str = Field(..., description="Primeiro medicamento do par a verificar.")
    medicamento_b: str = Field(..., description="Segundo medicamento do par a verificar.")
    versao_pipeline: Optional[str] = Field(default=None, description="Versão opcional da pipeline.")


class PrepararBulaInput(BaseModel):
    """Parâmetros para solicitar preparo documental (Pipeline 2A) de uma bula local."""
    nome_arquivo: str = Field(..., description="Nome exato do arquivo TXT da bula no acervo local.")


class ClassificarTrechosJevInput(BaseModel):
    """Parâmetros para classificação tipada de pertinência/fronteira na API externa Jev."""
    id_bula: str = Field(..., description="Identificador numérico ou lógico da bula de origem.")
    span_id: str = Field(..., description="Identificador único do trecho/span avaliado.")
    texto_trecho: str = Field(..., min_length=5, description="Texto integral do trecho documental a classificar.")
    pergunta_id: str = Field(
        default="pertinencia_interacao",
        description="ID da pergunta tipada ('pertinencia_interacao' ou 'continuidade_fronteira')."
    )
    texto_pergunta: str = Field(
        default="Este trecho relata interação com medicamentos, substâncias ou alimentos?",
        description="Enunciado da pergunta tipada enviada ao classificador Jev."
    )


class RecuperarEvidenciasInput(BaseModel):
    """Parâmetros para busca semântica e expansão de contexto pai no índice FAISS derivado."""
    medicamentos_lista_atual: List[str] = Field(
        ...,
        min_length=2,
        description="Lista atual de medicamentos do usuário para recuperar e filtrar evidências por par."
    )
    expandir_contexto_pai: bool = Field(
        default=True,
        description="Se verdadeiro, expande cada span filho até os offsets de seu bloco pai."
    )


class ConsultarSQLLeituraInput(BaseModel):
    """Parâmetros para consulta estruturada somente-leitura via Text-to-Query SQLite."""
    solicitacao: str = Field(
        ...,
        description="Pergunta em linguagem natural ou consulta SELECT sobre estado, histórico ou verificações."
    )
    usuario_id: str = Field(
        default="usr_padrao",
        description="Identificador do usuário autenticado para isolamento obrigatório."
    )
    limite: int = Field(default=10, ge=1, le=50, description="Limite máximo de linhas retornadas.")


class PersistirVerificacaoValidadaInput(BaseModel):
    """Parâmetros para persistência controlada de verificação de par via serviço de domínio."""
    medicamento_a: str = Field(..., description="Primeiro medicamento do par.")
    medicamento_b: str = Field(..., description="Segundo medicamento do par.")
    status: StatusVerificacaoPar = Field(..., description="Status validado do par.")
    severidade: SeveridadeInteracao = Field(default=SeveridadeInteracao.NAO_APLICAVEL)
    efeito_clinico: Optional[str] = Field(default=None, description="Resumo do efeito clínico verificado.")
    motivo_inconclusivo: Optional[MotivoInconclusivo] = Field(default=None)
    id_bula_evidencia: Optional[str] = Field(default=None)
    nome_arquivo_evidencia: Optional[str] = Field(default=None)
    trecho_citado: Optional[str] = Field(default=None)


class EspecificacaoFerramentaCatalogo(BaseModel):
    """Metadados formais de governança de cada ferramenta no catálogo da Tarefa t51."""
    nome: str
    categoria: CategoriaFerramenta
    descricao: str
    schema_entrada: Dict[str, Any]
    regra_cache: str
    erros_tratados: List[str]
    permite_escrita_sql_arbitraria: bool = False


class ServicoEspecialistaCompartilhado:
    """
    Serviço compartilhado pelas execuções em lote e sob demanda.
    Encapsula o acesso ao SQLite, aos 3 níveis de cache, ao classificador externo Jev,
    ao índice FAISS derivado e ao serviço Text-to-Query de leitura isolada.
    """

    def __init__(
        self,
        banco: Optional[BancoSQLite] = None,
        caches: Optional[GerenciadorCaches] = None,
        jev_adapter: Optional[JevAdapter] = None,
        indice_derivado: Optional[IndiceDerivadoPiloto] = None,
        recuperador_rag: Optional[RecuperadorEvidenciasContextuais] = None,
        diretorio_txt: Path = TXT_DIR_PADRAO
    ):
        self.banco = banco or BancoSQLite()
        self.caches = caches or GerenciadorCaches(self.banco, diretorio_txt=diretorio_txt)
        self.jev_adapter = jev_adapter or JevAdapter()
        self.indice_derivado = indice_derivado or IndiceDerivadoPiloto()
        self.recuperador_rag = recuperador_rag or RecuperadorEvidenciasContextuais(
            indice_derivado=self.indice_derivado,
            diretorio_txt=diretorio_txt
        )
        self.text_to_query = ServicoTextToQuerySQLite(self.banco)
        self.diretorio_txt = diretorio_txt
        self.historico_invocacoes_ferramentas: List[Dict[str, Any]] = []
        self.historico_eventos_agente: List[Dict[str, Any]] = []

    def _registrar_invocacao(self, ferramenta: str, entrada: Dict[str, Any], saida: Dict[str, Any]) -> None:
        self.historico_invocacoes_ferramentas.append({
            "ferramenta": ferramenta,
            "entrada": entrada,
            "saida": saida
        })

    # --------------------------------------------------------------------------
    # 1. consultar_analises (Hardcoded / Cache Nível 3)
    # --------------------------------------------------------------------------
    def consultar_analises(
        self,
        medicamento_a: str,
        medicamento_b: str,
        versao_pipeline: Optional[str] = None
    ) -> Dict[str, Any]:
        """Consulta o Cache Nível 3 (verificações de pares) por chave simétrica canônica."""
        try:
            chave = gerar_chave_par(medicamento_a, medicamento_b)
        except ValueError as exc:
            res = {"encontrado": False, "erro": str(exc)}
            self._registrar_invocacao("consultar_analises", {"medicamento_a": medicamento_a, "medicamento_b": medicamento_b}, res)
            return res

        reg = self.caches.obter_verificacao_par(medicamento_a, medicamento_b, versao_pipeline=versao_pipeline)
        if reg and reg.is_valido_para_cache:
            res = {
                "encontrado": True,
                "cache_hit_nivel": 3,
                "chave_par": chave,
                "status": reg.status.value,
                "severidade": reg.severidade.value,
                "efeito_clinico": reg.efeito_clinico,
                "motivo_inconclusivo": reg.motivo_inconclusivo.value if reg.motivo_inconclusivo else None,
                "total_evidencias": len(reg.evidencias),
                "evidencias": [
                    {
                        "id_bula": e.id_bula,
                        "nome_arquivo": e.nome_arquivo,
                        "trecho_citado": e.trecho_citado,
                        "nli_resultado": e.nli_resultado.value
                    }
                    for e in reg.evidencias
                ]
            }
        else:
            res = {
                "encontrado": False,
                "cache_hit_nivel": None,
                "chave_par": chave,
                "mensagem": "Nenhuma verificação conclusiva em cache para o par."
            }
        self._registrar_invocacao("consultar_analises", {"medicamento_a": medicamento_a, "medicamento_b": medicamento_b}, res)
        return res

    # --------------------------------------------------------------------------
    # 2. preparar_bula (Hardcoded / Pipeline 2A + Cache Nível 2)
    # --------------------------------------------------------------------------
    def preparar_bula(self, nome_arquivo: str) -> Dict[str, Any]:
        """Executa ou reutiliza o preparo documental (Pipeline 2A) de uma bula."""
        raiz = Path(self.diretorio_txt).resolve()
        caminho = (raiz / nome_arquivo).resolve()
        if caminho.parent != raiz or caminho.suffix.lower() != ".txt" or not caminho.is_file():
            raise ValueError("Fonte não autorizada: selecione um TXT existente na pasta controlada de bulas.")
        pipeline = PipelinePreparoJev(jev_adapter=self.jev_adapter, caches=self.caches)
        resultado = pipeline.executar_preparo(caminho)
        foi_cache = "cache de preparo" in (resultado.detalhes or "").lower()
        res = {
            "id_bula": resultado.id_bula,
            "nome_arquivo": resultado.nome_arquivo,
            "status_preparo": resultado.status.value,
            "cache_hit_nivel_2": foi_cache,
            "total_blocos_iniciais": resultado.total_blocos_iniciais,
            "total_spans_aprovados": resultado.total_spans_aprovados,
            "taxa_compressao_texto": resultado.taxa_compressao_texto,
            "detalhes": resultado.detalhes
        }
        self._registrar_invocacao("preparar_bula", {"nome_arquivo": nome_arquivo}, res)
        return res

    # --------------------------------------------------------------------------
    # 3. classificar_trechos_interacao (API Externa Jev + Cache Nível 1)
    # --------------------------------------------------------------------------
    def classificar_trechos_interacao(
        self,
        id_bula: str,
        span_id: str,
        texto_trecho: str,
        pergunta_id: str = "pertinencia_interacao",
        texto_pergunta: str = "Este trecho relata interação com medicamentos, substâncias ou alimentos?"
    ) -> Dict[str, Any]:
        """
        Ferramenta de API Externa (`typesafe-ai/jev`):
        1. Confere se o hash SHA-256 do contexto + pergunta_id + versão já existe no Cache Nível 1.
        2. Se existir, retorna imediatamente (`cache_hit = True`, `chamada_remota_realizada = False`).
        3. Se não existir, invoca o `JevAdapter` (API TypeSafe System One ou modo configurado),
           persiste a decisão no Cache Nível 1 e devolve classe, probabilidade, versão e tokens.
        """
        pergunta_obj = PerguntaJev(pergunta_id=pergunta_id, texto_pergunta=texto_pergunta,
            tipo_pergunta="fronteira" if "fronteira" in pergunta_id or "continuidade" in pergunta_id else "pertinencia")
        versao_alvo = self.jev_adapter.namespace_cache([pergunta_obj])
        hash_ctx = self.caches.gerar_hash_contexto(texto_trecho)

        em_cache = self.caches.obter_classificacao_jev(
            hash_contexto=hash_ctx,
            pergunta_id=pergunta_id,
            versao_jev=versao_alvo
        )
        if em_cache is not None:
            res = {
                "span_id": span_id,
                "id_bula": id_bula,
                "pergunta_id": pergunta_id,
                "hash_contexto": hash_ctx,
                "decisao": em_cache.decisao.value,
                "probabilidade": em_cache.probabilidade,
                "motivo": em_cache.motivo,
                "tokens_consumidos_chamada": 0,
                "tokens_originais_registrados": em_cache.tokens_consumidos,
                "modo_execucao": em_cache.modo_execucao, "recibo": em_cache.recibo,
                "versao_jev": (em_cache.recibo or {}).get("modelo", self.jev_adapter.config.model_version + "-dummy"),
                "namespace_cache": versao_alvo,
                "cache_hit": True,
                "chamada_remota_realizada": False
            }
            self._registrar_invocacao(
                "classificar_trechos_interacao",
                {"id_bula": id_bula, "span_id": span_id, "pergunta_id": pergunta_id},
                res
            )
            return res

        span_obj = SpanDocumental(
            span_id=span_id,
            id_bula=id_bula,
            nome_arquivo=f"{id_bula}_trecho_avaliado.txt",
            offset_inicio=0,
            offset_fim=len(texto_trecho),
            texto=texto_trecho
        )
        pergunta_obj = PerguntaJev(
            pergunta_id=pergunta_id,
            texto_pergunta=texto_pergunta,
            tipo_pergunta="fronteira" if "fronteira" in pergunta_id or "continuidade" in pergunta_id else "pertinencia"
        )

        try:
            resp_jev = self.jev_adapter.classificar_spans(
                id_bula=id_bula,
                spans=[span_obj],
                perguntas=[pergunta_obj]
            )
            item = resp_jev.classificacoes[0]
            versao_efetiva = resp_jev.versao_jev
            # Gravar apenas no namespace correspondente à execução comprovada.
            self.caches.salvar_classificacao_jev(
                classificacao=item,
                id_bula=id_bula,
                hash_contexto=hash_ctx,
                pergunta_id=pergunta_id,
                versao_jev=versao_alvo
            )

            res = {
                "span_id": item.span_id,
                "id_bula": id_bula,
                "pergunta_id": pergunta_id,
                "hash_contexto": hash_ctx,
                "decisao": item.decisao.value,
                "probabilidade": item.probabilidade,
                "motivo": item.motivo,
                "tokens_consumidos_chamada": resp_jev.total_tokens,
                "recibo": item.recibo,
                "versao_jev": versao_efetiva,
                "namespace_cache": versao_alvo,
                "modo_execucao": "dummy" if self.jev_adapter.modo_dummy else "api_real_typesafe",
                "cache_hit": False,
                "chamada_remota_realizada": not self.jev_adapter.modo_dummy
            }
        except JevAdapterException as exc:
            res = {
                "span_id": span_id,
                "id_bula": id_bula,
                "pergunta_id": pergunta_id,
                "hash_contexto": hash_ctx,
                "erro": str(exc),
                "tipo_erro": type(exc).__name__,
                "cache_hit": False,
                "chamada_remota_realizada": False
            }

        self._registrar_invocacao(
            "classificar_trechos_interacao",
            {"id_bula": id_bula, "span_id": span_id, "pergunta_id": pergunta_id},
            res
        )
        return res

    # --------------------------------------------------------------------------
    # 4. recuperar_evidencias (Semântica / RAG Contextual sobre FAISS Derivado)
    # --------------------------------------------------------------------------
    def recuperar_evidencias(
        self,
        medicamentos_lista_atual: List[str],
        expandir_contexto_pai: bool = True
    ) -> Dict[str, Any]:
        """Recupera evidências contextuais do índice FAISS derivado filtradas pela lista atual."""
        resultado = self.recuperador_rag.recuperar_para_lista_medicamentos(
            lista_medicamentos=medicamentos_lista_atual,
            expandir_contexto_pai=expandir_contexto_pai
        )
        res = resultado.model_dump(mode="json")
        self._registrar_invocacao(
            "recuperar_evidencias",
            {"medicamentos_lista_atual": medicamentos_lista_atual, "expandir_contexto_pai": expandir_contexto_pai},
            {"pares_avaliados": len(res.get("pares_avaliados", [])), "evidencias": len(res.get("evidencias_filtradas_lista_atual", []))}
        )
        return res

    # --------------------------------------------------------------------------
    # 5. consultar_sql_leitura (Text-to-Query Somente-Leitura)
    # --------------------------------------------------------------------------
    def consultar_sql_leitura(
        self,
        solicitacao: str,
        usuario_id: str = "usr_padrao",
        limite: int = 10
    ) -> Dict[str, Any]:
        """Traduz e executa consulta SELECT isolada no SQLite com bloqueio de escrita."""
        res_obj = self.text_to_query.executar_consulta_natural(
            solicitacao=solicitacao,
            usuario_id=usuario_id,
            limite=limite
        )
        res = res_obj.model_dump(mode="json")
        self._registrar_invocacao(
            "consultar_sql_leitura",
            {"solicitacao": solicitacao, "usuario_id": usuario_id, "limite": limite},
            {"sql_gerado": res["sql_gerado"], "bloqueado": res["bloqueado_por_seguranca"],
             "total_linhas": res["total_linhas"], "tabelas_acessadas": res["tabelas_acessadas"], "linhas": res["linhas"]}
        )
        return res

    # --------------------------------------------------------------------------
    # 6. persistir_verificacao_validada (Hardcoded / Persistência Validada)
    # --------------------------------------------------------------------------
    def persistir_verificacao_validada(
        self,
        medicamento_a: str,
        medicamento_b: str,
        status: StatusVerificacaoPar,
        severidade: SeveridadeInteracao = SeveridadeInteracao.NAO_APLICAVEL,
        efeito_clinico: Optional[str] = None,
        motivo_inconclusivo: Optional[MotivoInconclusivo] = None,
        id_bula_evidencia: Optional[str] = None,
        nome_arquivo_evidencia: Optional[str] = None,
        trecho_citado: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Entrada legada do catálogo mantida para compatibilidade e recusa explícita.
        Somente a pipeline interna pode auditar fontes/NLI e promover uma candidata.
        Argumentos de ferramenta nunca constituem validação.
        """
        # Uma tool call contém dados não confiáveis. Só a pipeline interna pode
        # promover candidatas após conferir fonte, coerência e inferência NLI.
        res = {
            "persistido": False,
            "chave_par": gerar_chave_par(medicamento_a, medicamento_b),
            "erro": "Escrita direta bloqueada. Submeta candidatas à PipelineVerificacaoFactualPersistencia; evidência e status fornecidos pelo agente não constituem validação."
        }
        self._registrar_invocacao("persistir_verificacao_validada", {}, res)
        return res

    # ==========================================================================
    # EXPORTAÇÃO DO CATÁLOGO E FERRAMENTAS LANGCHAIN
    # ==========================================================================

    @classmethod
    def obter_catalogo_documentado(cls) -> List[EspecificacaoFerramentaCatalogo]:
        """Retorna o catálogo completo com categoria, schema, erros e regras de cache (`t51`)."""
        return [
            EspecificacaoFerramentaCatalogo(
                nome="consultar_analises",
                categoria=CategoriaFerramenta.HARDCODED_DETERMINISTICA,
                descricao=(
                    "Consulta o Cache Nível 3 (SQLite `verificacoes_pares`) usando chave canônica "
                    "simétrica (`gerar_chave_par`). Retorna análises de interação já validadas sem "
                    "repetir preparo, RAG ou inferência LLM."
                ),
                schema_entrada=ConsultarAnalisesInput.model_json_schema(),
                regra_cache="Leitura direta do Cache Nível 3 por `(chave_par, versao_pipeline)`. Invalidação seletiva por par.",
                erros_tratados=["ValueError (par com medicamentos idênticos ou vazios)", "sqlite3.Error"],
                permite_escrita_sql_arbitraria=False
            ),
            EspecificacaoFerramentaCatalogo(
                nome="preparar_bula",
                categoria=CategoriaFerramenta.HARDCODED_DETERMINISTICA,
                descricao=(
                    "Executa ou reutiliza a Pipeline 2A de preparo documental para uma bula TXT local: "
                    "segmentação estrutural com offsets reversíveis, triagem Jev, refinamento de parágrafos "
                    "e expansão bilateral de fronteiras."
                ),
                schema_entrada=PrepararBulaInput.model_json_schema(),
                regra_cache="Reutiliza Cache Nível 2 (`preparos_bulas` + `spans_bulas`) quando `CONCLUIDO_VALIDO` para a mesma versão.",
                erros_tratados=["Arquivo ausente ou corrompido (<150 caracteres -> `FALHA_TECNICA`)", "JevAdapterException"],
                permite_escrita_sql_arbitraria=False
            ),
            EspecificacaoFerramentaCatalogo(
                nome="classificar_trechos_interacao",
                categoria=CategoriaFerramenta.API_EXTERNA_REMOTA,
                descricao=(
                    "Ferramenta de API externa via function calling que consulta `POST https://api.typesafe.ai/v1/systemone` "
                    "(modelo `jev-1.14.0`) para classificar pertinência de interação ou continuidade de fronteira "
                    "em `RELEVANTE`, `INCERTO` ou `IRRELEVANTE` com probabilidades e contagem de tokens."
                ),
                schema_entrada=ClassificarTrechosJevInput.model_json_schema(),
                regra_cache="Cache Nível 1 (`classificacoes_jev`) indexado por `(hash_contexto_sha256, pergunta_id, versao_jev)`.",
                erros_tratados=["JevAuthenticationError (HTTP 401)", "JevRateLimitError (HTTP 429)", "Timeout / NetworkError com retry exponencial"],
                permite_escrita_sql_arbitraria=False
            ),
            EspecificacaoFerramentaCatalogo(
                nome="recuperar_evidencias",
                categoria=CategoriaFerramenta.SEMANTICA_INTERPRETATIVA,
                descricao=(
                    "Agente de recuperação semântica (RAG) sobre o índice vetorial FAISS derivado (1024d) "
                    "com transformação de consulta (`EXPANSAO_MULTI_QUERY`), expansão pelo bloco pai, "
                    "leitura ampliada de fontes `SEM_SELECAO_JEV`, fallback no FAISS legado e filtragem "
                    "estrita pelos pares da lista atual do usuário."
                ),
                schema_entrada=RecuperarEvidenciasInput.model_json_schema(),
                regra_cache="Utiliza o índice FAISS derivado versionado (`piloto-jev-v1.0`) e manifesto de cobertura sem reindexar.",
                erros_tratados=["Documento não encontrado (`DOCUMENTO_NAO_ENCONTRADO`)", "Cobertura insuficiente (`FALTA_DE_EVIDENCIA_DOCUMENTAL`)"],
                permite_escrita_sql_arbitraria=False
            ),
            EspecificacaoFerramentaCatalogo(
                nome="consultar_sql_leitura",
                categoria=CategoriaFerramenta.TEXT_TO_QUERY_SQL_LEITURA,
                descricao=(
                    "Traduz solicitações sobre estado, histórico, medicamentos e verificações em "
                    "consultas `SELECT` parametrizadas no SQLite, restritas por whitelist de tabelas, "
                    "`LIMIT <= 50` e isolamento obrigatório por `usuario_id`."
                ),
                schema_entrada=ConsultarSQLLeituraInput.model_json_schema(),
                regra_cache="Consulta transacional de leitura em tempo real sobre o estado relacional SQLite.",
                erros_tratados=[
                    "ViolacaoSegurancaSQLError (bloqueio de INSERT/UPDATE/DELETE/DROP/ALTER/PRAGMA/;)",
                    "ViolacaoSegurancaSQLError (ausência de filtro usuario_id em tabelas pessoais)"
                ],
                permite_escrita_sql_arbitraria=False
            ),
            EspecificacaoFerramentaCatalogo(
                nome="persistir_verificacao_validada",
                categoria=CategoriaFerramenta.HARDCODED_DETERMINISTICA,
                descricao=(
                    "Escrita direta bloqueada. Somente a pipeline interna de auditoria de fonte, coerência e NLI pode persistir verificações."
                ),
                schema_entrada=PersistirVerificacaoValidadaInput.model_json_schema(),
                regra_cache="Nunca grava cache por argumentos de ferramenta; exige auditoria interna.",
                erros_tratados=["Rejeição de INTERACAO_CONFIRMADA sem trecho citado ou fonte documental", "ValidationError Pydantic"],
                permite_escrita_sql_arbitraria=False
            )
        ]

    def obter_structured_tools(self) -> List[StructuredTool]:
        """Exporta as 6 ferramentas como `StructuredTool` para `create_agent`."""
        especificacoes = [
            (self.consultar_analises, "consultar_analises", "Consulta verificações de pares já validadas no Cache Nível 3 SQLite.", ConsultarAnalisesInput),
            (self.preparar_bula, "preparar_bula", "Executa ou reutiliza o preparo documental com Jev (Pipeline 2A) para uma bula TXT.", PrepararBulaInput),
            (self.classificar_trechos_interacao, "classificar_trechos_interacao", "Classifica um trecho documental na API externa TypeSafe Jev (pertinência ou fronteira) com cache SHA-256.", ClassificarTrechosJevInput),
            (self.recuperar_evidencias, "recuperar_evidencias", "Recupera evidências contextuais do índice FAISS derivado filtradas pelos pares da lista atual.", RecuperarEvidenciasInput),
            (self.consultar_sql_leitura, "consultar_sql_leitura", "Executa consulta Text-to-Query somente-leitura (SELECT) isolada por usuario_id no SQLite.", ConsultarSQLLeituraInput),
            (self.persistir_verificacao_validada, "persistir_verificacao_validada", "Escrita direta bloqueada; submeta candidatas à pipeline interna de verificação.", PersistirVerificacaoValidadaInput),
        ]
        def decorar(fn, nome, descricao, schema):
            @tool(nome, description=descricao, args_schema=schema)
            def executar(**kwargs):
                return fn(**kwargs)
            executar.handle_validation_error = lambda exc: (
                "ARGUMENTOS_INVALIDOS: corrija os campos " + ", ".join(sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]})) +
                " conforme o schema; nenhuma operacao foi executada.")
            executar.handle_tool_error = lambda exc: "FALHA_FERRAMENTA: operacao nao concluida."
            return executar
        return [decorar(*spec) for spec in especificacoes]

