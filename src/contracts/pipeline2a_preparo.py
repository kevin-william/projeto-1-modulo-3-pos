"""
Contratos da Pipeline 2A: Preparo Documental com Jev antes dos Embeddings.
Etapa 00 (t01, t02, t03).
"""

from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from src.contracts.enums import (
    DecisaoJevClasse,
    StatusPreparo,
    TipoBula
)


class BulaFonteMetadata(BaseModel):
    """Metadados de inventário de uma bula existente no acervo local."""
    id_registro: str = Field(..., description="ID numérico extraído do nome do arquivo")
    nome_arquivo: str = Field(..., description="Nome exato do arquivo no sistema de arquivos")
    nome_medicamento_inferido: str = Field(..., description="Nome derivado da convenção de nomenclatura")
    tipo_bula: TipoBula = Field(..., description="paciente, profissional ou outros")
    caracteres: int = Field(..., ge=0)
    bytes_tamanho: int = Field(..., ge=0)
    sha256_hash: str = Field(..., min_length=64, max_length=64)
    presente_no_faiss_legado: bool = Field(default=False)
    possui_secao_interacao: bool = Field(default=False)
    qualidade_valida: bool = Field(default=True)
    motivo_invalidez: Optional[str] = None


class SpanDocumental(BaseModel):
    """Trecho recortado do texto original da bula com offsets exatos e contexto."""
    span_id: str
    id_bula: str
    nome_arquivo: str
    offset_inicio: int = Field(..., ge=0)
    offset_fim: int = Field(..., ge=0)
    texto: str = Field(..., min_length=1)
    bloco_pai: Optional[str] = None
    titulo_secao: Optional[str] = None
    contexto_esquerda: Optional[str] = Field(None, description="Contexto expandido à esquerda para fronteiras")
    contexto_direita: Optional[str] = Field(None, description="Contexto expandido à direita para fronteiras")


class PerguntaJev(BaseModel):
    """Pergunta tipada enviada ao classificador Jev."""
    pergunta_id: str
    texto_pergunta: str
    tipo_pergunta: str = Field(default="pertinencia_interacao", description="pertinencia ou continuidade")


class ClassificacaoJevItem(BaseModel):
    """Decisão estruturada retornada pelo Jev para um determinado span/bloco."""
    span_id: str
    decisao: DecisaoJevClasse
    probabilidade: float = Field(..., ge=0.0, le=1.0)
    motivo: Optional[str] = None
    tokens_consumidos: int = Field(default=0, ge=0)
    modo_execucao: str = "desconhecido"
    recibo: Optional[dict] = None


class ClassificacaoJevRequest(BaseModel):
    """Contrato de domínio; o adaptador TypeSafe o converte em state/questions."""
    id_bula: str
    spans: List[SpanDocumental]
    perguntas: List[PerguntaJev]
    versao_politica_jev: str = Field(default="jev-v1.0")


class ClassificacaoJevResponse(BaseModel):
    """Retorno consolidado da classificação Jev."""
    id_bula: str
    classificacoes: List[ClassificacaoJevItem]
    versao_jev: str = Field(
        default="jev-1.14.0",
        description="ID nativo TypeSafe; o adaptador deve informar o modelo efetivamente retornado pela API",
    )
    total_tokens: int = Field(default=0, ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PreparoBulaRegistro(BaseModel):
    """Registro persistível de preparo de uma bula antes de gerar embeddings."""
    id_preparo: str
    id_bula: str
    nome_arquivo: str
    versao_segmentacao: str = Field(default="blocos-v1")
    versao_politica_jev: str = Field(default="jev-v1.0")
    spans_selecionados: List[SpanDocumental] = Field(default_factory=list)
    status: StatusPreparo = StatusPreparo.PENDENTE
    hash_manifesto_indice: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    detalhes_falha: Optional[str] = None
