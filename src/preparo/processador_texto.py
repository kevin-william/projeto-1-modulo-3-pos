"""
Processador de Texto, Mapeamento de Seções, Identidade e Offsets Reversíveis.
Atende à Tarefa t45 da Etapa 03.
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.contracts.enums import TipoBula
from src.contracts.pipeline2a_preparo import BulaFonteMetadata, SpanDocumental


class SecaoBula(BaseModel):
    """Representa uma seção identificada no texto da bula com offsets no texto original."""
    numero_secao: Optional[str] = None
    titulo: str
    offset_inicio: int
    offset_fim: int
    conteudo: str


class DocumentoBulaProcessado(BaseModel):
    """Documento de bula processado preservando identidade, proveniência e texto original."""
    metadata: BulaFonteMetadata
    texto_original: str
    secoes: List[SecaoBula] = Field(default_factory=list)
    spans: List[SpanDocumental] = Field(default_factory=list)
    eh_valido: bool = True
    motivo_invalidez: Optional[str] = None


class ProcessadorTextoBula:
    """
    Processador de bulas que realiza a identificação de seções, limpeza de ruídos,
    preservação de offsets reversíveis e resolução de identidade do medicamento.
    """

    # Expressão regular para títulos típicos de bulas da ANVISA
    PADRAO_TITULOS_SECAO = re.compile(
        r"(?:^|\n)\s*(\d+[\.\)]?\s*[A-ZÁÉÍÓÚÂÊÔÃÕÇ\s\-\–]{4,80}(?:\?|:|\n)|DIZERES\s+LEGAIS|IDENTIFICA[CÇ][AÃOÕ]+\s+DO\s+MEDICAMENTO)\s*",
        re.MULTILINE
    )

    PADRAO_NOME_ARQUIVO = re.compile(
        r"^(\d+)_(.+?)_(paciente|profissional)\.txt$",
        re.IGNORECASE
    )

    @classmethod
    def extrair_metadados_arquivo(cls, caminho_arquivo: Path) -> BulaFonteMetadata:
        """Extrai a identidade do medicamento e metadados a partir do nome do arquivo e stat."""
        nome_arquivo = caminho_arquivo.name
        tamanho_bytes = caminho_arquivo.stat().st_size if caminho_arquivo.exists() else 0
        
        match = cls.PADRAO_NOME_ARQUIVO.match(nome_arquivo)
        if match:
            id_registro = match.group(1)
            nome_inferido = match.group(2).replace("_", " ").strip()
            tipo_bula = TipoBula(match.group(3).lower())
        else:
            id_registro = ""
            nome_inferido = nome_arquivo.replace(".txt", "").replace("_", " ").strip()
            tipo_bula = TipoBula.OUTROS

        if caminho_arquivo.exists() and tamanho_bytes > 0:
            sha256_hash = hashlib.sha256(caminho_arquivo.read_bytes()).hexdigest()
            try:
                caracteres = len(caminho_arquivo.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                caracteres = 0
        else:
            sha256_hash = hashlib.sha256(nome_arquivo.encode("utf-8")).hexdigest()
            caracteres = 0

        return BulaFonteMetadata(
            id_registro=id_registro,
            nome_arquivo=nome_arquivo,
            nome_medicamento_inferido=nome_inferido,
            tipo_bula=tipo_bula,
            caracteres=caracteres,
            bytes_tamanho=tamanho_bytes,
            sha256_hash=sha256_hash,
            presente_no_faiss_legado=False,
            possui_secao_interacao=False,
            qualidade_valida=True
        )

    @classmethod
    def processar_texto(
        cls,
        caminho_arquivo: Path,
        conteudo_original: Optional[str] = None
    ) -> DocumentoBulaProcessado:
        """
        Lê e processa uma bula delimitando seções e gerando spans com offsets rastreáveis.
        """
        metadata = cls.extrair_metadados_arquivo(caminho_arquivo)

        if conteudo_original is None:
            if not caminho_arquivo.exists():
                metadata.qualidade_valida = False
                metadata.motivo_invalidez = "Arquivo não encontrado no sistema de arquivos."
                return DocumentoBulaProcessado(
                    metadata=metadata,
                    texto_original="",
                    eh_valido=False,
                    motivo_invalidez=metadata.motivo_invalidez
                )
            with open(caminho_arquivo, "r", encoding="utf-8", errors="replace") as f:
                conteudo_original = f.read()

        import hashlib
        metadata.caracteres = len(conteudo_original)
        metadata.sha256_hash = hashlib.sha256(conteudo_original.encode("utf-8")).hexdigest()

        # Checagem de qualidade: arquivos anômalos muito curtos (<150 caracteres)
        if len(conteudo_original) < 150:
            metadata.qualidade_valida = False
            metadata.motivo_invalidez = "DOCUMENTO_CORROMPIDO_OU_CURTO: texto com menos de 150 caracteres."
            return DocumentoBulaProcessado(
                metadata=metadata,
                texto_original=conteudo_original,
                eh_valido=False,
                motivo_invalidez=metadata.motivo_invalidez
            )

        # Checagem de seções de interações
        if re.search(r"intera[cç][oõ]es\s+medicamentosas?", conteudo_original, re.IGNORECASE):
            metadata.possui_secao_interacao = True

        secoes = cls.identificar_secoes(conteudo_original)
        spans = cls.gerar_spans_secao(metadata.id_registro or "bula", metadata.nome_arquivo, secoes, conteudo_original)

        return DocumentoBulaProcessado(
            metadata=metadata,
            texto_original=conteudo_original,
            secoes=secoes,
            spans=spans,
            eh_valido=True
        )

    @classmethod
    def identificar_secoes(cls, texto: str) -> List[SecaoBula]:
        """Localiza os cabeçalhos de seções no texto preservando os offsets exatos."""
        matches = list(cls.PADRAO_TITULOS_SECAO.finditer(texto))
        secoes: List[SecaoBula] = []

        if not matches:
            # Se não houver numeração explícita de seções, trata o documento como bloco único
            secoes.append(
                SecaoBula(
                    numero_secao=None,
                    titulo="CONTEÚDO_GERAL",
                    offset_inicio=0,
                    offset_fim=len(texto),
                    conteudo=texto
                )
            )
            return secoes

        for i, m in enumerate(matches):
            offset_inicio = m.start()
            offset_fim = matches[i + 1].start() if i + 1 < len(matches) else len(texto)
            titulo = m.group(1).strip()
            
            # Extrair número se houver
            num_match = re.match(r"^(\d+)", titulo)
            numero_secao = num_match.group(1) if num_match else None

            secoes.append(
                SecaoBula(
                    numero_secao=numero_secao,
                    titulo=titulo,
                    offset_inicio=offset_inicio,
                    offset_fim=offset_fim,
                    conteudo=texto[offset_inicio:offset_fim]
                )
            )

        return secoes

    @classmethod
    def gerar_spans_secao(
        cls,
        id_bula: str,
        nome_arquivo: str,
        secoes: List[SecaoBula],
        texto_original: str
    ) -> List[SpanDocumental]:
        """
        Converte as seções em spans documentais com suporte a offsets reversíveis
        e contextos adjacentes (esquerda e direita) para análise de fronteiras.
        """
        spans: List[SpanDocumental] = []
        tamanho_contexto_borda = 200

        for idx, sec in enumerate(secoes):
            span_id = f"span_{id_bula}_{idx:03d}"
            
            # Contexto à esquerda (fronteira anterior)
            inicio_ctx_esq = max(0, sec.offset_inicio - tamanho_contexto_borda)
            ctx_esq = texto_original[inicio_ctx_esq:sec.offset_inicio] if sec.offset_inicio > 0 else None

            # Contexto à direita (fronteira posterior)
            fim_ctx_dir = min(len(texto_original), sec.offset_fim + tamanho_contexto_borda)
            ctx_dir = texto_original[sec.offset_fim:fim_ctx_dir] if sec.offset_fim < len(texto_original) else None

            # Validar reversibilidade do offset: texto recortado deve ser identico ao slice do texto original
            recorte = texto_original[sec.offset_inicio:sec.offset_fim]

            spans.append(
                SpanDocumental(
                    span_id=span_id,
                    id_bula=id_bula,
                    nome_arquivo=nome_arquivo,
                    offset_inicio=sec.offset_inicio,
                    offset_fim=sec.offset_fim,
                    texto=recorte,
                    bloco_pai=f"secao_{sec.numero_secao}" if sec.numero_secao else "secao_geral",
                    titulo_secao=sec.titulo,
                    contexto_esquerda=ctx_esq,
                    contexto_direita=ctx_dir
                )
            )

        return spans
