"""
Contratos da Pipeline 2B: Extração de Candidatos, Verificação NLI e Cache Relacional de Interações.
Etapa 00 (t01, t03).
"""

from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field

from src.contracts.enums import (
    StatusVerificacaoPar,
    MotivoInconclusivo,
    ClassificacaoNLI,
    SeveridadeInteracao
)
from src.contracts.pipeline2a_preparo import SpanDocumental
from src.config import versao_analise


class RelacaoExtraidaCandidata(BaseModel):
    """
    Relação preliminar extraída pelo modelo gerador (MiniMax) via Prompt/Parser JSON.
    Representa uma hipótese documental antes da validação NLI e consistência factual.
    """
    id_candidato: str
    medicamento_principal: str = Field(..., description="Medicamento foco da bula em análise")
    medicamento_interagente: str = Field(..., description="Outro medicamento ou substância citada")
    mencao_literal: str = Field(..., description="Trecho exato da frase na bula")
    efeito_clinico: str = Field(..., description="Aumento de toxicidade, redução de eficácia, etc.")
    severidade_preliminar: SeveridadeInteracao = SeveridadeInteracao.DESCONHECIDA
    span_origem_id: str
    status_validacao: str = Field(
        default="CANDIDATA",
        description="Marca explicitamente a relação como CANDIDATA até a verificação NLI (Etapa 08)."
    )


RelacaoInteracaoCandidata = RelacaoExtraidaCandidata


class VerificacaoNLIItem(BaseModel):
    """Resultado da checagem NLI entre a evidência documental (premissa) e a relação extraída (hipótese)."""
    id_candidato: str
    premissa_texto: str
    hipotese_texto: str
    classificacao: ClassificacaoNLI
    score_confianca: float = Field(..., ge=0.0, le=1.0)
    justificativa_coerencia: Optional[str] = None


class EvidenciaInteracao(BaseModel):
    """Evidência documental auditada que fundamenta uma verificação."""
    id_evidencia: str
    id_bula: str
    nome_arquivo: str
    trecho_citado: str
    sha256_fonte: Optional[str] = None
    span_origem: Optional[SpanDocumental] = None
    nli_resultado: ClassificacaoNLI = ClassificacaoNLI.SUSTENTADA
    score_confianca: float = Field(default=1.0, ge=0.0, le=1.0)


class VerificacaoParRegistro(BaseModel):
    """
    Registro definitivo persistido no SQLite para um par canônico de medicamentos.
    Constitui a unidade principal de reaproveitamento de cache relacional.
    """
    chave_par: str = Field(..., description="Chave canônica gerada por gerar_chave_par(A, B)")
    medicamento_a_norm: str
    medicamento_b_norm: str
    status: StatusVerificacaoPar
    severidade: SeveridadeInteracao = SeveridadeInteracao.NAO_APLICAVEL
    efeito_clinico: Optional[str] = None
    motivo_inconclusivo: Optional[MotivoInconclusivo] = None
    evidencias: List[EvidenciaInteracao] = Field(default_factory=list)
    versao_pipeline: str = Field(default_factory=versao_analise)
    versao_prompt: str = Field(default="prompt-extracao-v1")
    versao_regras_nli: str = Field(default="nli-coerencia-v1")
    timestamp_verificacao: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_valido_para_cache(self) -> bool:
        """Indica se a verificação é conclusiva e pode ser reutilizada sem nova inferência."""
        if self.status in (StatusVerificacaoPar.INTERACAO_CONFIRMADA, StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA):
            return bool(self.evidencias) and all(
                e.nli_resultado == ClassificacaoNLI.SUSTENTADA and bool(e.trecho_citado.strip())
                for e in self.evidencias
            )
        return self.status in [
            StatusVerificacaoPar.INTERACAO_CONFIRMADA,
            StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA,
            StatusVerificacaoPar.INCONCLUSIVO
        ]


class ProcessamentoLoteStatus(BaseModel):
    """Controle de processamento em lote ou sob demanda para acompanhamento de tarefas."""
    processamento_id: str
    etapa: str = Field(default="preparo_ou_analise")
    total_itens: int = Field(..., ge=0)
    itens_concluidos: int = Field(default=0, ge=0)
    itens_com_falha: int = Field(default=0, ge=0)
    status: str = Field(default="EM_EXECUCAO")  # EM_EXECUCAO, FINALIZADO, FALHA
    mensagem: Optional[str] = None
    data_inicio: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data_fim: Optional[datetime] = None
