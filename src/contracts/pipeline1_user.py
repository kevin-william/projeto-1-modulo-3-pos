"""
Contratos da Pipeline 1: Cadastro de Medicamentos e Consulta de Interações do Usuário.
Etapa 00 (t00, t03).
"""

from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator

from src.contracts.enums import (
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    SeveridadeInteracao
)
from src.contracts.common import (
    DISCLAIMER_MEDICO_PADRAO,
    normalizar_nome_medicamento,
    gerar_chave_par,
    verificar_termo_emergencia,
    ALERTA_EMERGENCIA_PADRAO
)


class MedicamentoItem(BaseModel):
    """Representa um medicamento cadastrado na lista do usuário."""
    nome_informado: str = Field(..., min_length=2, max_length=150, description="Nome inserido no formulário")
    nome_normalizado: str = Field(..., description="Nome canônico normalizado")
    id_referencia: Optional[str] = Field(None, description="Identificador único ou código de registro, se resolvido")

    @classmethod
    def criar(cls, nome: str, id_referencia: Optional[str] = None) -> "MedicamentoItem":
        norm = normalizar_nome_medicamento(nome)
        if not norm or len(norm) < 2:
            raise ValueError(f"Nome de medicamento inválido ou muito curto: '{nome}'")
        return cls(nome_informado=nome.strip(), nome_normalizado=norm, id_referencia=id_referencia)


class AtualizarListaMedicamentosRequest(BaseModel):
    """Contrato PUT /usuarios/{usuario_id}/medicamentos."""
    usuario_id: str = Field(..., min_length=1, max_length=100)
    medicamentos: List[str] = Field(..., description="Lista de nomes de medicamentos informados pelo usuário")

    @field_validator("medicamentos")
    @classmethod
    def validar_medicamentos_unicos(cls, v: List[str]) -> List[str]:
        vistos = set()
        resultado = []
        for m in v:
            norm = normalizar_nome_medicamento(m)
            if norm and norm not in vistos:
                vistos.add(norm)
                resultado.append(m.strip())
        return resultado


class ListaMedicamentosResponse(BaseModel):
    """Contrato GET /usuarios/{usuario_id}/medicamentos."""
    usuario_id: str
    medicamentos: List[MedicamentoItem]
    total_itens: int
    data_atualizacao: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConsultaInteracoesRequest(BaseModel):
    """Contrato POST /usuarios/{usuario_id}/consultas-interacoes."""
    usuario_id: str
    observacoes_usuario: Optional[str] = Field(None, max_length=500)


class EvidenciaResumo(BaseModel):
    """Trecho de evidência textual extraído de uma bula."""
    id_bula: str
    nome_arquivo: str
    trecho_citado: str
    nli_classificacao: str
    confianca: float = Field(default=1.0, ge=0.0, le=1.0)


class ResultadoParConsulta(BaseModel):
    """Resultado da avaliação de interação entre um par específico da lista atual."""
    chave_par: str = Field(..., description="Chave canônica simétrica normalizada")
    medicamento_a: str
    medicamento_b: str
    status: StatusVerificacaoPar
    severidade: SeveridadeInteracao = SeveridadeInteracao.NAO_APLICAVEL
    descricao_interacao: Optional[str] = None
    motivo_inconclusivo: Optional[MotivoInconclusivo] = None
    evidencias: List[EvidenciaResumo] = Field(default_factory=list)
    reaproveitado_cache: bool = False
    versao_verificacao: str = Field(default="1.0.0")
    fontes_disponiveis: List[str] = Field(default_factory=list)
    medicamentos_sem_fonte: List[str] = Field(default_factory=list)


class ConsultaInteracoesResponse(BaseModel):
    """Resposta estruturada de consulta de interações para o formulário."""
    consulta_id: str
    usuario_id: str
    status_geral: StatusConsulta
    total_medicamentos: int
    medicamentos_avaliados: List[str]
    total_pares_analisados: int
    resultados_pares: List[ResultadoParConsulta]
    disclaimer: str = Field(default=DISCLAIMER_MEDICO_PADRAO)
    alerta_emergencia: Optional[str] = None
    processamento_id_pendente: Optional[str] = None
    data_consulta: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def gerar_para_lista(
        cls,
        consulta_id: str,
        usuario_id: str,
        medicamentos_nomes: List[str],
        resultados_pares: List[ResultadoParConsulta],
        processamento_id_pendente: Optional[str] = None,
        texto_adicional: Optional[str] = None
    ) -> "ConsultaInteracoesResponse":
        # Checar se há alerta de emergência no texto adicional ou nos nomes
        alerta = None
        if texto_adicional and verificar_termo_emergencia(texto_adicional):
            alerta = ALERTA_EMERGENCIA_PADRAO
            return cls(
                consulta_id=consulta_id,
                usuario_id=usuario_id,
                status_geral=StatusConsulta.RECUSA_SEGURANCA,
                total_medicamentos=len(medicamentos_nomes),
                medicamentos_avaliados=medicamentos_nomes,
                total_pares_analisados=0,
                resultados_pares=[],
                disclaimer=DISCLAIMER_MEDICO_PADRAO,
                alerta_emergencia=alerta
            )

        status_geral = (
            StatusConsulta.EM_PROCESSAMENTO
            if processamento_id_pendente
            else StatusConsulta.CONCLUIDA
        )

        return cls(
            consulta_id=consulta_id,
            usuario_id=usuario_id,
            status_geral=status_geral,
            total_medicamentos=len(medicamentos_nomes),
            medicamentos_avaliados=medicamentos_nomes,
            total_pares_analisados=len(resultados_pares),
            resultados_pares=resultados_pares,
            disclaimer=DISCLAIMER_MEDICO_PADRAO,
            processamento_id_pendente=processamento_id_pendente
        )
