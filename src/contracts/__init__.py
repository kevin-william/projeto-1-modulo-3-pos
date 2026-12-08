"""
Módulo de Contratos e Modelos de Domínio - Projeto Bulas em Contexto.
Etapa 00 (t00, t01, t02, t03).
"""

from src.contracts.enums import (
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    DecisaoJevClasse,
    StatusPreparo,
    ClassificacaoNLI,
    SeveridadeInteracao,
    TipoBula
)
from src.contracts.common import (
    DISCLAIMER_MEDICO_PADRAO,
    ALERTA_EMERGENCIA_PADRAO,
    normalizar_nome_medicamento,
    gerar_chave_par,
    verificar_termo_emergencia
)
from src.contracts.pipeline1_user import (
    MedicamentoItem,
    AtualizarListaMedicamentosRequest,
    ListaMedicamentosResponse,
    ConsultaInteracoesRequest,
    ConsultaInteracoesResponse,
    ResultadoParConsulta,
    EvidenciaResumo
)
from src.contracts.pipeline2a_preparo import (
    BulaFonteMetadata,
    SpanDocumental,
    PerguntaJev,
    ClassificacaoJevItem,
    ClassificacaoJevRequest,
    ClassificacaoJevResponse,
    PreparoBulaRegistro
)
from src.contracts.pipeline2b_analise import (
    RelacaoExtraidaCandidata,
    VerificacaoNLIItem,
    EvidenciaInteracao,
    VerificacaoParRegistro,
    ProcessamentoLoteStatus
)

__all__ = [
    "StatusConsulta",
    "StatusVerificacaoPar",
    "MotivoInconclusivo",
    "DecisaoJevClasse",
    "StatusPreparo",
    "ClassificacaoNLI",
    "SeveridadeInteracao",
    "TipoBula",
    "DISCLAIMER_MEDICO_PADRAO",
    "ALERTA_EMERGENCIA_PADRAO",
    "normalizar_nome_medicamento",
    "gerar_chave_par",
    "verificar_termo_emergencia",
    "MedicamentoItem",
    "AtualizarListaMedicamentosRequest",
    "ListaMedicamentosResponse",
    "ConsultaInteracoesRequest",
    "ConsultaInteracoesResponse",
    "ResultadoParConsulta",
    "EvidenciaResumo",
    "BulaFonteMetadata",
    "SpanDocumental",
    "PerguntaJev",
    "ClassificacaoJevItem",
    "ClassificacaoJevRequest",
    "ClassificacaoJevResponse",
    "PreparoBulaRegistro",
    "RelacaoExtraidaCandidata",
    "VerificacaoNLIItem",
    "EvidenciaInteracao",
    "VerificacaoParRegistro",
    "ProcessamentoLoteStatus"
]
