"""
Testes unitários para os contratos Pydantic e regras de domínio da Etapa 00.
"""

import pytest
from pydantic import ValidationError

from src.contracts import (
    MedicamentoItem,
    AtualizarListaMedicamentosRequest,
    ConsultaInteracoesResponse,
    ResultadoParConsulta,
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    SeveridadeInteracao,
    DISCLAIMER_MEDICO_PADRAO,
    ALERTA_EMERGENCIA_PADRAO,
    normalizar_nome_medicamento,
    gerar_chave_par,
    verificar_termo_emergencia,
    SpanDocumental,
    ClassificacaoJevItem,
    DecisaoJevClasse,
    RelacaoExtraidaCandidata,
    VerificacaoParRegistro,
    ClassificacaoNLI
)


def test_normalizacao_medicamento():
    assert normalizar_nome_medicamento(" Ácido Acetilsalicílico 100mg ") == "acido acetilsalicilico 100mg"
    assert normalizar_nome_medicamento("CLORIDRATO DE FLUOXETINA!!") == "cloridrato de fluoxetina"
    assert normalizar_nome_medicamento("") == ""


def test_chave_par_simetrica():
    chave1 = gerar_chave_par("Etoricoxibe", "Varfarina")
    chave2 = gerar_chave_par("varfarina", "etoricoxibe")
    assert chave1 == chave2
    assert chave1 == "etoricoxibe__e__varfarina"


def test_chave_par_medicamento_identico_falha():
    with pytest.raises(ValueError, match="Não é permitido formar par com o mesmo medicamento"):
        gerar_chave_par("Aspirina", "aspirina")


def test_atualizar_lista_medicamentos_remove_duplicatas():
    req = AtualizarListaMedicamentosRequest(
        usuario_id="user_123",
        medicamentos=["Aspirina", "aspirina", "Ibuprofeno", "IBUPROFENO ", "Paracetamol"]
    )
    # Deve manter apenas as entradas únicas
    assert len(req.medicamentos) == 3
    assert req.medicamentos == ["Aspirina", "Ibuprofeno", "Paracetamol"]


def test_disclaimer_sempre_presente():
    res = ConsultaInteracoesResponse.gerar_para_lista(
        consulta_id="c_01",
        usuario_id="user_1",
        medicamentos_nomes=["Medicamento A", "Medicamento B"],
        resultados_pares=[]
    )
    assert res.disclaimer == DISCLAIMER_MEDICO_PADRAO
    assert "fins exclusivamente informativos" in res.disclaimer


def test_alerta_emergencia_recusa_imediata():
    res = ConsultaInteracoesResponse.gerar_para_lista(
        consulta_id="c_02",
        usuario_id="user_emergency",
        medicamentos_nomes=["Medicamento X"],
        resultados_pares=[],
        texto_adicional="Socorro, acho que tive uma superdosagem e intoxicação agora"
    )
    assert res.status_geral == StatusConsulta.RECUSA_SEGURANCA
    assert res.alerta_emergencia == ALERTA_EMERGENCIA_PADRAO
    assert "SAMU (192)" in res.alerta_emergencia


def test_contrato_span_documental():
    span = SpanDocumental(
        span_id="span_01",
        id_bula="100290226",
        nome_arquivo="100290226_etoricoxibe_paciente.txt",
        offset_inicio=1500,
        offset_fim=1950,
        texto="Não use este medicamento junto com ácido acetilsalicílico...",
        titulo_secao="6. INTERAÇÕES MEDICAMENTOSAS"
    )
    assert span.offset_fim > span.offset_inicio
    json_str = span.model_dump_json()
    assert "100290226" in json_str


def test_contrato_classificacao_jev():
    item = ClassificacaoJevItem(
        span_id="span_01",
        decisao=DecisaoJevClasse.RELEVANTE,
        probabilidade=0.98,
        motivo="Contém lista explícita de fármacos que interagem",
        tokens_consumidos=140
    )
    assert item.decisao == DecisaoJevClasse.RELEVANTE
    assert item.probabilidade == 0.98


def test_verificacao_par_cache_valido():
    reg = VerificacaoParRegistro(
        chave_par=gerar_chave_par("Etoricoxibe", "Varfarina"),
        medicamento_a_norm="etoricoxibe",
        medicamento_b_norm="varfarina",
        status=StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        severidade=SeveridadeInteracao.GRAVE,
        efeito_clinico="Aumento do tempo de protrombina (risco hemorrágico)"
    )
    assert reg.is_valido_para_cache is False
    from src.contracts.pipeline2b_analise import EvidenciaInteracao
    reg.evidencias = [EvidenciaInteracao(id_evidencia="fixture", id_bula="fixture",
        nome_arquivo="fixture.txt", trecho_citado="Exemplo sintético de evidência aprovada.")]
    assert reg.is_valido_para_cache is True
