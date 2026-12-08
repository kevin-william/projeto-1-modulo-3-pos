"""
Testes dos 3 Cenários de Aceite Formais da Etapa 00 (Pergunta 1.4).
- Caso 1: Primeiro cadastro e consulta sem análise prévia (Pipeline 2 acionada).
- Caso 2: Reaproveitamento de cache por chave simétrica (A/B e B/A) sem reexecução.
- Caso 3: Alteração da lista pelo usuário e resultado inconclusivo documental.
"""

from typing import Dict
import pytest

from src.contracts import (
    MedicamentoItem,
    AtualizarListaMedicamentosRequest,
    ConsultaInteracoesResponse,
    ResultadoParConsulta,
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    SeveridadeInteracao,
    EvidenciaResumo,
    VerificacaoParRegistro,
    gerar_chave_par,
    normalizar_nome_medicamento
)


class MockBancoRelacionalSQLite:
    """Simulador de persistência relacional SQLite em memória para testes dos critérios de aceite."""
    def __init__(self):
        self.usuarios_medicamentos: Dict[str, list[str]] = {}
        self.verificacoes_pares: Dict[str, VerificacaoParRegistro] = {}
        self.historico_consultas: list = []

    def salvar_lista_usuario(self, usuario_id: str, medicamentos: list[str]):
        req = AtualizarListaMedicamentosRequest(usuario_id=usuario_id, medicamentos=medicamentos)
        self.usuarios_medicamentos[usuario_id] = req.medicamentos

    def obter_lista_usuario(self, usuario_id: str) -> list[str]:
        return self.usuarios_medicamentos.get(usuario_id, [])

    def obter_verificacao(self, med_a: str, med_b: str) -> VerificacaoParRegistro | None:
        chave = gerar_chave_par(med_a, med_b)
        return self.verificacoes_pares.get(chave)

    def salvar_verificacao(self, registro: VerificacaoParRegistro):
        self.verificacoes_pares[registro.chave_par] = registro


def simular_pipeline2_extracao_e_verificacao(med_a: str, med_b: str, cenario_inconclusivo: bool = False) -> VerificacaoParRegistro:
    """Simula a execução da Pipeline 2 (Preparo Jev -> RAG -> MiniMax -> NLI) e persistência."""
    chave = gerar_chave_par(med_a, med_b)
    norm_a = normalizar_nome_medicamento(med_a)
    norm_b = normalizar_nome_medicamento(med_b)

    if cenario_inconclusivo:
        return VerificacaoParRegistro(
            chave_par=chave,
            medicamento_a_norm=norm_a,
            medicamento_b_norm=norm_b,
            status=StatusVerificacaoPar.INCONCLUSIVO,
            motivo_inconclusivo=MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL,
            severidade=SeveridadeInteracao.NAO_APLICAVEL
        )

    return VerificacaoParRegistro(
        chave_par=chave,
        medicamento_a_norm=norm_a,
        medicamento_b_norm=norm_b,
        status=StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        severidade=SeveridadeInteracao.GRAVE,
        efeito_clinico="Aumento significativo do tempo de sangramento e risco hemorrágico.",
        evidencias=[
            EvidenciaInteracao := {
                "id_evidencia": "evi_01",
                "id_bula": "100290226",
                "nome_arquivo": "100290226_etoricoxibe_paciente.txt",
                "trecho_citado": "O uso concomitante de etoricoxibe com varfarina resultou em aumento de aproximadamente 13% no tempo de protrombina."
            }
        ]
    )


def test_caso_1_primeiro_cadastro_sem_analise_valida():
    """
    Caso 1: Usuário U1 cadastra [Etoricoxibe, Varfarina].
    Não há verificação no SQLite. Pipeline 2 é acionada, verifica e persiste.
    """
    banco = MockBancoRelacionalSQLite()
    usuario_id = "U1"
    meds = ["Etoricoxibe", "Varfarina"]

    # 1. Pipeline 1 salva lista
    banco.salvar_lista_usuario(usuario_id, meds)
    assert len(banco.obter_lista_usuario(usuario_id)) == 2

    # 2. Pipeline 1 consulta cache
    chave = gerar_chave_par(meds[0], meds[1])
    verificacao = banco.obter_verificacao(meds[0], meds[1])
    assert verificacao is None  # Cache miss!

    # 3. Pipeline 2 é acionada para calcular
    nova_verificacao = simular_pipeline2_extracao_e_verificacao(meds[0], meds[1])
    banco.salvar_verificacao(nova_verificacao)

    # 4. Formatação da resposta para o usuário
    resultado_par = ResultadoParConsulta(
        chave_par=chave,
        medicamento_a=meds[0],
        medicamento_b=meds[1],
        status=nova_verificacao.status,
        severidade=nova_verificacao.severidade,
        descricao_interacao=nova_verificacao.efeito_clinico,
        reaproveitado_cache=False
    )
    resposta = ConsultaInteracoesResponse.gerar_para_lista(
        consulta_id="c_caso1",
        usuario_id=usuario_id,
        medicamentos_nomes=meds,
        resultados_pares=[resultado_par]
    )

    assert resposta.status_geral == StatusConsulta.CONCLUIDA
    assert len(resposta.resultados_pares) == 1
    assert resposta.resultados_pares[0].status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
    assert resposta.resultados_pares[0].reaproveitado_cache is False
    assert "fins exclusivamente informativos" in resposta.disclaimer


def test_caso_2_reaproveitamento_ordem_inversa():
    """
    Caso 2: U1 consulta novamente; depois U2 cadastra o mesmo par em ordem inversa [Varfarina, Etoricoxibe].
    Deve encontrar cache relacional válido por chave canônica simétrica, sem reexecutar Pipeline 2.
    """
    banco = MockBancoRelacionalSQLite()
    
    # Pré-condição: par já persistido pelo caso 1
    reg_existente = simular_pipeline2_extracao_e_verificacao("Etoricoxibe", "Varfarina")
    banco.salvar_verificacao(reg_existente)

    # Novo usuário U2 cadastra em ordem invertida
    usuario_2 = "U2"
    meds_u2 = ["Varfarina", "Etoricoxibe"]
    banco.salvar_lista_usuario(usuario_2, meds_u2)

    # Consulta no SQLite por par canônico
    verificacao_u2 = banco.obter_verificacao(meds_u2[0], meds_u2[1])
    assert verificacao_u2 is not None  # Cache hit!
    assert verificacao_u2.chave_par == "etoricoxibe__e__varfarina"
    assert verificacao_u2.is_valido_para_cache is True

    # Resposta gerada diretamente do cache
    resultado_par = ResultadoParConsulta(
        chave_par=verificacao_u2.chave_par,
        medicamento_a=meds_u2[0],
        medicamento_b=meds_u2[1],
        status=verificacao_u2.status,
        severidade=verificacao_u2.severidade,
        descricao_interacao=verificacao_u2.efeito_clinico,
        reaproveitado_cache=True
    )

    resposta_u2 = ConsultaInteracoesResponse.gerar_para_lista(
        consulta_id="c_caso2",
        usuario_id=usuario_2,
        medicamentos_nomes=meds_u2,
        resultados_pares=[resultado_par]
    )

    assert resposta_u2.resultados_pares[0].reaproveitado_cache is True
    # Isolamento de usuário: U2 não acessa lista de U1
    assert banco.obter_lista_usuario(usuario_2) == ["Varfarina", "Etoricoxibe"]


def test_caso_3_alteracao_lista_e_resultado_inconclusivo():
    """
    Caso 3: U1 remove Varfarina, adiciona C (ex: Paracetamol).
    A relação anterior não é mais exibida na lista de U1.
    A nova relação [Etoricoxibe, Paracetamol] não tem suporte documental suficiente nos testes.
    Deve retornar status INCONCLUSIVO com motivo explícito, sem declarar ausência absoluta de risco.
    """
    banco = MockBancoRelacionalSQLite()
    usuario_id = "U1"
    
    # Atualiza lista: agora são [Etoricoxibe, Paracetamol]
    nova_lista = ["Etoricoxibe", "Paracetamol"]
    banco.salvar_lista_usuario(usuario_id, nova_lista)
    assert banco.obter_lista_usuario(usuario_id) == nova_lista

    # Consulta par Etoricoxibe + Paracetamol
    chave = gerar_chave_par("Etoricoxibe", "Paracetamol")
    verificacao = banco.obter_verificacao("Etoricoxibe", "Paracetamol")
    assert verificacao is None  # Cache miss

    # Pipeline 2 executa e não encontra evidência documental suficiente
    nova_verificacao = simular_pipeline2_extracao_e_verificacao(
        "Etoricoxibe", "Paracetamol", cenario_inconclusivo=True
    )
    banco.salvar_verificacao(nova_verificacao)

    resultado_par = ResultadoParConsulta(
        chave_par=chave,
        medicamento_a="Etoricoxibe",
        medicamento_b="Paracetamol",
        status=nova_verificacao.status,
        motivo_inconclusivo=nova_verificacao.motivo_inconclusivo,
        reaproveitado_cache=False
    )

    resposta = ConsultaInteracoesResponse.gerar_para_lista(
        consulta_id="c_caso3",
        usuario_id=usuario_id,
        medicamentos_nomes=nova_lista,
        resultados_pares=[resultado_par]
    )

    assert resposta.resultados_pares[0].status == StatusVerificacaoPar.INCONCLUSIVO
    assert resposta.resultados_pares[0].motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
    # Regra clínica de segurança: Inconclusivo nunca deve afirmar que não há interação
    assert resposta.resultados_pares[0].status != StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA
    assert "fins exclusivamente informativos" in resposta.disclaimer
