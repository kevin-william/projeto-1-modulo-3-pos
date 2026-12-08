"""Testes de mudança de cor das fontes de acordo com o nível de interação."""
import pytest
from textual.widgets import Static

from src.contracts.common import gerar_chave_par
from src.contracts.enums import SeveridadeInteracao, StatusConsulta, StatusVerificacaoPar
from src.contracts.pipeline1_user import ConsultaInteracoesResponse, ResultadoParConsulta
from src.demo import criar_endpoints_demo
from src.integracao.tui_textual import ControladorFormularioTextual
from src.persistencia.banco_sqlite import BancoSQLite
from src.tui.app import BulasApp


def criar_controle_com_dados(severidade: SeveridadeInteracao, status: StatusVerificacaoPar = StatusVerificacaoPar.INTERACAO_CONFIRMADA):
    banco = BancoSQLite(":memory:")
    endpoints = criar_endpoints_demo(banco)
    controle = ControladorFormularioTextual(usuario_id="usr_cores", endpoints=endpoints)
    par = ResultadoParConsulta(
        chave_par=gerar_chave_par("MedicamentoA", "MedicamentoB"),
        medicamento_a="MedicamentoA",
        medicamento_b="MedicamentoB",
        medicamento_a_norm="medicamentoa",
        medicamento_b_norm="medicamentob",
        status=status,
        severidade=severidade,
        descricao_interacao="Alteração observada na combinação clínica",
        evidencias=[]
    )
    controle.ultima_consulta = ConsultaInteracoesResponse(
        consulta_id="c_teste_cores",
        usuario_id="usr_cores",
        status_geral=StatusConsulta.CONCLUIDA,
        total_medicamentos=2,
        medicamentos_avaliados=["MedicamentoA", "MedicamentoB"],
        total_pares_analisados=1,
        resultados_pares=[par],
        disclaimer="Aviso de teste"
    )
    return controle


def test_cor_vermelho_para_interacao_grave():
    """Interações graves devem usar a cor vermelha (bold red)."""
    controle = criar_controle_com_dados(SeveridadeInteracao.GRAVE)
    tabela = controle.renderizar_tabela_resumida_interacoes()
    assert "[bold red]" in tabela
    assert "• Interação documentada com MedicamentoB (grave)" in tabela
    assert "[/bold red]" in tabela

    dossie = controle.renderizar_dossie_detalhado_central()
    assert "[bold red]GRAVE (Interação Grave)[/bold red]" in dossie


def test_cor_azul_para_baixa_interacao():
    """Baixas interações (LEVE) devem usar a cor azul (bold blue)."""
    controle = criar_controle_com_dados(SeveridadeInteracao.LEVE)
    tabela = controle.renderizar_tabela_resumida_interacoes()
    assert "[bold blue]" in tabela
    assert "• Interação documentada com MedicamentoB (leve)" in tabela
    assert "[/bold blue]" in tabela

    dossie = controle.renderizar_dossie_detalhado_central()
    assert "[bold blue]LEVE (Baixa Interação)[/bold blue]" in dossie


def test_cor_azul_para_relato_sem_relevancia_clinica():
    """Relatos sem relevância clínica representam baixa interação e usam azul."""
    controle = criar_controle_com_dados(SeveridadeInteracao.NAO_APLICAVEL, status=StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA)
    tabela = controle.renderizar_tabela_resumida_interacoes()
    assert "[bold blue]" in tabela
    assert "• Relato sem relevância clínica com MedicamentoB" in tabela


def test_cor_amarela_para_interacao_moderada():
    """Interações moderadas devem usar amarelo (bold yellow)."""
    controle = criar_controle_com_dados(SeveridadeInteracao.MODERADA)
    tabela = controle.renderizar_tabela_resumida_interacoes()
    assert "[bold yellow]" in tabela
    assert "• Interação documentada com MedicamentoB (moderada)" in tabela


def test_tui_renderiza_spans_coloridos():
    """O widget #resultados com markup=True aplica os spans de cor Textual/Rich."""
    app = BulasApp("usr_cores")
    app.controle = criar_controle_com_dados(SeveridadeInteracao.GRAVE)
    tabela_markup = app.controle.renderizar_tabela_resumida_interacoes()

    widget = Static(tabela_markup, id="resultados", markup=True)
    renderizado = widget.render()
    
    # O objeto Text deve conter spans com 'bold red'
    spans_estilos = [span.style for span in renderizado.spans]
    assert "bold red" in spans_estilos
