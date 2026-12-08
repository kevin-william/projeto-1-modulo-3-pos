"""Testes da nova metodologia de apresentação de resultados de interações na TUI."""
import pytest
from textual.widgets import Input, Static

from src.demo import criar_endpoints_demo
from src.integracao.tui_textual import ControladorFormularioTextual
from src.persistencia.banco_sqlite import BancoSQLite
from src.tui.app import BulasApp


@pytest.fixture
def endpoints_demo(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(str(tmp_path / "tabela_teste.db")))
    endpoints.put_usuarios_medicamentos("usr_tabela", ["Etoricoxibe", "Carbonato de Lítio"])
    return endpoints


@pytest.mark.asyncio
async def test_tabela_resumida_aba_principal_e_dossie_central(endpoints_demo):
    """Valida a separação entre a tabela limpa na aba principal e o dossiê detalhado na central."""
    controle = ControladorFormularioTextual("usr_tabela", endpoints_demo)
    await controle.acao_consultar_interacoes_async()

    # 1. Verifica a tabela resumida da aba principal
    tabela_texto = controle.renderizar_tabela_resumida_interacoes()
    assert "Medicamento" in tabela_texto
    assert "Possíveis Interações na sua Lista" in tabela_texto
    assert "Etoricoxibe" in tabela_texto
    assert "Carbonato de Lítio" in tabela_texto
    assert "Interação documentada" in tabela_texto

    # Garante que não vazaram termos técnicos ou arquivos brutos na tabela principal
    assert ".txt" not in tabela_texto
    assert "NLI:" not in tabela_texto
    assert "Trecho Citado" not in tabela_texto

    # 2. Verifica o dossiê detalhado para a Central de Acompanhamento
    dossie = controle.renderizar_dossie_detalhado_central()
    assert "DOSSIÊ TÉCNICO E EVIDÊNCIAS DA CONSULTA" in dossie
    assert "Etoricoxibe + Carbonato de Lítio" in dossie
    assert "Status de Verificação:" in dossie
    assert "Severidade Clínica:" in dossie
    assert "Bula:" in dossie
    assert ".txt" in dossie
    assert "Validação NLI:" in dossie
    assert "Trecho Citado:" in dossie


@pytest.mark.asyncio
async def test_tui_atualiza_tabela_e_dossie_em_tempo_real(endpoints_demo):
    """Valida que a TUI exibe a tabela em #resultados e o dossiê em #dossie_detalhado_consulta."""
    app = BulasApp("usr_tabela", endpoints=endpoints_demo, modo_exibicao="dummy")

    async with app.run_test(size=(120, 45)) as pilot:
        # Executa consulta na aba principal
        await pilot.click("#consultar")
        await app.workers.wait_for_complete()
        await pilot.pause(0.3)

        # 1. Na aba principal, #resultados deve conter a tabela
        resultados_render = str(app.query_one("#resultados", Static).render())
        assert "Medicamento" in resultados_render
        assert "Possíveis Interações" in resultados_render
        assert "Interação documentada" in resultados_render
        assert ".txt" not in resultados_render

        # 2. Na Central de Acompanhamento, o dossiê detalhado deve estar completo
        await pilot.click("#--content-tab-tab_acompanhamento")
        await pilot.pause()

        dossie_render = str(app.query_one("#dossie_detalhado_consulta", Static).render())
        assert "DOSSIÊ TÉCNICO E EVIDÊNCIAS" in dossie_render
        assert "Validação NLI:" in dossie_render
        assert "Bula:" in dossie_render
