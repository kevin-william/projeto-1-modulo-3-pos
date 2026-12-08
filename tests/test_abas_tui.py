"""Testes automatizados das abas da TUI, botões explicativos e acompanhamento humanizado."""
import pytest
from textual.widgets import Button, Input, ProgressBar, Static, TabbedContent, TabPane

from src.demo import criar_endpoints_demo
from src.persistencia.banco_sqlite import BancoSQLite
from src.tui.app import BulasApp


@pytest.mark.asyncio
async def test_existencia_abas_e_botoes_explicativos(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(str(tmp_path / "tui_abas.db")))
    app = BulasApp("usuario_teste", endpoints=endpoints, modo_exibicao="dummy")

    async with app.run_test(size=(120, 45)) as pilot:
        # 1. Verifica existência do TabbedContent e das abas
        tabbed = app.query_one(TabbedContent)
        assert tabbed is not None

        panes = app.query(TabPane)
        titulos = [p.id for p in panes]
        assert "tab_consulta" in titulos
        assert "tab_guiado" in titulos
        assert "tab_agente" in titulos
        assert "tab_acompanhamento" in titulos

        # 2. Clica na aba Fluxo Guiado
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()

        btn_guiado_para_que_serve = app.query_one("#guiado_para_que_serve", Button)
        btn_guiado_como_usar = app.query_one("#guiado_como_usar", Button)
        assert btn_guiado_para_que_serve is not None
        assert btn_guiado_como_usar is not None

        # Clica em "Para que serve" no Fluxo Guiado
        await pilot.click("#guiado_para_que_serve")
        await pilot.pause()
        ajuda_guiado_texto = str(app.query_one("#ajuda_guiado", Static).render())
        assert "PARA QUE SERVE O FLUXO GUIADO" in ajuda_guiado_texto
        assert "CoALA" in ajuda_guiado_texto

        # Clica em "Como usar" no Fluxo Guiado
        await pilot.click("#guiado_como_usar")
        await pilot.pause()
        ajuda_guiado_texto = str(app.query_one("#ajuda_guiado", Static).render())
        assert "COMO USAR O FLUXO GUIADO" in ajuda_guiado_texto
        assert "Troque o segundo por" in ajuda_guiado_texto

        # 3. Clica na aba Executar Agente
        await pilot.click("#--content-tab-tab_agente")
        await pilot.pause()

        btn_agente_para_que_serve = app.query_one("#agente_para_que_serve", Button)
        btn_agente_como_usar = app.query_one("#agente_como_usar", Button)
        assert btn_agente_para_que_serve is not None
        assert btn_agente_como_usar is not None

        # Clica em "Para que serve" no Executar Agente
        await pilot.click("#agente_para_que_serve")
        await pilot.pause()
        ajuda_agente_texto = str(app.query_one("#ajuda_agente", Static).render())
        assert "PARA QUE SERVE O EXECUTAR AGENTE" in ajuda_agente_texto
        assert "consultar_analises" in ajuda_agente_texto

        # Clica em "Como usar" no Executar Agente
        await pilot.click("#agente_como_usar")
        await pilot.pause()
        ajuda_agente_texto = str(app.query_one("#ajuda_agente", Static).render())
        assert "COMO USAR O EXECUTAR AGENTE" in ajuda_agente_texto
        assert "Consulte via SQL" in ajuda_agente_texto or "Consulte no banco SQL" in ajuda_agente_texto

        # 4. Clica na Central de Acompanhamento
        await pilot.click("#--content-tab-tab_acompanhamento")
        await pilot.pause()
        assert app.query_one("#timeline_acompanhamento", Static) is not None


@pytest.mark.asyncio
async def test_acompanhamento_progresso_e_output_humanizado(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(str(tmp_path / "tui_prog.db")))
    endpoints.put_usuarios_medicamentos("usr_prog", ["Etoricoxibe", "Carbonato de Lítio"])
    app = BulasApp("usr_prog", endpoints=endpoints, modo_exibicao="dummy")

    async with app.run_test(size=(120, 45)) as pilot:
        # Testa envio do Fluxo Guiado e acompanhamento de etapas
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()

        app.query_one("#guiado", Input).value = "Adicione Paracetamol"
        await pilot.click("#enviar")
        await app.workers.wait_for_complete()
        await pilot.pause(0.5)

        # Verifica que o progresso concluiu e a saída humanizada foi apresentada
        progresso_guiado = str(app.query_one("#progresso_guiado", Static).render())
        assert "concluído" in progresso_guiado.lower() or "sucesso" in progresso_guiado.lower()

        saida_guiado = str(app.query_one("#saida_guiado", Static).render())
        assert "Você solicitou" in saida_guiado
        assert "Resposta do Assistente" in saida_guiado

        # Testa execução do Agente e etapas humanizadas
        await pilot.click("#--content-tab-tab_agente")
        await pilot.pause()

        app.query_one("#agente", Input).value = "Consulte no SQL os medicamentos"
        await pilot.click("#executar_agente")
        await app.workers.wait_for_complete()
        await pilot.pause(0.5)

        progresso_agente = str(app.query_one("#progresso_agente", Static).render())
        assert "concluída" in progresso_agente.lower() or "sucesso" in progresso_agente.lower()

        passos_agente = str(app.query_one("#passos_agente", Static).render())
        assert len(passos_agente) > 0

        saida_agente = str(app.query_one("#saida_agente", Static).render())
        assert "Consulta solicitada" in saida_agente

        # Verifica que o histórico central registrou as atividades humanizadas
        await pilot.click("#--content-tab-tab_acompanhamento")
        await pilot.pause()
        timeline = str(app.query_one("#timeline_acompanhamento", Static).render())
        assert "FLUXO GUIADO" in timeline
        assert "EXECUTAR AGENTE" in timeline
