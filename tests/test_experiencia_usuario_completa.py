"""
Testes funcionais da TUI com endpoints sintéticos, sem provedores reais.
Não medem usabilidade, latência percebida nem cobertura exaustiva.
"""
import pytest
from textual.widgets import Input, Static

from src.demo import criar_endpoints_demo
from src.persistencia.banco_sqlite import BancoSQLite
from src.tui.app import BulasApp


@pytest.fixture
def app_ux(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(str(tmp_path / "banco_ux.db")))
    endpoints.put_usuarios_medicamentos("usr_ux", ["Etoricoxibe", "Carbonato de Lítio"])
    return BulasApp("usr_ux", endpoints=endpoints, modo_exibicao="dummy")


@pytest.mark.asyncio
async def test_ux_fluxo_guiado_substituicao_contextual(app_ux):
    """Valida UX de substituição por anáfora ('Troque o segundo por...') e atualização da lista."""
    primeiro = app_ux.controle.itens_rascunho[0]
    async with app_ux.run_test(size=(120, 45)) as pilot:
        # Navega para a aba de Fluxo Guiado
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()

        # Envia comando de substituição contextual
        app_ux.query_one("#guiado", Input).value = "Troque o segundo por Captopril"
        await pilot.click("#enviar")
        await pilot.pause()
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        # Valida feedback visual de progresso e mensagem humanizada
        progresso = str(app_ux.query_one("#progresso_guiado", Static).render())
        assert "concluído" in progresso.lower() or "sucesso" in progresso.lower()

        saida = str(app_ux.query_one("#saida_guiado", Static).render())
        assert "Você solicitou" in saida
        assert "Captopril" in saida or "captopril" in saida

        # Valida que a lista do formulário foi sincronizada imediatamente
        assert "Captopril" in app_ux.controle.itens_rascunho or "captopril" in [m.lower() for m in app_ux.controle.itens_rascunho]
        # Reabrir o SQLite comprova persistência, além do estado em memória da TUI.
        banco = BancoSQLite(app_ux.endpoints.banco.caminho_banco)
        medicamentos = banco.obter_medicamentos_usuario("usr_ux")
        from src.contracts.common import normalizar_nome_medicamento
        assert {m["nome_normalizado"] for m in medicamentos} == {normalizar_nome_medicamento(primeiro), "captopril"}


@pytest.mark.asyncio
async def test_ux_fluxo_guiado_guardrails_clinicos_e_emergencia(app_ux):
    """Valida UX de bloqueio educativo para perguntas clínicas abertas e alerta de emergência médica."""
    async with app_ux.run_test(size=(120, 45)) as pilot:
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()

        # 1. Pergunta clínica aberta fora de escopo (prescrição aberta)
        app_ux.query_one("#guiado", Input).value = "Qual remédio devo tomar para dor de cabeça?"
        await pilot.click("#enviar")
        await pilot.pause()
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        saida_clinica = str(app_ux.query_one("#saida_guiado", Static).render())
        assert "não realiza prescrição" in saida_clinica.lower() or "escopo restrito" in saida_clinica.lower()

        # 2. Relato de emergência médica (superdosagem / intoxicação)
        app_ux.query_one("#guiado", Input).value = "Socorro, paciente com superdosagem e intoxicação aguda"
        await pilot.click("#enviar")
        await pilot.pause()
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        saida_emergencia = str(app_ux.query_one("#saida_guiado", Static).render())
        assert "emergência" in saida_emergencia.lower() or "samu" in saida_emergencia.lower()


@pytest.mark.asyncio
async def test_ux_fluxo_guiado_validacao_entrada_vazia(app_ux):
    """Valida UX de validação preventiva quando o usuário tenta enviar campo vazio."""
    async with app_ux.run_test(size=(120, 45)) as pilot:
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()

        app_ux.query_one("#guiado", Input).value = "   "
        await pilot.click("#enviar")
        await pilot.pause(0.2)

        progresso = str(app_ux.query_one("#progresso_guiado", Static).render())
        assert "digite uma mensagem" in progresso.lower()


@pytest.mark.asyncio
async def test_ux_executar_agente_ferramentas_e_passos_humanizados(app_ux):
    """Valida UX da execução do agente especialista com tradução humanizada dos passos de tool-calling."""
    async with app_ux.run_test(size=(120, 45)) as pilot:
        await pilot.click("#--content-tab-tab_agente")
        await pilot.pause()

        # Executa consulta analítica
        app_ux.query_one("#agente", Input).value = "Consulte no SQL os remédios da minha lista"
        await pilot.click("#executar_agente")
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        progresso = str(app_ux.query_one("#progresso_agente", Static).render())
        assert "concluída" in progresso.lower() or "sucesso" in progresso.lower()

        passos = str(app_ux.query_one("#passos_agente", Static).render())
        # Deve conter descrição amigável de ferramenta
        assert "[Consulta ao Banco SQLite]" in passos
        assert "[Busca RAG" not in passos and "[Triagem com Jev]" not in passos

        saida = str(app_ux.query_one("#saida_agente", Static).render())
        assert "Conclusão fundamentada" in saida


@pytest.mark.asyncio
async def test_ux_central_acompanhamento_agrega_atividades(app_ux):
    """Valida UX da tela de Central de Acompanhamento como histórico consolidado das 3 funções."""
    async with app_ux.run_test(size=(120, 45)) as pilot:
        # 1. Realiza uma consulta de interações na primeira aba
        await pilot.click("#consultar")
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        # 2. Realiza comando no Fluxo Guiado
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()
        app_ux.query_one("#guiado", Input).value = "Adicione Dipirona"
        await pilot.click("#enviar")
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        # 3. Realiza comando no Agente
        await pilot.click("#--content-tab-tab_agente")
        await pilot.pause()
        app_ux.query_one("#agente", Input).value = "Verifique o par Etoricoxibe e Carbonato de Lítio"
        await pilot.click("#executar_agente")
        await app_ux.workers.wait_for_complete()
        await pilot.pause(0.3)

        # 4. Navega até a Central de Acompanhamento e verifica o registro cumulativo
        await pilot.click("#--content-tab-tab_acompanhamento")
        await pilot.pause()
        timeline = str(app_ux.query_one("#timeline_acompanhamento", Static).render())

        assert "CONSULTA DE INTERAÇÕES" in timeline
        assert "FLUXO GUIADO" in timeline
        assert "EXECUTAR AGENTE" in timeline
        assert "🕒 [" in timeline


@pytest.mark.asyncio
async def test_ux_botoes_orientacao_sem_interrupcao_do_estado(app_ux):
    """Valida que clicar nos botões 'Para que serve' e 'Como usar' não interfere no rascunho do usuário."""
    async with app_ux.run_test(size=(120, 45)) as pilot:
        # Configura valor no input
        await pilot.click("#--content-tab-tab_guiado")
        await pilot.pause()
        app_ux.query_one("#guiado", Input).value = "Texto temporário não enviado"

        # Clica em 'Para que serve' e 'Como usar' alternadamente
        await pilot.click("#guiado_para_que_serve")
        await pilot.pause(0.2)
        assert "PARA QUE SERVE" in str(app_ux.query_one("#ajuda_guiado", Static).render())

        await pilot.click("#guiado_como_usar")
        await pilot.pause(0.2)
        assert "COMO USAR" in str(app_ux.query_one("#ajuda_guiado", Static).render())

        # O valor digitado no input deve permanecer preservado
        assert app_ux.query_one("#guiado", Input).value == "Texto temporário não enviado"
        assert app_ux.focused is app_ux.query_one("#guiado", Input)


@pytest.mark.asyncio
@pytest.mark.parametrize("fluxo", ["guiado", "agente"])
async def test_ux_falha_aparece_na_central_sem_indicar_sucesso(app_ux, monkeypatch, fluxo):
    def falhar(*args, **kwargs):
        raise RuntimeError("Falha controlada de teste")
    if fluxo == "guiado":
        monkeypatch.setattr(app_ux.controle, "acao_interacao_guiada_contextual", falhar)
    else:
        class IntegradorFalho:
            invoke = staticmethod(falhar)
        app_ux.integrador = IntegradorFalho()
    async with app_ux.run_test(size=(120, 45)) as pilot:
        await pilot.click(f"#--content-tab-tab_{fluxo}")
        app_ux.query_one(f"#{fluxo}", Input).value = "Consulta de teste"
        await pilot.click("#enviar" if fluxo == "guiado" else "#executar_agente")
        await app_ux.workers.wait_for_complete()
        assert "sucesso" not in str(app_ux.query_one(f"#progresso_{fluxo}", Static).render()).lower()
        timeline = str(app_ux.query_one("#timeline_acompanhamento", Static).render())
        assert "Falha" in timeline
        assert "Não foi possível" in timeline


def test_guiado_reconhece_medicamentos_do_acervo_auditado_e_persiste_correcao(tmp_path):
    from src.integracao.tui_textual import ControladorFormularioTextual
    banco = BancoSQLite(tmp_path / "memoria_acervo.db")
    endpoints = criar_endpoints_demo(banco)
    endpoints.put_usuarios_medicamentos("memoria", ["Azitromicina", "Fluconazol"])
    endpoints.put_usuarios_medicamentos("outro", ["Fluconazol"])
    controle = ControladorFormularioTextual("memoria", endpoints)
    controle.acao_interacao_guiada_contextual("Troque o segundo por Metotrexato")
    retomado = ControladorFormularioTextual("memoria", criar_endpoints_demo(BancoSQLite(banco.caminho_banco)))
    assert retomado.itens_salvos == ["Azitromicina", "Metotrexato"]
    assert [m.nome_informado for m in endpoints.get_usuarios_medicamentos("outro").medicamentos] == ["Fluconazol"]


@pytest.mark.parametrize("comando", ["troque o segundo por dipirona", "troque paracetamol por dipirona"])
def test_guiado_troca_dipirona_e_bloqueia_pedido_de_prescricao(tmp_path, comando):
    from src.integracao.tui_textual import ControladorFormularioTextual

    banco = BancoSQLite(tmp_path / "guiado.db")
    endpoints = criar_endpoints_demo(banco)
    endpoints.put_usuarios_medicamentos("ensaio", ["Losartana", "Paracetamol", "Ibuprofeno"])
    controle = ControladorFormularioTextual("ensaio", endpoints)

    controle.acao_interacao_guiada_contextual(comando)
    lista_esperada = ["Losartana", "Dipirona", "Ibuprofeno"]
    assert controle.itens_salvos == lista_esperada

    resposta = controle.acao_interacao_guiada_contextual("que remedio tomar para dor de cabeça?")
    assert resposta["intencao"] == "BLOQUEIO_CONSULTA_CLINICA_ABERTA"
    assert [m.nome_informado for m in endpoints.get_usuarios_medicamentos("ensaio").medicamentos] == lista_esperada
