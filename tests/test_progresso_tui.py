import asyncio
import threading

import pytest
from textual.widgets import Button, ProgressBar, Static

from src.demo import criar_endpoints_demo
from src.integracao.tui_textual import ControladorFormularioTextual
from src.persistencia.banco_sqlite import BancoSQLite
from src.tui.app import BulasApp


def preparar(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(tmp_path / 'consulta.db'))
    endpoints.put_usuarios_medicamentos('progresso', ['Etoricoxibe', 'Carbonato de Lítio'])
    return endpoints


@pytest.mark.asyncio
async def test_eventos_reais_da_consulta_e_cache_sem_repetir_analise(tmp_path, monkeypatch):
    endpoints = preparar(tmp_path)
    controle = ControladorFormularioTextual('progresso', endpoints)
    eventos = []
    await controle.acao_consultar_interacoes_async(ao_progresso=eventos.append)
    assert [e.etapa for e in eventos if e.estado == 'concluida'][:2] == ['lista', 'cache']
    assert any('sustentação da evidência' in e.detalhe for e in eventos)
    assert controle.etapas_consulta['analise'].concluidos == 1
    assert controle.etapas_consulta['resultados'].estado == 'concluida'

    def proibido(*a, **kw):
        raise AssertionError('Não deve repetir inferência em cache')
    monkeypatch.setattr(endpoints, '_executar_analise_e_verificacao_par_unico', proibido)
    eventos.clear()
    await controle.acao_consultar_interacoes_async(ao_progresso=eventos.append)
    assert controle.ultima_consulta.resultados_pares[0].reaproveitado_cache
    assert controle.etapas_consulta['analise'].estado == 'dispensada'
    assert controle.etapas_consulta['cache'].concluidos == 1
    assert not any('sustentação da evidência' in e.detalhe for e in eventos)


@pytest.mark.asyncio
@pytest.mark.parametrize('cancelar', [False, True])
async def test_tela_exibe_progresso_antes_do_fim_e_cancelamento_cooperativo(tmp_path, monkeypatch, cancelar):
    endpoints = preparar(tmp_path)
    if cancelar:
        endpoints.put_usuarios_medicamentos('progresso', ['Etoricoxibe', 'Carbonato de Lítio', 'Captopril'])
    iniciou, liberar = threading.Event(), threading.Event()
    original = endpoints._executar_analise_e_verificacao_par_unico

    def demorar(*args, **kwargs):
        iniciou.set()
        if not liberar.wait(10):
            raise TimeoutError('Teste não liberou processamento')
        return original(*args, **kwargs)

    monkeypatch.setattr(endpoints, '_executar_analise_e_verificacao_par_unico', demorar)
    app = BulasApp('progresso', endpoints=endpoints, modo_exibicao='dummy')
    async with app.run_test(size=(120, 45)) as pilot:
        try:
            await pilot.click('#consultar')
            for _ in range(200):
                if iniciou.is_set():
                    break
                await asyncio.sleep(.01)
            assert iniciou.is_set()
            await pilot.pause()
            assert app.controle.worker_em_execucao
            assert app.query_one('#acompanhamento').display
            assert 'Em andamento' in str(app.query_one('#etapas', Static).render())
            assert 'Par 1/' in str(app.query_one('#detalhe_progresso', Static).render())
            assert app.query_one('#progresso_consulta', ProgressBar).progress == 0
            assert app.query_one('#consultar', Button).disabled
            assert app.query_one('#salvar', Button).disabled
            if cancelar:
                await pilot.click('#cancelar')
                assert 'aguardando' in app.controle.status_barra_execucao
        finally:
            liberar.set()
        await app.workers.wait_for_complete()
        assert not app.query_one('#consultar', Button).disabled
        assert app.query_one('#cancelar', Button).disabled
        if cancelar:
            assert app.controle.progresso_atual.estado == 'cancelada'
            assert app.controle.progresso_atual.concluidos < app.controle.progresso_atual.total
            assert len(app.controle.ultima_consulta.resultados_pares) == 1
        else:
            assert app.controle.progresso_atual.estado == 'concluida'
            assert 'Interação documentada' in str(app.query_one('#resultados', Static).render())


@pytest.mark.asyncio
async def test_falha_visivel_sem_conclusao_falsa_e_lista_curta_dispensa_etapas(tmp_path, monkeypatch):
    endpoints = preparar(tmp_path)
    controle = ControladorFormularioTextual('progresso', endpoints)
    original = endpoints.post_usuarios_consultas_interacoes

    def falhar(*args, **kwargs):
        raise RuntimeError('Falha simulada')

    monkeypatch.setattr(endpoints, 'post_usuarios_consultas_interacoes', falhar)
    with pytest.raises(RuntimeError):
        await controle.acao_consultar_interacoes_async()
    assert controle.progresso_atual.estado == 'erro'
    assert controle.progresso_atual.concluidos == 0
    assert not controle.worker_em_execucao

    monkeypatch.setattr(endpoints, 'post_usuarios_consultas_interacoes', original)
    endpoints.put_usuarios_medicamentos('progresso', ['Etoricoxibe'])
    await controle.acao_consultar_interacoes_async()
    assert controle.etapas_consulta['cache'].estado == 'dispensada'
    assert controle.etapas_consulta['analise'].estado == 'dispensada'
    assert controle.progresso_atual.estado == 'concluida'
