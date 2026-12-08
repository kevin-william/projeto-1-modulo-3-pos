import json
from pathlib import Path
import pytest
from src.avaliacao.validacao_fluxo_v4 import salvar


def test_gravacao_atomica_retenta_bloqueio_transitorio_windows(tmp_path,monkeypatch):
    destino=tmp_path/'checkpoint.json';destino.write_text('{"antes":true}',encoding='utf-8')
    original=Path.replace;chamadas=[]
    def substituir(self,target):
        if Path(target)==destino:
            chamadas.append(1)
            if len(chamadas)<3:raise PermissionError('Bloqueio transitório de teste')
        return original(self,target)
    monkeypatch.setattr(Path,'replace',substituir)
    monkeypatch.setattr('src.avaliacao.validacao_fluxo_v4.time.sleep',lambda _:None)
    salvar(destino,{'fontes':535})
    assert json.loads(destino.read_text(encoding='utf-8'))=={'fontes':535}
    assert len(chamadas)==3 and not list(tmp_path.glob('*.tmp'))


@pytest.mark.asyncio
async def test_demonstracao_isola_banco_e_identifica_dummy(tmp_path,monkeypatch):
    import scripts.demonstrar_etapa11 as demo
    from textual.widgets import Input,Static
    monkeypatch.setattr(demo,'RAIZ_PROJETO',tmp_path)
    app=demo.criar_app(dummy=True)
    async with app.run_test(size=(120,45)) as pilot:
        await pilot.pause()
        assert 'dummy' in str(app.query_one('#estado',Static).render())
        for nome in ['Etoricoxibe','Carbonato de Lítio']:
            app.query_one('#medicamento',Input).value=nome
            assert await pilot.click('#adicionar');await pilot.pause(.6)
        assert await pilot.click('#salvar')
        await pilot.pause()
        assert len(app.controle.itens_salvos)==2
    assert len(list(tmp_path.rglob('*.db')))==1
