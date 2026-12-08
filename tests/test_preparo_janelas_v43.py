from pathlib import Path
from src.preparo.preparo_documental_janelas_v4 import PreparoDocumentalJanelasV4 as Preparo
from src.preparo.processador_texto import ProcessadorTextoBula
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.adaptadores.jev_adapter import JevAdapter


def test_janelas_literais_sobrepostas_preservam_citacao_na_fronteira(tmp_path):
    fonte=tmp_path/'000000001_a_profissional.txt'
    citacao='O uso concomitante de A e B pode aumentar a toxicidade de B.'
    texto=('Dados farmacológicos de associação.\n'*90)+citacao+('\nDados de associação terapêutica.'*100)
    fonte.write_text(texto,encoding='utf-8')
    doc=ProcessadorTextoBula.processar_texto(fonte)
    janelas=Preparo.janelas(doc)
    assert len(janelas)>1
    assert any(citacao in texto[a:b] for a,b in janelas)
    assert all(0<=a<b<=len(texto) and b-a<=Preparo.TAMANHO for a,b in janelas)


def test_preparo_retoma_sem_reclassificar_e_isola_documento_irmao(tmp_path,monkeypatch):
    banco=BancoSQLite(tmp_path/'teste.db');caches=GerenciadorCaches(banco,tmp_path)
    adapter=JevAdapter(modo_dummy=True)
    pipeline=Preparo(adapter,caches)
    fonte=tmp_path/'000000001_a_profissional.txt'
    fonte.write_text('6. INTERAÇÕES MEDICAMENTOSAS\nO uso concomitante de A com B pode aumentar a toxicidade.\n'*5,encoding='utf-8')
    r=pipeline.executar_preparo(fonte)
    assert r.spans_finais
    monkeypatch.setattr(adapter,'classificar_span',lambda *a,**kw: (_ for _ in ()).throw(AssertionError('Cache deveria evitar nova chamada')))
    assert pipeline.executar_preparo(fonte).spans_finais==r.spans_finais
    fonte.write_text(fonte.read_text(encoding='utf-8')+'\nNova informação de interação.',encoding='utf-8')
    import pytest
    with pytest.raises(AssertionError):pipeline.executar_preparo(fonte)
    with banco.transacao() as conn:
        assert conn.execute('SELECT COUNT(*) FROM preparos_bulas').fetchone()[0]==0


def test_documento_invalido_nao_chama_jev(tmp_path,monkeypatch):
    adapter=JevAdapter(modo_dummy=True)
    monkeypatch.setattr(adapter,'classificar_span',lambda *a,**kw: (_ for _ in ()).throw(AssertionError('Não chamar API')))
    fonte=tmp_path/'invalido.txt';fonte.write_text('curto',encoding='utf-8')
    r=Preparo(adapter,GerenciadorCaches(BancoSQLite(),tmp_path)).executar_preparo(fonte)
    assert r.status.value=='FALHA_TECNICA' and not r.spans_finais
