import json
from pathlib import Path
import httpx
import pytest
from src.adaptadores.jev_adapter import JevAdapter, JevConfig, JevAdapterException
from src.contracts.pipeline2a_preparo import PerguntaJev, SpanDocumental, ClassificacaoJevItem
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
from src.avaliacao.validacao_fluxo_v4 import avaliar_liberacao, hash_objeto, executar_casos, sha, conciliar, executar_lote_controlado


P = PerguntaJev(pergunta_id="p", texto_pergunta="Há interação?")
S = SpanDocumental(span_id="s", id_bula="b", nome_arquivo="b.txt", texto="Texto público.", offset_inicio=0, offset_fim=14)


def nativo():
    return {"model": "jev-1.14.0", "answers": {"p": {"choice": "RELEVANTE",
            "confidence": .98, "probabilities": {"RELEVANTE": .98, "IRRELEVANTE": .02}}},
            "usage": {"input_tokens": 20, "output_tokens": 3}}


def api(monkeypatch, handler):
    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    return JevAdapter(JevConfig(api_key="teste-local-sem-valor", max_retries=3), modo_dummy=False)


@pytest.mark.parametrize("falha", ["results", "usage", "modelo", "choice", "tokens", "json"])
def test_real_rejeita_resposta_sem_prova_nativa(monkeypatch, falha):
    dados = nativo()
    if falha == "results": dados = {"results": [{"confidence": .99}]}
    if falha == "usage": del dados["usage"]
    if falha == "modelo": dados["model"] = "outro"
    if falha == "choice": dados["answers"]["p"]["choice"] = "inventada"
    if falha == "tokens": dados["usage"]["input_tokens"] = -1
    adapter = api(monkeypatch, lambda req: httpx.Response(200, content=b"{x" if falha == "json" else json.dumps(dados).encode()))
    with pytest.raises(JevAdapterException): adapter.classificar_span(S, P)
    assert len(adapter.eventos_http) == 1
    assert adapter.eventos_http[0]["erro"]


@pytest.mark.parametrize("status", [401, 429])
def test_http_falha_nao_vira_decisao(monkeypatch, status):
    adapter = api(monkeypatch, lambda req: httpx.Response(status, text="segredo-nao-exibir"))
    with pytest.raises(JevAdapterException) as erro: adapter.classificar_span(S, P)
    assert "segredo" not in str(erro.value)
    assert adapter.eventos_http[0]["http_status"] == status


def test_timeout_duas_vezes_e_sucesso_na_ultima_tentativa(monkeypatch):
    chamadas = []
    def handler(req):
        chamadas.append(req)
        if len(chamadas) < 3: raise httpx.ReadTimeout("timeout")
        return httpx.Response(200, json=nativo(), headers={"x-request-id": "req-1"})
    monkeypatch.setattr("src.adaptadores.jev_adapter.time.sleep", lambda _: None)
    adapter = api(monkeypatch, handler)
    item = adapter.classificar_span(S, P)
    assert item.tokens_consumidos == 23
    assert item.recibo["request_id"] == "req-1"
    assert item.recibo["tentativas"] == 3
    assert item.recibo["resposta_nativa"] == nativo()
    assert len(adapter.eventos_http) == 3


def test_cache_isola_dummy_real_pergunta_e_preserva_historico():
    banco = BancoSQLite()
    cache = GerenciadorCaches(banco)
    dummy = JevAdapter(modo_dummy=True)
    real = JevAdapter(JevConfig(api_key="teste"), modo_dummy=False)
    item = dummy.classificar_span(S, P)
    # Mesmo uma classificação histórica rotulada com o nome real fica fora do namespace novo.
    cache.salvar_classificacao_jev(item, "b", "h", "p", real.config.model_version)
    nd, nr = dummy.namespace_cache([P]), real.namespace_cache([P])
    cache.salvar_classificacao_jev(item, "b", "h", "p", nd)
    assert cache.obter_classificacao_jev("h", "p", nr) is None
    assert cache.obter_classificacao_jev("h", "p", nd).modo_execucao == "dummy"
    assert real.namespace_cache([P.model_copy(update={"texto_pergunta": "Outra?"})]) != nr
    with pytest.raises(ValueError): cache.salvar_classificacao_jev(item, "b", "h", "p", nr)
    with banco.transacao() as conn:
        assert conn.execute("SELECT COUNT(*) FROM classificacoes_jev").fetchone()[0] == 1


def test_preparo_invalida_fonte_modo_e_bula_irma(tmp_path):
    from src.demo import DEMO_DIR
    fonte = tmp_path / "000000001_etoricoxibe_profissional.txt"
    fonte.write_bytes(next(DEMO_DIR.glob("*.txt")).read_bytes())
    caches = GerenciadorCaches(BancoSQLite(), diretorio_txt=tmp_path)
    pipeline = PipelinePreparoJev(caches=caches, jev_adapter=JevAdapter(modo_dummy=True))
    pipeline.executar_preparo(fonte)
    assert pipeline.obter_preparo_atual(fonte)
    irma = tmp_path / "000000001_etoricoxibe_paciente.txt"
    irma.write_bytes(fonte.read_bytes())
    assert pipeline.obter_preparo_atual(irma) is None
    real = PipelinePreparoJev(caches=caches, jev_adapter=JevAdapter(modo_dummy=False))
    assert real.obter_preparo_atual(fonte) is None
    fonte.write_text(fonte.read_text(encoding="utf-8") + "\nMudança.", encoding="utf-8")
    assert pipeline.obter_preparo_atual(fonte) is None


def test_liberacao_nao_aceita_metricas_ausentes_ou_de_outro_piloto():
    piloto = {"casos": [{"recibo": {"id_local": str(i)}, "sha256_fonte": "a"*64, "acerto": True}
                         for i in range(24)], "erros": 0, "acuracia_classificacao": 1, "namespace": "jev-v4:api:x"}
    qualidade = {"recall_selecao": 1, "recall_rag": 1, "precisao_extracao": 1,
                 "acuracia_nli": 1, "recall_extracao": 1, "recall_confirmacao":1, "erros_criticos": 0, "revisao_independente": True, "avaliacao_completa":True}
    conciliacao = {"status": "CONCILIADO"}
    assert not avaliar_liberacao(piloto, conciliacao, qualidade)["liberado"]
    qualidade["sha256_piloto"] = conciliacao["sha256_piloto"] = hash_objeto(piloto)
    assert avaliar_liberacao(piloto, conciliacao, qualidade)["liberado"]
    del qualidade["recall_rag"]
    assert not avaliar_liberacao(piloto, conciliacao, qualidade)["liberado"]


def test_conciliacao_exige_evento_unico_modelo_e_tokens():
    recibo = {"id_local": "local-1", "request_id": "req-1", "modelo": "jev-1.14.0", "input_tokens": 20, "output_tokens": 3}
    piloto = {"casos": [{"recibo": recibo}]}
    evento = {k:v for k,v in recibo.items() if k != "id_local"}
    assert conciliar(piloto, []) ["status"] == "PENDENTE"
    assert conciliar(piloto, [evento])["status"] == "CONCILIADO"
    assert conciliar(piloto, [evento, evento])["status"] == "PENDENTE"
    assert conciliar(piloto, [dict(evento, output_tokens=99)])["status"] == "PENDENTE"


def test_lote_bloqueado_nao_cria_diretorio_ou_chama_api(tmp_path, monkeypatch):
    destino = tmp_path / "nao-criado"
    monkeypatch.setattr("src.avaliacao.validacao_fluxo_v4.JevAdapter", lambda: pytest.fail("API não deveria ser criada"))
    with pytest.raises(ValueError, match="Lote bloqueado"):
        executar_lote_controlado({}, {}, {}, {}, destino)
    assert not destino.exists()


def test_piloto_retoma_sem_nova_chamada_e_detecta_fonte_alterada(tmp_path, monkeypatch):
    from src.avaliacao.validacao_fluxo_v4 import PERGUNTA
    fonte = tmp_path / "b.txt"
    fonte.write_text(S.texto, encoding="utf-8")
    caso = {"id": "caso-1", "nome_arquivo": fonte.name, "sha256_fonte": sha(fonte),
            "inicio": 0, "fim": len(S.texto), "texto": S.texto}
    chamadas = []
    def handler(req):
        chamadas.append(req)
        dados = nativo()
        dados["answers"][PERGUNTA.pergunta_id] = dados["answers"].pop("p")
        return httpx.Response(200, json=dados)
    adapter = api(monkeypatch, handler)
    r1 = executar_casos([caso], tmp_path / "isolado", adapter, tmp_path)
    r2 = executar_casos([caso], tmp_path / "isolado", adapter, tmp_path)
    assert len(chamadas) == 1
    assert r1["novas_respostas_nativas"] == 1 and r2["novas_respostas_nativas"] == 0
    assert r2["tokens_nativos_respostas"] == 23
    assert r2["casos"][0]["cache_hit"]
    fonte.write_text("Mudou", encoding="utf-8")
    with pytest.raises(ValueError, match="Fonte mudou"):
        executar_casos([caso], tmp_path / "isolado", adapter, tmp_path)
    assert len(chamadas) == 1


def test_cache_corrompido_nao_se_torna_prova_real():
    banco = BancoSQLite()
    cache = GerenciadorCaches(banco)
    namespace = JevAdapter(modo_dummy=False).namespace_cache([P])
    item = ClassificacaoJevItem(span_id="s", decisao="RELEVANTE", probabilidade=.9,
                               modo_execucao="api", recibo={"http_status": 200})
    with banco.transacao() as conn:
        conn.execute("INSERT INTO classificacoes_jev_v4 VALUES (?, ?, ?, ?)", ("h", "p", namespace, item.model_dump_json()))
    assert cache.obter_classificacao_jev("h", "p", namespace) is None
    with pytest.raises(ValueError): cache.salvar_classificacao_jev(item, "b", "h", "p", namespace)


def test_analise_de_par_invalida_modo_jev_e_limiar_nli(monkeypatch):
    from src.config import versao_analise
    inicial = versao_analise()
    monkeypatch.setenv("JEV_ADAPTER_TYPE", "api")
    real = versao_analise()
    assert real != inicial
    monkeypatch.setenv("NLI_THRESHOLD", ".99")
    assert versao_analise() != real


def test_orcamento_interrompe_antes_de_nova_chamada(monkeypatch):
    from src.avaliacao.validacao_fluxo_v4 import JevAdapterComOrcamento
    adapter = JevAdapterComOrcamento(JevConfig(api_key="teste"), modo_dummy=False, limite_tokens=1)
    adapter.tokens_sessao = 1
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("HTTP não deve ser chamado"))
    with pytest.raises(RuntimeError, match="Orçamento"):
        adapter.classificar_span(S, P)


def test_lote_retoma_por_documento_sem_repetir_concluidos(tmp_path, monkeypatch):
    pytest.importorskip("faiss")
    from src.demo import DEMO_DIR
    from src.avaliacao.validacao_fluxo_v4 import PERGUNTA
    from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
    raiz = tmp_path / "fontes"
    raiz.mkdir()
    arquivos = []
    for numero in (1, 2):
        p = raiz / f"00000000{numero}_etoricoxibe_profissional.txt"
        p.write_bytes(next(DEMO_DIR.glob("*.txt")).read_bytes())
        arquivos.append({"nome_arquivo": p.name, "sha256_fonte": sha(p)})
    inventario = {"total_fontes": 2, "fontes": arquivos}
    monkeypatch.setenv("JEV_ADAPTER_TYPE", "api")
    monkeypatch.setenv("TYPESAFE_API_KEY", "teste-sem-valor")
    real = JevAdapter(modo_dummy=False)
    piloto = {"namespace": real.namespace_cache([PERGUNTA])}
    # O gate é testado separadamente; aqui verificamos as transações e a retomada do executor.
    monkeypatch.setattr("src.avaliacao.validacao_fluxo_v4.avaliar_liberacao", lambda *a: {"liberado": True})
    original_client = httpx.Client
    chamadas = []
    def handler(req):
        chamadas.append(req)
        pergunta = next(iter(json.loads(req.content)["questions"]))
        dados = nativo()
        dados["answers"][pergunta] = dados["answers"].pop("p")
        return httpx.Response(200, json=dados)
    monkeypatch.setattr(httpx, "Client", lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw))
    primeira = executar_lote_controlado(inventario, piloto, {}, {}, tmp_path / "lotes", raiz, limite=1)
    n = len(chamadas)
    assert primeira["processados_nesta_execucao"] == 1 and n > 0
    segunda = executar_lote_controlado(inventario, piloto, {}, {}, tmp_path / "lotes", raiz, limite=1)
    assert segunda["processados_nesta_execucao"] == 1
    terceira = executar_lote_controlado(inventario, piloto, {}, {}, tmp_path / "lotes", raiz)
    assert terceira["processados_nesta_execucao"] == 0
    assert Path(segunda["pasta"], "lote_v4.faiss").exists()
