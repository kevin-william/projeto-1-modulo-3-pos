"""
Suíte de testes de garantia contra o uso de dummy como padrão implícito.
Atende à matriz de comportamentos do Plano de Implementação (Seção 8.2).
"""

import os
import tempfile
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import httpx

from src.config import (
    ConfiguracaoExecucao,
    resolver_configuracao,
    versao_analise,
    obter_modo_llm,
    obter_modo_jev,
    obter_modo_nli,
    MODO_GERADOR_PADRAO,
    MODO_JEV_PADRAO,
    MODO_NLI_PADRAO
)
from src.adaptadores.llm_factory import LLMFactory, DummyChatModel
from src.adaptadores.jev_adapter import (
    JevAdapter,
    JevConfig,
    JevAuthenticationError,
    JevRateLimitError,
    JevAdapterException
)
from src.verificacao.verificador_nli import VerificadorFactualNLI
from src.verificacao.pipeline_verificacao_persistencia import PipelineVerificacaoFactualPersistencia
from src.persistencia.banco_sqlite import BancoSQLite
from src.contracts.pipeline2a_preparo import SpanDocumental, PerguntaJev
from src.demo import criar_endpoints_demo
from src.agente.comprovacao_jev_function_calling import executar_comprovacao_jev_function_calling


def _criar_span(span_id: str, texto: str) -> SpanDocumental:
    return SpanDocumental(
        span_id=span_id,
        id_bula="bula_01",
        nome_arquivo="bula_01.txt",
        offset_inicio=0,
        offset_fim=len(texto),
        texto=texto
    )


# ------------------------------------------------------------------------------
# 1. Modos ausentes: padrão real (minimax, api, transformers)
# ------------------------------------------------------------------------------
def test_comportamento_1_modos_ausentes_selecionam_padroes_reais():
    cfg = resolver_configuracao(env={})
    assert cfg.modo_gerador == "minimax"
    assert cfg.modo_jev == "api"
    assert cfg.modo_nli == "transformers"
    assert cfg.origem_gerador == "padrao"
    assert cfg.origem_jev == "padrao"
    assert cfg.origem_nli == "padrao"


# ------------------------------------------------------------------------------
# 2. Variáveis vazias ou com espaços: tratadas como ausência (padrão real)
# ------------------------------------------------------------------------------
def test_comportamento_2_variaveis_vazias_ou_espacos_equivalem_a_ausencia():
    env_vazio = {
        "MODEL_ADAPTER_TYPE": "   ",
        "JEV_ADAPTER_TYPE": "",
        "NLI_BACKEND": " \t "
    }
    cfg = resolver_configuracao(env=env_vazio)
    assert cfg.modo_gerador == "minimax"
    assert cfg.modo_jev == "api"
    assert cfg.modo_nli == "transformers"
    assert cfg.origem_gerador == "padrao"
    assert cfg.origem_jev == "padrao"
    assert cfg.origem_nli == "padrao"


# ------------------------------------------------------------------------------
# 3. Normalização consistente (maiúsculas e espaços)
# ------------------------------------------------------------------------------
def test_comportamento_3_normalizacao_consistente_maiusculas_e_espacos():
    env_misto = {
        "MODEL_ADAPTER_TYPE": "  MiniMax  ",
        "JEV_ADAPTER_TYPE": "  API \n",
        "NLI_BACKEND": " Transformers "
    }
    cfg = resolver_configuracao(env=env_misto)
    assert cfg.modo_gerador == "minimax"
    assert cfg.modo_jev == "api"
    assert cfg.modo_nli == "transformers"
    assert cfg.origem_gerador == "ambiente"
    assert cfg.origem_jev == "ambiente"
    assert cfg.origem_nli == "ambiente"


# ------------------------------------------------------------------------------
# 4. Valores desconhecidos e argumentos explícitos vazios geram erro claro
# ------------------------------------------------------------------------------
def test_comportamento_4_valores_desconhecidos_e_argumentos_vazios_falham():
    # Variável desconhecida no ambiente
    with pytest.raises(ValueError, match="MODEL_ADAPTER_TYPE"):
        resolver_configuracao(env={"MODEL_ADAPTER_TYPE": "dumy"})

    with pytest.raises(ValueError, match="JEV_ADAPTER_TYPE"):
        resolver_configuracao(env={"JEV_ADAPTER_TYPE": "apii"})

    with pytest.raises(ValueError, match="NLI_BACKEND"):
        resolver_configuracao(env={"NLI_BACKEND": "transformer"})

    # Argumentos explícitos textuais vazios
    with pytest.raises(ValueError, match="gerador LLM não pode ser vazio"):
        LLMFactory.criar_llm(tipo="   ")

    with pytest.raises(ValueError, match="tipo de Jev não pode ser vazio"):
        JevAdapter(tipo="   ")

    with pytest.raises(ValueError, match="backend NLI não pode ser vazio"):
        VerificadorFactualNLI(backend="   ")

    with pytest.raises(ValueError, match="desconhecido"):
        LLMFactory.criar_llm(tipo="outro_modelo")


# ------------------------------------------------------------------------------
# 5. Dummy explícito por ambiente: funcionamento offline dos três componentes
# ------------------------------------------------------------------------------
def test_comportamento_5_dummy_explicito_por_ambiente_funciona_offline():
    env_dummy = {
        "MODEL_ADAPTER_TYPE": "dummy",
        "JEV_ADAPTER_TYPE": "dummy",
        "NLI_BACKEND": "dummy"
    }
    cfg = resolver_configuracao(env=env_dummy)
    assert cfg.modo_gerador == "dummy"
    assert cfg.modo_jev == "dummy"
    assert cfg.modo_nli == "dummy"

    llm = LLMFactory.criar_llm(env=env_dummy)
    assert isinstance(llm, DummyChatModel)
    assert llm.modo_dummy is True

    jev = JevAdapter(env=env_dummy)
    assert jev.modo_dummy is True
    span = _criar_span("s1", "Uso concomitante com varfarina contraindicado.")
    resp = jev.classificar_spans("b1", [span])
    assert resp.versao_jev.endswith("-dummy")

    nli = VerificadorFactualNLI(env=env_dummy)
    assert nli.backend == "dummy"
    assert nli.modo_dummy is True


# ------------------------------------------------------------------------------
# 6. Seleção explícita por argumento/injeção: precedência e metadados
# ------------------------------------------------------------------------------
def test_comportamento_6_selecao_explicita_prevalece_sobre_ambiente():
    # Ambiente com padrões reais
    env_real = {
        "MODEL_ADAPTER_TYPE": "minimax",
        "JEV_ADAPTER_TYPE": "api",
        "NLI_BACKEND": "transformers"
    }

    # Argumentos explícitos selecionam dummy
    llm = LLMFactory.criar_llm(tipo="dummy", env=env_real)
    assert llm.tipo_adaptador == "dummy"
    assert llm.modo_dummy is True

    jev = JevAdapter(tipo="dummy", env=env_real)
    assert jev.tipo_adaptador == "dummy"
    assert jev.modo_dummy is True

    nli = VerificadorFactualNLI(backend="dummy", env=env_real)
    assert nli.tipo_adaptador == "dummy"
    assert nli.modo_dummy is True

    # versao_analise com override reflete o modo explícito
    v_override = versao_analise(gerador="dummy", nli="dummy", jev_modo="dummy", env=env_real)
    assert "5.0.0:dummy:dummy:" in v_override


# ------------------------------------------------------------------------------
# 7. Gerador real com NLI dummy: homologação bloqueada
# ------------------------------------------------------------------------------
def test_comportamento_7_gerador_real_com_nli_dummy_bloqueia_homologacao(tmp_path):
    banco = BancoSQLite(str(tmp_path / "teste_bloqueio.db"))
    nli_dummy = VerificadorFactualNLI(backend="dummy")

    # Injeção de gerador real em ambiente com NLI dummy deve falhar na validação de homologação
    with pytest.raises(ValueError, match="O fluxo real exige NLI_BACKEND=transformers"):
        PipelineVerificacaoFactualPersistencia(
            banco=banco,
            verificador_nli=nli_dummy,
            modo_gerador="minimax"
        )

    # Injeção de gerador dummy em ambiente real deve ser aceita como simulação
    pipe_dummy = PipelineVerificacaoFactualPersistencia(
        banco=banco,
        verificador_nli=nli_dummy,
        modo_gerador="dummy",
        env={"MODEL_ADAPTER_TYPE": "minimax"}
    )
    assert pipe_dummy.modo_gerador == "dummy"


# ------------------------------------------------------------------------------
# 8. Chaves ausentes: falha explícita antes de qualquer chamada remota
# ------------------------------------------------------------------------------
def test_comportamento_8_chaves_ausentes_falham_explicitamente_sem_fabricar_resultado():
    env_sem_chaves = {
        "MODEL_ADAPTER_TYPE": "minimax",
        "JEV_ADAPTER_TYPE": "api",
        "OPENCODE_GO_API_KEY": "",
        "MINIMAX_API_KEY": "",
        "TYPESAFE_API_KEY": ""
    }

    # Gerador MiniMax sem chave falha imediatamente na fábrica
    with pytest.raises(ValueError, match="OPENCODE_GO_API_KEY ou MINIMAX_API_KEY"):
        LLMFactory.criar_llm(tipo="minimax", env=env_sem_chaves)

    # Jev real sem chave falha antes da requisição HTTP
    adapter = JevAdapter(tipo="api", env=env_sem_chaves)
    span = _criar_span("s1", "Texto de teste para triagem.")
    with pytest.raises(JevAuthenticationError, match="TYPESAFE_API_KEY"):
        adapter.classificar_spans("b1", [span])


# ------------------------------------------------------------------------------
# 9. HTTP 401/429, timeout e resposta inválida geram erro técnico, nunca dummy
# ------------------------------------------------------------------------------
def test_comportamento_9_erros_http_preservam_falha_tecnica_sem_fallback():
    cfg = JevConfig(api_key="chave_teste_valida_12345", max_retries=1)
    adapter = JevAdapter(config=cfg, modo_dummy=False)
    span = _criar_span("s1", "Texto clínico para teste de falhas.")

    # 401
    mock_resp_401 = MagicMock(status_code=401)
    with patch("httpx.Client.post", return_value=mock_resp_401):
        with pytest.raises(JevAuthenticationError):
            adapter.classificar_spans("b1", [span])

    # 429
    mock_resp_429 = MagicMock(status_code=429)
    with patch("httpx.Client.post", return_value=mock_resp_429):
        with pytest.raises(JevRateLimitError):
            adapter.classificar_spans("b1", [span])

    # Timeout
    with patch("httpx.Client.post", side_effect=httpx.TimeoutException("Timeout de teste")):
        with pytest.raises(JevAdapterException):
            adapter.classificar_spans("b1", [span])

    # Resposta malformada/inesperada
    mock_resp_invalida = MagicMock(status_code=200, json=lambda: {"model": "modelo_errado"})
    with patch("httpx.Client.post", return_value=mock_resp_invalida):
        with pytest.raises(JevAdapterException):
            adapter.classificar_spans("b1", [span])


# ------------------------------------------------------------------------------
# 10. Falha nos pesos/dependências NLI: erro de disponibilidade, nunca NLI simulado
# ------------------------------------------------------------------------------
def test_comportamento_10_falha_pesos_nli_lanca_erro_sem_trocar_para_dummy():
    nli = VerificadorFactualNLI(backend="transformers")
    assert nli.backend == "transformers"

    with patch.object(nli, "_carregar_modelo", side_effect=OSError("Pesos locais indisponíveis")):
        with pytest.raises(OSError, match="Pesos locais indisponíveis"):
            nli._inferir("Premissa de teste", "Hipótese de teste")


# ------------------------------------------------------------------------------
# 11. Padrão omitido e padrão explicitamente equivalente: mesma assinatura funcional
# ------------------------------------------------------------------------------
def test_comportamento_11_equivalencia_semantica_de_assinatura():
    env_omitido = {}
    env_explicito = {
        "MODEL_ADAPTER_TYPE": "minimax",
        "JEV_ADAPTER_TYPE": "api",
        "NLI_BACKEND": "transformers"
    }

    sig_omitida = versao_analise(env=env_omitido)
    sig_explicita = versao_analise(env=env_explicito)

    assert sig_omitida == sig_explicita
    assert sig_omitida.startswith("5.0.0:minimax:transformers:")


# ------------------------------------------------------------------------------
# 12. Real e dummy: assinaturas separadas e namespaces de cache distintos
# ------------------------------------------------------------------------------
def test_comportamento_12_assinaturas_e_caches_separados_entre_real_e_dummy():
    sig_real = versao_analise(env={"MODEL_ADAPTER_TYPE": "minimax", "JEV_ADAPTER_TYPE": "api", "NLI_BACKEND": "transformers"})
    sig_dummy = versao_analise(env={"MODEL_ADAPTER_TYPE": "dummy", "JEV_ADAPTER_TYPE": "dummy", "NLI_BACKEND": "dummy"})

    assert sig_real != sig_dummy
    assert "5.0.0:minimax:transformers:" in sig_real
    assert "5.0.0:dummy:dummy:" in sig_dummy

    pergunta = [PerguntaJev(pergunta_id="p1", texto_pergunta="Pergunta teste", tipo_pergunta="pertinencia")]
    jev_dummy = JevAdapter(modo_dummy=True)
    jev_real = JevAdapter(modo_dummy=False, config=JevConfig(api_key="chave_teste"))

    ns_dummy = jev_dummy.namespace_cache(pergunta)
    ns_real = jev_real.namespace_cache(pergunta)

    assert ns_dummy != ns_real
    assert "jev-v4:dummy:" in ns_dummy
    assert "jev-v4:api:" in ns_real


# ------------------------------------------------------------------------------
# 13. Demo explícita: autossuficiente e offline mesmo sob ambiente com padrão real
# ------------------------------------------------------------------------------
def test_comportamento_13_demo_autossuficiente_em_ambiente_real(tmp_path):
    # Simula ambiente pessoal configurado para produção real
    with patch.dict(os.environ, {
        "MODEL_ADAPTER_TYPE": "minimax",
        "JEV_ADAPTER_TYPE": "api",
        "NLI_BACKEND": "transformers",
        "OPENCODE_GO_API_KEY": "",
        "TYPESAFE_API_KEY": ""
    }):
        banco = BancoSQLite(str(tmp_path / "demo_teste.db"))
        endpoints = criar_endpoints_demo(banco)

        endpoints.put_usuarios_medicamentos("usuario_demo", ["Etoricoxibe", "Carbonato de Lítio"])
        res1 = endpoints.post_usuarios_consultas_interacoes("usuario_demo")
        res2 = endpoints.post_usuarios_consultas_interacoes("usuario_demo")

        assert len(res1.resultados_pares) == 1
        assert res1.resultados_pares[0].status.value == "INTERACAO_CONFIRMADA"
        assert res2.resultados_pares[0].reaproveitado_cache is True


# ------------------------------------------------------------------------------
# 14. Migração do parâmetro legado Jev: argumentos respeitados e sem chamadas indevidas
# ------------------------------------------------------------------------------
def test_comportamento_14_migracao_parametro_legado_jev(tmp_path):
    banco = BancoSQLite(str(tmp_path / "jev_fc_legado.db"))

    # Uso do novo argumento explícito modo_dummy=True
    res_novo = executar_comprovacao_jev_function_calling(
        banco=banco,
        caminho_relatorio=tmp_path / "rel_novo.json",
        modo_dummy=True
    )
    t1_novo = res_novo["primeira_execucao_miss_chamada_externa"]["resultado_ferramenta"]
    assert t1_novo.get("modo_execucao") == "dummy"

    # Uso do parâmetro legado com False (simulado/offline) emite aviso de depreciação e executa dummy
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res_legado = executar_comprovacao_jev_function_calling(
            banco=banco,
            caminho_relatorio=tmp_path / "rel_legado.json",
            usar_api_real_se_disponivel=False
        )
        assert any(issubclass(item.category, DeprecationWarning) for item in w)
        t1_legado = res_legado["primeira_execucao_miss_chamada_externa"]["resultado_ferramenta"]
        assert t1_legado.get("modo_execucao") == "dummy"

    # Parâmetro legado com True em ambiente sem chave NÃO deve virar dummy silenciosamente
    with patch.dict(os.environ, {"TYPESAFE_API_KEY": ""}, clear=False):
        with pytest.raises(JevAuthenticationError):
            executar_comprovacao_jev_function_calling(
                banco=banco,
                caminho_relatorio=tmp_path / "rel_erro.json",
                usar_api_real_se_disponivel=True
            )


# ------------------------------------------------------------------------------
# 15. Importação e resolução de configuração sem I/O remoto
# ------------------------------------------------------------------------------
def test_comportamento_15_importacao_e_resolucao_sem_io_remoto():
    with patch("httpx.Client.post", side_effect=RuntimeError("I/O HTTP inesperado")):
        with patch("httpx.get", side_effect=RuntimeError("I/O HTTP inesperado")):
            # Resolução e inspeção não realizam rede
            cfg = resolver_configuracao(env={})
            assert cfg.modo_gerador == "minimax"
            assert cfg.modo_jev == "api"
            assert cfg.modo_nli == "transformers"
            sig = versao_analise(env={})
            assert sig.startswith("5.0.0:minimax:transformers:")


# ------------------------------------------------------------------------------
# 16. Subprocesso hermético sem leitura do .env pessoal
# ------------------------------------------------------------------------------
def test_comportamento_16_subprocesso_hermetico_sem_dotenv():
    import subprocess
    import sys
    env_isolado = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
        "PATH": sys.prefix + ";" + os.environ.get("PATH", ""),
        "PYTHONPATH": ".",
        "IGNORAR_DOTENV": "1"
    }
    codigo = (
        "import src.config as cfg\n"
        "c = cfg.resolver_configuracao()\n"
        "assert c.modo_gerador == 'minimax', c.modo_gerador\n"
        "assert c.modo_jev == 'api', c.modo_jev\n"
        "assert c.modo_nli == 'transformers', c.modo_nli\n"
        "assert c.origem_gerador == 'padrao'\n"
        "assert c.origem_jev == 'padrao'\n"
        "assert c.origem_nli == 'padrao'\n"
        "print('HERMETIC_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", codigo],
        env=env_isolado,
        capture_output=True,
        text=True
    )
    assert proc.returncode == 0, f"Falha no subprocesso: {proc.stderr}"
    assert "HERMETIC_OK" in proc.stdout
