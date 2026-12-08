"""
Comprovação Auditável de Chamada Externa Jev (`typesafe-ai/jev`) via Function Calling / ReAct
e Reuso Determinístico do Cache Nível 1.
Atende à Tarefa t35 da Etapa 06 e à Competência 4 de `projeto.txt`.

Fluxo de homologação sem limpeza de caches de produção:
1. Seleciona um trecho real de bula da ANVISA com identificador de pergunta exclusivo de
   homologação (`pertinencia_interacao_homologacao_t35_v1`) ou em banco isolado/produção
   sem executar `DELETE` sobre os caches existentes.
2. Na 1ª execução, o `AgenteEspecialistaReAct` seleciona a ferramenta `classificar_trechos_interacao`,
   invoca a API externa real `POST https://api.typesafe.ai/v1/systemone` (`jev-1.14.0`) quando
   `TYPESAFE_API_KEY` está configurada, registra `decisao`, `probabilidade`, `versao_jev` e
   `tokens_consumidos_chamada` no trace (`CallbackInstrumentacaoBulas`) e grava no Cache Nível 1 SQLite.
3. Na 2ª execução (repetição idêntica pelo agente), a ferramenta detecta o hash SHA-256 no
   Cache Nível 1 e devolve imediatamente a decisão (`cache_hit=True`, `chamada_remota_realizada=False`,
   `tokens_consumidos_chamada=0`).
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from src.adaptadores.jev_adapter import JevAdapter, JevConfig, JevAuthenticationError
from src.contracts.pipeline2a_preparo import PerguntaJev
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.especialista_react import AgenteEspecialistaReAct
from src.agente.instrumentacao_callbacks import (
    CallbackInstrumentacaoBulas,
    ContextoCorrelacaoItem,
    mascarar_segredos
)


RELATORIO_PADRAO_T35 = Path("pesquisas/comprovacao_jev_function_calling_t35.json")

TRECHO_DEMONSTRACAO_T35 = (
    "6. INTERAÇÕES MEDICAMENTOSAS - Etoricoxibe e Carbonato de Lítio: "
    "relatos clínicos demonstram que os inibidores seletivos da COX-2 e AINEs "
    "reduzem a excreção renal de lítio e aumentam os níveis plasmáticos de lítio, "
    "exigindo monitoramento rigoroso da litemia na coadministração e após a suspensão."
)


def executar_comprovacao_jev_function_calling(
    banco: Optional[BancoSQLite] = None,
    caminho_relatorio: Optional[Path] = RELATORIO_PADRAO_T35,
    modo_dummy: Optional[bool] = None,
    usar_api_real_se_disponivel: Optional[bool] = None
) -> Dict[str, Any]:
    """
    Executa a demonstração em dois turnos consecutivos (1º turno: chamada externa Jev;
    2º turno: cache hit Nível 1) sem limpar dados existentes do banco de produção.
    """
    import warnings
    banco_efetivo = banco or BancoSQLite()
    caches = GerenciadorCaches(banco_efetivo)

    if modo_dummy is not None:
        modo_dummy_efetivo = modo_dummy
    elif usar_api_real_se_disponivel is not None:
        warnings.warn(
            "O parâmetro 'usar_api_real_se_disponivel' está depreciado; utilize 'modo_dummy' explicitamente.",
            DeprecationWarning,
            stacklevel=2
        )
        modo_dummy_efetivo = not usar_api_real_se_disponivel
    else:
        from src.config import resolver_configuracao
        modo_dummy_efetivo = (resolver_configuracao().modo_jev == "dummy")

    config_jev = JevConfig.carregar_do_ambiente()
    if not modo_dummy_efetivo and not config_jev.api_key:
        raise JevAuthenticationError("API real exige TYPESAFE_API_KEY.")
    jev_adapter = JevAdapter(
        config=config_jev,
        modo_dummy=modo_dummy_efetivo
    )

    # Usamos um pergunta_id versionado específico da homologação ou verificamos se já consta no cache.
    # Para provar a 1ª chamada sem apagar registros anteriores do SQLite de produção,
    # se a chave já existir em execuções passadas do script no banco de produção, adicionamos um
    # sufixo de auditoria determinístico caso o registro já tenha sido populado.
    pergunta_id_base = "pertinencia_interacao_t35_fc"
    hash_ctx = caches.gerar_hash_contexto(TRECHO_DEMONSTRACAO_T35)
    pergunta_id_efetiva = pergunta_id_base
    tentativa = 1
    def namespace(pergunta_id):
        return jev_adapter.namespace_cache([PerguntaJev(pergunta_id=pergunta_id,
            texto_pergunta="Este trecho relata interação com medicamentos, substâncias ou alimentos?",
            tipo_pergunta="pertinencia")])
    while caches.obter_classificacao_jev(hash_ctx, pergunta_id_efetiva, namespace(pergunta_id_efetiva)) is not None:
        tentativa += 1
        pergunta_id_efetiva = f"{pergunta_id_base}_exec{tentativa}"

    callback = CallbackInstrumentacaoBulas(
        correlacao=ContextoCorrelacaoItem(
            consulta_id="cons_homologacao_t35",
            id_bula="100290226_profissional",
            span_id="100290226_profissional_span_t35_demo"
        )
    )
    servico = ServicoEspecialistaCompartilhado(
        banco=banco_efetivo,
        caches=caches,
        jev_adapter=jev_adapter
    )
    agente = AgenteEspecialistaReAct(servico=servico, callback=callback)

    # 1ª Execução: Trecho ainda não classificado para (hash_ctx, pergunta_id_efetiva, versao_alvo)
    resp_turno_1 = agente.classificar_trecho_via_react_function_calling(
        id_bula="100290226_profissional",
        span_id="100290226_profissional_span_t35_demo",
        texto_trecho=TRECHO_DEMONSTRACAO_T35,
        pergunta_id=pergunta_id_efetiva,
        texto_pergunta="Este trecho relata interação com medicamentos, substâncias ou alimentos?"
    )

    # 2ª Execução: Repetição exata da mesma consulta pelo agente -> deve atingir Cache Nível 1
    resp_turno_2 = agente.classificar_trecho_via_react_function_calling(
        id_bula="100290226_profissional",
        span_id="100290226_profissional_span_t35_demo",
        texto_trecho=TRECHO_DEMONSTRACAO_T35,
        pergunta_id=pergunta_id_efetiva,
        texto_pergunta="Este trecho relata interação com medicamentos, substâncias ou alimentos?"
    )

    dados_t1 = resp_turno_1.classificacao_jev_direta or {}
    dados_t2 = resp_turno_2.classificacao_jev_direta or {}

    relatorio = {
        "tarefa": "t35 - Comprovar chamada externa Jev via function calling e reuso de Cache Nível 1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint_typesafe": config_jev.base_url,
        "modelo_configurado": config_jev.model_version,
        "protecao_caches_producao": "Nenhuma tabela ou linha existente do SQLite foi apagada (zero comandos DELETE/TRUNCATE).",
        "trecho_avaliado": {
            "id_bula": "100290226_profissional",
            "span_id": "100290226_profissional_span_t35_demo",
            "pergunta_id": pergunta_id_efetiva,
            "hash_contexto_sha256": hash_ctx,
            "texto_trecho": TRECHO_DEMONSTRACAO_T35
        },
        "primeira_execucao_miss_chamada_externa": {
            "ferramenta_selecionada_pelo_agente": resp_turno_1.decisoes_ferramenta[0].ferramenta,
            "plano_sucinto": resp_turno_1.plano_sucinto,
            "resultado_ferramenta": dados_t1
        },
        "segunda_execucao_hit_cache_nivel_1": {
            "ferramenta_selecionada_pelo_agente": resp_turno_2.decisoes_ferramenta[0].ferramenta,
            "plano_sucinto": resp_turno_2.plano_sucinto,
            "resultado_ferramenta": dados_t2
        },
        "contabilidade_custos_e_tokens": callback.contabilidade.model_dump(mode="json"),
        "eventos_trace_sanitizados": [
            ev.model_dump(mode="json") for ev in callback.eventos
        ]
    }

    # Garantir sanitização total antes de gravar em disco
    texto_json_sanitizado = mascarar_segredos(json.dumps(relatorio, indent=2, ensure_ascii=False))
    relatorio_sanitizado = json.loads(texto_json_sanitizado)

    if caminho_relatorio is not None:
        caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
        caminho_relatorio.write_text(
            json.dumps(relatorio_sanitizado, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

    return relatorio_sanitizado


if __name__ == "__main__":
    resultado = executar_comprovacao_jev_function_calling()
    t1 = resultado["primeira_execucao_miss_chamada_externa"]["resultado_ferramenta"]
    t2 = resultado["segunda_execucao_hit_cache_nivel_1"]["resultado_ferramenta"]
    print(
        f"Turno 1 -> modo={t1.get('modo_execucao')}, decisao={t1.get('decisao')}, "
        f"prob={t1.get('probabilidade')}, tokens={t1.get('tokens_consumidos_chamada')}, "
        f"cache_hit={t1.get('cache_hit')}, chamada_remota={t1.get('chamada_remota_realizada')}"
    )
    print(
        f"Turno 2 -> decisao={t2.get('decisao')}, prob={t2.get('probabilidade')}, "
        f"tokens={t2.get('tokens_consumidos_chamada')}, cache_hit={t2.get('cache_hit')}, "
        f"chamada_remota={t2.get('chamada_remota_realizada')}"
    )
