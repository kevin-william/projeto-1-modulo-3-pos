"""
Avaliação Integrada de Qualidade e Trajetória (LangSmith Dataset & Experiments) e
Medição de Custos por Camada (Separando Medidos Reais de Estimados).
Atende à Tarefa t81 da Etapa 10 e à Competência 5 de `projeto.txt`.

Dimensões avaliadas:
1. Qualidade da resposta: correção clínica/documental do status, ancoragem de evidências,
   consistência NLI, filtragem estrita pela lista atual e presença de disclaimer/alertas.
2. Trajetória do agente: seleção correta da rota condicional, invocação ordenada das
   ferramentas (API externa Jev, RAG vetorial, Text-to-Query SQL, Memória CoALA, Verificação NLI)
   e ausência de inferência redundante em hits de cache.
3. Contabilidade de custos por camada: separa rigorosamente o custo real faturado na API
   TypeSafe Jev (`jev-1.14.0` no lote de 500 bulas) dos custos locais/estimados de embeddings,
   geração (`minimax-m3` / assinatura mensal OpenCode Go) e verificação NLI.
"""

from datetime import datetime, timezone
from src.config import RAIZ_PROJETO

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

from src.contracts.enums import StatusConsulta, StatusVerificacaoPar
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.integracao.endpoints_pipelines import (
    ServicoEndpointsPipelines,
    construir_integrador_com_historico
)
from src.integracao.tui_textual import ControladorFormularioTextual
from src.avaliacao.lote_preparo_indice_t58 import (
    CAMINHO_BANCO_LOTE_ETAPA_10,
    RELATORIO_LOTE_T58,
    TARIFA_JEV_USD_POR_MILHAO_TOKENS
)
from src.avaliacao.lote_extracao_verificacao_t48 import RELATORIO_EXTRACAO_LOTE_T48


RELATORIO_AVALIACAO_T81 = (RAIZ_PROJETO / 'pesquisas/relatorio_avaliacao_langsmith_custos_t81.json')
CAMINHO_MATRIZ_20_CASOS = (RAIZ_PROJETO / 'pesquisas/matriz_20_casos_e2e.json')


class AvaliadorLangSmithCustosT81:
    """
    Executa os experimentos de qualidade e trajetória sobre o dataset reservado nas duas
    pipelines e consolida os custos medidos vs. estimados por camada (`t81`).
    """

    def __init__(
        self,
        banco: Optional[BancoSQLite] = None,
        relatorios_t58: Optional[List[Path]] = None,
        caminho_relatorio_t48: Path = RELATORIO_EXTRACAO_LOTE_T48,
        caminho_saida: Path = RELATORIO_AVALIACAO_T81,
        publicar_langsmith: bool = False
    ):
        load_dotenv()
        self.publicar_langsmith = publicar_langsmith
        self.relatorios_t58 = [Path(p) for p in (relatorios_t58 or [RELATORIO_LOTE_T58])]
        self.caminho_relatorio_t48 = Path(caminho_relatorio_t48)
        self.caminho_saida = Path(caminho_saida)
        self.banco = banco or BancoSQLite(":memory:")
        self.caches = GerenciadorCaches(self.banco)
        self.endpoints = ServicoEndpointsPipelines(banco=self.banco, caches=self.caches)
        self.langsmith_api_key_presente = bool(
            os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
        )

    def _executar_experimentos_trajetoria_e_qualidade(self) -> Dict[str, Any]:
        from src.avaliacao.experimentos_integrador import avaliar_integrador
        return avaliar_integrador(publicar=self.publicar_langsmith)

    def _agregar_relatorios_t58(self) -> Dict[str, Any]:
        """Soma consumo Jev, chunks e caracteres de um ou mais relatórios de lote t58."""
        rels = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in self.relatorios_t58 if p.exists()
        ]
        if not rels:
            return {}
        soma_orc = ("tokens_consumidos_lote_500", "chamadas_http_reais_realizadas",
                    "hits_cache_jev_nivel_1", "custo_real_medido_jev_usd")
        orc = dict(rels[0]["consumo_e_orcamento_jev_real"])
        for k in soma_orc:
            orc[k] = sum(r["consumo_e_orcamento_jev_real"].get(k, 0) for r in rels)
        orc["custo_real_medido_jev_usd"] = round(orc["custo_real_medido_jev_usd"], 6)
        idx = dict(rels[0]["indice_derivado_publicado"])
        for k in ("total_chunks_indexados", "caracteres_originais_lote_500",
                  "caracteres_indexados_lote_500", "latencia_geracao_embeddings_ms"):
            idx[k] = sum(r["indice_derivado_publicado"].get(k, 0) for r in rels)
        return {
            "consumo_e_orcamento_jev_real": orc,
            "indice_derivado_publicado": idx,
            "lotes_agregados": len(rels)
        }

    def gerar_relatorio_avaliacao_e_custos(self) -> Dict[str, Any]:
        """
        Consolida os resultados do lote (`t58` + `t48`) e dos experimentos de qualidade/trajetória
        em um relatório auditável com separação estrita de custos medidos vs. estimados (`t81`).
        """
        dados_t58 = self._agregar_relatorios_t58()
        dados_t48 = (
            json.loads(self.caminho_relatorio_t48.read_text(encoding="utf-8"))
            if self.caminho_relatorio_t48.exists()
            else {}
        )

        experimentos = self._executar_experimentos_trajetoria_e_qualidade()

        consumo_jev = dados_t58.get("consumo_e_orcamento_jev_real", {})
        indice_info = dados_t58.get("indice_derivado_publicado", {})
        tokens_jev_reais = int(consumo_jev.get("tokens_consumidos_lote_500", 0))
        custo_jev_real_usd = float(consumo_jev.get("custo_real_medido_jev_usd", 0.0))

        chars_orig_500 = int(indice_info.get("caracteres_originais_lote_500", 0))
        chars_idx_500 = int(indice_info.get("caracteres_indexados_lote_500", 0))
        tokens_orig_estimados = chars_orig_500 // 4
        tokens_idx_estimados = chars_idx_500 // 4
        tokens_poupados_entrada_gerador = max(0, tokens_orig_estimados - tokens_idx_estimados)

        relatorio = {
            "etapa_tarefa": "Etapa 10 - t81: Avaliar o integrador e medir custo por camada",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experimentos_langsmith_qualidade_e_trajetoria": experimentos,
            "custos_por_camada_medidos_vs_estimados": {
                "camada_1_triagem_jev_typesafe_real": {
                    "tipo_medicao": "TOKENS_MEDIDOS_CUSTO_CALCULADO_POR_TARIFA_DE_REFERENCIA",
                    "servico": "POST https://api.typesafe.ai/v1/systemone",
                    "modelo": "jev-1.14.0",
                    "tarifa_publica_usd_por_1m_tokens_entrada": TARIFA_JEV_USD_POR_MILHAO_TOKENS,
                    "teto_seguranca_configurado_tokens": consumo_jev.get("teto_seguranca_tokens_jev", 8_000_000),
                    "tokens_consumidos_lote_500_medidos": tokens_jev_reais,
                    "chamadas_http_reais": consumo_jev.get("chamadas_http_reais_realizadas", 0),
                    "hits_cache_nivel_1": consumo_jev.get("hits_cache_jev_nivel_1", 0),
                    "custo_calculado_usd": custo_jev_real_usd
                },
                "camada_2_embeddings_e_indice_faiss_derivado": {
                    "tipo_medicao": "MEDIDO_EXECUCAO_LOCAL_CPU",
                    "modelo": "feature-hashing-bulas-1024d-v1 (GeradorEmbeddingsBula)",
                    "total_vetores_gerados_lote_500": indice_info.get("total_chunks_indexados", 0),
                    "latencia_medida_ms": indice_info.get("latencia_geracao_embeddings_ms", 0.0),
                    "custo_api_externa_usd": 0.0
                },
                "camada_3_geracao_e_extracao_minimax_opencode_go": {
                    "tipo_medicao": "ORCAMENTO_ASSINATURA_MENSAL_FIXA_E_SIMULACAO_EQUIVALENTE_POR_TOKEN",
                    "modelo_configurado": "minimax-m3 (OpenCode Go) / extrator estruturado local no lote",
                    "tokens_entrada_sem_jev_estimados_lote_500": tokens_orig_estimados,
                    "tokens_entrada_apos_jev_estimados_lote_500": tokens_idx_estimados,
                    "tokens_entrada_poupados_pelo_jev_lote_500": tokens_poupados_entrada_gerador,
                    "simulacao_equivalente_sem_jev_usd_a_0_30_por_1m": round((tokens_orig_estimados / 1_000_000.0) * 0.30, 4),
                    "simulacao_equivalente_com_jev_usd_a_0_30_por_1m": round((tokens_idx_estimados / 1_000_000.0) * 0.30, 4),
                    "nota_orcamentaria_obrigatoria": (
                        "A economia de tokens de entrada reduz latência, janela de contexto e consumo das franquias "
                        "de requisições de 5h/semanal/mensal do plano OpenCode Go, mas NÃO reduz automaticamente "
                        "o valor fixo da mensalidade da assinatura Go."
                    )
                },
                "camada_4_verificacao_factual_nli_e_coerencia": {
                    "tipo_medicao": "MEDIDO_EXECUCAO_LOCAL",
                    "modelo_regras": "nli-ptbr-bulas-auditor-v1.0 + ValidadorCoerenciaFontesDirecao",
                    "total_candidatas_auditadas_lote": dados_t48.get("contabilidade_fontes_e_relacoes", {}).get(
                        "total_candidatas_extraidas_avaliadas", 0
                    ),
                    "pares_confirmados_persistidos": dados_t48.get("contabilidade_fontes_e_relacoes", {}).get(
                        "pares_interacao_confirmada", 0
                    ),
                    "latencia_lote_verificacao_s": dados_t48.get("latencia_execucao_t48_s", 0.0),
                    "custo_api_externa_usd": 0.0
                },
                "camada_5_caches_sqlite_3_niveis": {
                    "hits_cache_nivel_1_jev": consumo_jev.get("hits_cache_jev_nivel_1", 0),
                    "taxa_reuso_cache_nivel_3_segunda_passagem": dados_t48.get(
                        "contabilidade_fontes_e_relacoes", {}
                    ).get("taxa_reuso_segunda_passagem")
                }
            }
        }

        self.caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        self.caminho_saida.write_text(
            json.dumps(relatorio, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        return relatorio


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--publicar-langsmith", action="store_true")
    ap.add_argument("--t58", action="append", default=[])
    ap.add_argument("--t48", default=str(RELATORIO_EXTRACAO_LOTE_T48))
    ap.add_argument("--saida", default=str(RELATORIO_AVALIACAO_T81))
    args = ap.parse_args()
    av = AvaliadorLangSmithCustosT81(
        relatorios_t58=[Path(x) for x in args.t58] or None,
        caminho_relatorio_t48=Path(args.t48),
        caminho_saida=Path(args.saida),
        publicar_langsmith=args.publicar_langsmith
    )
    rel = av.gerar_relatorio_avaliacao_e_custos()
    exp = rel["experimentos_langsmith_qualidade_e_trajetoria"]
    c1 = rel["custos_por_camada_medidos_vs_estimados"]["camada_1_triagem_jev_typesafe_real"]
    print(
        f"[CONCLUÍDO t81] Casos={exp['total_casos_executados']} | "
        f"Qualidade={exp['score_medio_qualidade']*100:.1f}% | "
        f"Trajetória={exp['score_medio_trajetoria']*100:.1f}% | "
        f"Custo Jev calculado por tokens=US$ {c1['custo_calculado_usd']:.4f} ({c1['tokens_consumidos_lote_500_medidos']} tokens)"
    )
