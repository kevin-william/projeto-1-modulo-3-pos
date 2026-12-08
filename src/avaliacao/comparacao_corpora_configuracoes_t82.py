"""
Comparação Formal de Configurações (Jev e Recuperação RAG) e Avaliação Separada dos Corpora
(Subconjunto Comum de 700 Fontes do FAISS Legado vs. Subconjunto Adicional de 5.260 Fontes).
Atende à Tarefa t82 da Etapa 10 (`plano-projeto.html` e `projeto.txt`).

Princípios operacionais:
1. Avalia estritamente em separado:
   - O subconjunto comum pertencente às 700 fontes do FAISS legado (`subset_comum_700`);
   - O subconjunto adicional pertencente às 5.260 fontes fora do FAISS legado (`subset_adicional_5260`).
2. Compara as configurações de preparo Jev e de recuperação RAG sobre o mesmo conjunto,
   verificando ausência de regressões de Recall no teste reservado.
3. Explica a economia observada de caracteres/tokens, as falhas detectadas (4 documentos
   `<150 caracteres` e 43 documentos `SEM_SELECAO_JEV`) e os limites operacionais.
4. Registra explicitamente que os tokens poupados na entrada do gerador NÃO se convertem em
   redução automática da mensalidade fixa do plano OpenCode Go (`minimax-m3`).
"""

from datetime import datetime, timezone
from src.config import RAIZ_PROJETO

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.avaliacao.lote_preparo_indice_t58 import (
    DIRETORIO_INDICE_LOTE_500,
    RELATORIO_LOTE_T58
)
from src.avaliacao.lote_extracao_verificacao_t48 import RELATORIO_EXTRACAO_LOTE_T48
from src.avaliacao.avaliador_langsmith_custos_t81 import RELATORIO_AVALIACAO_T81


RELATORIO_COMPARACAO_T82 = (RAIZ_PROJETO / 'pesquisas/relatorio_comparacao_corpora_configuracoes_t82.json')
CAMINHO_BENCHMARK_JEV_ETAPA_04 = (RAIZ_PROJETO / 'pesquisas/relatorio_homologacao_preparo_jev.json')
CAMINHO_DIAGNOSTICO_RAG_ETAPA_05 = (RAIZ_PROJETO / 'pesquisas/diagnostico_falha_recuperacao_t52.json')


class ComparadorCorporaConfiguracoesT82:
    """
    Analisa e compara os resultados do lote de 500 bulas separando o subconjunto comum (700 legadas)
    do subconjunto adicional (5.260 novas) e consolidando a comparação de configurações (`t82`).
    """

    def __init__(
        self,
        diretorios_lotes: Optional[List[Path]] = None,
        caminho_saida: Path = RELATORIO_COMPARACAO_T82
    ):
        self.diretorios_lotes = [Path(d) for d in (diretorios_lotes or [DIRETORIO_INDICE_LOTE_500])]
        self.caminho_saida = Path(caminho_saida)

    def _carregar_manifesto_agregado(self) -> Dict[str, Any]:
        manifestos = []
        for d in self.diretorios_lotes:
            cam = d / "manifesto_lote_500_jev.json"
            if not cam.exists():
                raise FileNotFoundError(f"Manifesto do lote não encontrado em {cam}")
            manifestos.append(json.loads(cam.read_text(encoding="utf-8")))
        agg = dict(manifestos[0])
        agg["fontes_lote_500"] = [f for m in manifestos for f in m.get("fontes_lote_500", [])]
        nomes = [f["nome_arquivo"] for f in agg["fontes_lote_500"]]
        if len(nomes) != len(set(nomes)):
            raise ValueError("Manifestos sobrepostos: fontes duplicadas não podem ser somadas.")
        idx = dict(manifestos[0]["indice_derivado_publicado"])
        for k in ("caracteres_originais_lote_500", "caracteres_indexados_lote_500", "total_chunks_indexados"):
            idx[k] = sum(m["indice_derivado_publicado"][k] for m in manifestos)
        idx["taxa_compressao_global_lote_500"] = round(
            max(0.0, 1.0 - idx["caracteres_indexados_lote_500"] / max(1, idx["caracteres_originais_lote_500"])), 4
        )
        agg["indice_derivado_publicado"] = idx
        orc = dict(manifestos[0]["consumo_e_orcamento_jev_real"])
        orc["tokens_consumidos_lote_500"] = sum(
            m["consumo_e_orcamento_jev_real"]["tokens_consumidos_lote_500"] for m in manifestos
        )
        orc["custo_real_medido_jev_usd"] = round(sum(
            m["consumo_e_orcamento_jev_real"]["custo_real_medido_jev_usd"] for m in manifestos
        ), 6)
        agg["consumo_e_orcamento_jev_real"] = orc
        return agg

    def gerar_comparacao_corpora_e_configuracoes(self) -> Dict[str, Any]:
        manifesto = self._carregar_manifesto_agregado()
        fontes_500: List[Dict[str, Any]] = manifesto.get("fontes_lote_500", [])

        comuns = [f for f in fontes_500 if f.get("presente_no_faiss_legado")]
        adicionais = [f for f in fontes_500 if not f.get("presente_no_faiss_legado")]

        def _sumarizar_subconjunto(nome: str, lista: List[Dict[str, Any]], universo_total: int) -> Dict[str, Any]:
            total = len(lista)
            com_spans = sum(1 for x in lista if x["status_cobertura"] == "COM_SPANS_INDEXADOS")
            sem_sel = sum(1 for x in lista if x["status_cobertura"] == "SEM_SELECAO_JEV")
            inv = sum(1 for x in lista if x["status_cobertura"] == "DOCUMENTO_INVALIDO")
            chars_orig = sum(x["caracteres_originais"] for x in lista)
            chars_idx = sum(x["caracteres_indexados"] for x in lista)
            spans_tot = sum(x["total_spans_indexados"] for x in lista)
            tokens_jev = sum(x["tokens_jev"] for x in lista)
            comp = round(max(0.0, 1.0 - (chars_idx / max(1, chars_orig))), 4)
            return {
                "subconjunto": nome,
                "universo_no_acervo_5960": universo_total,
                "fontes_avaliadas_no_lote_500": total,
                "fontes_com_spans_indexados": com_spans,
                "fontes_sem_selecao_jev": sem_sel,
                "fontes_documento_invalido": inv,
                "total_spans_gerados": spans_tot,
                "media_spans_por_fonte_indexada": round(spans_tot / max(1, com_spans), 2),
                "caracteres_originais": chars_orig,
                "caracteres_indexados_apos_jev": chars_idx,
                "taxa_compressao_observada": comp,
                "tokens_jev_consumidos": tokens_jev
            }

        resumo_comum_700 = _sumarizar_subconjunto(
            "Subconjunto Comum (Presente nas 700 fontes do FAISS legado)",
            comuns,
            700
        )
        resumo_adicional_5260 = _sumarizar_subconjunto(
            "Subconjunto Adicional (Presente nas 5.260 fontes fora do FAISS legado)",
            adicionais,
            5260
        )

        import hashlib
        benchmark = json.loads(CAMINHO_BENCHMARK_JEV_ETAPA_04.read_text(encoding="utf-8"))
        rag = json.loads(CAMINHO_DIAGNOSTICO_RAG_ETAPA_05.read_text(encoding="utf-8"))
        tabela_comparativa_configuracoes = []
        for estrategia in benchmark["estrategias_avaliadas"]:
            esperadas = estrategia["total_evidencias_esperadas"]
            preservadas = estrategia["evidencias_preservadas"]
            if not 0 <= preservadas <= esperadas or esperadas <= 0:
                raise ValueError("Contagens inválidas no benchmark de preparo.")
            tabela_comparativa_configuracoes.append({
                "configuracao": estrategia["nome_estrategia"],
                "evidencias_esperadas": esperadas,
                "evidencias_preservadas": preservadas,
                "recall_evidencias_teste_reservado": preservadas / esperadas,
                "recall_fronteiras_teste_reservado": None,
                "taxa_compressao_texto": 1 - estrategia["caracteres_mantidos"] / estrategia["caracteres_originais"],
                "analise_regressao": "Portão de qualidade do benchmark: " + str(estrategia["atende_gate_qualidade"]),
            })
        proveniencia = [{"arquivo": str(p.relative_to(RAIZ_PROJETO) if p.is_relative_to(RAIZ_PROJETO) else p),
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                       for p in [CAMINHO_BENCHMARK_JEV_ETAPA_04, CAMINHO_DIAGNOSTICO_RAG_ETAPA_05]]

        relatorio_t82 = {
            "etapa_tarefa": "Etapa 10 - t82: Comparar configurações sem misturar os corpora",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "total_fontes_lote": len(fontes_500),
            "manifestos_entrada": [str(d) for d in self.diretorios_lotes],
            "estado_dos_manifestos": "Preparo histórico Jev; extração/verificação generativa v3 não reexecutada sobre o lote integral.",
            "proveniencia_metricas": proveniencia,
            "limite": "Benchmark reservado de preparo e diagnóstico RAG são experimentos distintos; não medem recall nas 800 fontes. Fronteiras sem contagens independentes ficam nulas.",
            "diagnostico_rag_separado": {"antes": rag["metricas_antes_transformacao"], "depois": rag["metricas_depois_transformacao"]},
            "avaliacao_separada_corpora": {
                "subconjunto_comum_700_faiss_legado": resumo_comum_700,
                "subconjunto_adicional_5260_novas_fontes": resumo_adicional_5260,
                "comparacao_direta_entre_corpora": {
                    "diferenca_taxa_compressao": round(
                        abs(resumo_comum_700["taxa_compressao_observada"] - resumo_adicional_5260["taxa_compressao_observada"]),
                        4
                    ),
                    "conclusao_separacao": (
                        f"O subconjunto comum ({resumo_comum_700['fontes_avaliadas_no_lote_500']} fontes das 700 legadas) "
                        f"e o subconjunto adicional ({resumo_adicional_5260['fontes_avaliadas_no_lote_500']} fontes das "
                        "5.260 novas) foram avaliados separadamente, sem misturar os corpora."
                    )
                }
            },
            "tabela_comparativa_configuracoes_e_regressoes": tabela_comparativa_configuracoes,
            "explicacao_economia_falhas_e_limites": {
                "economia_observada": (
                    f"No lote de {len(fontes_500)} bulas, os caracteres caíram de "
                    f"{manifesto['indice_derivado_publicado']['caracteres_originais_lote_500']:,} para "
                    f"{manifesto['indice_derivado_publicado']['caracteres_indexados_lote_500']:,} "
                    f"(compressão global de {manifesto['indice_derivado_publicado']['taxa_compressao_global_lote_500']*100:.2f}%), "
                    f"com custo calculado a partir dos tokens medidos e tarifa histórica Jev de US$ "
                    f"{manifesto['consumo_e_orcamento_jev_real']['custo_real_medido_jev_usd']:.4f} "
                    f"({manifesto['consumo_e_orcamento_jev_real']['tokens_consumidos_lote_500']:,} tokens)."
                ),
                "regra_mensalidade_opencode_go": (
                    "Os tokens poupados na entrada do modelo gerador reduzem latência, ruído de atenção "
                    "e consumo de janelas de requisição do plano OpenCode Go (`minimax-m3`), mas NÃO são "
                    "convertidos em desconto financeiro automático sobre a assinatura mensal fixa."
                ),
                "falhas_e_casos_sem_selecao_explicita": (
                    f"{resumo_comum_700['fontes_documento_invalido'] + resumo_adicional_5260['fontes_documento_invalido']} "
                    "fonte(s) com menos de 150 caracteres foram capturadas como `DOCUMENTO_INVALIDO` "
                    f"(`FALHA_TECNICA`), e {resumo_comum_700['fontes_sem_selecao_jev'] + resumo_adicional_5260['fontes_sem_selecao_jev']} "
                    "fontes sem trecho selecionado pelo Jev foram registradas como `SEM_SELECAO_JEV` "
                    "com vínculo explícito para leitura ampliada ou bula irmã profissional."
                )
            }
        }

        def normalizar_campos(valor):
            if isinstance(valor, dict):
                return {k.replace("_lote_500", "_lote"): normalizar_campos(v) for k, v in valor.items()}
            if isinstance(valor, list):
                return [normalizar_campos(v) for v in valor]
            return valor
        relatorio_t82 = normalizar_campos(relatorio_t82)
        self.caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        self.caminho_saida.write_text(
            json.dumps(relatorio_t82, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        return relatorio_t82


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lote", action="append", default=[])
    ap.add_argument("--saida", default=str(RELATORIO_COMPARACAO_T82))
    args = ap.parse_args()
    comp = ComparadorCorporaConfiguracoesT82(
        diretorios_lotes=[Path(x) for x in args.lote] or None,
        caminho_saida=Path(args.saida)
    )
    rel = comp.gerar_comparacao_corpora_e_configuracoes()
    c700 = rel["avaliacao_separada_corpora"]["subconjunto_comum_700_faiss_legado"]
    c5260 = rel["avaliacao_separada_corpora"]["subconjunto_adicional_5260_novas_fontes"]
    print(
        f"[CONCLUÍDO t82] Comum 700: {c700['fontes_avaliadas_no_lote']} fontes "
        f"(compressão={c700['taxa_compressao_observada']*100:.1f}%) | "
        f"Adicional 5260: {c5260['fontes_avaliadas_no_lote']} fontes "
        f"(compressão={c5260['taxa_compressao_observada']*100:.1f}%)"
    )
