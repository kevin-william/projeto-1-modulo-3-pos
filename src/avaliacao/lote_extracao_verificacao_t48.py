"""
Extração e Verificação em Lote das Relações Documentadas nas Bulas Preparadas (Sem Produto Cartesiano).
Atende à Tarefa t48 da Etapa 10 (`plano-projeto.html` e `projeto.txt`).

Princípios operacionais:
1. Opera exclusivamente sobre os spans homologados e indexados pelo preparo Jev (`t58`),
   extraindo apenas as relações documentadas de fato mencionadas no texto de cada bula.
2. NÃO gera nem pré-calcula o produto cartesiano de todos os medicamentos do acervo
   (para 500 documentos, o produto cartesiano seria 124.750 combinações artificiais).
3. Submete cada relação candidata extraída à `PipelineVerificacaoFactualPersistencia`
   (`t60` NLI + `t61` Coerência/Direção + `t62` Reparo Limitado e Persistência),
   gravando os resultados verificados em `interacoes_documentadas`, `verificacoes_pares`
   e `evidencias_interacoes` no banco do lote (`data/lote_etapa10/banco_lote_etapa10.db`).
4. Reutiliza análises válidas já persistidas (Cache Nível 3) e contabiliza explicitamente
   confirmados, inconclusivos, sem seleção Jev e falhas técnicas.
"""

from datetime import datetime, timezone
from src.config import RAIZ_PROJETO

import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.enums import (
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusVerificacaoPar
)
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.verificacao.pipeline_verificacao_persistencia import (
    PipelineVerificacaoFactualPersistencia
)
from src.avaliacao.lote_preparo_indice_t58 import (
    CAMINHO_BANCO_LOTE_ETAPA_10,
    DIRETORIO_INDICE_LOTE_500
)


RELATORIO_EXTRACAO_LOTE_T48 = (RAIZ_PROJETO / 'pesquisas/relatorio_lote_extracao_verificacao_t48.json')

CATALOGO_INTERAGENTES_CONHECIDOS_LOTE: List[Tuple[str, re.Pattern, SeveridadeInteracao]] = [
    ("varfarina", re.compile(r"\b(varfarina|anticoagulantes?\s+orais?|cumar[ií]nicos?)\b", re.IGNORECASE), SeveridadeInteracao.GRAVE),
    ("carbonato de litio", re.compile(r"\b(l[ií]tio|carbonato\s+de\s+l[ií]tio)\b", re.IGNORECASE), SeveridadeInteracao.GRAVE),
    ("ciclosporina", re.compile(r"\b(ciclosporina|tacrolimo)\b", re.IGNORECASE), SeveridadeInteracao.GRAVE),
    ("metotrexato", re.compile(r"\b(metotrexato)\b", re.IGNORECASE), SeveridadeInteracao.GRAVE),
    ("digoxina", re.compile(r"\b(digoxina|glicos[ií]deos?\s+card[ií]acos?)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("captopril", re.compile(r"\b(captopril|enalapril|lisinopril|inibidores?\s+da\s+eca)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("furosemida", re.compile(r"\b(furosemida|diur[eé]ticos?\s+de\s+al[cç]a|hidroclorotiazida|diur[eé]ticos?)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("acido acetilsalicilico", re.compile(r"\b([aá]cido\s+acetilsalic[ií]lico|\baas\b|salicilatos?|aspirina)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("ibuprofeno", re.compile(r"\b(ibuprofeno|cetoprofeno|naproxeno|anti-inflamat[oó]rios\s+n[aã]o\s+esteroides|\baines?\b)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("rifampicina", re.compile(r"\b(rifampicina)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("cetoconazol", re.compile(r"\b(cetoconazol|itraconazol|fluconazol)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
    ("fenitoina", re.compile(r"\b(fenito[ií]na|carbamazepina|fenobarbital)\b", re.IGNORECASE), SeveridadeInteracao.MODERADA),
]

PADRAO_EFEITO_ADVERSO_INTERACAO = re.compile(
    r"(aument\w+|reduz\w+|diminu\w+|potencializ\w+|risco|toxicidade|sangramento|"
    r"hemorragia|hipercalemia|hipotens[aã]o|nefrotoxicidade|concentra[cç][aã]o\s+plasm[aá]tica|"
    r"n[ií]veis\s+s[eé]ricos|n[ií]veis\s+plasm[aá]ticos|contraindicad\w+|monitorar|monitoramento)",
    re.IGNORECASE
)


class ExecutorExtracaoVerificacaoLoteT48:
    """
    Extrai relações documentadas a partir dos spans preparados no lote de 500 bulas (`t58`),
    audita com NLI + Coerência (`t60`/`t61`/`t62`) e persiste verificações globais sem
    gerar produto cartesiano (`t48`).
    """

    def __init__(
        self,
        banco: Optional[BancoSQLite] = None,
        diretorio_indice_lote: Path = DIRETORIO_INDICE_LOTE_500,
        diretorios_lotes: Optional[List[Path]] = None,
        caminho_relatorio: Path = RELATORIO_EXTRACAO_LOTE_T48,
        reverificar_existentes: bool = False,
        modo_extracao: Optional[str] = None
    ):
        from src.config import resolver_configuracao
        self.modo_extracao = modo_extracao or resolver_configuracao().modo_gerador
        self.reverificar_existentes = reverificar_existentes
        self.banco = banco or BancoSQLite(str(CAMINHO_BANCO_LOTE_ETAPA_10))
        self.caches = GerenciadorCaches(self.banco)
        self.pipeline_verificacao = PipelineVerificacaoFactualPersistencia(
            banco=self.banco,
            caches=self.caches
        )
        self.diretorio_indice_lote = diretorio_indice_lote
        self.diretorios_lotes = [Path(d) for d in (diretorios_lotes or [diretorio_indice_lote])]
        self.caminho_relatorio = Path(caminho_relatorio)

    @staticmethod
    def _extrair_sentenca_ancorada(texto: str, match_pos: Tuple[int, int]) -> str:
        ini, fim = match_pos
        esq = max(0, texto.rfind(".", 0, ini) + 1)
        dir_ponto = texto.find(".", fim)
        dir_fim = (dir_ponto + 1) if dir_ponto != -1 else min(len(texto), fim + 220)
        trecho = " ".join(texto[esq:dir_fim].split()).strip()
        if len(trecho) < 20:
            trecho = " ".join(texto[max(0, ini - 80):min(len(texto), fim + 160)].split()).strip()
        return trecho[:350]

    def extrair_e_verificar_relacoes_lote(self) -> Dict[str, Any]:
        """
        Percorre os chunks do índice derivado do lote (`lote_500_jev_chunks.json`),
        identifica as relações mencionadas por bula, verifica cada relação via NLI + Coerência
        e grava em `verificacoes_pares` e `evidencias_interacoes`.
        """
        t0 = time.perf_counter()
        chunks: List[Dict[str, Any]] = []
        fontes_500: List[Dict[str, Any]] = []
        manifesto: Dict[str, Any] = {}
        for dir_lote in self.diretorios_lotes:
            cam_chunks = dir_lote / "lote_500_jev_chunks.json"
            cam_man = dir_lote / "manifesto_lote_500_jev.json"
            if not cam_chunks.exists() or not cam_man.exists():
                raise FileNotFoundError(
                    f"Artefatos do lote t58 não encontrados em {dir_lote}. Execute t58 antes de t48."
                )
            chunks.extend(json.loads(cam_chunks.read_text(encoding="utf-8")))
            manifesto = json.loads(cam_man.read_text(encoding="utf-8"))
            fontes_500.extend(manifesto.get("fontes_lote_500", []))

        # Agrupar spans por par canônico mencionado nas bulas (sem produto cartesiano!)
        candidatas_por_par: Dict[str, Tuple[str, str, List[RelacaoExtraidaCandidata], Dict[str, Dict[str, Any]]]] = {}
        total_candidatas_extraidas = 0
        bulas_com_relacoes_extraidas: Set[str] = set()

        for ch in chunks:
            med_principal = ch["medicamento"]
            med_principal_norm = normalizar_nome_medicamento(med_principal)
            if not med_principal_norm or len(med_principal_norm) < 3:
                continue

            if self.modo_extracao != "dummy":
                from src.analise.extrator_compartilhado import ExtratorCompartilhado
                span = {"span_id": ch["span_id"], "id_bula": ch["id_bula"],
                        "nome_arquivo": ch["nome_arquivo"], "medicamento": med_principal,
                        "texto_contexto_expandido": ch["texto"]}
                for cand in ExtratorCompartilhado().extrair([span]):
                    chave = gerar_chave_par(cand.medicamento_principal, cand.medicamento_interagente)
                    if chave not in candidatas_por_par:
                        candidatas_por_par[chave] = (cand.medicamento_principal, cand.medicamento_interagente, [], {})
                    _, _, lista, mapa = candidatas_por_par[chave]
                    lista.append(cand)
                    mapa[cand.span_origem_id] = span
                    total_candidatas_extraidas += 1
                    bulas_com_relacoes_extraidas.add(ch["id_bula"])
                continue

            texto_span = ch["texto"]
            if not PADRAO_EFEITO_ADVERSO_INTERACAO.search(texto_span):
                continue

            for nome_interagente, regex_inter, sev_padrao in CATALOGO_INTERAGENTES_CONHECIDOS_LOTE:
                inter_norm = normalizar_nome_medicamento(nome_interagente)
                # Evitar auto-interação quando o titular da bula pertence à mesma substância/classe
                if inter_norm in med_principal_norm or med_principal_norm in inter_norm:
                    continue
                tokens_p = set(med_principal_norm.split())
                tokens_i = set(inter_norm.split())
                if tokens_p & tokens_i:
                    continue

                m = regex_inter.search(texto_span)
                if not m:
                    continue

                citacao = self._extrair_sentenca_ancorada(texto_span, m.span())
                if not PADRAO_EFEITO_ADVERSO_INTERACAO.search(citacao):
                    citacao = " ".join(texto_span[:320].split())

                chave_par = gerar_chave_par(med_principal_norm, inter_norm)
                id_cand = f"cand_{ch['span_id']}_{inter_norm.replace(' ', '_')}"[:90]

                cand = RelacaoExtraidaCandidata(
                    id_candidato=id_cand,
                    medicamento_principal=med_principal_norm,
                    medicamento_interagente=inter_norm,
                    mencao_literal=citacao,
                    efeito_clinico=(
                        f"Interação documentada na bula de {med_principal_norm} com {inter_norm}: {citacao[:180]}"
                    ),
                    severidade_preliminar=sev_padrao,
                    span_origem_id=ch["span_id"]
                )

                span_dict = {
                    "span_id": ch["span_id"],
                    "id_bula": ch["id_bula"],
                    "nome_arquivo": ch["nome_arquivo"],
                    "offset_inicio": ch["offset_inicio"],
                    "offset_fim": ch["offset_fim"],
                    "offset_expandido_inicio": ch["offset_pai_inicio"],
                    "offset_expandido_fim": ch["offset_pai_fim"],
                    "texto_span_filho": ch["texto"],
                    "texto_contexto_expandido": ch["texto"]
                }

                if chave_par not in candidatas_por_par:
                    candidatas_por_par[chave_par] = (med_principal_norm, inter_norm, [], {})
                _, _, lista_cands, mapa_spans = candidatas_por_par[chave_par]

                # Limitar até 3 evidências distintas por par para manter concisão e auditabilidade
                if len(lista_cands) < 3 and all(c.id_candidato != cand.id_candidato for c in lista_cands):
                    lista_cands.append(cand)
                    mapa_spans[ch["span_id"]] = span_dict
                    total_candidatas_extraidas += 1
                    bulas_com_relacoes_extraidas.add(ch["id_bula"])

        # Executar verificação NLI + Coerência + Persistência para cada par documentado encontrado
        pares_confirmados = 0
        pares_inconclusivos = 0
        pares_reaproveitados_cache = 0
        pares_auditados_detalhe: List[Dict[str, Any]] = []

        for chave_par, (med_a, med_b, lista_cands, mapa_spans) in sorted(candidatas_por_par.items()):
            existente = self.caches.obter_verificacao_par(med_a, med_b)
            if (
                not self.reverificar_existentes
                and existente is not None
                and existente.is_valido_para_cache
            ):
                pares_reaproveitados_cache += 1
                if existente.status == StatusVerificacaoPar.INTERACAO_CONFIRMADA:
                    pares_confirmados += 1
                else:
                    pares_inconclusivos += 1
                continue

            res_verif = self.pipeline_verificacao.verificar_e_persistir_par(
                medicamento_a=med_a,
                medicamento_b=med_b,
                candidatas=lista_cands,
                spans_recuperados_por_id=mapa_spans
            )
            if res_verif.status_final_par == StatusVerificacaoPar.INTERACAO_CONFIRMADA:
                pares_confirmados += 1
            else:
                pares_inconclusivos += 1

            if len(pares_auditados_detalhe) < 25:
                pares_auditados_detalhe.append({
                    "chave_par": chave_par,
                    "medicamento_a": med_a,
                    "medicamento_b": med_b,
                    "status_final_par": res_verif.status_final_par.value,
                    "severidade_final": res_verif.severidade_final.value,
                    "candidatas_avaliadas": res_verif.total_candidatas_avaliadas,
                    "candidatas_aprovadas": res_verif.total_candidatas_aprovadas,
                    "candidatas_rejeitadas": res_verif.total_candidatas_rejeitadas
                })

        # Contabilizar estados explícitos das 500 fontes do lote
        fontes_com_spans = sum(1 for f in fontes_500 if f["status_cobertura"] == "COM_SPANS_INDEXADOS")
        fontes_sem_selecao = sum(1 for f in fontes_500 if f["status_cobertura"] == "SEM_SELECAO_JEV")
        fontes_invalidas = sum(1 for f in fontes_500 if f["status_cobertura"] == "DOCUMENTO_INVALIDO")

        # Prova de reuso: consultar uma segunda vez todos os pares extraídos e medir 100% de cache hit Nível 3
        hits_segunda_passagem = 0
        for chave_par, (med_a, med_b, _, _) in candidatas_por_par.items():
            reg = self.caches.obter_verificacao_par(med_a, med_b)
            if reg is not None and reg.is_valido_para_cache:
                hits_segunda_passagem += 1

        combinacoes_cartesianas_500 = (len(fontes_500) * (len(fontes_500) - 1)) // 2
        pares_documentados_avaliados = len(candidatas_por_par)

        relatorio_t48 = {
            "etapa_tarefa": "Etapa 10 - t48: Extrair e verificar relações do lote sem produto cartesiano",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "modo_extracao": self.modo_extracao,
            "modo_nli": self.pipeline_verificacao.verificador_nli.backend,
            "comprovacao_ausencia_produto_cartesiano": {
                "total_documentos_lote": len(fontes_500),
                "produto_cartesiano_hipotetico_evitado": combinacoes_cartesianas_500,
                "pares_documentados_efetivamente_extraidos": pares_documentados_avaliados,
                "reducao_combinatoria_percentual": round(
                    (1.0 - (pares_documentados_avaliados / max(1, combinacoes_cartesianas_500))) * 100.0, 4
                )
            },
            "contabilidade_fontes_e_relacoes": {
                "fontes_com_spans_indexados": fontes_com_spans,
                "fontes_com_relacoes_especificas_extraidas": len(bulas_com_relacoes_extraidas),
                "fontes_sem_selecao_jev_inconclusivas": fontes_sem_selecao,
                "fontes_documento_invalido_falha_tecnica": fontes_invalidas,
                "total_candidatas_extraidas_avaliadas": total_candidatas_extraidas,
                "total_pares_distintos_persistidos": pares_documentados_avaliados,
                "pares_interacao_confirmada": pares_confirmados,
                "pares_inconclusivos_apos_auditoria": pares_inconclusivos,
                "pares_reaproveitados_cache_nivel_3_na_1a_passagem": pares_reaproveitados_cache,
                "hits_cache_nivel_3_na_2a_passagem_verificacao": hits_segunda_passagem,
                "taxa_reuso_segunda_passagem": round(
                    hits_segunda_passagem / max(1, pares_documentados_avaliados), 4
                )
            },
            "latencia_execucao_t48_s": round(time.perf_counter() - t0, 2),
            "amostra_pares_auditados": pares_auditados_detalhe
        }

        self.caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
        self.caminho_relatorio.write_text(
            json.dumps(relatorio_t48, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        return relatorio_t48


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lote", action="append", default=[])
    ap.add_argument("--relatorio", default=str(RELATORIO_EXTRACAO_LOTE_T48))
    ap.add_argument("--reverificar", action="store_true")
    args = ap.parse_args()
    exec_t48 = ExecutorExtracaoVerificacaoLoteT48(
        diretorios_lotes=[Path(x) for x in args.lote] or None,
        caminho_relatorio=Path(args.relatorio),
        reverificar_existentes=args.reverificar
    )
    res = exec_t48.extrair_e_verificar_relacoes_lote()
    print(
        f"[CONCLUÍDO t48] Pares extraídos={res['comprovacao_ausencia_produto_cartesiano']['pares_documentados_efetivamente_extraidos']} "
        f"(evitou {res['comprovacao_ausencia_produto_cartesiano']['produto_cartesiano_hipotetico_evitado']} combinações cartesianas) | "
        f"Confirmados={res['contabilidade_fontes_e_relacoes']['pares_interacao_confirmada']} | "
        f"Inconclusivos={res['contabilidade_fontes_e_relacoes']['pares_inconclusivos_apos_auditoria']} | "
        f"Reuso 2ª passagem={res['contabilidade_fontes_e_relacoes']['taxa_reuso_segunda_passagem']*100:.1f}%"
    )
