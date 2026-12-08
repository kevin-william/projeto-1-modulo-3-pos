"""
Gerenciador dos Três Níveis de Cache e Controle de Concorrência/Trabalho.
Atende à Tarefa t46 da Etapa 03.
"""

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from pathlib import Path
from src.config import TXT_BULAS_DIR

from src.contracts.enums import (
    StatusVerificacaoPar,
    MotivoInconclusivo,
    DecisaoJevClasse,
    StatusPreparo,
    ClassificacaoNLI,
    SeveridadeInteracao
)
from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.pipeline2a_preparo import (
    ClassificacaoJevItem,
    PreparoBulaRegistro,
    SpanDocumental
)
from src.contracts.pipeline2b_analise import (
    VerificacaoParRegistro,
    EvidenciaInteracao
)
from src.persistencia.banco_sqlite import BancoSQLite


class GerenciadorCaches:
    """
    Controla os 3 níveis de cache e garante concorrência e idempotência:
    - Nível 1: Cache de decisões Jev (por hash de contexto, pergunta e versão)
    - Nível 2: Cache de preparo documental e índice derivado (por versão)
    - Nível 3: Cache relacional de verificação de par canônico (com evidências)
    """

    def __init__(self, banco: BancoSQLite, diretorio_txt: Optional[Path] = None):
        self.banco = banco
        self.diretorio_txt = Path(diretorio_txt or TXT_BULAS_DIR).resolve()

    @staticmethod
    def gerar_hash_contexto(texto: str) -> str:
        """Gera SHA-256 do trecho avaliado pelo Jev."""
        return hashlib.sha256(texto.encode("utf-8")).hexdigest()

    # ==========================================================================
    # CACHE NÍVEL 1: DECISÕES JEV
    # ==========================================================================

    def obter_classificacao_jev(
        self,
        hash_contexto: str,
        pergunta_id: str,
        versao_jev: str
    ) -> Optional[ClassificacaoJevItem]:
        if versao_jev.startswith("jev-v4:"):
            with self.banco.transacao() as conn:
                row = conn.execute("SELECT item_json FROM classificacoes_jev_v4 WHERE "
                                   "hash_contexto=? AND pergunta_id=? AND namespace=?",
                                   (hash_contexto, pergunta_id, versao_jev)).fetchone()
            if not row:
                return None
            try:
                item = ClassificacaoJevItem.model_validate_json(row[0])
            except ValueError:
                return None
            return item if self._origem_jev_valida(item, versao_jev) else None
        with self.banco.transacao() as conn:
            cursor = conn.execute(
                "SELECT span_id, decisao, probabilidade, motivo, tokens_consumidos "
                "FROM classificacoes_jev "
                "WHERE hash_contexto = ? AND pergunta_id = ? AND versao_jev = ?",
                (hash_contexto, pergunta_id, versao_jev)
            )
            row = cursor.fetchone()
            if not row:
                return None

            return ClassificacaoJevItem(
                span_id=row["span_id"],
                decisao=DecisaoJevClasse(row["decisao"]),
                probabilidade=row["probabilidade"],
                motivo=row["motivo"],
                tokens_consumidos=row["tokens_consumidos"]
            )

    def salvar_classificacao_jev(
        self,
        classificacao: ClassificacaoJevItem,
        id_bula: str,
        hash_contexto: str,
        pergunta_id: str,
        versao_jev: str
    ) -> None:
        if versao_jev.startswith("jev-v4:"):
            if not self._origem_jev_valida(classificacao, versao_jev):
                raise ValueError("Origem da classificação incompatível com o namespace do cache.")
            with self.banco.transacao() as conn:
                conn.execute("INSERT INTO classificacoes_jev_v4 VALUES (?, ?, ?, ?) "
                             "ON CONFLICT(hash_contexto, pergunta_id, namespace) DO UPDATE SET "
                             "item_json=excluded.item_json",
                             (hash_contexto, pergunta_id, versao_jev, classificacao.model_dump_json()))
            return
        id_classificacao = f"jev_{uuid.uuid4().hex[:12]}"
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO classificacoes_jev (id_classificacao, span_id, id_bula, hash_contexto, "
                "pergunta_id, decisao, probabilidade, motivo, tokens_consumidos, versao_jev) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(hash_contexto, pergunta_id, versao_jev) DO UPDATE SET "
                "probabilidade = excluded.probabilidade, decisao = excluded.decisao",
                (
                    id_classificacao,
                    classificacao.span_id,
                    id_bula,
                    hash_contexto,
                    pergunta_id,
                    classificacao.decisao.value,
                    classificacao.probabilidade,
                    classificacao.motivo,
                    classificacao.tokens_consumidos,
                    versao_jev
                )
            )

    @staticmethod
    def _origem_jev_valida(item, namespace):
        modo = namespace.split(":")[1]
        if item.modo_execucao != modo:
            return False
        if modo == "dummy":
            return item.recibo is None
        recibo = item.recibo or {}
        entrada, saida = recibo.get("input_tokens"), recibo.get("output_tokens")
        return (modo == "api" and recibo.get("origem_usage") == "resposta_nativa"
                and type(recibo.get("http_status")) is int and 200 <= recibo["http_status"] < 300
                and bool(recibo.get("id_local")) and bool(recibo.get("sha256_resposta"))
                and type(entrada) is int and type(saida) is int and min(entrada, saida) >= 0
                and entrada + saida == item.tokens_consumidos)

    # ==========================================================================
    # CACHE NÍVEL 2: PREPARO E ÍNDICE DE BULAS
    # ==========================================================================

    def obter_preparo_bula(
        self,
        id_bula: str,
        versao_segmentacao: str = "blocos-v1",
        versao_politica_jev: str = "jev-v1.0"
    ) -> Optional[PreparoBulaRegistro]:
        with self.banco.transacao() as conn:
            cursor = conn.execute(
                "SELECT id_preparo, id_bula, versao_segmentacao, versao_politica_jev, "
                "status, hash_manifesto_indice, timestamp, detalhes_falha "
                "FROM preparos_bulas "
                "WHERE id_bula = ? AND versao_segmentacao = ? AND versao_politica_jev = ?",
                (id_bula, versao_segmentacao, versao_politica_jev)
            )
            row = cursor.fetchone()
            if not row:
                return None

            # Recuperar nome_arquivo da tabela de bulas
            cursor_bula = conn.execute("SELECT nome_arquivo FROM bulas_fontes WHERE id_registro = ?", (id_bula,))
            row_bula = cursor_bula.fetchone()
            nome_arquivo = row_bula["nome_arquivo"] if row_bula else "arquivo_desconhecido.txt"

            return PreparoBulaRegistro(
                id_preparo=row["id_preparo"],
                id_bula=row["id_bula"],
                nome_arquivo=nome_arquivo,
                versao_segmentacao=row["versao_segmentacao"],
                versao_politica_jev=row["versao_politica_jev"],
                status=StatusPreparo(row["status"]),
                hash_manifesto_indice=row["hash_manifesto_indice"],
                detalhes_falha=row["detalhes_falha"]
            )

    def salvar_preparo_bula(self, preparo: PreparoBulaRegistro) -> None:
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO preparos_bulas (id_preparo, id_bula, versao_segmentacao, versao_politica_jev, "
                "status, hash_manifesto_indice, detalhes_falha) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id_bula, versao_segmentacao, versao_politica_jev) DO UPDATE SET "
                "status = excluded.status, hash_manifesto_indice = excluded.hash_manifesto_indice, "
                "detalhes_falha = excluded.detalhes_falha",
                (
                    preparo.id_preparo,
                    preparo.id_bula,
                    preparo.versao_segmentacao,
                    preparo.versao_politica_jev,
                    preparo.status.value,
                    preparo.hash_manifesto_indice,
                    preparo.detalhes_falha
                )
            )

    # ==========================================================================
    # CACHE NÍVEL 3: ANÁLISE RELACIONAL DE PAR E CONTROLE DE TRABALHO
    # ==========================================================================

    def obter_verificacao_par(
        self,
        med_a: str,
        med_b: str,
        versao_pipeline: Optional[str] = None
    ) -> Optional[VerificacaoParRegistro]:
        chave = gerar_chave_par(med_a, med_b)
        with self.banco.transacao() as conn:
            query = "SELECT chave_par, medicamento_a_norm, medicamento_b_norm, status, severidade, " \
                    "efeito_clinico, motivo_inconclusivo, versao_pipeline, timestamp, versao_regras_nli, versao_prompt " \
                    "FROM verificacoes_pares WHERE chave_par = ?"
            params = [chave]
            if versao_pipeline is None:
                from src.config import versao_analise
                versao_pipeline = versao_analise()
            if versao_pipeline:
                query += " AND versao_pipeline = ?"
                params.append(versao_pipeline)

            cursor = conn.execute(query, params)
            row = cursor.fetchone()
            if not row:
                return None

            # Carregar evidências vinculadas
            cursor_evi = conn.execute(
                "SELECT id_evidencia, id_bula, nome_arquivo, trecho_citado, nli_resultado, confianca, sha256_fonte "
                "FROM evidencias_interacoes WHERE chave_par = ?",
                (chave,)
            )
            evidencias = [
                EvidenciaInteracao(
                    id_evidencia=r["id_evidencia"],
                    id_bula=r["id_bula"],
                    nome_arquivo=r["nome_arquivo"],
                    trecho_citado=r["trecho_citado"],
                    sha256_fonte=r["sha256_fonte"],
                    nli_resultado=ClassificacaoNLI(r["nli_resultado"]),
                    score_confianca=r["confianca"]
                )
                for r in cursor_evi.fetchall()
            ]

            for ev in evidencias:
                if ev.sha256_fonte:
                    fonte = (self.diretorio_txt / ev.nome_arquivo).resolve()
                    if fonte.parent != self.diretorio_txt or not fonte.is_file() or hashlib.sha256(fonte.read_bytes()).hexdigest() != ev.sha256_fonte:
                        return None

            return VerificacaoParRegistro(
                chave_par=row["chave_par"],
                medicamento_a_norm=row["medicamento_a_norm"],
                medicamento_b_norm=row["medicamento_b_norm"],
                status=StatusVerificacaoPar(row["status"]),
                severidade=SeveridadeInteracao(row["severidade"]),
                efeito_clinico=row["efeito_clinico"],
                motivo_inconclusivo=MotivoInconclusivo(row["motivo_inconclusivo"]) if row["motivo_inconclusivo"] else None,
                evidencias=evidencias,
                versao_pipeline=row["versao_pipeline"],
                versao_regras_nli=row["versao_regras_nli"] or "LEGADO_NAO_HOMOLOGADO",
                versao_prompt=row["versao_prompt"] or "LEGADO_NAO_HOMOLOGADO"
            )

    def reservar_processamento_par(self, med_a: str, med_b: str, versao_pipeline: str = "2.0.0") -> bool:
        """
        Tenta reservar o processamento de um par para evitar execuções concorrentes duplicadas.
        Retorna True se reservou com sucesso; False se o par já estiver em processamento ou já for válido.
        """
        chave = gerar_chave_par(med_a, med_b)
        norm_a = normalizar_nome_medicamento(med_a)
        norm_b = normalizar_nome_medicamento(med_b)

        with self.banco.transacao() as conn:
            from src.config import versao_analise
            versao_pipeline = versao_analise()
            cursor = conn.execute("SELECT status FROM verificacoes_pares WHERE chave_par = ? AND versao_pipeline = ?", (chave, versao_pipeline))
            row = cursor.fetchone()
            if row:
                status_atual = row["status"]
                # Se já estiver válido ou já estiver em processamento, não duplica
                if status_atual in [
                    StatusVerificacaoPar.INTERACAO_CONFIRMADA.value,
                    StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA.value,
                    StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA.value,
                    StatusVerificacaoPar.INCONCLUSIVO.value,
                    StatusVerificacaoPar.EM_PROCESSAMENTO.value
                ]:
                    return False

            # Inserir ou atualizar para EM_PROCESSAMENTO
            conn.execute(
                "INSERT INTO verificacoes_pares (chave_par, medicamento_a_norm, medicamento_b_norm, "
                "status, versao_pipeline) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(chave_par) DO UPDATE SET status = 'EM_PROCESSAMENTO', versao_pipeline = excluded.versao_pipeline",
                (chave, norm_a, norm_b, StatusVerificacaoPar.EM_PROCESSAMENTO.value, versao_pipeline)
            )
            return True

    def reservar_ou_aguardar_par(self, med_a: str, med_b: str, versao_pipeline: str = "2.0.0") -> str:
        """
        Retorna 'RESERVADO' se adquiriu o lock de processamento do par ou
        'AGUARDANDO_CONCORRENTE' se já estiver em processamento/concluído.
        """
        reservou = self.reservar_processamento_par(med_a, med_b, versao_pipeline=versao_pipeline)
        return "RESERVADO" if reservou else "AGUARDANDO_CONCORRENTE"

    def salvar_verificacao_par(self, registro: VerificacaoParRegistro) -> None:
        """Persiste a verificação e suas evidências de forma transacional."""
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO verificacoes_pares (chave_par, medicamento_a_norm, medicamento_b_norm, "
                "status, severidade, efeito_clinico, motivo_inconclusivo, versao_pipeline) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(chave_par) DO UPDATE SET "
                "status = excluded.status, severidade = excluded.severidade, "
                "efeito_clinico = excluded.efeito_clinico, motivo_inconclusivo = excluded.motivo_inconclusivo, "
                "versao_pipeline = excluded.versao_pipeline, timestamp = CURRENT_TIMESTAMP",
                (
                    registro.chave_par,
                    registro.medicamento_a_norm,
                    registro.medicamento_b_norm,
                    registro.status.value,
                    registro.severidade.value,
                    registro.efeito_clinico,
                    registro.motivo_inconclusivo.value if registro.motivo_inconclusivo else None,
                    registro.versao_pipeline
                )
            )

            # Uma revalidação substitui atomicamente as evidências do par.
            conn.execute("UPDATE verificacoes_pares SET versao_regras_nli=?, versao_prompt=? WHERE chave_par=?",
                         (registro.versao_regras_nli, registro.versao_prompt, registro.chave_par))
            conn.execute("DELETE FROM evidencias_interacoes WHERE chave_par = ?", (registro.chave_par,))
            # Inserir evidências
            for evi in registro.evidencias:
                conn.execute(
                    "INSERT INTO evidencias_interacoes (id_evidencia, chave_par, id_bula, nome_arquivo, "
                    "trecho_citado, nli_resultado, confianca, sha256_fonte) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(id_evidencia) DO UPDATE SET "
                    "nli_resultado = excluded.nli_resultado, confianca = excluded.confianca",
                    (
                        evi.id_evidencia,
                        registro.chave_par,
                        evi.id_bula,
                        evi.nome_arquivo,
                        evi.trecho_citado,
                        evi.nli_resultado.value,
                        evi.score_confianca, evi.sha256_fonte
                    )
                )

    def invalidar_verificacao_par(self, med_a: str, med_b: str) -> bool:
        """Invalida exclusivamente o par especificado (invalidação seletiva)."""
        chave = gerar_chave_par(med_a, med_b)
        with self.banco.transacao() as conn:
            cursor = conn.execute("DELETE FROM verificacoes_pares WHERE chave_par = ?", (chave,))
            return cursor.rowcount > 0

    def invalidar_cache_par(self, med_a: str, med_b: str) -> bool:
        """Alias compatível com a documentação da Etapa 03 e casos E2E para invalidação seletiva de par."""
        return self.invalidar_verificacao_par(med_a, med_b)

    def invalidar_todos_os_pares(self) -> int:
        """Invalida o cache global de pares em caso de atualização de prompt ou versão de modelo."""
        with self.banco.transacao() as conn:
            cursor = conn.execute("DELETE FROM verificacoes_pares")
            return cursor.rowcount
