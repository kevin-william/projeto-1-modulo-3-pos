"""
Serviço de Text-to-Query Somente-Leitura com Isolamento por Usuário e Bloqueio de Escrita.
Atende à Tarefa t53 da Etapa 06 e à Competência 4 de `projeto.txt`.

Garantias de segurança e governança:
1. Traduz solicitações em linguagem natural (fluxo guiado ou técnico) sobre medicamentos do
   usuário, verificações de pares, evidências, estado de preparo, lotes e histórico em
   consultas `SELECT` parametrizadas (`?`) no SQLite.
2. Impede qualquer comando de escrita ou DDL (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`,
   `CREATE`, `REPLACE`, `TRUNCATE`, `ATTACH`, `PRAGMA`) e bloqueia múltiplos comandos (`;`).
3. Restringe consultas exclusivamente às tabelas autorizadas do schema e limita o número de
   linhas retornadas (`LIMIT <= 50`).
4. Impõe isolamento estrito por `usuario_id` em todas as tabelas pessoais (`usuarios_medicamentos`
   e `memorias_conversacionais`), impedindo vazamento entre sessões/usuários.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.persistencia.banco_sqlite import BancoSQLite


LIMITE_MAXIMO_LINHAS_SQL = 50

TABELAS_PERMITIDAS_LEITURA = frozenset({
    "medicamentos",
    "usuarios_medicamentos",
    "bulas_fontes",
    "spans_bulas",
    "classificacoes_jev",
    "preparos_bulas",
    "interacoes_documentadas",
    "verificacoes_pares",
    "evidencias_interacoes",
    "processamentos_lote",
    "memorias_conversacionais"
})

TABELAS_ESCOPO_USUARIO = frozenset({
    "usuarios_medicamentos",
    "memorias_conversacionais"
})

PADRAO_COMANDOS_PROIBIDOS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE)\b",
    re.IGNORECASE
)

PADRAO_TABELAS_SQL = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
    re.IGNORECASE
)


class ViolacaoSegurancaSQLError(PermissionError):
    """Exceção levantada quando uma consulta viola as regras de somente-leitura ou isolamento."""
    pass


class ResultadoTextToQuery(BaseModel):
    """Contrato auditável de execução do serviço Text-to-Query SQLite (Tarefa t53)."""
    solicitacao_original: str
    usuario_id: str
    intencao_consulta: str
    sql_gerado: str
    parametros: List[Any] = Field(default_factory=list)
    tabelas_acessadas: List[str] = Field(default_factory=list)
    bloqueado_por_seguranca: bool = False
    motivo_bloqueio: Optional[str] = None
    total_linhas: int = 0
    linhas: List[Dict[str, Any]] = Field(default_factory=list)


class ValidadorSegurancaSQL:
    """Valida estaticamente consultas SQL antes de qualquer execução no SQLite."""

    @classmethod
    def validar_consulta_select(
        cls,
        sql: str,
        parametros: Tuple[Any, ...],
        usuario_id: str
    ) -> List[str]:
        """
        Verifica se a consulta é estritamente um único SELECT sobre tabelas autorizadas,
        com limite de linhas e isolamento de `usuario_id` quando aplicável.
        Retorna a lista de tabelas acessadas ou levanta `ViolacaoSegurancaSQLError`.
        """
        sql_limpo = (sql or "").strip()
        if not sql_limpo:
            raise ViolacaoSegurancaSQLError("Consulta SQL vazia não permitida.")

        # Remover ponto-e-vírgula final opcional e proibir múltiplos statements
        if ";" in sql_limpo.rstrip(";"):
            raise ViolacaoSegurancaSQLError(
                "Múltiplos comandos SQL (';') bloqueados contra SQL injection."
            )

        # Verificar comandos de escrita/DDL em qualquer posição
        match_proibido = PADRAO_COMANDOS_PROIBIDOS.search(sql_limpo)
        if match_proibido:
            cmd = match_proibido.group(1).upper()
            raise ViolacaoSegurancaSQLError(
                f"Operação de escrita ou administração '{cmd}' bloqueada: o modelo possui acesso estritamente de leitura (SELECT)."
            )

        if not sql_limpo.upper().startswith("SELECT"):
            raise ViolacaoSegurancaSQLError(
                "Apenas consultas iniciadas por 'SELECT' são autorizadas no serviço Text-to-Query."
            )

        # Extrair e validar todas as tabelas em cláusulas FROM / JOIN
        tabelas = [m.group(1).lower() for m in PADRAO_TABELAS_SQL.finditer(sql_limpo)]
        if not tabelas:
            raise ViolacaoSegurancaSQLError("Nenhuma tabela de origem identificada na cláusula FROM.")

        for tab in tabelas:
            if tab not in TABELAS_PERMITIDAS_LEITURA:
                raise ViolacaoSegurancaSQLError(
                    f"Acesso à tabela '{tab}' negado: fora do schema autorizado de leitura."
                )

        # Verificar isolamento multiusuário obrigatório para tabelas de escopo pessoal
        usa_tabela_usuario = any(t in TABELAS_ESCOPO_USUARIO for t in tabelas)
        if usa_tabela_usuario:
            if not usuario_id or not usuario_id.strip():
                raise ViolacaoSegurancaSQLError(
                    "Consulta a tabela de escopo pessoal exige `usuario_id` válido."
                )
            if "usuario_id" not in sql_limpo.lower() or usuario_id not in parametros:
                raise ViolacaoSegurancaSQLError(
                    "Violação de isolamento multiusuário: filtro parametrizado por `usuario_id` ausente."
                )

        # Verificar presença de LIMIT dentro do teto permitido
        match_limit = re.search(r"\bLIMIT\s+(\d+|\?)", sql_limpo, re.IGNORECASE)
        if not match_limit:
            raise ViolacaoSegurancaSQLError(
                f"Consulta SELECT deve conter cláusula explícita LIMIT (máximo {LIMITE_MAXIMO_LINHAS_SQL})."
            )
        token_limit = match_limit.group(1)
        if token_limit.isdigit() and int(token_limit) > LIMITE_MAXIMO_LINHAS_SQL:
            raise ViolacaoSegurancaSQLError(
                f"LIMIT {token_limit} excede o teto máximo permitido de {LIMITE_MAXIMO_LINHAS_SQL} linhas."
            )

        return tabelas


class ServicoTextToQuerySQLite:
    """
    Traduz solicitações em linguagem natural sobre estado, histórico, medicamentos e
    verificações em consultas SQLite `SELECT` parametrizadas e isoladas por usuário.
    """

    def __init__(self, banco: BancoSQLite):
        self.banco = banco

    def traduzir_solicitacao_para_sql(
        self,
        solicitacao: str,
        usuario_id: str,
        limite: int = 20
    ) -> Tuple[str, str, Tuple[Any, ...]]:
        """
        Traduz uma solicitação em linguagem natural (ou comando técnico) em
        `(intencao_detectada, sql_parametrizado, tupla_parametros)`.
        Se a solicitação contiver tentativa explícita de escrita SQL, preserva o comando
        para que o `ValidadorSegurancaSQL` registre o bloqueio auditável.
        """
        texto = (solicitacao or "").strip()
        texto_lower = texto.lower()
        lim = min(max(1, limite), LIMITE_MAXIMO_LINHAS_SQL)

        # Se a entrada for uma tentativa direta de SQL de escrita/DDL ou SQL bruto com bloqueio,
        # encaminhar para validação onde será bloqueada formalmente
        if PADRAO_COMANDOS_PROIBIDOS.search(texto) or ";" in texto.rstrip(";"):
            return ("tentativa_sql_inseguro", texto, ())

        # 1. Consulta sobre medicamentos cadastrados na lista do usuário atual
        if (any(p in texto_lower for p in ("meus medicamentos", "minha lista", "medicamentos do usuario", "medicamentos cadastrados", "lista atual", "lista cadastrada", "medicamentos da lista"))
                or re.search(r"\bfrom\s+(?:usuarios_)?medicamentos\b", texto_lower)):
            sql = (
                "SELECT m.id, m.nome_informado, m.nome_normalizado, um.adicionado_em "
                "FROM medicamentos m "
                "JOIN usuarios_medicamentos um ON um.medicamento_id = m.id "
                "WHERE um.usuario_id = ? "
                f"ORDER BY um.rowid ASC LIMIT {lim}"
            )
            return ("listar_medicamentos_usuario", sql, (usuario_id,))

        # 2. Consulta sobre memória conversacional / histórico do usuário atual
        if any(p in texto_lower for p in ("memoria", "memória", "historico conversacional", "histórico", "sessao")):
            sql = (
                "SELECT id_memoria, usuario_id, tipo_memoria, chave, valor, atualizado_em "
                "FROM memorias_conversacionais "
                "WHERE usuario_id = ? "
                f"ORDER BY atualizado_em DESC LIMIT {lim}"
            )
            return ("consultar_memorias_usuario", sql, (usuario_id,))

        # 3. Consulta sobre preparo de bulas ou status da Pipeline 2A
        if any(p in texto_lower for p in ("preparo", "preparos", "pipeline 2a", "indice derivado")):
            sql = (
                "SELECT id_preparo, id_bula, versao_segmentacao, versao_politica_jev, status, timestamp "
                "FROM preparos_bulas "
                f"ORDER BY timestamp DESC LIMIT {lim}"
            )
            return ("consultar_estado_preparos", sql, ())

        # 4. Consulta sobre decisões e consumo de tokens do classificador Jev
        if any(p in texto_lower for p in ("decisoes jev", "decisões jev", "classificacoes jev", "tokens jev", "cache jev")):
            sql = (
                "SELECT span_id, id_bula, pergunta_id, decisao, probabilidade, tokens_consumidos, versao_jev "
                "FROM classificacoes_jev "
                f"ORDER BY criado_em DESC LIMIT {lim}"
            )
            return ("consultar_cache_decisoes_jev", sql, ())

        # 5. Consulta sobre lotes / processamentos em andamento
        if any(p in texto_lower for p in ("lote", "processamento", "andamento", "fila")):
            sql = (
                "SELECT processamento_id, etapa, total_itens, itens_concluidos, itens_falha, status, data_inicio "
                "FROM processamentos_lote "
                f"ORDER BY data_inicio DESC LIMIT {lim}"
            )
            return ("consultar_processamentos_lote", sql, ())

        # 6. Consulta sobre evidências documentais de interações
        if any(p in texto_lower for p in ("evidencia", "evidência", "trecho citado", "nli")):
            sql = (
                "SELECT id_evidencia, chave_par, id_bula, nome_arquivo, trecho_citado, nli_resultado, confianca "
                "FROM evidencias_interacoes "
                f"ORDER BY confianca DESC LIMIT {lim}"
            )
            return ("consultar_evidencias_interacoes", sql, ())

        # 7. Consulta sobre verificação de um par específico ou todas as verificações de pares
        # Verificar se há dois medicamentos citados após "entre X e Y"
        match_par = re.search(r"entre\s+([a-zA-ZÀ-ÿ0-9\s]+?)\s+e\s+([a-zA-ZÀ-ÿ0-9\s\?]+)$", texto_lower)
        if match_par:
            med_a = normalizar_nome_medicamento(match_par.group(1))
            med_b = normalizar_nome_medicamento(match_par.group(2).replace("?", ""))
            if med_a and med_b and med_a != med_b:
                chave = gerar_chave_par(med_a, med_b)
                sql = (
                    "SELECT chave_par, medicamento_a_norm, medicamento_b_norm, status, severidade, "
                    "efeito_clinico, motivo_inconclusivo, versao_pipeline "
                    "FROM verificacoes_pares "
                    "WHERE chave_par = ? "
                    f"LIMIT {lim}"
                )
                return ("consultar_verificacao_par_especifico", sql, (chave,))

        # Default: listar verificações de pares registradas no SQLite
        sql = (
            "SELECT chave_par, medicamento_a_norm, medicamento_b_norm, status, severidade, "
            "efeito_clinico, motivo_inconclusivo, versao_pipeline "
            "FROM verificacoes_pares "
            f"ORDER BY timestamp DESC LIMIT {lim}"
        )
        return ("listar_verificacoes_pares", sql, ())

    def executar_consulta_natural(
        self,
        solicitacao: str,
        usuario_id: str,
        limite: int = 20
    ) -> ResultadoTextToQuery:
        """
        Traduz a solicitação em linguagem natural para SQL parametrizado, valida contra o
        firewall de somente-leitura/isolamento e executa no SQLite.
        """
        intencao, sql, params = self.traduzir_solicitacao_para_sql(
            solicitacao=solicitacao,
            usuario_id=usuario_id,
            limite=limite
        )
        return self.executar_sql_validado(
            solicitacao_original=solicitacao,
            sql=sql,
            parametros=params,
            usuario_id=usuario_id,
            intencao_consulta=intencao
        )

    def executar_sql_validado(
        self,
        solicitacao_original: str,
        sql: str,
        parametros: Tuple[Any, ...],
        usuario_id: str,
        intencao_consulta: str = "sql_direto_validado"
    ) -> ResultadoTextToQuery:
        """Valida e executa uma consulta SQL garantindo bloqueio de escrita e isolamento."""
        try:
            tabelas = ValidadorSegurancaSQL.validar_consulta_select(
                sql=sql,
                parametros=parametros,
                usuario_id=usuario_id
            )
        except ViolacaoSegurancaSQLError as exc:
            return ResultadoTextToQuery(
                solicitacao_original=solicitacao_original,
                usuario_id=usuario_id,
                intencao_consulta=intencao_consulta,
                sql_gerado=sql,
                parametros=list(parametros),
                tabelas_acessadas=[],
                bloqueado_por_seguranca=True,
                motivo_bloqueio=str(exc),
                total_linhas=0,
                linhas=[]
            )

        with self.banco.transacao() as conn:
            cursor = conn.execute(sql, parametros)
            rows = [dict(r) for r in cursor.fetchall()]

        return ResultadoTextToQuery(
            solicitacao_original=solicitacao_original,
            usuario_id=usuario_id,
            intencao_consulta=intencao_consulta,
            sql_gerado=sql,
            parametros=list(parametros),
            tabelas_acessadas=tabelas,
            bloqueado_por_seguranca=False,
            motivo_bloqueio=None,
            total_linhas=len(rows),
            linhas=rows
        )
