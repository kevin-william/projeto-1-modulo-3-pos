"""
Camada de Persistência Relacional SQLite.
Atende à Tarefa t42 da Etapa 03.
"""

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from src.contracts.enums import (
    StatusConsulta,
    StatusVerificacaoPar,
    MotivoInconclusivo,
    DecisaoJevClasse,
    StatusPreparo,
    ClassificacaoNLI,
    SeveridadeInteracao,
    TipoBula
)
from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento


SCHEMA_SQL = """
-- 1. Medicamentos normalizados
CREATE TABLE IF NOT EXISTS medicamentos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nome_informado TEXT NOT NULL,
    nome_normalizado TEXT NOT NULL UNIQUE,
    id_referencia TEXT,
    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Vínculos de medicamentos por usuário (Isolamento Multiusuário)
CREATE TABLE IF NOT EXISTS usuarios_medicamentos (
    usuario_id TEXT NOT NULL,
    medicamento_id INTEGER NOT NULL,
    adicionado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (usuario_id, medicamento_id),
    FOREIGN KEY (medicamento_id) REFERENCES medicamentos(id) ON DELETE CASCADE
);

-- 3. Fontes de bulas catalogadas e auditadas
CREATE TABLE IF NOT EXISTS bulas_fontes (
    id_registro TEXT PRIMARY KEY,
    nome_arquivo TEXT NOT NULL UNIQUE,
    nome_medicamento_inferido TEXT NOT NULL,
    tipo_bula TEXT NOT NULL,
    caracteres INTEGER NOT NULL,
    bytes_tamanho INTEGER NOT NULL,
    sha256_hash TEXT NOT NULL,
    presente_no_faiss_legado INTEGER NOT NULL DEFAULT 0,
    possui_secao_interacao INTEGER NOT NULL DEFAULT 0,
    qualidade_valida INTEGER NOT NULL DEFAULT 1,
    motivo_invalidez TEXT,
    importado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. Spans recortados com offsets rastreáveis
CREATE TABLE IF NOT EXISTS spans_bulas (
    span_id TEXT PRIMARY KEY,
    id_bula TEXT NOT NULL,
    nome_arquivo TEXT NOT NULL,
    offset_inicio INTEGER NOT NULL,
    offset_fim INTEGER NOT NULL,
    texto TEXT NOT NULL,
    titulo_secao TEXT,
    bloco_pai TEXT,
    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (id_bula) REFERENCES bulas_fontes(id_registro) ON DELETE CASCADE
);

-- 5. Cache de Decisões Tipadas do Jev
CREATE TABLE IF NOT EXISTS classificacoes_jev (
    id_classificacao TEXT PRIMARY KEY,
    span_id TEXT NOT NULL,
    id_bula TEXT NOT NULL,
    hash_contexto TEXT NOT NULL,
    pergunta_id TEXT NOT NULL,
    decisao TEXT NOT NULL,
    probabilidade REAL NOT NULL,
    motivo TEXT,
    tokens_consumidos INTEGER NOT NULL DEFAULT 0,
    versao_jev TEXT NOT NULL,
    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(hash_contexto, pergunta_id, versao_jev)
);

-- 6. Preparos de bulas e versões de índice
CREATE TABLE IF NOT EXISTS preparos_bulas (
    id_preparo TEXT PRIMARY KEY,
    id_bula TEXT NOT NULL,
    versao_segmentacao TEXT NOT NULL,
    versao_politica_jev TEXT NOT NULL,
    status TEXT NOT NULL,
    hash_manifesto_indice TEXT,
    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    detalhes_falha TEXT,
    UNIQUE(id_bula, versao_segmentacao, versao_politica_jev)
);

-- 7. Relações documentadas extraídas (Candidatas e Verificadas)
CREATE TABLE IF NOT EXISTS interacoes_documentadas (
    id_relacao TEXT PRIMARY KEY,
    medicamento_principal TEXT NOT NULL,
    medicamento_interagente TEXT NOT NULL,
    mencao_literal TEXT NOT NULL,
    efeito_clinico TEXT NOT NULL,
    severidade TEXT NOT NULL,
    span_origem_id TEXT,
    status_validacao TEXT NOT NULL DEFAULT 'CANDIDATA',
    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 8. Verificações definitivas de pares (Cache de Nível 3)
CREATE TABLE IF NOT EXISTS verificacoes_pares (
    chave_par TEXT PRIMARY KEY,
    medicamento_a_norm TEXT NOT NULL,
    medicamento_b_norm TEXT NOT NULL,
    status TEXT NOT NULL,
    severidade TEXT NOT NULL DEFAULT 'NAO_APLICAVEL',
    efeito_clinico TEXT,
    motivo_inconclusivo TEXT,
    versao_pipeline TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 9. Evidências associadas às verificações de pares
CREATE TABLE IF NOT EXISTS evidencias_interacoes (
    id_evidencia TEXT PRIMARY KEY,
    chave_par TEXT NOT NULL,
    id_bula TEXT NOT NULL,
    nome_arquivo TEXT NOT NULL,
    trecho_citado TEXT NOT NULL,
    nli_resultado TEXT NOT NULL,
    confianca REAL NOT NULL DEFAULT 1.0,
    FOREIGN KEY (chave_par) REFERENCES verificacoes_pares(chave_par) ON DELETE CASCADE
);

-- 10. Controle de tarefas e lotes (Idempotência e Concorrência)
CREATE TABLE IF NOT EXISTS processamentos_lote (
    processamento_id TEXT PRIMARY KEY,
    etapa TEXT NOT NULL,
    total_itens INTEGER NOT NULL,
    itens_concluidos INTEGER NOT NULL DEFAULT 0,
    itens_falha INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'EM_ANDAMENTO',
    data_inicio TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    data_fim TIMESTAMP
);

-- 11. Memória Conversacional e Episódica (Isolamento por Usuário)
CREATE TABLE IF NOT EXISTS memorias_conversacionais (
    id_memoria TEXT PRIMARY KEY,
    usuario_id TEXT NOT NULL,
    tipo_memoria TEXT NOT NULL,
    chave TEXT NOT NULL,
    valor TEXT NOT NULL,
    atualizado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(usuario_id, tipo_memoria, chave)
);

-- Índices de consulta rápida
CREATE INDEX IF NOT EXISTS idx_usr_med ON usuarios_medicamentos(usuario_id);
CREATE INDEX IF NOT EXISTS idx_verif_norm ON verificacoes_pares(medicamento_a_norm, medicamento_b_norm);
CREATE INDEX IF NOT EXISTS idx_jev_hash ON classificacoes_jev(hash_contexto, pergunta_id);
"""


class BancoSQLite:
    """Gerenciador de conexão e transações SQLite."""

    def __init__(self, caminho_banco: str = ":memory:"):
        self.caminho_banco = caminho_banco
        self._conn_memoria: Optional[sqlite3.Connection] = None
        self._lock_memoria = threading.RLock()
        if caminho_banco != ":memory:":
            Path(caminho_banco).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._conn_memoria = sqlite3.connect(":memory:", check_same_thread=False)
            self._conn_memoria.row_factory = sqlite3.Row
            self._conn_memoria.execute("PRAGMA foreign_keys = ON;")
        self.inicializar_schema()

    def obter_conexao(self) -> sqlite3.Connection:
        if self._conn_memoria is not None:
            return self._conn_memoria
        conn = sqlite3.connect(self.caminho_banco)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def transacao(self) -> Generator[sqlite3.Connection, None, None]:
        with self._lock_memoria:
            conn = self.obter_conexao()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                if self._conn_memoria is None:
                    conn.close()

    def inicializar_schema(self) -> None:
        with self.transacao() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute("CREATE TABLE IF NOT EXISTS preparos_documentos_v4 ("
                         "chave TEXT PRIMARY KEY, nome_arquivo TEXT NOT NULL, resultado_json TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS classificacoes_jev_v4 ("
                         "hash_contexto TEXT, pergunta_id TEXT, namespace TEXT, item_json TEXT NOT NULL, "
                         "PRIMARY KEY(hash_contexto, pergunta_id, namespace))")
            # Migrações aditivas: preservam bancos e evidências históricos.
            for tabela, coluna, tipo in (
                ("verificacoes_pares", "versao_regras_nli", "TEXT"),
                ("verificacoes_pares", "versao_prompt", "TEXT"),
                ("evidencias_interacoes", "sha256_fonte", "TEXT"),
            ):
                colunas = {r[1] for r in conn.execute(f"PRAGMA table_info({tabela})")}
                if coluna not in colunas:
                    conn.execute(f"ALTER TABLE {tabela} ADD COLUMN {coluna} {tipo}")

    # --------------------------------------------------------------------------
    # Operações da Pipeline 1 (Usuários e Medicamentos)
    # --------------------------------------------------------------------------

    def salvar_medicamentos_usuario(self, usuario_id: str, nomes_medicamentos: List[str]) -> List[int]:
        """Salva ou substitui a lista de medicamentos do usuário com isolamento multiusuário."""
        ids_inseridos: List[int] = []
        with self.transacao() as conn:
            # 1. Limpar lista anterior do usuário (preserva medicamentos no cadastro global)
            conn.execute("DELETE FROM usuarios_medicamentos WHERE usuario_id = ?", (usuario_id,))

            # 2. Inserir/resolver medicamentos e associar ao usuário
            for nome in nomes_medicamentos:
                norm = normalizar_nome_medicamento(nome)
                if not norm:
                    continue
                cursor = conn.execute(
                    "INSERT INTO medicamentos (nome_informado, nome_normalizado) VALUES (?, ?) "
                    "ON CONFLICT(nome_normalizado) DO UPDATE SET nome_informado = excluded.nome_informado "
                    "RETURNING id",
                    (nome.strip(), norm)
                )
                row = cursor.fetchone()
                med_id = row["id"]
                ids_inseridos.append(med_id)

                conn.execute(
                    "INSERT OR IGNORE INTO usuarios_medicamentos (usuario_id, medicamento_id) VALUES (?, ?)",
                    (usuario_id, med_id)
                )
        return ids_inseridos

    def obter_medicamentos_usuario(self, usuario_id: str) -> List[Dict[str, Any]]:
        """Recupera os vínculos na ordem salva, também usada nas referências posicionais."""
        with self.transacao() as conn:
            cursor = conn.execute(
                "SELECT m.id, m.nome_informado, m.nome_normalizado, m.id_referencia "
                "FROM medicamentos m "
                "JOIN usuarios_medicamentos um ON um.medicamento_id = m.id "
                "WHERE um.usuario_id = ? "
                "ORDER BY um.rowid ASC",
                (usuario_id,)
            )
            return [dict(row) for row in cursor.fetchall()]

    # --------------------------------------------------------------------------
    # Operações de Bulas e Fontes
    # --------------------------------------------------------------------------

    def registrar_bula_fonte(self, meta: Dict[str, Any]) -> None:
        with self.transacao() as conn:
            conn.execute(
                "INSERT INTO bulas_fontes (id_registro, nome_arquivo, nome_medicamento_inferido, tipo_bula, "
                "caracteres, bytes_tamanho, sha256_hash, presente_no_faiss_legado, possui_secao_interacao, "
                "qualidade_valida, motivo_invalidez) "
                "VALUES (:id_registro, :nome_arquivo, :nome_medicamento_inferido, :tipo_bula, "
                ":caracteres, :bytes_tamanho, :sha256_hash, :presente_no_faiss_legado, :possui_secao_interacao, "
                ":qualidade_valida, :motivo_invalidez) "
                "ON CONFLICT(id_registro) DO UPDATE SET caracteres = excluded.caracteres, "
                "sha256_hash = excluded.sha256_hash",
                meta
            )

    def salvar_bula_fonte(self, meta: Any) -> None:
        """Aceita instância de BulaFonteMetadata ou dicionário."""
        if hasattr(meta, "model_dump"):
            d = meta.model_dump()
            if isinstance(d.get("tipo_bula"), TipoBula):
                d["tipo_bula"] = d["tipo_bula"].value
            elif hasattr(d.get("tipo_bula"), "value"):
                d["tipo_bula"] = d["tipo_bula"].value
        else:
            d = dict(meta)
        self.registrar_bula_fonte(d)

    def salvar_spans_bula(self, id_bula: str, spans: List[Any]) -> None:
        """Salva a lista de spans documentais associados a uma bula."""
        with self.transacao() as conn:
            # Limpar spans anteriores da mesma bula
            conn.execute("DELETE FROM spans_bulas WHERE id_bula = ?", (id_bula,))
            for s in spans:
                if hasattr(s, "model_dump"):
                    d = s.model_dump()
                else:
                    d = dict(s)
                conn.execute(
                    "INSERT INTO spans_bulas (span_id, id_bula, nome_arquivo, offset_inicio, offset_fim, texto, titulo_secao, bloco_pai) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        d["span_id"],
                        d["id_bula"],
                        d["nome_arquivo"],
                        d["offset_inicio"],
                        d["offset_fim"],
                        d["texto"],
                        d.get("titulo_secao"),
                        d.get("bloco_pai")
                    )
                )

    def obter_spans_bula(self, id_bula: str) -> List[Dict[str, Any]]:
        """Recupera todos os spans salvos de uma determinada bula."""
        with self.transacao() as conn:
            cursor = conn.execute(
                "SELECT span_id, id_bula, nome_arquivo, offset_inicio, offset_fim, texto, titulo_secao, bloco_pai "
                "FROM spans_bulas WHERE id_bula = ? ORDER BY offset_inicio ASC",
                (id_bula,)
            )
            return [dict(row) for row in cursor.fetchall()]

    # --------------------------------------------------------------------------
    # Operações de Memória Conversacional e Episódica (Etapa 07)
    # --------------------------------------------------------------------------

    def salvar_memoria_usuario(
        self,
        id_memoria: str,
        usuario_id: str,
        tipo_memoria: str,
        chave: str,
        valor: str
    ) -> None:
        """Persiste ou atualiza um registro de memória isolado por usuario_id."""
        with self.transacao() as conn:
            conn.execute(
                "INSERT INTO memorias_conversacionais (id_memoria, usuario_id, tipo_memoria, chave, valor) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(usuario_id, tipo_memoria, chave) DO UPDATE SET "
                "valor = excluded.valor, atualizado_em = CURRENT_TIMESTAMP",
                (id_memoria, usuario_id, tipo_memoria, chave, valor)
            )

    def obter_memorias_usuario(
        self,
        usuario_id: str,
        tipo_memoria: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Recupera registros de memória estritamente isolados por usuario_id."""
        with self.transacao() as conn:
            if tipo_memoria:
                cursor = conn.execute(
                    "SELECT id_memoria, usuario_id, tipo_memoria, chave, valor, atualizado_em "
                    "FROM memorias_conversacionais "
                    "WHERE usuario_id = ? AND tipo_memoria = ? "
                    "ORDER BY atualizado_em ASC",
                    (usuario_id, tipo_memoria)
                )
            else:
                cursor = conn.execute(
                    "SELECT id_memoria, usuario_id, tipo_memoria, chave, valor, atualizado_em "
                    "FROM memorias_conversacionais "
                    "WHERE usuario_id = ? "
                    "ORDER BY atualizado_em ASC",
                    (usuario_id,)
                )
            return [dict(row) for row in cursor.fetchall()]
