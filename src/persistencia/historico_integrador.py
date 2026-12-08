"""Histórico LangChain persistido e separado por usuário e sessão."""
from typing import List, Sequence
import json
import threading
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict
from src.persistencia.banco_sqlite import BancoSQLite


class HistoricoIntegradorSQLite(BaseChatMessageHistory):
    _locks = {}
    _guard = threading.Lock()
    def __init__(self, banco: BancoSQLite, usuario_id: str, session_id: str):
        if not usuario_id.strip() or not session_id.strip():
            raise ValueError("Usuário e sessão são obrigatórios.")
        self.banco, self.usuario_id, self.session_id = banco, usuario_id, session_id
        with banco.transacao() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS historico_integrador (
                id INTEGER PRIMARY KEY AUTOINCREMENT, usuario_id TEXT NOT NULL,
                session_id TEXT NOT NULL, mensagem TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hist_integrador ON historico_integrador(usuario_id, session_id, id)")
            conn.execute("""CREATE TABLE IF NOT EXISTS falhas_integrador (
                id INTEGER PRIMARY KEY AUTOINCREMENT, usuario_id TEXT NOT NULL,
                session_id TEXT NOT NULL, tipo_erro TEXT NOT NULL,
                ocorrido_em TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def bloqueio_sessao(self):
        with self._guard:
            origem = str(self.banco.caminho_banco)
            if origem == ":memory:":
                origem = id(self.banco)
            return self._locks.setdefault((origem, self.usuario_id, self.session_id), threading.RLock())

    def registrar_falha(self, tipo_erro):
        with self.banco.transacao() as conn:
            conn.execute("INSERT INTO falhas_integrador(usuario_id,session_id,tipo_erro) VALUES (?,?,?)",
                         (self.usuario_id, self.session_id, tipo_erro))

    @property
    def messages(self) -> List[BaseMessage]:
        with self.banco.transacao() as conn:
            rows = conn.execute(
                "SELECT mensagem FROM historico_integrador WHERE usuario_id=? AND session_id=? ORDER BY id",
                (self.usuario_id, self.session_id)
            ).fetchall()
        return messages_from_dict([json.loads(r[0]) for r in rows])

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        with self.banco.transacao() as conn:
            conn.executemany(
                "INSERT INTO historico_integrador(usuario_id,session_id,mensagem) VALUES (?,?,?)",
                [(self.usuario_id, self.session_id, json.dumps(m, ensure_ascii=False))
                 for m in messages_to_dict(list(messages))]
            )

    def clear(self) -> None:
        with self.banco.transacao() as conn:
            conn.execute("DELETE FROM historico_integrador WHERE usuario_id=? AND session_id=?",
                         (self.usuario_id, self.session_id))
