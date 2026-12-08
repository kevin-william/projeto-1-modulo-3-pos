"""
Gerenciamento de Janela de Contexto (Sliding Window + Sumarização Fiel) e Índice Vetorial
Separado de Memórias de Longo Prazo.
Atende à Tarefa t43 da Etapa 07 e à Competência 3 de `projeto.txt`.

Garantias arquiteturais:
1. NUNCA insere conversas, episódios ou preferências de usuários nos índices FAISS de bulas
   (`data/indices_derivados/` ou FAISS legado). O índice vetorial de memórias reside em
   estrutura própria e isolada (`data/indices_memorias/`).
2. Mantém o SQLite (`memorias_conversacionais`) como fonte de verdade canônica.
3. Toda busca vetorial ou relacional filtra obrigatoriamente por `usuario_id`, impedindo
   qualquer vazamento entre usuários ou casos.
4. Gerencia o crescimento da conversa combinando `trim_messages` (sliding window que
   preserva pares íntegros de pergunta/resposta) com sumarização fiel determinística dos
   turnos antigos deslocados da janela ativa.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid
import numpy as np
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, trim_messages

from src.persistencia.banco_sqlite import BancoSQLite
from src.preparo.indice_derivado_piloto import GeradorEmbeddingsBula


DIRETORIO_INDICE_MEMORIAS_PADRAO = Path("data/indices_memorias")


class ItemMemoriaIndexada(BaseModel):
    """Unidade de memória de longo prazo (episódica ou semântica) indexada por usuário."""
    id_memoria: str
    usuario_id: str
    tipo_memoria: str  # SEMANTICA, EPISODICA, CURTO_PRAZO_RESUMO
    chave: str
    texto_valor: str
    atualizado_em: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ResultadoBuscaMemoriaVetorial(BaseModel):
    """Resultado de recuperação semântica/episódica sobre o índice exclusivo de memórias."""
    id_memoria: str
    usuario_id: str
    tipo_memoria: str
    chave: str
    texto_valor: str
    score_similaridade: float


class EstadoJanelaContextoConversa(BaseModel):
    """Estado auditável da janela deslizante + resumo fiel + memórias recuperadas (`t43`)."""
    usuario_id: str
    session_id: str
    total_mensagens_brutas: int
    mensagens_na_janela_ativa: int
    mensagens_sumarizadas_fora_da_janela: int
    pares_chamada_resposta_preservados: bool
    resumo_fiel_acumulado: str
    memorias_relevantes_recuperadas: List[ResultadoBuscaMemoriaVetorial] = Field(default_factory=list)


class IndiceVetorialMemoriasUsuario:
    """
    Índice vetorial exclusivo para memórias conversacionais (semânticas e episódicas),
    completamente separado do índice FAISS documental das bulas (`t43`).
    """

    def __init__(
        self,
        banco: BancoSQLite,
        diretorio_indice: Optional[Path] = None,
        gerador_embeddings: Optional[GeradorEmbeddingsBula] = None
    ):
        self.banco = banco
        if diretorio_indice is None:
            if str(banco.caminho_banco) == ":memory:":
                import tempfile
                self._temporario = tempfile.TemporaryDirectory(prefix="memorias_")
                diretorio_indice = Path(self._temporario.name)
            else:
                db_path = Path(banco.caminho_banco).resolve()
                diretorio_indice = db_path.parent / (db_path.stem + "_indices_memorias")
        self.diretorio_indice = Path(diretorio_indice)
        self.diretorio_indice.mkdir(parents=True, exist_ok=True)
        self.caminho_metadados = self.diretorio_indice / "memorias_vetoriais_metadados.json"
        self.gerador_embeddings = gerador_embeddings or GeradorEmbeddingsBula()
        self.itens: List[ItemMemoriaIndexada] = []
        self.matriz_vetores: np.ndarray = np.zeros((0, 1024), dtype=np.float32)
        self.sincronizar_do_sqlite()

    def sincronizar_do_sqlite(self) -> int:
        """
        Reconstrói ou sincroniza os vetores em memória a partir da fonte de verdade SQLite
        (`memorias_conversacionais`), garantindo consistência após reinício da aplicação.
        """
        with self.banco.transacao() as conn:
            cursor = conn.execute(
                "SELECT id_memoria, usuario_id, tipo_memoria, chave, valor, atualizado_em "
                "FROM memorias_conversacionais ORDER BY atualizado_em ASC"
            )
            rows = [dict(r) for r in cursor.fetchall()]

        self.itens = [
            ItemMemoriaIndexada(
                id_memoria=r["id_memoria"],
                usuario_id=r["usuario_id"],
                tipo_memoria=r["tipo_memoria"],
                chave=r["chave"],
                texto_valor=r["valor"],
                atualizado_em=str(r["atualizado_em"])
            )
            for r in rows
        ]
        if self.itens:
            textos = [f"{it.tipo_memoria} | {it.chave}: {it.texto_valor}" for it in self.itens]
            self.matriz_vetores = self.gerador_embeddings.gerar_matriz_vetores(textos)
        else:
            self.matriz_vetores = np.zeros((0, 1024), dtype=np.float32)

        self._salvar_manifesto_separado()
        return len(self.itens)

    def _salvar_manifesto_separado(self) -> None:
        """Salva metadados no diretório exclusivo de memórias para auditoria de separação física."""
        dados = {
            "escopo_indice": "MEMORIAS_CONVERSACIONAIS_USUARIOS",
            "contaminacao_indice_bulas": False,
            "diretorio_isolado": str(self.diretorio_indice),
            "total_memorias_indexadas": len(self.itens),
            "dimensao_vetorial": 1024
        }
        try:
            self.caminho_metadados.write_text(
                json.dumps(dados, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
        except Exception:
            pass

    def registrar_ou_atualizar_memoria(
        self,
        usuario_id: str,
        tipo_memoria: str,
        chave: str,
        texto_valor: str
    ) -> ItemMemoriaIndexada:
        """
        Grava a memória no SQLite (fonte de verdade) e atualiza o índice vetorial separado.
        """
        id_mem = f"mem_{usuario_id}_{tipo_memoria.lower()}_{uuid.uuid4().hex[:8]}"
        self.banco.salvar_memoria_usuario(
            id_memoria=id_mem,
            usuario_id=usuario_id,
            tipo_memoria=tipo_memoria,
            chave=chave,
            valor=texto_valor
        )
        self.sincronizar_do_sqlite()
        return ItemMemoriaIndexada(
            id_memoria=id_mem,
            usuario_id=usuario_id,
            tipo_memoria=tipo_memoria,
            chave=chave,
            texto_valor=texto_valor
        )

    def buscar_memorias_relevantes(
        self,
        usuario_id: str,
        consulta: str,
        top_k: int = 4,
        tipos_permitidos: Optional[List[str]] = None
    ) -> List[ResultadoBuscaMemoriaVetorial]:
        """
        Executa busca vetorial por produto interno (cosseno em vetores L2-normalizados)
        filtrando ESTRITAMENTE pelo `usuario_id` informado (`t43`).
        """
        if not self.itens or self.matriz_vetores.shape[0] == 0:
            self.sincronizar_do_sqlite()
        if not self.itens:
            return []

        vetor_q = self.gerador_embeddings.gerar_vetor(consulta)
        scores = np.dot(self.matriz_vetores, vetor_q)

        resultados_usuario: List[ResultadoBuscaMemoriaVetorial] = []
        for idx, item in enumerate(self.itens):
            if item.usuario_id != usuario_id:
                continue
            if tipos_permitidos and item.tipo_memoria not in tipos_permitidos:
                continue
            resultados_usuario.append(ResultadoBuscaMemoriaVetorial(
                id_memoria=item.id_memoria,
                usuario_id=item.usuario_id,
                tipo_memoria=item.tipo_memoria,
                chave=item.chave,
                texto_valor=item.texto_valor,
                score_similaridade=round(float(scores[idx]), 4)
            ))

        resultados_usuario.sort(key=lambda r: r.score_similaridade, reverse=True)
        return resultados_usuario[:top_k]


class GerenciadorJanelaContextoMemoria:
    """
    Combina Sliding Window (`trim_messages`) com sumarização fiel determinística dos turnos
    antigos e busca vetorial no índice exclusivo de memórias (`t43`).
    """

    def __init__(
        self,
        indice_memorias: IndiceVetorialMemoriasUsuario,
        max_pares_janela: int = 3
    ):
        self.indice_memorias = indice_memorias
        self.max_pares_janela = max_pares_janela

    def aplicar_janela_deslizante_e_resumo(
        self,
        usuario_id: str,
        session_id: str,
        mensagens_historico: List[BaseMessage],
        consulta_atual: str
    ) -> Tuple[List[BaseMessage], EstadoJanelaContextoConversa]:
        """
        1. Usa `trim_messages` (`langchain_core.messages`) para manter apenas os últimos
           `max_pares_janela * 2` turnos completos (iniciando sempre em `HumanMessage`
           para nunca quebrar pares de chamada/resposta).
        2. Sumariza fielmente todas as mensagens anteriores que saíram da janela ativa e
           persiste o resumo no SQLite (`memorias_conversacionais`).
        3. Recupera memórias semânticas e episódicas relevantes do usuário no índice vetorial
           exclusivo de memórias.
        """
        max_msgs = self.max_pares_janela * 2

        # Aplicar trim_messages oficial do LangChain
        mensagens_janela = trim_messages(
            mensagens_historico,
            max_tokens=max_msgs,
            token_counter=len,  # contagem exata por número de mensagens
            strategy="last",
            start_on="human",
            include_system=False,
            allow_partial=False
        )

        num_brutas = len(mensagens_historico)
        num_janela = len(mensagens_janela)
        num_podadas = max(0, num_brutas - num_janela)

        # Verificar integridade dos pares Humano -> IA na janela ativa
        pares_integros = True
        if num_janela > 0 and not isinstance(mensagens_janela[0], HumanMessage):
            pares_integros = False

        # Gerar ou recuperar resumo fiel das mensagens que saíram da janela deslizante
        resumo_fiel = ""
        if num_podadas > 0:
            antigas = mensagens_historico[:num_podadas]
            fatos_sumarizados: List[str] = []
            for m in antigas:
                papel = "Usuário" if isinstance(m, HumanMessage) else "Assistente"
                conteudo_curto = str(m.content).replace("\n", " ").strip()[:160]
                fatos_sumarizados.append(f"[{papel}: {conteudo_curto}]")
            resumo_fiel = "Resumo fiel dos turnos anteriores: " + " -> ".join(fatos_sumarizados)
            self.indice_memorias.registrar_ou_atualizar_memoria(
                usuario_id=usuario_id,
                tipo_memoria="CURTO_PRAZO_RESUMO",
                chave=f"resumo_sessao_{session_id}",
                texto_valor=resumo_fiel
            )
        else:
            # Verificar se já havia resumo persistido para esta sessão
            existentes = self.indice_memorias.banco.obter_memorias_usuario(
                usuario_id=usuario_id,
                tipo_memoria="CURTO_PRAZO_RESUMO"
            )
            for reg in existentes:
                if reg["chave"] == f"resumo_sessao_{session_id}":
                    resumo_fiel = reg["valor"]
                    break

        memorias_vetoriais = self.indice_memorias.buscar_memorias_relevantes(
            usuario_id=usuario_id,
            consulta=consulta_atual,
            top_k=4,
            tipos_permitidos=["SEMANTICA", "EPISODICA"]
        )

        mensagens_finais: List[BaseMessage] = []
        if resumo_fiel or memorias_vetoriais:
            blocos_sistema = []
            if resumo_fiel:
                blocos_sistema.append(resumo_fiel)
            if memorias_vetoriais:
                itens_str = "; ".join(
                    f"({m.tipo_memoria}) {m.chave}={m.texto_valor}"
                    for m in memorias_vetoriais
                )
                blocos_sistema.append(f"Memórias de longo prazo recuperadas para {usuario_id}: {itens_str}")
            mensagens_finais.append(SystemMessage(content="\n".join(blocos_sistema)))

        mensagens_finais.extend(mensagens_janela)

        estado = EstadoJanelaContextoConversa(
            usuario_id=usuario_id,
            session_id=session_id,
            total_mensagens_brutas=num_brutas,
            mensagens_na_janela_ativa=num_janela,
            mensagens_sumarizadas_fora_da_janela=num_podadas,
            pares_chamada_resposta_preservados=pares_integros,
            resumo_fiel_acumulado=resumo_fiel,
            memorias_relevantes_recuperadas=memorias_vetoriais
        )
        return mensagens_finais, estado
