"""Fluxo guiado com intencoes, entidades e estado explicito SQLite."""

from enum import Enum
import json
import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.persistencia.historico_integrador import HistoricoIntegradorSQLite
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from src.contracts.common import (
    DISCLAIMER_MEDICO_PADRAO,
    gerar_chave_par,
    normalizar_nome_medicamento,
    verificar_termo_emergencia
)
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.instrumentacao_callbacks import CallbackInstrumentacaoBulas
from src.agente.roteador_fluxos import (
    OrquestradorFluxosCachePreparoAnalise,
    ResultadoRoteamentoPar
)
from src.memoria.indice_memorias_usuario import (
    EstadoJanelaContextoConversa,
    GerenciadorJanelaContextoMemoria,
    IndiceVetorialMemoriasUsuario
)


class IntencaoFluxoGuiado(str, Enum):
    """Intenções estruturadas reconhecidas no fluxo guiado do formulário (`t41`)."""
    ADICIONAR_MEDICAMENTOS = "ADICIONAR_MEDICAMENTOS"
    CORRIGIR_SUBSTITUIR_MEDICAMENTO = "CORRIGIR_SUBSTITUIR_MEDICAMENTO"
    REMOVER_MEDICAMENTO = "REMOVER_MEDICAMENTO"
    CONFIRMAR_E_CONSULTAR_INTERACOES = "CONFIRMAR_E_CONSULTAR_INTERACOES"
    DETALHAR_EVIDENCIA_PAR_ANTERIOR = "DETALHAR_EVIDENCIA_PAR_ANTERIOR"
    REGISTRAR_PREFERENCIA_SEMANTICA = "REGISTRAR_PREFERENCIA_SEMANTICA"
    RETOMAR_CONTEXTO_SESSAO = "RETOMAR_CONTEXTO_SESSAO"
    RECUSA_PERGUNTA_CLINICA_ABERTA = "RECUSA_PERGUNTA_CLINICA_ABERTA"
    ALERTA_EMERGENCIA_MEDICA = "ALERTA_EMERGENCIA_MEDICA"


class EntidadesExtraidasTurno(BaseModel):
    """Entidades estruturadas extraídas da ação/mensagem do usuário em cada turno (`t41`)."""
    intencao: IntencaoFluxoGuiado
    medicamentos_adicionados: List[str] = Field(default_factory=list)
    medicamento_alvo_remocao: Optional[str] = None
    medicamento_antigo_correcao: Optional[str] = None
    medicamento_novo_correcao: Optional[str] = None
    referencia_contextual_resolvida: Optional[str] = None
    preferencia_semantica_extraida: Optional[str] = None
    decomposicao_subtarefas: List[str] = Field(default_factory=list)


class RespostaTurnoFluxoGuiado(BaseModel):
    """Contrato auditável de saída de um turno do fluxo guiado com memória (`t41`/`t43`)."""
    usuario_id: str
    session_id: str
    mensagem_usuario: str
    entidades: EntidadesExtraidasTurno
    lista_medicamentos_atual: List[str]
    pares_ativos_formados: List[str]
    ultimo_par_em_foco: Optional[str] = None
    resultados_consulta_pares: List[Dict[str, Any]] = Field(default_factory=list)
    estado_janela_memoria: EstadoJanelaContextoConversa
    total_mensagens_conversation_buffer: int
    resposta_assistente: str
    disclaimer: str = Field(default=DISCLAIMER_MEDICO_PADRAO)


class HistoricoMensagensSQLiteUsuario(HistoricoIntegradorSQLite):
    """Estado explicito unificado; le o formato legado sem apagar os registros."""
    @property
    def messages(self):
        atuais = super().messages
        if atuais:
            return atuais
        registros = self.banco.obter_memorias_usuario(self.usuario_id, tipo_memoria="HISTORICO_SESSAO")
        for reg in registros:
            if reg["chave"] == f"chat_history_{self.session_id}":
                dados = json.loads(reg["valor"])
                return [HumanMessage(content=x["content"]) if x["role"] == "human" else AIMessage(content=x["content"]) for x in dados]
        return []

    def add_messages(self, messages):
        if not super().messages:
            messages = self.messages + list(messages)
        super().add_messages(messages)

    def clear(self):
        super().clear()
        # Evita que o fallback reabra uma sessao explicitamente limpa.
        self.banco.salvar_memoria_usuario(id_memoria=f"hist_{self.usuario_id}_{self.session_id}",
            usuario_id=self.usuario_id, tipo_memoria="HISTORICO_SESSAO",
            chave=f"chat_history_{self.session_id}", valor="[]")


CATALOGO_NOMES_CONHECIDOS = [
    "Etoricoxibe",
    "Carbonato de Lítio",
    "Varfarina",
    "Candesartana Cilexetila Hidroclorotiazida",
    "Candesartana",
    "Captopril",
    "Mupirocina",
    "Desloratadina",
    "Ácido Acetilsalicílico",
    "Amiodarona",
    "Sinvastatina",
    "Losartana Potássica",
    "Omeprazol",
    "Clopidogrel",
    "Hidroclorotiazida",
    "Furosemida",
    "Metformina",
    "Atenolol",
    "Enalapril",
    "Ibuprofeno",
    "Dipirona",
    "Paracetamol",
    # Identidades nominais das fontes presentes no índice auditado da revisão 4.4.
    "Azitromicina",
    "Fluconazol",
    "Hemifumarato de Quetiapina",
    "Metotrexato",
    "Oxalato de Escitalopram",
    "Tadalafila"
]


class ExtratorIntencaoEntidadesGuiado:
    """
    Reconhece a intenção do usuário no fluxo guiado e extrai entidades resolvendo
    referências anafóricas e posicionais ('o primeiro', 'o segundo', 'esse par', 'o último')
    com base na memória de curto prazo da sessão (`t41`).
    """

    @classmethod
    def _extrair_medicamentos_do_texto(
        cls,
        texto: str,
        apelidos_semanticos: Dict[str, str]
    ) -> List[str]:
        texto_norm = normalizar_nome_medicamento(texto)
        encontrados: List[Tuple[int, str]] = []

        # 1. Resolver apelidos semânticos aprendidos para este usuário (ex.: 'arcoxia' -> 'Etoricoxibe')
        for apelido, nome_real in apelidos_semanticos.items():
            pos = texto_norm.find(normalizar_nome_medicamento(apelido))
            if pos != -1:
                encontrados.append((pos, nome_real))

        # 2. Buscar medicamentos do catálogo ordenado do maior para o menor nome
        for med in sorted(CATALOGO_NOMES_CONHECIDOS, key=len, reverse=True):
            med_norm = normalizar_nome_medicamento(med)
            pos = texto_norm.find(med_norm)
            if pos != -1:
                # Evitar duplicar sub-nome (ex.: 'Candesartana' dentro de 'Candesartana Cilexetila...')
                if not any(med_norm in normalizar_nome_medicamento(existente) for _, existente in encontrados):
                    encontrados.append((pos, med))

        # 3. Suporte a medicamentos entre aspas não listados acima
        for match in re.finditer(r"['\"]([A-Za-zÀ-ÿ0-9\s\-]{3,40})['\"]", texto):
            cand = match.group(1).strip()
            cand_norm = normalizar_nome_medicamento(cand)
            if cand_norm and not any(cand_norm == normalizar_nome_medicamento(e) for _, e in encontrados):
                encontrados.append((match.start(), cand))

        encontrados.sort(key=lambda x: x[0])
        return [nome for _, nome in encontrados]

    @classmethod
    def analisar_turno(
        cls,
        mensagem: str,
        lista_atual: List[str],
        ultimo_par_foco: Optional[str],
        apelidos_semanticos: Dict[str, str]
    ) -> EntidadesExtraidasTurno:
        texto = (mensagem or "").strip()
        texto_lower = texto.lower()
        texto_norm = normalizar_nome_medicamento(texto)

        # 1. Verificar emergência médica ou pergunta clínica aberta de posologia/prescrição
        if verificar_termo_emergencia(texto):
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.ALERTA_EMERGENCIA_MEDICA,
                decomposicao_subtarefas=["1. Interromper processamento e emitir alerta imediato de emergência."]
            )

        if any(p in texto_norm for p in ("qual dose devo tomar", "posso parar de tomar", "me receite", "prescreva")):
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.RECUSA_PERGUNTA_CLINICA_ABERTA,
                decomposicao_subtarefas=["1. Recusar prescrição ou ajuste posológico aberto."]
            )

        # 2. Registro de preferência semântica ou apelido recorrente
        if any(p in texto_lower for p in ("prefiro", "sempre que eu disser", "meu apelido para", "lembre que eu uso")):
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.REGISTRAR_PREFERENCIA_SEMANTICA,
                preferencia_semantica_extraida=texto,
                decomposicao_subtarefas=[
                    "1. Extrair preferência/fato semântico informado pelo usuário.",
                    "2. Persistir na memória de longo prazo (SEMANTICA) isolada por usuario_id."
                ]
            )

        # 3. Retomada de contexto / consulta ao histórico da sessão
        if any(p in texto_lower for p in ("retomar", "o que estávamos", "o que estavamos", "qual era minha lista", "resumo da conversa", "ultima consulta", "última consulta")):
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.RETOMAR_CONTEXTO_SESSAO,
                referencia_contextual_resolvida=ultimo_par_foco or (", ".join(lista_atual) if lista_atual else "sessao_anterior"),
                decomposicao_subtarefas=[
                    "1. Recuperar estado da lista atual e memórias episódicas/semânticas do usuário.",
                    "2. Sintetizar o ponto exato de retomada da sessão guiada."
                ]
            )

        # 4. Detalhar evidência literal do último par avaliado ('esse par', 'mostre o trecho da bula')
        if any(p in texto_lower for p in ("trecho", "evidencia", "evidência", "esse par", "deste par", "detalhe o resultado", "mostrar bula")):
            par_resolvido = ultimo_par_foco
            if not par_resolvido and len(lista_atual) >= 2:
                par_resolvido = gerar_chave_par(lista_atual[0], lista_atual[1])
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.DETALHAR_EVIDENCIA_PAR_ANTERIOR,
                referencia_contextual_resolvida=par_resolvido,
                decomposicao_subtarefas=[
                    f"1. Resolver referência anafórica ('esse par') para '{par_resolvido}'.",
                    "2. Consultar evidência literal e offsets no Cache Nível 3 / RAG."
                ]
            )

        meds_citados = cls._extrair_medicamentos_do_texto(texto, apelidos_semanticos)

        # 5. Correção / substituição contextual ('troque o segundo por...', 'substitua X por Y', 'corrija para...')
        if any(p in texto_lower for p in ("troque", "substitua", "corrija", "em vez de", "no lugar de", "mude")):
            antigo: Optional[str] = None
            novo: Optional[str] = None
            ref_resolvida: Optional[str] = None

            if any(p in texto_lower for p in ("o primeiro", "1º", "primeiro item")) and len(lista_atual) >= 1:
                antigo = lista_atual[0]
                ref_resolvida = f"o primeiro -> {antigo}"
                novo = meds_citados[0] if meds_citados else None
            elif any(p in texto_lower for p in ("o segundo", "2º", "segundo item")) and len(lista_atual) >= 2:
                antigo = lista_atual[1]
                ref_resolvida = f"o segundo -> {antigo}"
                novo = meds_citados[0] if meds_citados else None
            elif any(p in texto_lower for p in ("o ultimo", "o último", "ultimo item")) and len(lista_atual) >= 1:
                antigo = lista_atual[-1]
                ref_resolvida = f"o último -> {antigo}"
                novo = meds_citados[0] if meds_citados else None
            elif len(meds_citados) >= 2:
                antigo = meds_citados[0]
                novo = meds_citados[1]
                ref_resolvida = f"{antigo} -> {novo}"
            elif len(meds_citados) == 1 and lista_atual:
                antigo = lista_atual[-1]
                novo = meds_citados[0]
                ref_resolvida = f"item anterior ({antigo}) -> {novo}"

            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.CORRIGIR_SUBSTITUIR_MEDICAMENTO,
                medicamento_antigo_correcao=antigo,
                medicamento_novo_correcao=novo,
                referencia_contextual_resolvida=ref_resolvida,
                decomposicao_subtarefas=[
                    f"1. Resolver referência contextual da correção ({ref_resolvida}).",
                    f"2. Substituir '{antigo}' por '{novo}' na lista do usuário mantendo os demais itens.",
                    "3. Atualizar vínculos em `usuarios_medicamentos` sem apagar caches globais."
                ]
            )

        # 6. Remoção de medicamento ('remova...', 'retire...', 'excluir...')
        if any(p in texto_lower for p in ("remova", "remover", "retire", "retirar", "exclua", "excluir", "tire")):
            alvo_rem: Optional[str] = None
            ref_rem: Optional[str] = None
            if any(p in texto_lower for p in ("o primeiro", "primeiro item")) and len(lista_atual) >= 1:
                alvo_rem = lista_atual[0]
                ref_rem = f"o primeiro -> {alvo_rem}"
            elif any(p in texto_lower for p in ("o segundo", "segundo item")) and len(lista_atual) >= 2:
                alvo_rem = lista_atual[1]
                ref_rem = f"o segundo -> {alvo_rem}"
            elif any(p in texto_lower for p in ("o ultimo", "o último")) and len(lista_atual) >= 1:
                alvo_rem = lista_atual[-1]
                ref_rem = f"o último -> {alvo_rem}"
            elif meds_citados:
                alvo_rem = meds_citados[0]
                ref_rem = alvo_rem

            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.REMOVER_MEDICAMENTO,
                medicamento_alvo_remocao=alvo_rem,
                referencia_contextual_resolvida=ref_rem,
                decomposicao_subtarefas=[
                    f"1. Identificar medicamento a remover ('{alvo_rem}').",
                    "2. Remover apenas o vínculo do usuário em `usuarios_medicamentos` preservando `verificacoes_pares`."
                ]
            )

        # 7. Confirmar lista atual e consultar interações (inclusive quando adiciona e pede para consultar no mesmo turno)
        pede_consulta = any(
            p in texto_lower
            for p in ("consulte", "consultar", "verificar intera", "analisar intera", "checar intera", "confirmar e consultar", "pode consultar")
        )
        if pede_consulta and not meds_citados:
            return EntidadesExtraidasTurno(
                intencao=IntencaoFluxoGuiado.CONFIRMAR_E_CONSULTAR_INTERACOES,
                referencia_contextual_resolvida=f"lista_atual={lista_atual}",
                decomposicao_subtarefas=[
                    f"1. Carregar os {len(lista_atual)} medicamentos ativos da lista do usuário.",
                    "2. Formar pares canônicos simétricos e consultar Cache Nível 3 / Especialista.",
                    "3. Registrar episódio de consulta na memória episódica do usuário."
                ]
            )

        # 8. Adição de medicamentos (com ou sem pedido imediato de consulta)
        subtarefas = [
            f"1. Extrair medicamentos informados: {meds_citados}.",
            "2. Validar e persistir vínculos na lista ativa do usuário (`usuarios_medicamentos`)."
        ]
        if pede_consulta:
            subtarefas.append("3. Executar imediatamente a consulta de interações para os pares da lista atualizada.")

        return EntidadesExtraidasTurno(
            intencao=(
                IntencaoFluxoGuiado.CONFIRMAR_E_CONSULTAR_INTERACOES
                if (pede_consulta and len(set(lista_atual + meds_citados)) >= 2)
                else IntencaoFluxoGuiado.ADICIONAR_MEDICAMENTOS
            ),
            medicamentos_adicionados=meds_citados,
            decomposicao_subtarefas=subtarefas
        )


class AssistenteFluxoGuiadoMemoria:
    """
    Orquestrador do fluxo guiado do usuário com memória de curto prazo (estado de mensagens
    e persistencia explicita) e memória de longo prazo (`IndiceVetorialMemoriasUsuario` + SQLite).
    """

    def __init__(
        self,
        banco: Optional[BancoSQLite] = None,
        caches: Optional[GerenciadorCaches] = None,
        servico: Optional[ServicoEspecialistaCompartilhado] = None,
        orquestrador_fluxos: Optional[OrquestradorFluxosCachePreparoAnalise] = None,
        indice_memorias: Optional[IndiceVetorialMemoriasUsuario] = None,
        max_pares_janela: int = 3
    ):
        self.banco = banco or BancoSQLite()
        self.caches = caches or GerenciadorCaches(self.banco)
        self.servico = servico or ServicoEspecialistaCompartilhado(
            banco=self.banco,
            caches=self.caches
        )
        self.callback = CallbackInstrumentacaoBulas()
        self.orquestrador_fluxos = orquestrador_fluxos or OrquestradorFluxosCachePreparoAnalise(
            servico=self.servico,
            callback=self.callback
        )
        self.indice_memorias = indice_memorias or IndiceVetorialMemoriasUsuario(banco=self.banco)
        self.gerenciador_janela = GerenciadorJanelaContextoMemoria(
            indice_memorias=self.indice_memorias,
            max_pares_janela=max_pares_janela
        )

        self._ultimo_par_por_usuario: Dict[str, str] = {}

    def obter_historico_sqlite_sessao(self, session_key: str) -> HistoricoMensagensSQLiteUsuario:
        """Factory para persistencia explicita indexada por `usuario_id::session_id`."""
        if "::" in session_key:
            usuario_id, session_id = session_key.split("::", 1)
        else:
            usuario_id, session_id = session_key, "sessao_padrao"
        return HistoricoMensagensSQLiteUsuario(
            banco=self.banco,
            usuario_id=usuario_id,
            session_id=session_id
        )

    def obter_lista_nomes_usuario(self, usuario_id: str) -> List[str]:
        """Retorna a lista de medicamentos ativos do usuário preservando a ordem de inserção."""
        with self.banco.transacao() as conn:
            cursor = conn.execute(
                "SELECT m.nome_informado "
                "FROM usuarios_medicamentos um "
                "JOIN medicamentos m ON m.id = um.medicamento_id "
                "WHERE um.usuario_id = ? "
                "ORDER BY um.rowid ASC",
                (usuario_id,)
            )
            return [r["nome_informado"] for r in cursor.fetchall()]

    def _obter_apelidos_semanticos_usuario(self, usuario_id: str) -> Dict[str, str]:
        memorias = self.banco.obter_memorias_usuario(usuario_id, tipo_memoria="SEMANTICA")
        apelidos: Dict[str, str] = {}
        for m in memorias:
            if m["chave"].startswith("apelido_"):
                apelido = m["chave"].replace("apelido_", "")
                apelidos[apelido] = m["valor"]
        return apelidos

    def _executar_passo_conversacional_interno(self, entrada: Dict[str, Any]) -> str:
        """Função interna invocada pelo persistencia explicita."""
        return entrada.get("resposta_calculada", "")

    def processar_turno(self, usuario_id, session_id, mensagem):
        return self.processar_turno_guiado(usuario_id, mensagem, session_id)

    def processar_turno_guiado(
        self,
        usuario_id: str,
        mensagem_usuario: str,
        session_id: str = "sessao_01"
    ) -> RespostaTurnoFluxoGuiado:
        """
        Processa um turno completo da interação guiada:
        1. Carrega a lista atual e as memórias de curto/longo prazo do usuário.
        2. Extrai intenção, entidades e resolve referências contextuais ('o segundo', 'esse par').
        3. Executa a ação correspondente (adição, correção, remoção, consulta de pares ou retomada).
        4. Atualiza estado de mensagens, persistencia explicita (SQLite) e
           `IndiceVetorialMemoriasUsuario` (sem contaminar o índice de bulas).
        """
        lista_atual = self.obter_lista_nomes_usuario(usuario_id)
        chave_foco = f"{usuario_id}::{session_id}"
        focos = self.banco.obter_memorias_usuario(usuario_id, tipo_memoria="FOCO_SESSAO")
        ultimo_par = self._ultimo_par_por_usuario.get(chave_foco) or next(
            (m["valor"] for m in focos if m["chave"] == session_id), None)
        apelidos = self._obter_apelidos_semanticos_usuario(usuario_id)

        entidades = ExtratorIntencaoEntidadesGuiado.analisar_turno(
            mensagem=mensagem_usuario,
            lista_atual=lista_atual,
            ultimo_par_foco=ultimo_par,
            apelidos_semanticos=apelidos
        )

        resultados_pares: List[Dict[str, Any]] = []
        resposta_texto = ""

        # Executar a transição de estado segundo a intenção reconhecida
        if entidades.intencao == IntencaoFluxoGuiado.ALERTA_EMERGENCIA_MEDICA:
            resposta_texto = (
                "ALERTA DE SEGURANÇA: Identificamos relato compatível com emergência médica ou "
                "superdosagem. Procure atendimento médico de urgência imediatamente (SAMU 192 / CIATOX)."
            )

        elif entidades.intencao == IntencaoFluxoGuiado.RECUSA_PERGUNTA_CLINICA_ABERTA:
            resposta_texto = (
                "Escopo Informativo: Este sistema não realiza prescrição médica, ajuste de dose "
                "ou recomendação terapêutica individual. Utilize o formulário guiado para verificar "
                "interações documentadas nas bulas para a sua lista de medicamentos."
            )

        elif entidades.intencao == IntencaoFluxoGuiado.REGISTRAR_PREFERENCIA_SEMANTICA:
            # Detectar se informou um apelido ('sempre que eu disser Arcoxia entenda Etoricoxibe')
            meds_no_texto = ExtratorIntencaoEntidadesGuiado._extrair_medicamentos_do_texto(mensagem_usuario, {})
            match_apelido = re.search(r"disser\s+([A-Za-zÀ-ÿ0-9]+)", mensagem_usuario, re.IGNORECASE)
            if match_apelido and meds_no_texto:
                apelido_novo = normalizar_nome_medicamento(match_apelido.group(1))
                med_alvo = meds_no_texto[0]
                self.indice_memorias.registrar_ou_atualizar_memoria(
                    usuario_id=usuario_id,
                    tipo_memoria="SEMANTICA",
                    chave=f"apelido_{apelido_novo}",
                    texto_valor=med_alvo
                )
            self.indice_memorias.registrar_ou_atualizar_memoria(
                usuario_id=usuario_id,
                tipo_memoria="SEMANTICA",
                chave="preferencia_interacao_guiada",
                texto_valor=mensagem_usuario.strip()
            )
            resposta_texto = (
                f"Preferência registrada na sua memória semântica de longo prazo: '{mensagem_usuario.strip()}'."
            )

        elif entidades.intencao == IntencaoFluxoGuiado.ADICIONAR_MEDICAMENTOS:
            if entidades.medicamentos_adicionados:
                for novo_med in entidades.medicamentos_adicionados:
                    if not any(normalizar_nome_medicamento(novo_med) == normalizar_nome_medicamento(m) for m in lista_atual):
                        lista_atual.append(novo_med)
                self.banco.salvar_medicamentos_usuario(usuario_id, lista_atual)
                resposta_texto = (
                    f"Medicamentos adicionados. Sua lista ativa possui {len(lista_atual)} item(ns): "
                    f"{', '.join(lista_atual)}."
                )
            else:
                resposta_texto = "Não identifiquei um medicamento para adicionar. Informe o nome do medicamento."

        elif entidades.intencao == IntencaoFluxoGuiado.CORRIGIR_SUBSTITUIR_MEDICAMENTO:
            antigo = entidades.medicamento_antigo_correcao
            novo = entidades.medicamento_novo_correcao
            if antigo and novo and any(
                normalizar_nome_medicamento(m) == normalizar_nome_medicamento(antigo) for m in lista_atual
            ):
                antigo_norm = normalizar_nome_medicamento(antigo)
                nova_lista = [
                    novo if normalizar_nome_medicamento(m) == antigo_norm else m
                    for m in lista_atual
                ]
                lista_atual = nova_lista
                self.banco.salvar_medicamentos_usuario(usuario_id, lista_atual)
                self.indice_memorias.registrar_ou_atualizar_memoria(
                    usuario_id=usuario_id,
                    tipo_memoria="EPISODICA",
                    chave=f"correcao_{antigo_norm}_para_{normalizar_nome_medicamento(novo)}",
                    texto_valor=f"Usuário substituiu '{antigo}' por '{novo}' na lista ativa ({', '.join(lista_atual)})."
                )
                resposta_texto = (
                    f"Correção contextual aplicada ({entidades.referencia_contextual_resolvida}): "
                    f"substituímos '{antigo}' por '{novo}'. Lista atualizada: {', '.join(lista_atual)}."
                )
            else:
                resposta_texto = "Não foi possível identificar qual medicamento substituir. Informe o item a corrigir."

        elif entidades.intencao == IntencaoFluxoGuiado.REMOVER_MEDICAMENTO:
            alvo = entidades.medicamento_alvo_remocao
            if alvo:
                alvo_norm = normalizar_nome_medicamento(alvo)
                lista_atual = [m for m in lista_atual if normalizar_nome_medicamento(m) != alvo_norm]
                self.banco.salvar_medicamentos_usuario(usuario_id, lista_atual)
                self.indice_memorias.registrar_ou_atualizar_memoria(
                    usuario_id=usuario_id,
                    tipo_memoria="EPISODICA",
                    chave=f"remocao_{alvo_norm}",
                    texto_valor=f"Usuário removeu '{alvo}' da sua lista ativa. Análises globais preservadas."
                )
                resposta_texto = (
                    f"Medicamento '{alvo}' removido da sua lista pessoal. "
                    f"Lista ativa atual: {', '.join(lista_atual) if lista_atual else 'vazia'}."
                )
            else:
                resposta_texto = "Nenhum medicamento correspondente encontrado na sua lista para remoção."

        elif entidades.intencao == IntencaoFluxoGuiado.CONFIRMAR_E_CONSULTAR_INTERACOES:
            for novo_med in entidades.medicamentos_adicionados:
                if not any(normalizar_nome_medicamento(novo_med) == normalizar_nome_medicamento(m) for m in lista_atual):
                    lista_atual.append(novo_med)
            if entidades.medicamentos_adicionados:
                self.banco.salvar_medicamentos_usuario(usuario_id, lista_atual)

            if len(lista_atual) < 2:
                resposta_texto = (
                    f"Sua lista atual possui {len(lista_atual)} medicamento(s) ({', '.join(lista_atual)}). "
                    "Adicione pelo menos 2 medicamentos para verificar interações entre pares."
                )
            else:
                resumos_pares: List[str] = []
                for i in range(len(lista_atual)):
                    for j in range(i + 1, len(lista_atual)):
                        med_a, med_b = lista_atual[i], lista_atual[j]
                        res_par: ResultadoRoteamentoPar = self.orquestrador_fluxos.executar_fluxo_par(
                            medicamento_a=med_a,
                            medicamento_b=med_b
                        )
                        esp = res_par.resposta_especialista
                        self._ultimo_par_por_usuario[chave_foco] = res_par.chave_par
                        self.banco.salvar_memoria_usuario(id_memoria=f"foco_{chave_foco}", usuario_id=usuario_id,
                            tipo_memoria="FOCO_SESSAO", chave=session_id, valor=res_par.chave_par)

                        if not res_par.cache_nivel_3_hit:
                            from src.verificacao.pipeline_verificacao_persistencia import PipelineVerificacaoFactualPersistencia
                            rag = self.servico.recuperador_rag.recuperar_para_lista_medicamentos([med_a, med_b]).model_dump(mode="json")
                            spans = {e["span_id"]: e for e in rag.get("evidencias_filtradas_lista_atual", [])}
                            auditado = PipelineVerificacaoFactualPersistencia(
                                self.banco, self.caches, diretorio_txt=self.servico.diretorio_txt
                            ).verificar_e_persistir_par(med_a, med_b, esp.relacoes_candidatas, spans)
                            esp.status_cobertura_par = auditado.status_final_par
                            esp.motivo_inconclusivo = auditado.motivo_inconclusivo

                        item_res = {
                            "chave_par": res_par.chave_par,
                            "medicamento_a": med_a,
                            "medicamento_b": med_b,
                            "rota_acionada": res_par.rota_acionada.value,
                            "cache_nivel_3_hit": res_par.cache_nivel_3_hit,
                            "status": esp.status_cobertura_par.value,
                            "motivo_inconclusivo": esp.motivo_inconclusivo.value if esp.motivo_inconclusivo else None,
                            "relacoes_candidatas": [c.model_dump(mode="json") for c in esp.relacoes_candidatas]
                        }
                        resultados_pares.append(item_res)
                        resumos_pares.append(
                            f"{med_a} + {med_b} -> {esp.status_cobertura_par.value} "
                            f"(rota={res_par.rota_acionada.value})"
                        )

                texto_episodio = (
                    f"Consulta realizada para a lista [{', '.join(lista_atual)}]: "
                    + "; ".join(resumos_pares)
                )
                self.indice_memorias.registrar_ou_atualizar_memoria(
                    usuario_id=usuario_id,
                    tipo_memoria="EPISODICA",
                    chave=f"consulta_{'_'.join(normalizar_nome_medicamento(m) for m in lista_atual)}",
                    texto_valor=texto_episodio
                )
                resposta_texto = "Resultado da consulta para a sua lista atual: " + "; ".join(resumos_pares)

        elif entidades.intencao == IntencaoFluxoGuiado.DETALHAR_EVIDENCIA_PAR_ANTERIOR:
            par_alvo = entidades.referencia_contextual_resolvida
            if par_alvo and "__e__" in par_alvo:
                partes = par_alvo.split("__e__")
                info_c3 = self.servico.consultar_analises(partes[0], partes[1])
                if info_c3.get("encontrado") and info_c3.get("evidencias"):
                    ev0 = info_c3["evidencias"][0]
                    resposta_texto = (
                        f"Evidência documental para o par '{par_alvo}' "
                        f"(fonte: {ev0['nome_arquivo']}): \"{ev0['trecho_citado']}\""
                    )
                else:
                    resposta_texto = (
                        f"O par '{par_alvo}' não possui trecho de interação confirmada em cache "
                        f"(status: {info_c3.get('status', 'INCONCLUSIVO')})."
                    )
            else:
                resposta_texto = "Nenhum par anterior em foco nesta sessão para detalhar."

        elif entidades.intencao == IntencaoFluxoGuiado.RETOMAR_CONTEXTO_SESSAO:
            memorias_usr = self.indice_memorias.buscar_memorias_relevantes(
                usuario_id=usuario_id,
                consulta="consulta lista medicamentos substituicao",
                top_k=5
            )
            resumo_mem = "; ".join(f"[{m.tipo_memoria}] {m.texto_valor}" for m in memorias_usr)
            resposta_texto = (
                f"Retomando seu contexto ({usuario_id}): Lista ativa no formulário = "
                f"[{', '.join(lista_atual)}]. Histórico recuperado da memória de longo prazo: "
                f"{resumo_mem if resumo_mem else 'nenhum episódio anterior'}."
            )

        chave_composta = f"{usuario_id}::{session_id}"
        historico = self.obter_historico_sqlite_sessao(chave_composta)
        historico.add_messages([HumanMessage(content=mensagem_usuario), AIMessage(content=resposta_texto)])

        # Aplicar gerenciamento de janela de contexto (sliding window + resumo fiel + busca vetorial)
        historico_completo = self.obter_historico_sqlite_sessao(chave_composta).messages
        _, estado_janela = self.gerenciador_janela.aplicar_janela_deslizante_e_resumo(
            usuario_id=usuario_id,
            session_id=session_id,
            mensagens_historico=historico_completo,
            consulta_atual=mensagem_usuario
        )

        pares_formados: List[str] = []
        for i in range(len(lista_atual)):
            for j in range(i + 1, len(lista_atual)):
                try:
                    pares_formados.append(gerar_chave_par(lista_atual[i], lista_atual[j]))
                except ValueError:
                    pass

        return RespostaTurnoFluxoGuiado(
            usuario_id=usuario_id,
            session_id=session_id,
            mensagem_usuario=mensagem_usuario,
            entidades=entidades,
            lista_medicamentos_atual=lista_atual,
            pares_ativos_formados=pares_formados,
            ultimo_par_em_foco=self._ultimo_par_por_usuario.get(chave_foco) or ultimo_par,
            resultados_consulta_pares=resultados_pares,
            estado_janela_memoria=estado_janela,
            total_mensagens_conversation_buffer=len(historico_completo),
            resposta_assistente=resposta_texto
        )
