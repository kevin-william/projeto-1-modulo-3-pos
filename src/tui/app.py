"""Aplicação interativa. Execute: python -m src.tui.app --usuario demo."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Collapsible,
    Footer,
    Header,
    Input,
    ProgressBar,
    RichLog,
    Static,
    TabbedContent,
    TabPane
)
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines, construir_integrador_com_historico
from src.integracao.tui_textual import ControladorFormularioTextual
from src.persistencia.banco_sqlite import BancoSQLite
from src.config import RAIZ_PROJETO


def humanizar_passo_agente(tool_name: str, observation: Any) -> str:
    """Traduz passos técnicos de tool-calling em linguagem clara e humanizada."""
    if tool_name == "consultar_sql_leitura":
        return "📊 [Consulta ao Banco SQLite] O agente consultou os dados de medicamentos cadastrados para o seu usuário."
    elif tool_name == "recuperar_evidencias":
        return "📚 [Busca RAG nas Bulas] O agente pesquisou no acervo oficial de bulas da ANVISA e recuperou os trechos clínicos com contexto original."
    elif tool_name == "classificar_trechos_interacao":
        info = ""
        if isinstance(observation, dict):
            hit = "reaproveitada do cache local" if observation.get("cache_hit") else "realizada na API TypeSafe"
            info = f" (triagem {hit})"
        return f"🔬 [Triagem com Jev] O agente enviou o trecho para confirmação de relevância clínica com o modelo Jev{info}."
    elif tool_name == "consultar_analises":
        return "⚡ [Verificação de Cache] O agente conferiu se o par de medicamentos já havia sido homologado e verificado previamente no banco."
    elif tool_name == "preparar_bula":
        return "📄 [Preparo Documental] O agente orquestrou a estruturação e segmentação de uma bula local."
    elif tool_name == "persistir_verificacao_validada":
        return "🔒 [Auditoria Clínica] O agente validou e registrou com segurança a interação no banco relacional."
    else:
        return f"⚙️ [Ferramenta {tool_name}] Execução de ferramenta concluída com sucesso."


class BulasApp(App):
    TITLE = "Bulas em Contexto"
    CSS = """
    Input { margin: 0 1; }
    Horizontal { height: auto; }
    Button { margin: 1; }
    #lista, #estado { padding: 1; height: auto; }
    #resultados { min-height: 8; padding: 1; height: auto; }
    RichLog { height: 8; border: solid $primary; }
    #acompanhamento { height: auto; padding: 1; border: solid $primary; }
    #etapas, #detalhe_progresso { height: auto; }
    .painel-ajuda { padding: 1; margin: 1 0; border: round $accent; background: $surface; }
    .painel-progresso-etapa { padding: 1; margin: 1 0; background: $surface-lighten-1; border: round $primary; }
    .painel-resposta-humanizada { padding: 1; margin: 1 0; background: $panel; border-left: thick $success; }
    .card-atividade { padding: 1; margin: 1 0; border: round $accent; background: $surface; }
    TabbedContent { height: auto; }
    TabPane { padding: 1; }
    """
    BINDINGS = [("ctrl+q", "quit", "Sair")]

    TEXTO_GUIADO_PARA_QUE_SERVE = (
        "PARA QUE SERVE O FLUXO GUIADO:\n"
        "O Fluxo Guiado é um assistente conversacional inteligente dotado de memória multi-turno "
        "(taxonomia CoALA: Working Memory, Semântica e Episódica). Ele permite gerenciar sua lista "
        "de medicamentos e esclarecer dúvidas contextuais em linguagem natural sem precisar clicar "
        "manualmente nos botões individuais do formulário.\n\n"
        "Principais funções:\n"
        "• Reconhece intenções (adicionar, remover, substituir, consultar e detalhar evidências).\n"
        "• Resolve referências de posição e anáforas ('o segundo', 'esse par', 'o último').\n"
        "• Mantém memória isolada por usuário de curto prazo (sessão) e longo prazo (preferências).\n"
        "• Proteção estrita: recusa consultas clínicas abertas (prescrição/posologia) e emite alerta de emergência médica."
    )

    TEXTO_GUIADO_COMO_USAR = (
        "COMO USAR O FLUXO GUIADO:\n"
        "Digite seu comando em linguagem natural no campo abaixo e clique em 'Enviar comando guiado'.\n\n"
        "Exemplos de comandos práticos:\n"
        "1. Substituição contextual: 'Troque o segundo por Carbonato de Lítio'\n"
        "2. Adicionar itens: 'Adicione Paracetamol e Omeprazol à minha lista'\n"
        "3. Remover item: 'Remova o Etoricoxibe da lista'\n"
        "4. Detalhar evidências: 'Mostre o trecho da bula sobre esse par' ou 'Explique essa interação'\n"
        "5. Salvar e consultar: 'Salve minha lista e consulte as interações'\n"
        "6. Definir preferência: 'Prefiro explicações resumidas'"
    )

    TEXTO_AGENTE_PARA_QUE_SERVE = (
        "PARA QUE SERVE O EXECUTAR AGENTE:\n"
        "O 'Executar Agente' aciona o Agente Especialista Integrador Unificado (baseado em LangChain "
        "create_agent com estado explícito e histórico persistente no SQLite).\n\n"
        "Ele é um agente analítico autônomo com capacidade de raciocínio e chamada de ferramentas (tool calling) sobre 6 ferramentas estruturadas:\n"
        "1. consultar_analises: Busca direta no Cache Nível 3 SQLite de pares já verificados.\n"
        "2. preparar_bula: Orquestra o pipeline 2A de segmentação e triagem de bulas.\n"
        "3. classificar_trechos_interacao: Triagem tipada de trechos na API externa da TypeSafe (Jev).\n"
        "4. recuperar_evidencias: Busca vetorial semântica no índice FAISS com contexto pai.\n"
        "5. consultar_sql_leitura: Text-to-Query para consultas SQL somente-leitura nas tabelas do usuário.\n"
        "6. persistir_verificacao_validada: Gravação formal e auditada de interações clínicas."
    )

    TEXTO_AGENTE_COMO_USAR = (
        "COMO USAR O EXECUTAR AGENTE:\n"
        "Digite uma consulta ou comando analítico no campo abaixo e clique em 'Executar agente'. "
        "O agente planeja as etapas e exibe as ferramentas executadas no log de execução inferior.\n\n"
        "Exemplos de solicitações para o agente:\n"
        "1. Consulta SQL de dados: 'Consulte no banco SQL quais medicamentos meu usuário possui cadastrados.'\n"
        "2. Recuperação RAG nas bulas: 'Recupere no índice RAG as evidências para Etoricoxibe e Carbonato de Lítio.'\n"
        "3. Triagem Jev de trecho: 'Classifique com o Jev o trecho: Pacientes em uso de varfarina devem monitorar coagulação.'\n"
        "4. Inspeção de cache de pares: 'Verifique no cache se existe análise pronta para o par Captopril e Paracetamol.'"
    )

    def __init__(self, usuario="demo", endpoints=None, modo_exibicao=None, **kwargs):
        super().__init__(**kwargs)
        banco = BancoSQLite(str(RAIZ_PROJETO / os.getenv("SQLITE_DB_PATH", "data/bulas_contexto.db"))) if endpoints is None else None
        if endpoints is None and os.getenv("BULAS_DEMO") == "1":
            from src.demo import criar_endpoints_demo
            endpoints = criar_endpoints_demo(banco)
        self.endpoints = endpoints or ServicoEndpointsPipelines(banco=banco)
        self.modo_exibicao = modo_exibicao
        self.controle = ControladorFormularioTextual(usuario, self.endpoints)
        self.integrador = construir_integrador_com_historico(self.endpoints.servico_especialista, usuario_id=usuario)
        self.historico_cards: List[str] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="estado")
        yield Static("", id="lista")
        with TabbedContent(initial="tab_consulta", id="abas_tui"):
            with TabPane("Consulta de Interações", id="tab_consulta"):
                with VerticalScroll():
                    yield Input(placeholder="Nome do medicamento", id="medicamento")
                    with Horizontal():
                        yield Button("Adicionar", id="adicionar")
                        yield Button("Remover", id="remover")
                        yield Button("Salvar lista", id="salvar", variant="primary")
                    with Horizontal():
                        yield Button("Consultar interações", id="consultar", variant="success")
                        yield Button("Cancelar", id="cancelar")
                        yield Button("Retomar", id="retomar")
                    with Vertical(id="acompanhamento"):
                        yield Static("", id="etapas", markup=False)
                        yield Static("", id="detalhe_progresso", markup=False)
                        yield ProgressBar(total=1, show_eta=False, id="progresso_consulta")
                    yield Static("A tabela de possíveis interações será exibida aqui após a consulta.", id="resultados", markup=True)
            with TabPane("Fluxo Guiado", id="tab_guiado"):
                with VerticalScroll():
                    with Horizontal():
                        yield Button("Para que serve", id="guiado_para_que_serve")
                        yield Button("Como usar", id="guiado_como_usar")
                    yield Input(placeholder="Fluxo guiado: Troque o segundo por ...", id="guiado")
                    with Horizontal():
                        yield Button("Enviar comando guiado", id="enviar", variant="primary")
                    with Vertical(classes="painel-progresso-etapa"):
                        yield Static("Aguardando seu comando em linguagem natural.", id="progresso_guiado")
                        yield ProgressBar(total=4, show_eta=False, id="barra_progresso_guiado")
                    yield Static("A resposta contextual humanizada aparecerá aqui.", id="saida_guiado", classes="painel-resposta-humanizada")
                    yield Static("Clique em 'Para que serve' ou 'Como usar' para ver as orientações do Fluxo Guiado.", id="ajuda_guiado", classes="painel-ajuda")
            with TabPane("Executar Agente", id="tab_agente"):
                with VerticalScroll():
                    with Horizontal():
                        yield Button("Para que serve", id="agente_para_que_serve")
                        yield Button("Como usar", id="agente_como_usar")
                    yield Input(placeholder="Agente: consulte SQL / triagem Jev de um trecho", id="agente")
                    with Horizontal():
                        yield Button("Executar agente", id="executar_agente", variant="primary")
                    with Vertical(classes="painel-progresso-etapa"):
                        yield Static("Aguardando sua consulta analítica para o agente.", id="progresso_agente")
                        yield ProgressBar(total=3, show_eta=False, id="barra_progresso_agente")
                    yield Static("Etapas das ferramentas acionadas aparecerão aqui.", id="passos_agente")
                    yield Static("A conclusão técnica fundamentada do agente aparecerá aqui.", id="saida_agente", classes="painel-resposta-humanizada")
                    yield Static("Clique em 'Para que serve' ou 'Como usar' para ver as orientações do Agente Especialista.", id="ajuda_agente", classes="painel-ajuda")
            with TabPane("Central de Acompanhamento", id="tab_acompanhamento"):
                with VerticalScroll():
                    yield Static("CENTRAL DE ACOMPANHAMENTO E HISTÓRICO DE PROCESSAMENTO\nAcompanhe aqui o fluxo, o raciocínio das ferramentas e as respostas humanizadas em tempo real.", id="titulo_acompanhamento")
                    yield Static("Nenhum dossiê de consulta gerado ainda.", id="dossie_detalhado_consulta", classes="card-atividade")
                    yield Static("Nenhuma atividade recente registrada.", id="timeline_acompanhamento", classes="card-atividade")
        yield RichLog(id="execucao", wrap=True, markup=False)
        yield Footer()

    def on_mount(self):
        self.query_one("#acompanhamento").display = False
        self.query_one("#cancelar", Button).disabled = True
        self.atualizar()

    def atualizar_progresso(self, evento):
        if not self.is_running or not self.query("#acompanhamento"):
            return
        painel = self.query_one("#acompanhamento")
        estava_oculto = not painel.display
        painel.display = True
        if estava_oculto:
            self.call_after_refresh(painel.scroll_visible, animate=False)
        nomes = {"lista": "Preparar consulta", "cache": "Verificar resultados salvos",
                 "analise": "Analisar e verificar pares", "resultados": "Exibir resultados"}
        estados = {"em_andamento": "Em andamento", "concluida": "Concluída",
                   "dispensada": "Dispensada", "cancelada": "Cancelada",
                   "interrompida": "Interrompida", "erro": "Falhou"}
        linhas = []
        for numero, (etapa, nome) in enumerate(nomes.items(), 1):
            progresso = self.controle.etapas_consulta.get(etapa)
            status = estados[progresso.estado] if progresso else "Aguardando"
            contagem = f" ({progresso.concluidos}/{progresso.total})" if progresso and progresso.total else ""
            linhas.append(f"{numero}. {nome}: {status}{contagem}")
        self.query_one("#etapas", Static).update("\n".join(linhas))
        detalhe = evento.detalhe
        if self.controle._evento_cancelamento.is_set() and self.controle.worker_em_execucao and evento.estado == "em_andamento":
            detalhe = "Cancelamento solicitado; aguardando a etapa atual terminar. " + detalhe
        self.query_one("#detalhe_progresso", Static).update("Progresso da etapa · " + detalhe)
        self.query_one("#progresso_consulta", ProgressBar).update(total=max(evento.total, 1), progress=evento.concluidos)
        self.atualizar()

    def atualizar(self):
        self.query_one("#lista", Static).update("Lista: " + ", ".join(self.controle.itens_rascunho))
        from src.config import resolver_configuracao
        modo = self.modo_exibicao or ("dummy" if os.getenv("BULAS_DEMO") == "1" else resolver_configuracao().modo_gerador)
        self.query_one("#estado", Static).update(f"Modo {modo} | {self.controle.status_barra_execucao}")

    def on_button_pressed(self, event: Button.Pressed):
        acao = event.button.id
        try:
            nome = self.query_one("#medicamento", Input).value
            if acao == "adicionar":
                self.controle.acao_adicionar_medicamento(nome)
            elif acao == "remover":
                self.controle.acao_remover_medicamento(nome)
            elif acao == "salvar":
                self.controle.acao_salvar_lista()
            elif acao == "retomar":
                self.controle.recarregar_sessao_do_banco()
            elif acao == "cancelar":
                self.controle.acao_cancelar_consulta()
            elif acao == "consultar":
                self.consultar()
            elif acao == "enviar":
                self.enviar_guiado()
            elif acao == "executar_agente":
                self.executar_agente()
            elif acao == "guiado_para_que_serve":
                self.query_one("#ajuda_guiado", Static).update(self.TEXTO_GUIADO_PARA_QUE_SERVE)
                self.query_one("#execucao", RichLog).write(self.TEXTO_GUIADO_PARA_QUE_SERVE)
            elif acao == "guiado_como_usar":
                self.query_one("#ajuda_guiado", Static).update(self.TEXTO_GUIADO_COMO_USAR)
                self.query_one("#execucao", RichLog).write(self.TEXTO_GUIADO_COMO_USAR)
            elif acao == "agente_para_que_serve":
                self.query_one("#ajuda_agente", Static).update(self.TEXTO_AGENTE_PARA_QUE_SERVE)
                self.query_one("#execucao", RichLog).write(self.TEXTO_AGENTE_PARA_QUE_SERVE)
            elif acao == "agente_como_usar":
                self.query_one("#ajuda_agente", Static).update(self.TEXTO_AGENTE_COMO_USAR)
                self.query_one("#execucao", RichLog).write(self.TEXTO_AGENTE_COMO_USAR)
            if acao in {"guiado_para_que_serve", "guiado_como_usar", "agente_para_que_serve", "agente_como_usar"}:
                campo = "guiado" if acao.startswith("guiado_") else "agente"
                self.query_one(f"#{campo}", Input).focus()
            self.atualizar()
        except Exception as exc:
            self.query_one("#execucao", RichLog).write(f"Falha: {type(exc).__name__}")

    def _adicionar_ao_historico_central(self, tipo: str, titulo: str, detalhes: List[str], conclusao: str):
        """Registra um card humanizado na Central de Acompanhamento."""
        agora = datetime.now().strftime("%H:%M:%S")
        linhas = [
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"🕒 [{agora}] {tipo}: {titulo}",
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        ]
        if detalhes:
            linhas.append("Etapas e ferramentas acionadas:")
            for d in detalhes:
                linhas.append(f"  • {d}")
        linhas.append("\nResultado / Conclusão:")
        linhas.append(conclusao)
        card_formatado = "\n".join(linhas)
        self.historico_cards.insert(0, card_formatado)
        self.query_one("#timeline_acompanhamento", Static).update("\n\n".join(self.historico_cards[:10]))

    def _atualizar_status_guiado(self, texto: str, passo: int):
        self.query_one("#progresso_guiado", Static).update(texto)
        self.query_one("#barra_progresso_guiado", ProgressBar).update(progress=passo)

    def _finalizar_sucesso_guiado(self, mensagem: str, resposta: str, intencao: str):
        self.query_one("#progresso_guiado", Static).update("✅ Processamento concluído com sucesso!")
        self.query_one("#barra_progresso_guiado", ProgressBar).update(progress=4)
        texto_saida = (
            f"💬 Você solicitou: \"{mensagem}\"\n"
            f"📌 Intenção identificada: {intencao}\n\n"
            f"🤖 Resposta do Assistente:\n{resposta}"
        )
        self.query_one("#saida_guiado", Static).update(texto_saida)
        self.query_one("#execucao", RichLog).write(f"Fluxo Guiado: {resposta}")
        self._adicionar_ao_historico_central(
            tipo="FLUXO GUIADO",
            titulo=f"Comando '{mensagem}'",
            detalhes=[f"Intenção reconhecida: {intencao}",
                      "Aplicadas as regras de escopo e segurança"],
            conclusao=resposta
        )

    def _finalizar_erro_guiado(self, mensagem: str, erro_msg: str):
        self.query_one("#progresso_guiado", Static).update("❌ Ocorreu uma instabilidade ao processar seu comando.")
        texto_erro = f"Não foi possível processar o comando '{mensagem}'. Detalhes: {erro_msg}"
        self.query_one("#saida_guiado", Static).update(texto_erro)
        self.query_one("#execucao", RichLog).write(f"Erro no Fluxo Guiado: {erro_msg}")
        self._adicionar_ao_historico_central("FLUXO GUIADO", "Falha no comando", [], texto_erro)

    def _atualizar_status_agente(self, texto: str, passo: int):
        self.query_one("#progresso_agente", Static).update(texto)
        self.query_one("#barra_progresso_agente", ProgressBar).update(progress=passo)

    def _registrar_passo_agente_visual(self, passos: List[str]):
        if passos:
            self.query_one("#passos_agente", Static).update("Etapas executadas pelo agente:\n" + "\n".join(f"  • {p}" for p in passos))
        else:
            self.query_one("#passos_agente", Static).update("Nenhuma ferramenta externa necessária para esta consulta.")

    def _finalizar_sucesso_agente(self, mensagem: str, resposta: str, passos: List[str]):
        self.query_one("#progresso_agente", Static).update("✅ Análise do agente concluída com sucesso!")
        self.query_one("#barra_progresso_agente", ProgressBar).update(progress=3)
        self._registrar_passo_agente_visual(passos)
        texto_saida = (
            f"🔍 Consulta solicitada: \"{mensagem}\"\n\n"
            f"💡 Conclusão fundamentada do Agente:\n{resposta}"
        )
        self.query_one("#saida_agente", Static).update(texto_saida)
        self.query_one("#execucao", RichLog).write(f"Agente: {resposta}")
        self._adicionar_ao_historico_central(
            tipo="EXECUTAR AGENTE",
            titulo=f"Consulta '{mensagem}'",
            detalhes=passos or ["Raciocínio direto baseado em conhecimento e contexto"],
            conclusao=resposta
        )

    def _finalizar_erro_agente(self, mensagem: str, erro_msg: str):
        self.query_one("#progresso_agente", Static).update("❌ Falha técnica ao executar as ferramentas do agente.")
        texto_erro = f"Não foi possível concluir a execução para '{mensagem}'. Detalhes: {erro_msg}"
        self.query_one("#saida_agente", Static).update(texto_erro)
        self.query_one("#execucao", RichLog).write(f"Erro no Agente: {erro_msg}")
        self._adicionar_ao_historico_central("EXECUTAR AGENTE", "Falha na execução", [], texto_erro)

    @work(exclusive=True, group="consulta", exit_on_error=False)
    async def consultar(self):
        botoes = (
            "consultar", "adicionar", "remover", "salvar", "retomar",
            "enviar", "executar_agente", "guiado_para_que_serve",
            "guiado_como_usar", "agente_para_que_serve", "agente_como_usar"
        )
        for nome in botoes:
            try:
                self.query_one(f"#{nome}", Button).disabled = True
            except Exception:
                pass
        self.query_one("#cancelar", Button).disabled = False
        self.query_one("#resultados", Static).update("Consultando interações. Acompanhe as etapas acima.")
        try:
            await self.controle.acao_consultar_interacoes_async(ao_progresso=self.atualizar_progresso)
            self.query_one("#resultados", Static).update(self.controle.renderizar_tabela_resumida_interacoes())
            if self.query("#dossie_detalhado_consulta"):
                self.query_one("#dossie_detalhado_consulta", Static).update(self.controle.renderizar_dossie_detalhado_central())
            # Registra também na central de acompanhamento
            if self.controle.ultima_consulta:
                c = self.controle.ultima_consulta
                resumo_pares = []
                for p in c.resultados_pares:
                    sev = p.severidade.value if hasattr(p.severidade, "value") else str(p.severidade)
                    sev_upper = sev.upper()
                    if sev_upper == "GRAVE":
                        cor = "bold red"
                    elif sev_upper in ("LEVE", "BAIXA", "BAIXO"):
                        cor = "bold blue"
                    elif sev_upper == "MODERADA":
                        cor = "bold yellow"
                    elif p.status.value == "RELATO_SEM_RELEVANCIA_CLINICA" or str(p.status) == "RELATO_SEM_RELEVANCIA_CLINICA":
                        cor = "bold blue"
                    else:
                        cor = ""
                    texto_par = f"[{p.medicamento_a} + {p.medicamento_b}]: {p.status.value} (Severidade: {sev})"
                    if cor:
                        resumo_pares.append(f"[{cor}]{texto_par}[/{cor}]")
                    else:
                        resumo_pares.append(texto_par)
                self._adicionar_ao_historico_central(
                    tipo="CONSULTA DE INTERAÇÕES",
                    titulo=f"Avaliação de {c.total_pares_analisados} par(es)",
                    detalhes=[f"{e.etapa}: {e.estado} — {e.detalhe}"
                              for e in self.controle.etapas_consulta.values()],
                    conclusao="\n".join(resumo_pares) if resumo_pares else "Nenhum par para analisar."
                )
        except Exception as exc:
            self.query_one("#execucao", RichLog).write(f"Consulta falhou: {type(exc).__name__}")
            self.query_one("#resultados", Static).update("Não foi possível concluir a consulta. Tente novamente.")
            self._adicionar_ao_historico_central("CONSULTA DE INTERAÇÕES", "Falha na consulta", [],
                                                "Não foi possível concluir a consulta.")
        finally:
            for nome in botoes:
                try:
                    self.query_one(f"#{nome}", Button).disabled = False
                except Exception:
                    pass
            try:
                self.query_one("#cancelar", Button).disabled = True
            except Exception:
                pass
            self.atualizar()

    @work(thread=True, exclusive=True, group="guiado", exit_on_error=False)
    def enviar_guiado(self):
        mensagem = self.query_one("#guiado", Input).value.strip()
        if not mensagem:
            self.call_from_thread(self._atualizar_status_guiado, "Por favor, digite uma mensagem ou comando antes de enviar.", 0)
            return

        def progredir(texto: str, passo: int):
            self.call_from_thread(self._atualizar_status_guiado, texto, passo)

        try:
            progredir("🔍 Passo 1/4: Analisando sua mensagem e identificando medicamentos...", 1)
            time.sleep(0.15)
            progredir("🧠 Passo 2/4: Consultando sua memória contextual e histórico CoALA...", 2)
            time.sleep(0.15)
            progredir("🛡️ Passo 3/4: Verificando regras de segurança e escopo clínico...", 3)
            
            res = self.controle.acao_interacao_guiada_contextual(mensagem)
            
            progredir("💾 Passo 4/4: Atualizando dados e gerando resposta humanizada...", 4)
            time.sleep(0.15)
            
            resposta = res.get("resposta", "")
            intencao = res.get("intencao", "")
            self.call_from_thread(self._finalizar_sucesso_guiado, mensagem, resposta, intencao)
            self.call_from_thread(self.atualizar)
        except Exception as exc:
            self.call_from_thread(self._finalizar_erro_guiado, mensagem, str(exc))

    @work(thread=True, exclusive=True, group="agente", exit_on_error=False)
    def executar_agente(self):
        mensagem = self.query_one("#agente", Input).value.strip()
        if not mensagem:
            self.call_from_thread(self._atualizar_status_agente, "Por favor, digite uma consulta para o agente antes de executar.", 0)
            return

        def progredir(texto: str, passo: int):
            self.call_from_thread(self._atualizar_status_agente, texto, passo)

        try:
            progredir("🧭 Passo 1/3: Compreendendo sua pergunta e planejando ferramentas...", 1)
            time.sleep(0.15)
            progredir("⚙️ Passo 2/3: Executando ferramentas especializadas (RAG / SQL / Jev / Cache)...", 2)
            
            res = self.integrador.processar_turno(self.integrador.usuario_id, "tui", mensagem)
            
            passos_humanizados = []
            log = self.query_one("#execucao", RichLog)
            for evento in res.get("eventos_ferramentas", []):
                observation = evento["saida"]
                passo_humano = humanizar_passo_agente(evento["ferramenta"], observation)
                passos_humanizados.append(passo_humano)
                self.call_from_thread(log.write, passo_humano)
                if evento["ferramenta"] == "classificar_trechos_interacao" and isinstance(observation, dict):
                    recibo = observation.get("recibo") or {}
                    self.call_from_thread(
                        log.write,
                        f"Detalhes Jev: chamada_remota={observation.get('chamada_remota_realizada')} | cache={observation.get('cache_hit')} | tokens={observation.get('tokens_consumidos_chamada')} | recibo={recibo.get('id_local', 'ausente')}"
                    )

            progredir("📝 Passo 3/3: Sintetizando todas as evidências coletadas em resposta clara...", 3)
            time.sleep(0.15)
            
            resposta_final = res.get("output", "")
            self.call_from_thread(self._finalizar_sucesso_agente, mensagem, resposta_final, passos_humanizados)
        except Exception as exc:
            self.call_from_thread(self._finalizar_erro_agente, mensagem, str(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--usuario", default="demo")
    args = parser.parse_args()
    BulasApp(args.usuario).run()


if __name__ == "__main__":
    main()
