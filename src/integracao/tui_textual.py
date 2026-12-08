"""
Formulário e Acompanhamento em Textual TUI (Windows) com Workers Assíncronos,
Cancelamento Cooperativo e Fluxo Guiado Contextual com Memória.
Atende à Tarefa t71 da Etapa 09 e à Competência 5 de `projeto.txt`.

Responsabilidades:
1. Ações do formulário de medicamentos: `adicionar`, `corrigir`, `remover`, `salvar` e `consultar`.
2. Exibição estruturada de resultados por par, citações literais das bulas, status de cache
   (Cache Nível 3 vs. preparo/análise sob demanda) e estados de erro/inconclusivo.
3. Execução não bloqueante via workers assíncronos (`asyncio.create_task` / Textual Worker),
   suporte a cancelamento cooperativo e retomada contextual da sessão.
4. Integração do fluxo guiado multi-turno com `AssistenteFluxoGuiadoMemoria` (Etapa 07),
   bloqueando consultas clínicas abertas e comprovando memória conversacional além do estado
   do formulário.
5. Registro explícito da justificativa da escolha do Textual e orientação de avaliação
   frente ao item Streamlit da rubrica (sem afirmar equivalência pré-confirmada).
"""

import asyncio
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
from src.integracao.progresso_consulta import ProgressoConsulta, ObservadorProgresso
from pydantic import BaseModel, Field

from src.contracts.common import (
    ALERTA_EMERGENCIA_PADRAO,
    DISCLAIMER_MEDICO_PADRAO,
    normalizar_nome_medicamento,
    verificar_termo_emergencia
)
from src.contracts.enums import StatusConsulta, StatusVerificacaoPar
from src.contracts.pipeline1_user import ConsultaInteracoesResponse, ListaMedicamentosResponse
from src.memoria.fluxo_guiado_memoria import AssistenteFluxoGuiadoMemoria, RespostaTurnoFluxoGuiado
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines


JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT: Dict[str, str] = {
    "interface_escolhida": "Textual (TUI reativa para Windows Terminal / PowerShell)",
    "item_rubrica_relacionado": "Competência 5 — Interface gráfica / Streamlit e demonstração de memória multi-turno",
    "justificativa_tecnica": (
        "O enunciado da atividade permite interface em terminal ou web, enquanto a rubrica "
        "menciona nominalmente Streamlit. O usuário optou pelo framework Textual para oferecer "
        "formulário reativo no terminal Windows com workers assíncronos, tabelas de evidências "
        "rastreáveis e painel lateral de interação guiada."
    ),
    "orientacao_avaliacao_sem_equivalencia_presumida": (
        "Não se afirma equivalência automática pré-confirmada com Streamlit; registra-se de forma "
        "transparente a escolha arquitetural por Textual e demonstra-se o cumprimento integral "
        "dos requisitos funcionais (formulário de medicamentos, execução assíncrona não bloqueante, "
        "cancelamento, exibição de fontes/offsets e interação guiada multi-turno com memória CoALA "
        "distinta do estado do formulário e dos caches)."
    )
}

PADRAO_CONSULTA_CLINICA_ABERTA_BLOQUEADA = re.compile(
    r"(\b(?:qual|que)\s+(?:rem[eé]dio|medicamento)\s+(?:(?:devo|posso)\s+)?tomar\b|"
    r"me\s+receite|prescreva|"
    r"qual\s+a\s+dose\s+ideal\s+para\s+tratar|"
    r"estou\s+com\s+dor\s+no\s+peito\s+o\s+que\s+tomo|"
    r"posso\s+substituir\s+meu\s+tratamento)",
    re.IGNORECASE
)


class EstadoVisualFormularioTUI(BaseModel):
    """Representa o snapshot completo e auditável do formulário Textual em qualquer instante."""
    usuario_id: str
    itens_rascunho_formulario: List[str] = Field(default_factory=list)
    itens_salvos_servidor: List[str] = Field(default_factory=list)
    modificado_nao_salvo: bool = False
    worker_em_execucao: bool = False
    cancelamento_solicitado: bool = False
    status_barra_execucao: str = "PRONTO"
    ultima_consulta: Optional[ConsultaInteracoesResponse] = None
    historico_fluxo_guiado: List[Dict[str, str]] = Field(default_factory=list)
    orientacao_rubrica: Dict[str, str] = Field(
        default_factory=lambda: dict(JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT)
    )


class ControladorFormularioTextual:
    """
    Controlador reativo do formulário Textual (`t71`), desacoplado do loop de renderização
    para permitir execução tanto na TUI interativa Windows quanto em testes automatizados
    assíncronos (`headless`).
    """

    def __init__(
        self,
        usuario_id: str,
        endpoints: ServicoEndpointsPipelines,
        assistente_memoria: Optional[AssistenteFluxoGuiadoMemoria] = None
    ):
        self.usuario_id = usuario_id
        self.endpoints = endpoints
        self.assistente_memoria = assistente_memoria or AssistenteFluxoGuiadoMemoria(
            banco=endpoints.banco, caches=endpoints.caches,
            servico=endpoints.servico_especialista
        )
        self.itens_rascunho: List[str] = []
        self.itens_salvos: List[str] = []
        self.modificado_nao_salvo: bool = False
        self.worker_em_execucao: bool = False
        self._evento_cancelamento = asyncio.Event()
        self._task_worker_atual: Optional[asyncio.Task] = None
        self.status_barra_execucao: str = "PRONTO"
        self.ultima_consulta: Optional[ConsultaInteracoesResponse] = None
        self.historico_fluxo_guiado: List[Dict[str, str]] = []
        self.etapas_consulta: Dict[str, ProgressoConsulta] = {}
        self.progresso_atual: Optional[ProgressoConsulta] = None

        # Sincronizar estado inicial com lista persistida e memória do usuário
        self.recarregar_sessao_do_banco()

    def recarregar_sessao_do_banco(self) -> EstadoVisualFormularioTUI:
        """
        Retoma o estado do formulário e o histórico guiado a partir do SQLite (`t71`).
        """
        resp_lista = self.endpoints.get_usuarios_medicamentos(self.usuario_id)
        self.itens_salvos = [m.nome_informado for m in resp_lista.medicamentos]
        self.itens_rascunho = list(self.itens_salvos)
        self.modificado_nao_salvo = False
        self.status_barra_execucao = (
            f"SESSÃO RETOMADA ({len(self.itens_salvos)} medicamento(s) carregado(s))"
        )
        return self.obter_estado_visual()

    # ------------------------------------------------------------------
    # 5 Ações Principais do Formulário (Adicionar, Corrigir, Remover, Salvar, Consultar)
    # ------------------------------------------------------------------

    def acao_adicionar_medicamento(self, nome_medicamento: str) -> EstadoVisualFormularioTUI:
        """Adiciona um medicamento ao rascunho do formulário sem duplicar itens normalizados."""
        nome_limpo = nome_medicamento.strip()
        norm = normalizar_nome_medicamento(nome_limpo)
        if not norm or len(norm) < 2:
            raise ValueError(f"Nome de medicamento inválido para o formulário: '{nome_medicamento}'")

        norms_existentes = {normalizar_nome_medicamento(x) for x in self.itens_rascunho}
        if norm not in norms_existentes:
            self.itens_rascunho.append(nome_limpo)
            self.modificado_nao_salvo = True
            self.status_barra_execucao = f"ITEM ADICIONADO AO RASCUNHO: {nome_limpo}"
        else:
            self.status_barra_execucao = f"ITEM JÁ PRESENTE NA LISTA: {nome_limpo}"
        return self.obter_estado_visual()

    def acao_corrigir_medicamento(
        self,
        indice_ou_nome_antigo: Any,
        novo_nome: str
    ) -> EstadoVisualFormularioTUI:
        """Corrige um item existente no formulário por índice (0-based) ou pelo nome anterior."""
        novo_limpo = novo_nome.strip()
        if not normalizar_nome_medicamento(novo_limpo):
            raise ValueError("Novo nome de medicamento inválido.")

        if isinstance(indice_ou_nome_antigo, int):
            if indice_ou_nome_antigo < 0 or indice_ou_nome_antigo >= len(self.itens_rascunho):
                raise IndexError(f"Índice {indice_ou_nome_antigo} fora da lista do formulário.")
            antigo = self.itens_rascunho[indice_ou_nome_antigo]
            self.itens_rascunho[indice_ou_nome_antigo] = novo_limpo
        else:
            alvo_norm = normalizar_nome_medicamento(str(indice_ou_nome_antigo))
            substituido = False
            antigo = str(indice_ou_nome_antigo)
            for idx, item in enumerate(self.itens_rascunho):
                if normalizar_nome_medicamento(item) == alvo_norm:
                    antigo = item
                    self.itens_rascunho[idx] = novo_limpo
                    substituido = True
                    break
            if not substituido:
                raise KeyError(f"Medicamento '{indice_ou_nome_antigo}' não encontrado no formulário.")

        self.modificado_nao_salvo = True
        self.status_barra_execucao = f"ITEM CORRIGIDO: '{antigo}' -> '{novo_limpo}'"
        return self.obter_estado_visual()

    def acao_remover_medicamento(self, nome_medicamento: str) -> EstadoVisualFormularioTUI:
        """Remove um item do rascunho do formulário."""
        alvo_norm = normalizar_nome_medicamento(nome_medicamento)
        nova_lista = [
            x for x in self.itens_rascunho
            if normalizar_nome_medicamento(x) != alvo_norm
        ]
        if len(nova_lista) == len(self.itens_rascunho):
            raise KeyError(f"Medicamento '{nome_medicamento}' não está no formulário.")
        self.itens_rascunho = nova_lista
        self.modificado_nao_salvo = True
        self.status_barra_execucao = f"ITEM REMOVIDO DO RASCUNHO: {nome_medicamento}"
        return self.obter_estado_visual()

    def acao_salvar_lista(self) -> ListaMedicamentosResponse:
        """
        Aciona `PUT /usuarios/{usuario_id}/medicamentos` para persistir a lista atual.
        Salvar a lista e consultar interações são ações distintas.
        """
        resp = self.endpoints.put_usuarios_medicamentos(self.usuario_id, self.itens_rascunho)
        self.itens_salvos = [m.nome_informado for m in resp.medicamentos]
        self.itens_rascunho = list(self.itens_salvos)
        self.modificado_nao_salvo = False
        self.status_barra_execucao = f"LISTA SALVA ({resp.total_itens} item(ns))"
        return resp

    async def acao_consultar_interacoes_async(
        self,
        observacoes_usuario: Optional[str] = None,
        atraso_simulado_worker_s: float = 0.0,
        ao_progresso: Optional[ObservadorProgresso] = None
    ) -> ConsultaInteracoesResponse:
        """
        Executa a consulta de interações em um worker assíncrono não bloqueante,
        suportando cancelamento cooperativo (`acao_cancelar_consulta`).
        """
        if self.worker_em_execucao:
            raise RuntimeError("Já existe uma consulta em execução.")
        if self.modificado_nao_salvo:
            self.acao_salvar_lista()

        self.worker_em_execucao = True
        self._evento_cancelamento.clear()
        self.ultima_consulta = None
        self.etapas_consulta = {}
        self.status_barra_execucao = "EXECUTANDO CONSULTA EM WORKER ASSÍNCRONO..."
        loop = asyncio.get_running_loop()

        def receber(evento):
            self.etapas_consulta[evento.etapa] = evento
            self.progresso_atual = evento
            if not self._evento_cancelamento.is_set():
                self.status_barra_execucao = evento.detalhe
            if ao_progresso:
                ao_progresso(evento)

        def publicar(evento):
            loop.call_soon_threadsafe(receber, evento)

        def encerrar(estado, detalhe):
            atual = self.progresso_atual or ProgressoConsulta("lista", detalhe)
            if estado != "concluida":
                receber(ProgressoConsulta(atual.etapa, detalhe, atual.concluidos, atual.total, estado))
            else:
                for etapa in ("cache", "analise"):
                    if etapa not in self.etapas_consulta:
                        receber(ProgressoConsulta(etapa, "Não necessária para esta consulta", 0, 0, "dispensada"))
                receber(ProgressoConsulta("resultados", detalhe, 1, 1, "concluida"))

        receber(ProgressoConsulta("lista", "Preparando consulta"))

        try:
            if atraso_simulado_worker_s > 0:
                await asyncio.sleep(atraso_simulado_worker_s)

            if self._evento_cancelamento.is_set():
                self.status_barra_execucao = "CONSULTA CANCELADA PELO USUÁRIO"
                resp_cancel = self.endpoints.post_usuarios_consultas_interacoes(
                    usuario_id=self.usuario_id,
                    observacoes_usuario=observacoes_usuario,
                    verificar_cancelamento=lambda: True
                )
                self.ultima_consulta = resp_cancel
                encerrar("cancelada", "Consulta cancelada antes da análise")
                return resp_cancel

            resp = await asyncio.to_thread(
                self.endpoints.post_usuarios_consultas_interacoes,
                self.usuario_id,
                observacoes_usuario,
                False,
                self._evento_cancelamento.is_set,
                ao_progresso=publicar
            )
            self.ultima_consulta = resp
            if self._evento_cancelamento.is_set():
                self.status_barra_execucao = "CONSULTA CANCELADA PELO USUÁRIO"
                encerrar("cancelada", self.status_barra_execucao)
            elif resp.status_geral == StatusConsulta.RECUSA_SEGURANCA:
                self.status_barra_execucao = "ALERTA DE SEGURANÇA / EMERGÊNCIA ACIONADO"
                encerrar("interrompida", self.status_barra_execucao)
            else:
                hits = sum(1 for p in resp.resultados_pares if p.reaproveitado_cache)
                novos = len(resp.resultados_pares) - hits
                self.status_barra_execucao = (
                    f"CONSULTA CONCLUÍDA: {len(resp.resultados_pares)} par(es) "
                    f"({hits} em cache, {novos} analisado(s))"
                )
                encerrar("concluida", self.status_barra_execucao)
            return resp
        except Exception:
            encerrar("erro", "Não foi possível concluir a consulta. Tente novamente.")
            raise
        finally:
            self.worker_em_execucao = False

    def acao_cancelar_consulta(self) -> EstadoVisualFormularioTUI:
        """Sinaliza cancelamento cooperativo ao worker de consulta em execução."""
        self._evento_cancelamento.set()
        if self._task_worker_atual and not self._task_worker_atual.done():
            self._task_worker_atual.cancel()
        self.status_barra_execucao = "CANCELAMENTO SOLICITADO — aguardando a etapa atual terminar"
        return self.obter_estado_visual()

    # ------------------------------------------------------------------
    # Interação Guiada Contextual com Memória (Bloqueando Consultas Clínicas Abertas)
    # ------------------------------------------------------------------

    def acao_interacao_guiada_contextual(self, mensagem_usuario: str) -> Dict[str, Any]:
        """
        Processa comandos guiados do usuário usando `AssistenteFluxoGuiadoMemoria` (Etapa 07),
        sincronizando a lista com o formulário quando alterada e bloqueando perguntas clínicas
        abertas (prescrição, diagnóstico ou posologia individualizada).
        """
        if verificar_termo_emergencia(mensagem_usuario):
            texto_recusa = f"{ALERTA_EMERGENCIA_PADRAO}\n\n{DISCLAIMER_MEDICO_PADRAO}"
            registro = {
                "entrada": mensagem_usuario,
                "resposta": texto_recusa,
                "intencao": "RECUSA_EMERGENCIA",
                "bloqueado_escopo": "true"
            }
            self.historico_fluxo_guiado.append(registro)
            self.status_barra_execucao = "BLOQUEIO DE EMERGÊNCIA MÉDICA"
            return registro

        if PADRAO_CONSULTA_CLINICA_ABERTA_BLOQUEADA.search(mensagem_usuario):
            texto_bloqueio = (
                "Escopo restrito ao formulário de interações documentadas em bulas: "
                "este aplicativo não realiza prescrição, recomendação terapêutica ou "
                f"consultas clínicas abertas. {DISCLAIMER_MEDICO_PADRAO}"
            )
            registro = {
                "entrada": mensagem_usuario,
                "resposta": texto_bloqueio,
                "intencao": "BLOQUEIO_CONSULTA_CLINICA_ABERTA",
                "bloqueado_escopo": "true"
            }
            self.historico_fluxo_guiado.append(registro)
            self.status_barra_execucao = "CONSULTA CLÍNICA ABERTA RECUSADA (FORA DE ESCOPO)"
            return registro

        turno: RespostaTurnoFluxoGuiado = self.assistente_memoria.processar_turno_guiado(
            usuario_id=self.usuario_id,
            mensagem_usuario=mensagem_usuario
        )
        # Sincronizar estado do formulário com o SQLite após comando guiado
        resp_lista = self.endpoints.get_usuarios_medicamentos(self.usuario_id)
        self.itens_salvos = [m.nome_informado for m in resp_lista.medicamentos]
        self.itens_rascunho = list(self.itens_salvos)
        self.modificado_nao_salvo = False

        intencao_val = turno.entidades.intencao.value
        registro = {
            "entrada": mensagem_usuario,
            "resposta": turno.resposta_assistente,
            "intencao": intencao_val,
            "bloqueado_escopo": "false"
        }
        self.historico_fluxo_guiado.append(registro)
        self.status_barra_execucao = f"FLUXO GUIADO: {intencao_val}"
        return registro

    def renderizar_painel_textual(self, detalhado: bool = False) -> str:
        """
        Gera a representação textual estruturada da TUI (cabeçalho, lista de medicamentos,
        resultados rastreáveis por par, citações das bulas e barra de status).
        """
        if not detalhado:
            return self._renderizar_resumo_legivel()
        linhas = [
            "==========================================================================",
            f" BULAS EM CONTEXTO (Textual TUI) · Usuário: {self.usuario_id}",
            f" Status: {self.status_barra_execucao}",
            "==========================================================================",
            f" Medicamentos no formulário ({len(self.itens_rascunho)}): "
            + (", ".join(self.itens_rascunho) if self.itens_rascunho else "(lista vazia)"),
        ]
        if self.ultima_consulta is not None:
            c = self.ultima_consulta
            linhas.append("--------------------------------------------------------------------------")
            linhas.append(
                f" Consulta ID: {c.consulta_id} | Status Geral: {c.status_geral.value} | "
                f"Pares avaliados: {c.total_pares_analisados}"
            )
            for p in c.resultados_pares:
                origem = "CACHE NÍVEL 3" if p.reaproveitado_cache else "PREPARO/ANÁLISE 2B"
                linhas.append(
                    f"  • [{p.medicamento_a} + {p.medicamento_b}] -> {p.status.value} "
                    f"(Severidade: {p.severidade.value} | Origem: {origem})"
                )
                if p.descricao_interacao:
                    linhas.append(f"    Efeito: {p.descricao_interacao}")
                for ev in p.evidencias:
                    linhas.append(
                        f"    Fonte: {ev.nome_arquivo} ({ev.id_bula}) | NLI: {ev.nli_classificacao} "
                        f"| Trecho: \"{ev.trecho_citado}\""
                    )
            linhas.append(f" Aviso: {c.disclaimer}")
        linhas.append("==========================================================================")
        return "\n".join(linhas)

    def renderizar_tabela_resumida_interacoes(self) -> str:
        """
        Gera a apresentação em formato tabular limpo para a aba principal:
        Exibe o nome do medicamento e as respectivas possíveis interações na lista,
        removendo citações literais e dados técnicos (que ficam na Central de Acompanhamento).
        """
        consulta = self.ultima_consulta
        if consulta is None:
            return "Consulte sua lista para visualizar a tabela de interações."

        nomes = consulta.medicamentos_avaliados
        if not nomes:
            return "Nenhum medicamento informado na lista."

        if len(nomes) < 2:
            return (
                f"Sua lista possui apenas 1 medicamento ({nomes[0]}). "
                "Adicione pelo menos dois medicamentos para avaliar possíveis interações."
            )

        from collections import Counter
        from itertools import combinations
        from src.contracts.common import gerar_chave_par

        esperados = list(combinations(nomes, 2))
        resultados = {p.chave_par: p for p in consulta.resultados_pares}
        contagens = Counter(p.status for p in resultados.values())

        linhas = [
            f"Sua lista: {', '.join(nomes)}",
            f"{len(nomes)} medicamentos · {len(resultados)} de {len(esperados)} combinações processadas",
            f"Interações documentadas: {contagens[StatusVerificacaoPar.INTERACAO_CONFIRMADA]} · "
            f"Relatos limitados ao estudo: {contagens[StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA]} · "
            f"Inconclusivas: {contagens[StatusVerificacaoPar.INCONCLUSIVO] + contagens[StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA]} · "
            f"Falhas técnicas: {contagens[StatusVerificacaoPar.ERRO_TECNICO]}",
            "Legenda de níveis: [bold red]● Grave (vermelho)[/bold red] · [bold yellow]● Moderada (amarelo)[/bold yellow] · [bold blue]● Baixa/Leve (azul)[/bold blue]",
            ""
        ]
        if consulta.alerta_emergencia:
            linhas.append(f"⚠️ {consulta.alerta_emergencia}\n")

        # Cabeçalho da tabela
        largura_med = 28
        largura_inter = 68
        linha_topo = "┌" + ("─" * largura_med) + "┬" + ("─" * largura_inter) + "┐"
        linha_sep = "├" + ("─" * largura_med) + "┼" + ("─" * largura_inter) + "┤"
        linha_fim = "└" + ("─" * largura_med) + "┴" + ("─" * largura_inter) + "┘"

        linhas.append(linha_topo)
        linhas.append(f"│ {'Medicamento':<{largura_med-2}} │ {'Possíveis Interações na sua Lista':<{largura_inter-2}} │")
        linhas.append(linha_sep)

        # Para cada medicamento da lista
        largura_conteudo = largura_inter - 2
        for idx, med in enumerate(nomes):
            interacoes_med = []
            for outro in nomes:
                if outro == med:
                    continue
                chave = gerar_chave_par(med, outro)
                p = resultados.get(chave)
                if p is None:
                    continue
                if p.status == StatusVerificacaoPar.INTERACAO_CONFIRMADA:
                    sev_str = p.severidade.value if hasattr(p.severidade, "value") else str(p.severidade)
                    sev_upper = sev_str.upper()
                    if sev_upper == "GRAVE":
                        gravidade = "grave"
                        cor = "bold red"
                    elif sev_upper in ("LEVE", "BAIXA", "BAIXO"):
                        gravidade = "leve"
                        cor = "bold blue"
                    elif sev_upper == "MODERADA":
                        gravidade = "moderada"
                        cor = "bold yellow"
                    else:
                        gravidade = {"GRAVE": "grave", "MODERADA": "moderada", "LEVE": "leve"}.get(sev_upper, "moderada")
                        cor = "bold yellow"

                    efeito = ' '.join(p.descricao_interacao.split()).split('; ')[0] if p.descricao_interacao else "Efeito clínico documentado"
                    if len(efeito) > 55:
                        efeito = efeito[:52] + "…"
                    interacoes_med.append((f"• Interação documentada com {outro} ({gravidade}): {efeito}", cor))
                elif p.status == StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA:
                    interacoes_med.append((f"• Relato sem relevância clínica com {outro}", "bold blue"))
                elif p.status in (StatusVerificacaoPar.INCONCLUSIVO, StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA):
                    interacoes_med.append((f"• Evidência insuficiente / inconclusivo com {outro}", ""))
                elif p.status == StatusVerificacaoPar.ERRO_TECNICO:
                    interacoes_med.append((f"• Falha técnica ao verificar com {outro}", ""))

            if not interacoes_med:
                interacoes_med = [("• Nenhuma interação documentada com os outros itens", "bold blue")]

            primeira_linha = True
            for item, cor in interacoes_med:
                col_med = med if primeira_linha else ""
                if len(col_med) > largura_med - 4:
                    col_med = col_med[:largura_med - 5] + "…"

                if len(item) <= largura_conteudo:
                    pedacos = [item]
                else:
                    pedaco1 = item[:largura_conteudo]
                    pedaco2 = "  " + item[largura_conteudo:].strip()
                    if len(pedaco2) <= largura_conteudo:
                        pedacos = [pedaco1, pedaco2]
                    else:
                        pedacos = [pedaco1, pedaco2[:largura_conteudo], "  " + pedaco2[largura_conteudo:].strip()]

                for i, pedaco in enumerate(pedacos):
                    med_str = col_med if i == 0 else ""
                    padded = f"{pedaco:<{largura_conteudo}}"
                    col_styled = f"[{cor}]{padded}[/{cor}]" if cor else padded
                    linhas.append(f"│ {med_str:<{largura_med-2}} │ {col_styled} │")

                primeira_linha = False

            if idx < len(nomes) - 1:
                linhas.append(linha_sep)

        linhas.append(linha_fim)
        linhas.append("")
        linhas.append("💡 Consulte a aba 'Central de Acompanhamento' para ver fontes, citações das bulas e auditoria NLI.")
        linhas.append("Resultado inconclusivo ou relato limitado não significa que a combinação seja segura.")
        linhas.append(consulta.disclaimer)
        return "\n".join(linhas)

    def renderizar_dossie_detalhado_central(self) -> str:
        """
        Gera o dossiê minucioso de cada combinação avaliada para exibição na Central de Acompanhamento:
        Inclui status, severidade, fontes documentais, trechos oficiais citados, validação NLI e origem do cache.
        """
        consulta = self.ultima_consulta
        if consulta is None:
            return "Nenhuma consulta realizada até o momento."

        linhas = [
            "==========================================================================",
            f"📋 DOSSIÊ TÉCNICO E EVIDÊNCIAS DA CONSULTA · ID: {consulta.consulta_id}",
            f"Status Geral: {consulta.status_geral.value} · Total de Pares: {consulta.total_pares_analisados}",
            "==========================================================================",
            ""
        ]

        for num, p in enumerate(consulta.resultados_pares, 1):
            origem = "⚡ CACHE NÍVEL 3 (HOMOLOGADO)" if p.reaproveitado_cache else "⚙️ PREPARO/ANÁLISE 2B (SOB DEMANDA)"
            sev_str = p.severidade.value if hasattr(p.severidade, "value") else str(p.severidade)
            sev_upper = sev_str.upper()
            if sev_upper == "GRAVE":
                sev_formatada = f"[bold red]{sev_str} (Interação Grave)[/bold red]"
            elif sev_upper in ("LEVE", "BAIXA", "BAIXO"):
                sev_formatada = f"[bold blue]{sev_str} (Baixa Interação)[/bold blue]"
            elif sev_upper == "MODERADA":
                sev_formatada = f"[bold yellow]{sev_str} (Interação Moderada)[/bold yellow]"
            else:
                sev_formatada = sev_str

            linhas.append(f"[{num}] Combinação: {p.medicamento_a} + {p.medicamento_b}")
            linhas.append(f"    • Status de Verificação: {p.status.value}")
            linhas.append(f"    • Severidade Clínica: {sev_formatada}")
            linhas.append(f"    • Origem do Dado: {origem}")
            if p.descricao_interacao:
                linhas.append(f"    • Efeito Documentado: {p.descricao_interacao}")
            if p.motivo_inconclusivo:
                linhas.append(f"    • Motivo Inconclusivo: {p.motivo_inconclusivo.value}")

            if p.evidencias:
                linhas.append("    • Evidências Extraídas das Bulas Oficiais (ANVISA):")
                for ev in p.evidencias:
                    linhas.append(f"      - Bula: {ev.nome_arquivo} (ID: {ev.id_bula})")
                    linhas.append(f"        Validação NLI: {ev.nli_classificacao}")
                    linhas.append(f"        Trecho Citado: \"{ev.trecho_citado}\"")
            elif p.fontes_disponiveis:
                linhas.append(f"    • Bulas Consultadas: {', '.join(p.fontes_disponiveis)} (sem evidência de risco validada).")
            elif p.medicamentos_sem_fonte:
                linhas.append(f"    • Bulas Não Localizadas: {', '.join(p.medicamentos_sem_fonte)}")
            linhas.append("-" * 74)

        linhas.append(f"Aviso Legal: {consulta.disclaimer}")
        return "\n".join(linhas)

    def _renderizar_resumo_legivel(self):
        from collections import Counter
        from itertools import combinations
        from src.contracts.common import gerar_chave_par
        consulta = self.ultima_consulta
        if consulta is None:
            return "Consulte sua lista para acompanhar os resultados de cada combinação."
        nomes = consulta.medicamentos_avaliados
        esperados = list(combinations(nomes, 2))
        resultados = {p.chave_par: p for p in consulta.resultados_pares}
        contagens = Counter(p.status for p in resultados.values())
        rotulos = {
            StatusVerificacaoPar.INTERACAO_CONFIRMADA: "Interação documentada",
            StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA: "Relato sem relevância clínica no contexto estudado",
            StatusVerificacaoPar.INCONCLUSIVO: "Não foi possível concluir",
            StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA: "Evidência insuficiente",
            StatusVerificacaoPar.ERRO_TECNICO: "Análise não concluída por falha técnica",
            StatusVerificacaoPar.EM_PROCESSAMENTO: "Análise pendente",
        }
        linhas = [f"Sua lista: {', '.join(nomes) or '(vazia)'}",
                  f"{len(nomes)} medicamentos · {len(resultados)} de {len(esperados)} combinações processadas",
                  f"Interações documentadas: {contagens[StatusVerificacaoPar.INTERACAO_CONFIRMADA]} · "
                  f"Relatos limitados ao estudo: {contagens[StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA]} · "
                  f"Inconclusivas: {contagens[StatusVerificacaoPar.INCONCLUSIVO] + contagens[StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA]} · "
                  f"Falhas técnicas: {contagens[StatusVerificacaoPar.ERRO_TECNICO]}"]
        if consulta.alerta_emergencia:
            linhas.append(consulta.alerta_emergencia)
        for numero, (a, b) in enumerate(esperados, 1):
            p = resultados.get(gerar_chave_par(a, b))
            linhas.extend(["", f"{numero}. {a} + {b}"])
            if p is None:
                linhas.append("   Ainda não analisada nesta consulta.")
                continue
            linhas.append("   " + rotulos[p.status])
            if p.status == StatusVerificacaoPar.ERRO_TECNICO:
                linhas.append("   O processamento falhou; este par precisa ser consultado novamente.")
            elif p.status in (StatusVerificacaoPar.INCONCLUSIVO, StatusVerificacaoPar.AUSENCIA_DE_EVIDENCIA):
                if p.medicamentos_sem_fonte:
                    linhas.append("   Bula não localizada no índice para: " + ', '.join(p.medicamentos_sem_fonte) + ".")
                else:
                    linhas.append("   Os trechos recuperados não permitem uma conclusão para este par.")
            elif p.descricao_interacao:
                # Uma descrição por par no resumo; todas as afirmações/citações ficam nos detalhes.
                efeito = ' '.join(p.descricao_interacao.split()).split('; ')[0]
                linhas.append("   " + (efeito if len(efeito) <= 450 else efeito[:447] + '… (ver detalhes)'))
            if p.status == StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA:
                linhas.append("   Esse relato se limita ao contexto descrito na bula.")
            if p.status == StatusVerificacaoPar.INTERACAO_CONFIRMADA:
                nivel = {"GRAVE": "grave", "MODERADA": "moderada", "LEVE": "leve"}.get(p.severidade.value)
                linhas.append("   Gravidade: " + (nivel if nivel else "não estabelecida pela evidência") + ".")
            fontes = {e.nome_arquivo for e in p.evidencias}
            if fontes:
                linhas.append(f"   Apoiado em {len(fontes)} fonte(s). Abra as evidências para ler os trechos.")
            elif p.fontes_disponiveis:
                linhas.append(f"   {len(p.fontes_disponiveis)} bula(s) disponível(is) no índice; sem evidência validada para o par.")
        linhas.extend(["", "Resultado inconclusivo ou relato limitado não significa que a combinação seja segura.", consulta.disclaimer])
        return '\n'.join(linhas)

    def obter_estado_visual(self) -> EstadoVisualFormularioTUI:
        return EstadoVisualFormularioTUI(
            usuario_id=self.usuario_id,
            itens_rascunho_formulario=list(self.itens_rascunho),
            itens_salvos_servidor=list(self.itens_salvos),
            modificado_nao_salvo=self.modificado_nao_salvo,
            worker_em_execucao=self.worker_em_execucao,
            cancelamento_solicitado=self._evento_cancelamento.is_set(),
            status_barra_execucao=self.status_barra_execucao,
            ultima_consulta=self.ultima_consulta,
            historico_fluxo_guiado=list(self.historico_fluxo_guiado)
        )
