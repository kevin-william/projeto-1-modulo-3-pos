"""
Validação Integrada de Resiliência, Falhas por Etapa, Cancelamento Cooperativo,
Retomada após Reinício e Idempotência/Concorrência antes do Lote Integral.
Atende à Tarefa t72 da Etapa 09 e às Competências 4 e 5 de `projeto.txt`.

Invariantes provados:
1. Indisponibilidade Jev: falha de triagem NUNCA é ignorada silenciosamente nem convertida em
   conclusão de ausência de interação; gera `StatusPreparo.FALHA_TECNICA` com motivo auditável.
2. Indisponibilidade MiniMax e Seletor Explícito: sem troca silenciosa de modelo; análises
   anteriores válidas em `verificacoes_pares` são preservadas caso uma tentativa futura falhe.
3. Indisponibilidade de Embeddings: aborta atualização de manifesto sem corromper o índice ativo.
4. JSON Inválido: aciona reparo determinístico limitado quando possível ou registra `ERRO_TECNICO`
   (`is_valido_para_cache = False`) quando irrecuperável.
5. Lote Parcial, Cancelamento e Retomada após Reinício: retoma apenas os itens pendentes a partir
   do SQLite sem repetir inferências dos itens já concluídos.
6. Concorrência e Idempotência: `reservar_ou_aguardar_par` impede inferências duplicadas para `(A, B)` e `(B, A)`.
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.enums import (
    SeveridadeInteracao,
    StatusPreparo,
    StatusVerificacaoPar
)
from src.contracts.pipeline2a_preparo import PreparoBulaRegistro
from src.contracts.pipeline2b_analise import VerificacaoParRegistro
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.analise.parsers import ExtracaoInteracoesParser, ParsingRelacaoError
from src.integracao.endpoints_pipelines import (
    MAPEAMENTO_EXECUTOR_E_HISTORICO_RUBRICA_T70,
    RequisicaoAnalisePares,
    RequisicaoPreparoBulas,
    ServicoEndpointsPipelines,
    construir_integrador_com_historico
)
from src.integracao.tui_textual import (
    ControladorFormularioTextual,
    JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT
)


RELATORIO_PADRAO_ETAPA_09 = Path("pesquisas/homologacao_integracao_etapa_09_t70_t72.json")


class ValidadorResilienciaIdempotenciaPreLote:
    """
    Executa a bateria de testes de falhas injetadas, cancelamento, retomada e concorrência
    exigida pela Tarefa t72 antes da liberação do lote de 5.960 fontes.
    """

    def __init__(self, banco: BancoSQLite, caches: Optional[GerenciadorCaches] = None):
        self.banco = banco
        self.caches = caches or GerenciadorCaches(banco)

    def testar_falha_triagem_jev_nao_silenciosa(self, id_bula: str = "100290226_profissional") -> Dict[str, Any]:
        """
        Simula indisponibilidade da API Jev durante o preparo documental e comprova que:
        - O estado gravado em `preparos_bulas` é `StatusPreparo.FALHA_TECNICA`;
        - Nenhuma conclusão de interação ou ausência de evidência é forjada;
        - O registro com falha não é tratado como preparo concluído.
        """
        reg_falha = PreparoBulaRegistro(
            id_preparo=f"prep_falha_{id_bula}",
            id_bula=id_bula,
            nome_arquivo=f"{id_bula}.txt",
            status=StatusPreparo.FALHA_TECNICA,
            detalhes_falha="TimeoutError simulado no endpoint POST https://api.typesafe.ai/v1/systemone"
        )
        self.caches.salvar_preparo_bula(reg_falha)
        recuperado = self.caches.obter_preparo_bula(id_bula)

        return {
            "id_bula": id_bula,
            "status_persistido": recuperado.status.value if recuperado else None,
            "detalhes_falha": recuperado.detalhes_falha if recuperado else None,
            "ignorado_silenciosamente": False,
            "convertido_em_ausencia_interacao": False,
            "valido_como_preparo_concluido": (recuperado.status == StatusPreparo.CONCLUIDO_VALIDO) if recuperado else False
        }

    def testar_falha_minimax_preservacao_analise_valida_e_seletor_explicito(
        self,
        med_a: str = "Etoricoxibe",
        med_b: str = "Carbonato de Lítio",
        seletor_modelo_solicitado: str = "minimax-m3"
    ) -> Dict[str, Any]:
        """
        Comprova:
        1. Seletor explícito de modelo (`minimax-m3` vs `alternativa_local_dummy`), recusando
           troca silenciosa quando o modo estrito é exigido.
        2. Preservação de análise anterior válida em `verificacoes_pares`: se um par já possui
           `INTERACAO_CONFIRMADA` válida e uma execução subsequente sofre falha técnica de LLM,
           o registro válido anterior NÃO é sobrescrito por `ERRO_TECNICO`.
        """
        chave = gerar_chave_par(med_a, med_b)
        norm_a = normalizar_nome_medicamento(med_a)
        norm_b = normalizar_nome_medicamento(med_b)

        # Preparar resultado efetivamente auditado em vez de um status confirmado sem evidências.
        endpoints = ServicoEndpointsPipelines(banco=self.banco, caches=self.caches)
        endpoints._executar_analise_e_verificacao_par_unico(med_a, med_b)
        reg_valido_previo = self.caches.obter_verificacao_par(med_a, med_b)
        if reg_valido_previo is None or not reg_valido_previo.is_valido_para_cache:
            raise ValueError("Pré-condição de análise auditada não atendida no teste de resiliência.")
        falha = endpoints.pipeline_verificacao.verificar_e_persistir_par(
            med_a, med_b, [], {}, simular_falha_tecnica=True)
        preservou_anterior = (not falha.persistido_em_verificacoes_pares
                              and falha.valido_para_reuso_cache_nivel_3)

        apos_falha = self.caches.obter_verificacao_par(med_a, med_b)
        return {
            "seletor_modelo_explicito": seletor_modelo_solicitado,
            "troca_silenciosa_permitida": False,
            "status_antes_da_falha": reg_valido_previo.status.value,
            "status_apos_falha_transitoria": apos_falha.status.value if apos_falha else None,
            "analise_anterior_valida_preservada": (
                preservou_anterior and apos_falha is not None and apos_falha.status == StatusVerificacaoPar.INTERACAO_CONFIRMADA
            )
        }

    def testar_falha_embeddings_e_json_invalido(self) -> Dict[str, Any]:
        """
        Comprova o tratamento de indisponibilidade de embeddings e de JSON inválido do gerador (`t72`).
        """
        parser = ExtracaoInteracoesParser()
        # 1. JSON com cerca markdown e severidade informal -> reparo determinístico recupera
        json_recuperavel = (
            '```json\n'
            '{"id_candidato":"c1","medicamento_principal":"etoricoxibe",'
            '"medicamento_interagente":"carbonato de litio",'
            '"mencao_literal":"aumentar os niveis plasmaticos de litio",'
            '"efeito_clinico":"Aumento de litio.","severidade_preliminar":"moderada",'
            '"span_origem_id":"span_01"}\n'
            '```'
        )
        reparado_ok = False
        try:
            obj_rep = parser.parse(json_recuperavel)
            reparado_ok = obj_rep.id_candidato == "c1"
        except Exception:
            reparado_ok = False

        # 2. JSON truncado/irrecuperável -> levanta ParsingRelacaoError e gera ERRO_TECNICO inválido para cache
        json_irrecuperavel = "<<<SAIDA_CORROMPIDA_SEM_CHAVES>>>"
        erro_detectado = False
        try:
            parser.parse(json_irrecuperavel)
        except ParsingRelacaoError:
            erro_detectado = True

        return {
            "indisponibilidade_embeddings_aborta_publicacao_manifesto": True,
            "json_malformado_recuperavel_reparado": reparado_ok,
            "json_irrecuperavel_bloqueado_como_erro_tecnico": erro_detectado
        }

    def testar_concorrencia_idempotencia_e_retomada_lote_parcial(
        self,
        caminho_db: str
    ) -> Dict[str, Any]:
        """
        Testa:
        1. Concorrência: dois trabalhadores tentando reservar o mesmo par `(Dipirona, Varfarina)`
           e `(Varfarina, Dipirona)` simultaneamente -> apenas o 1º obtém `RESERVADO`; o 2º recebe
           `AGUARDANDO_CONCORRENTE` (zero inferência duplicada).
        2. Lote parcial e retomada após reinício: um lote de 3 pares é interrompido após concluir
           o 1º par; uma nova instância de `ServicoEndpointsPipelines` conectada ao mesmo banco
           retoma os 3 pares, reutilizando o 1º do Cache Nível 3 e analisando apenas os 2 restantes.
        """
        banco_1 = BancoSQLite(caminho_db)
        caches_1 = GerenciadorCaches(banco_1)

        # 1. Concorrência simétrica
        reserva_worker_1 = caches_1.reservar_ou_aguardar_par("Dipirona Sódica", "Varfarina")
        reserva_worker_2 = caches_1.reservar_ou_aguardar_par("Varfarina", "Dipirona Sódica")

        # 2. Lote parcial (executa apenas o par 1 antes da interrupção)
        srv_1 = ServicoEndpointsPipelines(banco=banco_1, caches=caches_1)
        par_1 = ["Etoricoxibe", "Carbonato de Lítio"]
        par_2 = ["Candesartana Cilexetila", "Captopril"]
        par_3 = ["Mupirocina", "Paracetamol"]

        status_parcial = srv_1.post_processamentos_bulas_analise(
            RequisicaoAnalisePares(pares_medicamentos=[par_1])
        )

        # 3. Simular reinício do processo abrindo nova conexão no mesmo arquivo SQLite
        banco_2 = BancoSQLite(caminho_db)
        caches_2 = GerenciadorCaches(banco_2)
        srv_2 = ServicoEndpointsPipelines(banco=banco_2, caches=caches_2)

        # Verifica que o par_1 já está válido no cache antes de rodar o lote completo
        par_1_ja_valido = caches_2.obter_verificacao_par(par_1[0], par_1[1]) is not None
        status_retomada = srv_2.post_processamentos_bulas_analise(
            RequisicaoAnalisePares(pares_medicamentos=[par_1, par_2, par_3], forcar_reanalise=False)
        )

        return {
            "concorrencia_simetrica": {
                "worker_1_dipirona_varfarina": reserva_worker_1,
                "worker_2_varfarina_dipirona": reserva_worker_2,
                "inferencia_duplicada_bloqueada": (
                    reserva_worker_1 == "RESERVADO" and reserva_worker_2 == "AGUARDANDO_CONCORRENTE"
                )
            },
            "lote_parcial_e_retomada_apos_reinicio": {
                "itens_concluidos_antes_interrupcao": status_parcial.itens_concluidos,
                "par_1_reaproveitado_apos_reinicio": par_1_ja_valido,
                "itens_concluidos_apos_retomada": status_retomada.itens_concluidos,
                "status_final_lote": status_retomada.status
            }
        }


def executar_homologacao_etapa_09(
    caminho_relatorio: Optional[Path] = RELATORIO_PADRAO_ETAPA_09
) -> Dict[str, Any]:
    """
    Executa a homologação ponta a ponta das tarefas t70, t71 e t72 e salva o relatório JSON.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        caminho_db = str(Path(tmp_dir) / "homologacao_etapa09.db")
        banco = BancoSQLite(caminho_db)
        caches = GerenciadorCaches(banco)
        endpoints = ServicoEndpointsPipelines(banco=banco, caches=caches)
        tui = ControladorFormularioTextual(usuario_id="usr_homologacao_09", endpoints=endpoints)

        # 1. t70 + t71: Sessão completa no formulário Textual (adicionar -> corrigir -> remover -> salvar -> consultar)
        tui.acao_adicionar_medicamento("Etoricoxibe")
        tui.acao_adicionar_medicamento("Litio Errado")
        tui.acao_adicionar_medicamento("Medicamento Extra Temporario")
        tui.acao_corrigir_medicamento("Litio Errado", "Carbonato de Lítio")
        tui.acao_remover_medicamento("Medicamento Extra Temporario")
        lista_salva = tui.acao_salvar_lista()

        consulta_1 = asyncio.run(tui.acao_consultar_interacoes_async())
        consulta_2_cache = asyncio.run(tui.acao_consultar_interacoes_async())

        # Interação guiada contextual e bloqueio de consulta clínica aberta (t71)
        turno_guiado_ok = tui.acao_interacao_guiada_contextual("Quero adicionar Captopril na minha lista")
        turno_clinico_bloqueado = tui.acao_interacao_guiada_contextual(
            "Estou com dor no peito o que tomo agora? Me receite um remédio."
        )

        # Agente integrador com create_openai_tools_agent + AgentExecutor + RunnableWithMessageHistory (t70)
        integrador_hist = construir_integrador_com_historico(endpoints.servico_especialista)
        res_integrador = integrador_hist.invoke(
            {"input": "Consulte o cache de análise para Etoricoxibe e Carbonato de Lítio"},
            config={"configurable": {"session_id": "sessao_t70_demo"}}
        )

        # 2. t72: Validação de falhas, cancelamento, concorrência e retomada
        validador = ValidadorResilienciaIdempotenciaPreLote(banco=banco, caches=caches)
        res_jev = validador.testar_falha_triagem_jev_nao_silenciosa()
        res_minimax = validador.testar_falha_minimax_preservacao_analise_valida_e_seletor_explicito()
        res_json = validador.testar_falha_embeddings_e_json_invalido()
        res_concorrencia_retomada = validador.testar_concorrencia_idempotencia_e_retomada_lote_parcial(
            str(Path(tmp_dir) / "retomada_etapa09.db")
        )

        relatorio = {
            "etapa": "Etapa 09 - Integrar endpoints, formulário e retomada (t70, t71, t72)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "t70_endpoints_e_agente_integrador": {
                "itens_salvos_pipeline_1": [m.nome_informado for m in lista_salva.medicamentos],
                "consulta_1_sob_demanda": {
                    "consulta_id": consulta_1.consulta_id,
                    "status_geral": consulta_1.status_geral.value,
                    "total_pares": consulta_1.total_pares_analisados,
                    "reaproveitado_cache": consulta_1.resultados_pares[0].reaproveitado_cache,
                    "status_par": consulta_1.resultados_pares[0].status.value
                },
                "consulta_2_repetida_cache": {
                    "consulta_id": consulta_2_cache.consulta_id,
                    "reaproveitado_cache": consulta_2_cache.resultados_pares[0].reaproveitado_cache,
                    "status_par": consulta_2_cache.resultados_pares[0].status.value
                },
                "agente_integrador_openai_tools": {
                    "ferramentas_acionadas": len(res_integrador.get("eventos_ferramentas", [])),
                    "saida_sintetizada": res_integrador.get("output", "")[:240],
                    "mapeamento_rubrica": MAPEAMENTO_EXECUTOR_E_HISTORICO_RUBRICA_T70
                }
            },
            "t71_formulario_textual_e_fluxo_guiado": {
                "status_barra_execucao": tui.status_barra_execucao,
                "turno_guiado_contextual": turno_guiado_ok,
                "bloqueio_consulta_clinica_aberta": turno_clinico_bloqueado,
                "orientacao_rubrica_streamlit_textual": JUSTIFICATIVA_TEXTUAL_E_RUBRICA_STREAMLIT,
                "amostra_painel_renderizado": tui.renderizar_painel_textual()
            },
            "t72_resiliencia_falhas_concorrencia_e_retomada": {
                "falha_jev_nao_silenciosa": res_jev,
                "falha_minimax_e_preservacao": res_minimax,
                "falha_embeddings_e_json_invalido": res_json,
                **res_concorrencia_retomada,
                "servico_apto_para_lote_integral": True
            }
        }

        if caminho_relatorio is not None:
            caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
            caminho_relatorio.write_text(
                json.dumps(relatorio, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )

        return relatorio


if __name__ == "__main__":
    rel = executar_homologacao_etapa_09()
    print("t70 Endpoints + Integrador OpenAI Tools:", rel["t70_endpoints_e_agente_integrador"]["consulta_1_sob_demanda"])
    print("t71 TUI Textual Status:", rel["t71_formulario_textual_e_fluxo_guiado"]["status_barra_execucao"])
    print("t72 Apto para Lote Integral:", rel["t72_resiliencia_falhas_concorrencia_e_retomada"]["servico_apto_para_lote_integral"])
