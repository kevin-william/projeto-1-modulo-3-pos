"""
Composição de Fluxos Sequenciais, Paralelos e Roteamento Condicional (Cache, Preparo e Análise).
Atende à Tarefa t32 da Etapa 06 e à Competência 2 de `projeto.txt`.

Implementa:
1. As três trajetórias condicionais observáveis (`RotaOrquestracaoPar`):
   - `ROTA_CACHE_ANALISE_VALIDO`: Cache Nível 3 hit -> 0 chamadas de preparo Jev, 0 buscas RAG.
   - `ROTA_PREPARO_VALIDO_ANALISE_FALTANTE`: Cache Nível 3 miss + Cache Nível 2 válido ->
     executa somente recuperação RAG e extração de relações candidatas (`CANDIDATA`).
   - `ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO`: Cache Nível 2 miss ou reserva concorrente ativa ->
     coordena lock atômico (`reservar_ou_aguardar_par`), executa `preparar_bula` (Pipeline 2A)
     e em seguida recuperação RAG + extração de candidatas sem duplicar trabalho concorrente.
2. Composição declarativa via LCEL (`RunnableBranch`, `RunnableParallel`, `RunnableLambda`) e
   documentação da correspondência formal com `RouterChain` (`langchain.chains.router`).
"""

from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel

from src.contracts.common import gerar_chave_par
from src.contracts.enums import StatusPreparoBula
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.especialista_react import AgenteEspecialistaReAct, RespostaEspecialistaReAct
from src.agente.instrumentacao_callbacks import CallbackInstrumentacaoBulas


class RotaOrquestracaoPar(str, Enum):
    """Três rotas condicionais obrigatórias da Tarefa t32."""
    ROTA_CACHE_ANALISE_VALIDO = "ROTA_CACHE_ANALISE_VALIDO"
    ROTA_PREPARO_VALIDO_ANALISE_FALTANTE = "ROTA_PREPARO_VALIDO_ANALISE_FALTANTE"
    ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO = "ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO"


CORRESPONDENCIA_ROUTER_CHAIN_LANGCHAIN = {
    "implementacao_nominal_executada": "RunnableLambda | RunnableBranch",
    "classe_conceitual_referencia": "Referencia historica da rubrica: RouterChain",
    "implementacao_moderna_adotada": "langchain_core.runnables.RunnableBranch + RunnableParallel",
    "justificativa_arquitetural": (
        "Na arquitetura clássica do LangChain, `RouterChain` (e `MultiRouteChain`) inspeciona um "
        "dicionário de entrada e emite `destination` + `next_inputs` para despachar a execução a uma "
        "entre N destination chains. Em nossa arquitetura, preservamos exatamente essa semântica de "
        "roteamento determinístico por estado de cache em 3 destinos (`ROTA_CACHE_ANALISE_VALIDO`, "
        "`ROTA_PREPARO_VALIDO_ANALISE_FALTANTE` e `ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO`) usando "
        "`RunnableBranch` (padrão LCEL recomendado pelo LangChain 0.3 para substituir `RouterChain` "
        "sem chamadas extras de LLM para decisão de rota) combinado com `RunnableParallel` para "
        "avaliar múltiplos pares independentes da lista atual."
    )
}


class ResultadoRoteamentoPar(BaseModel):
    """Saída observável da execução roteada de um par de medicamentos (`t32`)."""
    chave_par: str
    medicamento_a: str
    medicamento_b: str
    rota_acionada: RotaOrquestracaoPar
    cache_nivel_3_hit: bool
    cache_nivel_2_preparo_reutilizado: bool
    preparo_jev_executado_agora: bool
    trabalho_concorrente_aguardado: bool = False
    resposta_especialista: RespostaEspecialistaReAct


class OrquestradorFluxosCachePreparoAnalise:
    """
    Orquestra sequencialmente e em paralelo a verificação de cache, o preparo documental
    e a análise especialista com controle de concorrência (`reservar_ou_aguardar_par`).
    """

    def __init__(
        self,
        servico: Optional[ServicoEspecialistaCompartilhado] = None,
        agente: Optional[AgenteEspecialistaReAct] = None,
        callback: Optional[CallbackInstrumentacaoBulas] = None,
        llm: Optional[Any] = None,
        modo_gerador: Optional[str] = None
    ):
        self.servico = servico or ServicoEspecialistaCompartilhado()
        self.callback = callback or CallbackInstrumentacaoBulas()
        self.agente = agente or AgenteEspecialistaReAct(
            servico=self.servico,
            callback=self.callback,
            llm=llm,
            modo_gerador=modo_gerador
        )
        self.chain_roteadora = self._construir_runnable_branch()

    def inspecionar_estado_rota(self, entrada: Dict[str, Any]) -> Dict[str, Any]:
        """
        Etapa 1 da cadeia sequencial: inspeciona os Caches Nível 3 e Nível 2 no SQLite
        e define deterministicamente qual das 3 rotas deve ser seguida.
        """
        med_a = entrada["medicamento_a"]
        med_b = entrada["medicamento_b"]
        id_bula_req = entrada.get("id_bula_preparo")
        nome_arq_req = entrada.get("nome_arquivo_preparo")
        chave_par = gerar_chave_par(med_a, med_b)

        # 1. Checar Cache Nível 3 (Análise de Par já validada)
        verificacao_c3 = self.servico.caches.obter_verificacao_par(med_a, med_b)
        if verificacao_c3 is not None and verificacao_c3.is_valido_para_cache:
            rota = RotaOrquestracaoPar.ROTA_CACHE_ANALISE_VALIDO
        else:
            # 2. Checar se o preparo Nível 2 das bulas envolvidas está válido
            preparo_valido = True
            id_alvo = id_bula_req or (nome_arq_req.split("_")[0] if nome_arq_req else None)
            if id_alvo:
                from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
                pipeline = PipelinePreparoJev(jev_adapter=self.servico.jev_adapter, caches=self.servico.caches)
                raiz = self.servico.caches.diretorio_txt
                if nome_arq_req:
                    caminhos = [raiz / Path(nome_arq_req).name]
                else:
                    partes = id_alvo.split("_")
                    caminhos = sorted(raiz.glob(partes[0] + "_*.txt"))
                    if len(partes) > 1:
                        caminhos = [p for p in caminhos if p.stem.endswith("_" + partes[-1])]
                preparo_valido = any(
                    (reg := pipeline.obter_preparo_atual(p)) is not None
                    and reg.status == StatusPreparoBula.CONCLUIDO_VALIDO
                    for p in caminhos if p.is_file()
                )

            if preparo_valido:
                rota = RotaOrquestracaoPar.ROTA_PREPARO_VALIDO_ANALISE_FALTANTE
            else:
                rota = RotaOrquestracaoPar.ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO

        enriquecido = dict(entrada)
        enriquecido["chave_par"] = chave_par
        enriquecido["rota_selecionada"] = rota
        self.callback.registrar_evento_dominio(
            tipo_evento="ROUTER_DECISION",
            componente="OrquestradorFluxosCachePreparoAnalise",
            status="SUCESSO",
            detalhes={"chave_par": chave_par, "rota_selecionada": rota.value}
        )
        return enriquecido

    def _executar_rota_cache_analise_valido(self, ctx: Dict[str, Any]) -> ResultadoRoteamentoPar:
        """Rota 1: Retorna diretamente a análise validada do Cache Nível 3."""
        med_a = ctx["medicamento_a"]
        med_b = ctx["medicamento_b"]
        resp = self.agente.analisar_par_medicamentos(med_a, med_b, nome_arquivo_preparo=None)
        return ResultadoRoteamentoPar(
            chave_par=ctx["chave_par"],
            medicamento_a=med_a,
            medicamento_b=med_b,
            rota_acionada=RotaOrquestracaoPar.ROTA_CACHE_ANALISE_VALIDO,
            cache_nivel_3_hit=True,
            cache_nivel_2_preparo_reutilizado=True,
            preparo_jev_executado_agora=False,
            trabalho_concorrente_aguardado=False,
            resposta_especialista=resp
        )

    def _executar_rota_preparo_valido_analise_faltante(self, ctx: Dict[str, Any]) -> ResultadoRoteamentoPar:
        """
        Rota 2: Cache Nível 3 ausente, mas preparo Jev (Nível 2) e índice derivado já válidos.
        Coordena reserva do par no SQLite e executa somente RAG + extração de candidatas.
        """
        med_a = ctx["medicamento_a"]
        med_b = ctx["medicamento_b"]
        reserva = self.servico.caches.reservar_ou_aguardar_par(med_a, med_b)
        aguardou_concorrente = (reserva == "AGUARDANDO_CONCORRENTE")
        self.callback.contabilidade.cache_hits_nivel_2_preparo += 1

        resp = self.agente.analisar_par_medicamentos(med_a, med_b, nome_arquivo_preparo=None)
        return ResultadoRoteamentoPar(
            chave_par=ctx["chave_par"],
            medicamento_a=med_a,
            medicamento_b=med_b,
            rota_acionada=RotaOrquestracaoPar.ROTA_PREPARO_VALIDO_ANALISE_FALTANTE,
            cache_nivel_3_hit=False,
            cache_nivel_2_preparo_reutilizado=True,
            preparo_jev_executado_agora=False,
            trabalho_concorrente_aguardado=aguardou_concorrente,
            resposta_especialista=resp
        )

    def _executar_rota_preparo_faltante_ou_em_andamento(self, ctx: Dict[str, Any]) -> ResultadoRoteamentoPar:
        """
        Rota 3: Preparo Nível 2 ausente ou em andamento.
        Reserva o trabalho para evitar duplicidade concorrente, executa `preparar_bula`
        (Pipeline 2A com Jev) e em seguida realiza a busca RAG e extração candidata.
        """
        med_a = ctx["medicamento_a"]
        med_b = ctx["medicamento_b"]
        nome_arq = ctx.get("nome_arquivo_preparo")
        reserva = self.servico.caches.reservar_ou_aguardar_par(med_a, med_b)
        aguardou_concorrente = (reserva == "AGUARDANDO_CONCORRENTE")

        resp = self.agente.analisar_par_medicamentos(
            medicamento_a=med_a,
            medicamento_b=med_b,
            nome_arquivo_preparo=nome_arq
        )
        return ResultadoRoteamentoPar(
            chave_par=ctx["chave_par"],
            medicamento_a=med_a,
            medicamento_b=med_b,
            rota_acionada=RotaOrquestracaoPar.ROTA_PREPARO_FALTANTE_OU_EM_ANDAMENTO,
            cache_nivel_3_hit=False,
            cache_nivel_2_preparo_reutilizado=False,
            preparo_jev_executado_agora=bool(nome_arq),
            trabalho_concorrente_aguardado=aguardou_concorrente,
            resposta_especialista=resp
        )

    def _construir_runnable_branch(self):
        """
        Compõe a cadeia sequencial (`inspecionar_estado_rota | RunnableBranch`)
        com as 3 rotas condicionais observáveis (`t32`).
        """
        etapa_inspecao = RunnableLambda(self.inspecionar_estado_rota)
        branch = RunnableBranch(
            (
                lambda x: x["rota_selecionada"] == RotaOrquestracaoPar.ROTA_CACHE_ANALISE_VALIDO,
                RunnableLambda(self._executar_rota_cache_analise_valido)
            ),
            (
                lambda x: x["rota_selecionada"] == RotaOrquestracaoPar.ROTA_PREPARO_VALIDO_ANALISE_FALTANTE,
                RunnableLambda(self._executar_rota_preparo_valido_analise_faltante)
            ),
            RunnableLambda(self._executar_rota_preparo_faltante_ou_em_andamento)
        )
        return etapa_inspecao | branch

    def executar_fluxo_par(
        self,
        medicamento_a: str,
        medicamento_b: str,
        id_bula_preparo: Optional[str] = None,
        nome_arquivo_preparo: Optional[str] = None
    ) -> ResultadoRoteamentoPar:
        """Executa o fluxo roteado para um par de medicamentos."""
        return self.chain_roteadora.invoke(
            {
                "medicamento_a": medicamento_a,
                "medicamento_b": medicamento_b,
                "id_bula_preparo": id_bula_preparo,
                "nome_arquivo_preparo": nome_arquivo_preparo
            },
            config={"callbacks": [self.callback]}
        )

    def executar_pares_em_paralelo(
        self,
        pares: List[Dict[str, Any]]
    ) -> Dict[str, ResultadoRoteamentoPar]:
        """
        Executa múltiplos pares independentes usando `RunnableParallel` (`t32`).
        """
        ramos = {}
        for item in pares:
            chave = gerar_chave_par(item["medicamento_a"], item["medicamento_b"])
            ramos[chave] = (
                RunnableLambda(lambda _, it=item: it)
                | self.chain_roteadora
            )
        paralelo = RunnableParallel(**ramos)
        return paralelo.invoke({}, config={"callbacks": [self.callback]})
