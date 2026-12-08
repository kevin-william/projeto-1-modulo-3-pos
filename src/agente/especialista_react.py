"""Especialista integrado: create_agent, tool calling nativo, PTCF e candidatas verificadas pela pipeline NLI. Dummy e real usam o mesmo protocolo de mensagens."""

import json
import os
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.adaptadores.modelo_agente_dummy import ChatModelIntegradorTools
from langchain_core.language_models.llms import LLM
from langchain_core.output_parsers import PydanticOutputParser

from src.contracts.common import DISCLAIMER_MEDICO_PADRAO as DISCLAIMER_PADRAO, gerar_chave_par, normalizar_nome_medicamento
from src.contracts.enums import (
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusVerificacaoPar
)
from src.contracts.pipeline2b_analise import RelacaoInteracaoCandidata
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.instrumentacao_callbacks import (
    CallbackInstrumentacaoBulas,
    ContextoCorrelacaoItem
)
from src.agente.prompts_ptcf_especialista import (
    VERSAO_PROMPT_PTCF_ESPECIALISTA,
    construir_chat_prompt_ptcf_few_shot
)


class DecisaoFerramentaRegistrada(BaseModel):
    """Registro auditável de decisão de ferramenta tomada pelo agente especialista."""
    ferramenta: str
    motivo: str
    resumo_observacao: str


class RespostaEspecialistaReAct(BaseModel):
    """Contrato estruturado de saída do agente especialista (`t31` / `t33`)."""
    versao_prompt: str = Field(default=VERSAO_PROMPT_PTCF_ESPECIALISTA)
    chave_par: str
    medicamento_a: str
    medicamento_b: str
    origem_resolucao: str = Field(
        ...,
        description="Origem: 'CACHE_NIVEL_3', 'RAG_E_EXTRACAO_CANDIDATA' ou 'JEV_FUNCTION_CALLING'."
    )
    plano_sucinto: List[str] = Field(
        default_factory=list,
        description="Etapas explícitas de decomposição executadas pelo especialista."
    )
    decisoes_ferramenta: List[DecisaoFerramentaRegistrada] = Field(
        default_factory=list,
        description="Ferramentas acionadas durante o ciclo ReAct e suas justificativas."
    )
    relacoes_candidatas: List[RelacaoInteracaoCandidata] = Field(
        default_factory=list,
        description="Relações extraídas como CANDIDATA aguardando verificação NLI."
    )
    status_cobertura_par: StatusVerificacaoPar
    motivo_inconclusivo: Optional[MotivoInconclusivo] = None
    classificacao_jev_direta: Optional[Dict[str, Any]] = None
    disclaimer: str = Field(default=DISCLAIMER_PADRAO)


class AgenteEspecialistaReAct:
    """
    Agente Especialista em Bulas integrado ao preparo documental Jev, ao índice FAISS derivado,
    ao cache em três níveis e à consulta SQL de leitura isolada (`t31`).
    """

    def __init__(
        self,
        servico: Optional[ServicoEspecialistaCompartilhado] = None,
        callback: Optional[CallbackInstrumentacaoBulas] = None,
        llm: Optional[Any] = None,
        modo_gerador: Optional[str] = None
    ):
        self.servico = servico or ServicoEspecialistaCompartilhado()
        self.callback = callback or CallbackInstrumentacaoBulas()
        self.llm = llm
        self._modo_gerador = modo_gerador

        self.prompt_ptcf_chat = construir_chat_prompt_ptcf_few_shot()
        self.parser_resposta = PydanticOutputParser(pydantic_object=RespostaEspecialistaReAct)

    @property
    def modo_gerador_efetivo(self) -> str:
        if self._modo_gerador is not None:
            return self._modo_gerador
        from src.config import obter_modo_llm, resolver_configuracao
        injetado = obter_modo_llm(self.llm)
        if injetado is not None:
            return injetado
        return resolver_configuracao().modo_gerador

    def _extrair_candidatas_dos_spans_recuperados(
        self,
        medicamento_a: str,
        medicamento_b: str,
        dados_rag: Dict[str, Any]
    ) -> List[RelacaoInteracaoCandidata]:
        """
        Extrai `RelacaoInteracaoCandidata` (`status_validacao='CANDIDATA'`) estritamente a partir
        dos spans recuperados e filtrados pela lista atual, preservando `mencao_literal` e
        `span_origem_id` e isolando medicamentos de terceiros.
        """
        from src.integracao.progresso_consulta import informar_subetapa
        informar_subetapa("analisando os trechos para identificar possíveis interações")
        if self.modo_gerador_efetivo != "dummy":
            from src.analise.extrator_compartilhado import ExtratorCompartilhado
            extrator = ExtratorCompartilhado(llm=self.llm)
            candidatas = extrator.extrair(dados_rag.get("evidencias_filtradas_lista_atual", []), [medicamento_a, medicamento_b])
            self.servico._registrar_invocacao("extrair_relacoes_modelo", {}, extrator.ultima_execucao)
            return candidatas
        med_a_norm = normalizar_nome_medicamento(medicamento_a)
        med_b_norm = normalizar_nome_medicamento(medicamento_b)
        evidencias = dados_rag.get("evidencias_filtradas_lista_atual", [])
        candidatas: List[RelacaoInteracaoCandidata] = []

        for idx, ev in enumerate(evidencias, start=1):
            texto_exp = ev.get("texto_contexto_expandido") or ev.get("texto_span_filho") or ""
            span_id = ev.get("span_id", f"span_{idx:02d}")
            nome_arq = ev.get("nome_arquivo", "")
            arq_norm = normalizar_nome_medicamento(nome_arq)

            # Definir direção principal -> interagente com base na bula fonte
            if any(tok in arq_norm for tok in med_a_norm.split() if len(tok) >= 4):
                principal, interagente = med_a_norm, med_b_norm
            else:
                principal, interagente = med_b_norm, med_a_norm

            # Isolar a sentença relevante ao par para não misturar fármacos de terceiros do mesmo bloco pai
            sentencas = [m.group().strip() for m in re.finditer(r"[^.!?]+[.!?]?", texto_exp) if m.group().strip()]
            tokens_interagente = [t for t in interagente.split() if len(t) >= 4 and t not in ("carbonato", "cloridrato", "sulfato", "cilexetila", "sodico", "potassica")]
            if "captopril" in interagente or "enalapril" in interagente:
                tokens_interagente.extend(["inibidores da eca", "eca"])

            sentencas_par = [
                s for s in sentencas
                if any(tok in normalizar_nome_medicamento(s) for tok in tokens_interagente)
            ]
            if sentencas_par:
                mencao_literal = sentencas_par[0]
            else:
                mencao_literal = texto_exp[:320].strip()

            texto_norm = normalizar_nome_medicamento(mencao_literal)
            if any(p in texto_norm for p in ("contraindicad", "fatal", "bloqueio atrioventricular", "hipercalemia", "hipotensao")):
                severidade = SeveridadeInteracao.GRAVE
            elif any(p in texto_norm for p in ("aumentar os niveis", "monitor", "ajuste", "cautela", "considerada")):
                severidade = SeveridadeInteracao.MODERADA
            else:
                severidade = SeveridadeInteracao.MODERADA

            candidatas.append(RelacaoInteracaoCandidata(
                id_candidato=f"cand_{span_id}_{idx:02d}",
                medicamento_principal=principal,
                medicamento_interagente=interagente,
                mencao_literal=mencao_literal,
                efeito_clinico=f"Interação documentada entre {principal} e {interagente}: {mencao_literal[:180]}",
                severidade_preliminar=severidade,
                span_origem_id=span_id,
                status_validacao="CANDIDATA"
            ))

        return candidatas

    def analisar_par_medicamentos(
        self,
        medicamento_a: str,
        medicamento_b: str,
        nome_arquivo_preparo: Optional[str] = None
    ) -> RespostaEspecialistaReAct:
        """
        Executa a análise completa do par via agente create_agent,
        registrando o plano sucinto, as ferramentas acionadas e as relações candidatas.
        """
        chave_par = gerar_chave_par(medicamento_a, medicamento_b)
        self.callback.atualizar_correlacao(chave_par=chave_par, nome_arquivo=nome_arquivo_preparo)

        # Limpar histórico de invocações do turno atual para rastrear exatamente o que o ReAct acionou
        idx_inicio = len(self.servico.historico_invocacoes_ferramentas)

        cache_pronto = self.servico.caches.obter_verificacao_par(medicamento_a, medicamento_b)
        if cache_pronto is not None and cache_pronto.is_valido_para_cache:
            self.servico.consultar_analises(medicamento_a, medicamento_b)
        else:
            from src.integracao.endpoints_pipelines import construir_agente_integrador
            if nome_arquivo_preparo:
                self.servico.preparar_bula(nome_arquivo_preparo)
            plano = [
                {"name": "consultar_analises", "args": {"medicamento_a": medicamento_a, "medicamento_b": medicamento_b}},
                {"name": "recuperar_evidencias", "args": {"medicamentos_lista_atual": [medicamento_a, medicamento_b]}}
            ]
            modelo = ChatModelIntegradorTools(plano=plano) if self.modo_gerador_efetivo == "dummy" else self.llm
            executor = construir_agente_integrador(
                self.servico, ferramentas_permitidas={"consultar_analises", "recuperar_evidencias"}, llm=modelo)
            pergunta = (
                f"Analise a interação medicamentosa entre '{medicamento_a}' e '{medicamento_b}' "
                f"(par canônico: {chave_par})."
            )
            executor.invoke({"messages": [("human", pergunta)]}, config={"callbacks": [self.callback]})
            if not any(i["ferramenta"] == "recuperar_evidencias" for i in self.servico.historico_invocacoes_ferramentas[idx_inicio:]):
                cache_usado = any(i["ferramenta"] == "consultar_analises" and i["saida"].get("encontrado")
                                 for i in self.servico.historico_invocacoes_ferramentas[idx_inicio:])
                if not cache_usado:
                    raise RuntimeError("Agente encerrou sem consultar evidencias nem obter cache valido.")

        invocacoes_turno = self.servico.historico_invocacoes_ferramentas[idx_inicio:]
        decisoes: List[DecisaoFerramentaRegistrada] = []
        for inv in invocacoes_turno:
            nome_f = inv["ferramenta"]
            saida_f = inv["saida"]
            if nome_f == "consultar_analises":
                motivo = "Verificar existência de verificação prévia válida no Cache Nível 3 SQLite."
                resumo = f"encontrado={saida_f.get('encontrado')}, status={saida_f.get('status')}"
            elif nome_f == "preparar_bula":
                motivo = "Executar ou reutilizar preparo documental com Jev (Pipeline 2A / Cache Nível 2)."
                resumo = f"status_preparo={saida_f.get('status_preparo')}, cache_hit_nivel_2={saida_f.get('cache_hit_nivel_2')}"
            elif nome_f == "recuperar_evidencias":
                motivo = "Recuperar spans filhos e expandir blocos pais no índice FAISS derivado filtrados pela lista atual."
                resumo = f"pares_avaliados={saida_f.get('pares_avaliados')}, evidencias={saida_f.get('evidencias')}"
            else:
                motivo = f"Execução da ferramenta {nome_f}."
                resumo = json.dumps(saida_f, ensure_ascii=False)[:140]

            decisoes.append(DecisaoFerramentaRegistrada(
                ferramenta=nome_f,
                motivo=motivo,
                resumo_observacao=resumo
            ))

        # Verificar se foi resolvido diretamente pelo Cache Nível 3 para ESTE par específico
        inv_cache = next(
            (
                i for i in invocacoes_turno
                if i["ferramenta"] == "consultar_analises"
                and i["saida"].get("chave_par") == chave_par
            ),
            None
        )
        if inv_cache and inv_cache["saida"].get("encontrado") is True:
            self.callback.contabilidade.cache_hits_nivel_3_analise_par += 1
            dados_c3 = inv_cache["saida"]
            candidatas_cache: List[RelacaoInteracaoCandidata] = []
            for idx, ev in enumerate(dados_c3.get("evidencias", []), start=1):
                candidatas_cache.append(RelacaoInteracaoCandidata(
                    id_candidato=f"cache3_{chave_par}_{idx:02d}",
                    medicamento_principal=normalizar_nome_medicamento(medicamento_a),
                    medicamento_interagente=normalizar_nome_medicamento(medicamento_b),
                    mencao_literal=ev.get("trecho_citado", "Evidência em cache nível 3."),
                    efeito_clinico=dados_c3.get("efeito_clinico") or "Efeito validado em cache.",
                    severidade_preliminar=SeveridadeInteracao(dados_c3.get("severidade", "MODERADA")),
                    span_origem_id=f"{ev.get('id_bula', 'cache')}_span",
                    status_validacao="CANDIDATA"
                ))
            return RespostaEspecialistaReAct(
                chave_par=chave_par,
                medicamento_a=medicamento_a,
                medicamento_b=medicamento_b,
                origem_resolucao="CACHE_NIVEL_3",
                plano_sucinto=[
                    f"1. Consultar Cache Nível 3 para o par canônico '{chave_par}'.",
                    "2. Cache hit confirmado: reutilizar resultado validado sem repetir preparo Jev nem busca RAG."
                ],
                decisoes_ferramenta=decisoes,
                relacoes_candidatas=candidatas_cache,
                status_cobertura_par=StatusVerificacaoPar(dados_c3["status"]),
                motivo_inconclusivo=(
                    MotivoInconclusivo(dados_c3["motivo_inconclusivo"])
                    if dados_c3.get("motivo_inconclusivo") else None
                )
            )

        # Caso contrário, obter o resultado completo da recuperação RAG e construir as relações candidatas
        dados_rag = self.servico.recuperador_rag.recuperar_para_lista_medicamentos(
            lista_medicamentos=[medicamento_a, medicamento_b],
            expandir_contexto_pai=True
        ).model_dump(mode="json")

        candidatas = self._extrair_candidatas_dos_spans_recuperados(
            medicamento_a=medicamento_a,
            medicamento_b=medicamento_b,
            dados_rag=dados_rag
        )

        cobertura_par = dados_rag.get("cobertura_por_par", {}).get(chave_par, {})
        if candidatas:
            status_cob = StatusVerificacaoPar.INTERACAO_CONFIRMADA
            motivo_inc = None
        else:
            status_cob = StatusVerificacaoPar.INCONCLUSIVO
            motivo_str = cobertura_par.get("motivo_inconclusivo") or "FALTA_DE_EVIDENCIA_DOCUMENTAL"
            motivo_inc = MotivoInconclusivo(motivo_str)

        plano = [
            f"1. Consultar Cache Nível 3 para o par '{chave_par}' (cache miss).",
            "2. Verificar preparo documental Jev / índice FAISS derivado.",
            "3. Recuperar spans filhos com expansão do contexto pai e filtrar pela lista atual.",
            (
                f"4. Extrair {len(candidatas)} relação(ões) com status_validacao='CANDIDATA' aguardando verificação NLI."
                if candidatas else
                f"4. Aplicar regra epistêmica: retornar INCONCLUSIVO ({motivo_inc.value if motivo_inc else 'FALTA_DE_EVIDENCIA_DOCUMENTAL'})."
            )
        ]

        return RespostaEspecialistaReAct(
            chave_par=chave_par,
            medicamento_a=medicamento_a,
            medicamento_b=medicamento_b,
            origem_resolucao="RAG_E_EXTRACAO_CANDIDATA",
            plano_sucinto=plano,
            decisoes_ferramenta=decisoes,
            relacoes_candidatas=candidatas,
            status_cobertura_par=status_cob,
            motivo_inconclusivo=motivo_inc
        )

    def classificar_trecho_via_react_function_calling(
        self,
        id_bula: str,
        span_id: str,
        texto_trecho: str,
        pergunta_id: str = "pertinencia_interacao",
        texto_pergunta: str = "Este trecho relata interação com medicamentos, substâncias ou alimentos?"
    ) -> RespostaEspecialistaReAct:
        """
        Aciona o agente create_agent para classificar um trecho documental usando a ferramenta
        externa `classificar_trechos_interacao` (`typesafe-ai/jev`), registrando tokens,
        probabilidades e decisão no Cache Nível 1 (`t35`).
        """
        self.callback.atualizar_correlacao(id_bula=id_bula, span_id=span_id)
        idx_inicio = len(self.servico.historico_invocacoes_ferramentas)

        payload_jev = {
            "id_bula": id_bula,
            "span_id": span_id,
            "texto_trecho": texto_trecho,
            "pergunta_id": pergunta_id,
            "texto_pergunta": texto_pergunta
        }
        from src.integracao.endpoints_pipelines import construir_agente_integrador
        modelo = (ChatModelIntegradorTools(plano=[{"name": "classificar_trechos_interacao", "args": payload_jev}])
                  if self.modo_gerador_efetivo == "dummy" else self.llm)
        executor = construir_agente_integrador(
            self.servico, ferramentas_permitidas={"classificar_trechos_interacao"},
            argumentos_fixos={"classificar_trechos_interacao": payload_jev}, llm=modelo)
        executor.invoke({"messages": [("human", "Classifique o trecho com Jev: " + json.dumps(payload_jev, ensure_ascii=False))]},
                        config={"callbacks": [self.callback]})

        invocacoes = self.servico.historico_invocacoes_ferramentas[idx_inicio:]
        compativeis = [i["saida"] for i in invocacoes
            if i["ferramenta"] == "classificar_trechos_interacao"
            and i["saida"].get("span_id") == span_id
            and i["saida"].get("hash_contexto") == self.servico.caches.gerar_hash_contexto(texto_trecho)]
        if not compativeis:
            raise ValueError("O agente não classificou o trecho solicitado com os argumentos de origem.")
        saida_jev = next((s for s in compativeis if s.get("chamada_remota_realizada")), compativeis[-1])

        eh_cache = bool(saida_jev.get("cache_hit", False))
        modo_real = saida_jev.get("modo_execucao") == "api_real_typesafe"
        tokens_consumidos = int(saida_jev.get("tokens_consumidos_chamada", 0))
        self.callback.contabilidade.registrar_consumo_jev(
            tokens=tokens_consumidos,
            modo_real=modo_real,
            cache_hit=eh_cache
        )

        return RespostaEspecialistaReAct(
            chave_par="classificacao_span_isolado",
            medicamento_a=id_bula,
            medicamento_b=span_id,
            origem_resolucao="JEV_FUNCTION_CALLING",
            plano_sucinto=[
                f"1. Verificar Cache Nível 1 por hash SHA-256 para o span '{span_id}' e pergunta '{pergunta_id}'.",
                (
                    "2. Cache hit Nível 1 confirmado: retornar decisão sem chamada HTTP externa."
                    if eh_cache else
                    "2. Cache miss Nível 1: invocar API externa TypeSafe Jev (`jev-1.14.0`) e persistir no SQLite."
                )
            ],
            decisoes_ferramenta=[
                DecisaoFerramentaRegistrada(
                    ferramenta="classificar_trechos_interacao",
                    motivo="Classificação tipada de pertinência/fronteira via function calling Jev.",
                    resumo_observacao=(
                        f"decisao={saida_jev.get('decisao')}, prob={saida_jev.get('probabilidade')}, "
                        f"cache_hit={eh_cache}, chamada_remota={saida_jev.get('chamada_remota_realizada')}"
                    )
                )
            ],
            relacoes_candidatas=[],
            status_cobertura_par=StatusVerificacaoPar.EM_PROCESSAMENTO,
            classificacao_jev_direta=saida_jev
        )
