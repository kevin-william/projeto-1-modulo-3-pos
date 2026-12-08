"""
Pipeline Integrada de Verificação Factual (NLI + Coerência + Direção), Correção Limitada
com Suporte Documental e Persistência Controlada no SQLite.
Atende à Tarefa t62 da Etapa 08 e à Competência 5 de `projeto.txt`.

Princípios operacionais:
1. Mantém candidatos (`interacoes_documentadas`) separados das verificações definitivas de pares
   (`verificacoes_pares` / `evidencias_interacoes`).
2. Aplica correção limitada determinística SOMENTE quando há suporte literal no span recuperado
   (ex.: desinverter `medicamento_principal` e `medicamento_interagente` conforme a bula fonte
   ou restaurar restrição condicional presente na premissa).
3. Falta de suporte factual/documental resulta em `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`).
4. Falha técnica resulta em `ERRO_TECNICO` (`is_valido_para_cache = False`), nunca sendo
   reaproveitada como conclusão documental.
5. Somente verificações válidas atendem consultas repetidas sem nova inferência.
"""

from datetime import datetime, timezone
import json
import os
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.enums import (
    ClassificacaoNLI,
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusVerificacaoPar
)
from src.contracts.pipeline2b_analise import (
    EvidenciaInteracao,
    RelacaoExtraidaCandidata,
    VerificacaoParRegistro
)
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
from src.agente.roteador_fluxos import OrquestradorFluxosCachePreparoAnalise, RotaOrquestracaoPar
from src.verificacao.verificador_nli import (
    ResultadoAuditoriaNLIDetalhado,
    VERSAO_MODELO_NLI,
    VERSAO_PROMPT_NLI,
    VerificadorFactualNLI
)
from src.verificacao.validador_coerencia_direcao import (
    MotivoInvalidezCoerencia,
    PADROES_RESTRICAO_CONDICIONAL,
    ResultadoValidacaoCoerenciaDirecao,
    ValidadorCoerenciaFontesDirecao
)
from src.preparo.piloto_rotulagem import TXT_DIR_PADRAO


RELATORIO_PADRAO_ETAPA_08 = Path("pesquisas/relatorio_verificacao_nli_t60_t62.json")


class ItemCandidataAuditada(BaseModel):
    """Registro completo da auditoria (NLI + Coerência + Reparo Limitado) de uma relação candidata."""
    id_candidato: str
    status_validacao_inicial: str = "CANDIDATA"
    status_validacao_final: str  # VERIFICADA_APROVADA, CORRIGIDA_LIMITADA_APROVADA, REJEITADA_AUDITORIA
    correcao_limitada_aplicada: bool = False
    descricao_correcao_limitada: Optional[str] = None
    candidata_final: RelacaoExtraidaCandidata
    auditoria_nli: ResultadoAuditoriaNLIDetalhado
    auditoria_coerencia: ResultadoValidacaoCoerenciaDirecao


class ResultadoVerificacaoEPersistenciaPar(BaseModel):
    """Resultado consolidado da Etapa 08 (`t62`) antes e após persistência no SQLite."""
    chave_par: str
    medicamento_a: str
    medicamento_b: str
    status_final_par: StatusVerificacaoPar
    severidade_final: SeveridadeInteracao = SeveridadeInteracao.NAO_APLICAVEL
    motivo_inconclusivo: Optional[MotivoInconclusivo] = None
    persistido_em_verificacoes_pares: bool
    valido_para_reuso_cache_nivel_3: bool
    total_candidatas_avaliadas: int
    total_candidatas_aprovadas: int
    total_candidatas_rejeitadas: int
    itens_auditados: List[ItemCandidataAuditada] = Field(default_factory=list)
    detalhes_erro_tecnico: Optional[str] = None


class PipelineVerificacaoFactualPersistencia:
    """
    Coordena a verificação NLI (`t60`), a validação determinística de coerência/fontes/direção (`t61`),
    o reparo limitado com evidência e a persistência separada entre `interacoes_documentadas`
    (candidatas) e `verificacoes_pares` (fatos verificados reutilizáveis) (`t62`).
    """

    def __init__(
        self,
        banco: BancoSQLite,
        caches: Optional[GerenciadorCaches] = None,
        verificador_nli: Optional[VerificadorFactualNLI] = None,
        diretorio_txt: Path = TXT_DIR_PADRAO,
        gerador_llm: Optional[Any] = None,
        modo_gerador: Optional[str] = None,
        env: Optional[Any] = None
    ):
        self.banco = banco
        self.caches = caches or GerenciadorCaches(banco, diretorio_txt=diretorio_txt)
        self.verificador_nli = verificador_nli or VerificadorFactualNLI(env=env)

        from src.config import resolver_configuracao, obter_modo_llm
        if modo_gerador is not None:
            if not isinstance(modo_gerador, str) or not modo_gerador.strip():
                raise ValueError("Argumento explícito para modo_gerador não pode ser vazio.")
            self.modo_gerador = modo_gerador.strip().lower()
        elif gerador_llm is not None:
            injetado = obter_modo_llm(gerador_llm)
            self.modo_gerador = injetado if injetado is not None else resolver_configuracao(env=env).modo_gerador
        else:
            self.modo_gerador = resolver_configuracao(env=env).modo_gerador

        if self.modo_gerador != "dummy" and self.verificador_nli.backend == "dummy":
            raise ValueError("O fluxo real exige NLI_BACKEND=transformers; verificação dummy não pode homologar geração real.")
        self.diretorio_txt = Path(diretorio_txt).resolve()

    def _fonte_autentica(self, span: dict, citacao: str) -> bool:
        nome = span.get("nome_arquivo", "")
        fonte = (self.diretorio_txt / nome).resolve()
        if not nome or fonte.parent != self.diretorio_txt or not fonte.is_file():
            return False
        texto = fonte.read_text(encoding="utf-8")
        premissa = span.get("texto_contexto_expandido") or span.get("texto_span_filho") or span.get("texto", "")
        # Somente diferenças de espaços/quebras de linha são admitidas. Não há
        # aprovação por sobreposição parcial de palavras ou substituição de termos.
        citacao, premissa, texto = (" ".join(t.split()) for t in (citacao, premissa, texto))
        return bool(citacao and premissa and citacao in premissa and premissa in texto)

    def _salvar_candidata_em_interacoes_documentadas(
        self,
        candidata: RelacaoExtraidaCandidata,
        status_validacao: str
    ) -> None:
        """
        Registra ou atualiza a relação na tabela `interacoes_documentadas` mantendo
        candidatas e rejeitadas estritamente separadas de `verificacoes_pares`.
        """
        with self.banco.transacao() as conn:
            conn.execute(
                "INSERT INTO interacoes_documentadas "
                "(id_relacao, medicamento_principal, medicamento_interagente, mencao_literal, "
                "efeito_clinico, severidade, span_origem_id, status_validacao) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id_relacao) DO UPDATE SET "
                "medicamento_principal = excluded.medicamento_principal, "
                "medicamento_interagente = excluded.medicamento_interagente, "
                "mencao_literal = excluded.mencao_literal, "
                "efeito_clinico = excluded.efeito_clinico, "
                "status_validacao = excluded.status_validacao",
                (
                    candidata.id_candidato,
                    candidata.medicamento_principal,
                    candidata.medicamento_interagente,
                    candidata.mencao_literal,
                    candidata.efeito_clinico,
                    candidata.severidade_preliminar.value,
                    candidata.span_origem_id,
                    status_validacao
                )
            )

    @staticmethod
    def aplicar_correcao_limitada_com_evidencia(
        candidata: RelacaoExtraidaCandidata,
        validacao_inicial: ResultadoValidacaoCoerenciaDirecao,
        premissa_texto: str
    ) -> Tuple[RelacaoExtraidaCandidata, str]:
        """
        Aplica reparo determinístico estritamente limitado quando sustentado pela evidência:
        - Se `INVERSAO_DIRECAO_EVIDENCIA`: corrige a direção (`medicamento_principal` <-> `medicamento_interagente`)
          para refletir o titular da bula fonte.
        - Se `PERDA_DE_RESTRICAO_CONTEXTUAL`: restaura literalmente a restrição condicional presente na premissa.
        """
        dados = candidata.model_dump()
        acoes: List[str] = []

        if MotivoInvalidezCoerencia.INVERSAO_DIRECAO_EVIDENCIA in validacao_inicial.motivos_reprovacao:
            antigo_p = dados["medicamento_principal"]
            antigo_i = dados["medicamento_interagente"]
            dados["medicamento_principal"] = antigo_i
            dados["medicamento_interagente"] = antigo_p
            acoes.append(f"Direção corrigida conforme bula fonte ({antigo_i} -> {antigo_p})")

        if MotivoInvalidezCoerencia.PERDA_DE_RESTRICAO_CONTEXTUAL in validacao_inicial.motivos_reprovacao:
            premissa_texto = VerificadorFactualNLI._janela_da_citacao(premissa_texto, candidata.mencao_literal)
            restricoes_encontradas = [
                desc for padrao, desc in PADROES_RESTRICAO_CONDICIONAL
                if padrao.search(premissa_texto)
            ]
            if restricoes_encontradas:
                complemento = f" [Restrição da bula: {', '.join(restricoes_encontradas)}]"
                dados["efeito_clinico"] = dados["efeito_clinico"].rstrip(".") + complemento + "."
                acoes.append(f"Restrição contextual restaurada da premissa ({', '.join(restricoes_encontradas)})")

        dados["status_validacao"] = "CORRIGIDA_LIMITADA_APROVADA"
        return RelacaoExtraidaCandidata(**dados), "; ".join(acoes)

    def verificar_e_persistir_par(
        self,
        medicamento_a: str,
        medicamento_b: str,
        candidatas: List[RelacaoExtraidaCandidata],
        spans_recuperados_por_id: Dict[str, Dict[str, Any]],
        simular_falha_tecnica: bool = False
    ) -> ResultadoVerificacaoEPersistenciaPar:
        """
        Executa a auditoria completa (NLI + Coerência + Direção + Reparo Limitado) para um par
        e persiste o resultado verificado no SQLite (`t62`).
        """
        chave_par = gerar_chave_par(medicamento_a, medicamento_b)
        med_a_norm = normalizar_nome_medicamento(medicamento_a)
        med_b_norm = normalizar_nome_medicamento(medicamento_b)

        # Tratamento explícito de falha técnica: registra ERRO_TECNICO que NÃO é válido para cache
        if simular_falha_tecnica:
            anterior = self.caches.obter_verificacao_par(medicamento_a, medicamento_b)
            if anterior is not None and anterior.is_valido_para_cache:
                return ResultadoVerificacaoEPersistenciaPar(
                    chave_par=chave_par, medicamento_a=medicamento_a, medicamento_b=medicamento_b,
                    status_final_par=anterior.status, severidade_final=anterior.severidade,
                    motivo_inconclusivo=anterior.motivo_inconclusivo,
                    persistido_em_verificacoes_pares=False, valido_para_reuso_cache_nivel_3=True,
                    total_candidatas_avaliadas=len(candidatas), total_candidatas_aprovadas=0,
                    total_candidatas_rejeitadas=len(candidatas),
                    detalhes_erro_tecnico="Falha de revalidação; resultado anterior válido preservado."
                )
            reg_erro = VerificacaoParRegistro(
                chave_par=chave_par,
                medicamento_a_norm=min(med_a_norm, med_b_norm),
                medicamento_b_norm=max(med_a_norm, med_b_norm),
                status=StatusVerificacaoPar.ERRO_TECNICO,
                severidade=SeveridadeInteracao.DESCONHECIDA,
                efeito_clinico=None,
                motivo_inconclusivo=None,
                evidencias=[],
                versao_regras_nli=self.verificador_nli.versao_modelo
            )
            self.caches.salvar_verificacao_par(reg_erro)
            return ResultadoVerificacaoEPersistenciaPar(
                chave_par=chave_par,
                medicamento_a=medicamento_a,
                medicamento_b=medicamento_b,
                status_final_par=StatusVerificacaoPar.ERRO_TECNICO,
                severidade_final=SeveridadeInteracao.DESCONHECIDA,
                persistido_em_verificacoes_pares=True,
                valido_para_reuso_cache_nivel_3=reg_erro.is_valido_para_cache,
                total_candidatas_avaliadas=len(candidatas),
                total_candidatas_aprovadas=0,
                total_candidatas_rejeitadas=len(candidatas),
                detalhes_erro_tecnico="Falha técnica no extrator ou verificador NLI; registro marcado como ERRO_TECNICO (inválido para cache)."
            )

        itens_auditados: List[ItemCandidataAuditada] = []
        evidencias_aprovadas: List[EvidenciaInteracao] = []
        candidatas_aprovadas: List[RelacaoExtraidaCandidata] = []

        from src.integracao.progresso_consulta import informar_subetapa
        for numero, cand in enumerate(candidatas, 1):
            informar_subetapa(f"verificando evidência {numero}/{len(candidatas)} nas fontes")
            # 1. Persistir inicialmente como CANDIDATA em interacoes_documentadas
            self._salvar_candidata_em_interacoes_documentadas(cand, "CANDIDATA")

            span_info = spans_recuperados_por_id.get(cand.span_origem_id, {})
            premissa = (
                span_info.get("texto_contexto_expandido")
                or span_info.get("texto_span_filho")
                or span_info.get("texto")
                or ""
            )
            id_bula = span_info.get("id_bula", "desconhecido")
            nome_arq = span_info.get("nome_arquivo", "desconhecido.txt")
            offsets = [
                int(span_info.get("offset_expandido_inicio", span_info.get("offset_inicio", 0))),
                int(span_info.get("offset_expandido_fim", span_info.get("offset_fim", 0)))
            ]

            # 2. Validar coerência, fontes, cobertura, restrição contextual e direção (t61)
            val_coerencia = ValidadorCoerenciaFontesDirecao.validar_relacao_candidata(
                candidata=cand,
                spans_recuperados_por_id=spans_recuperados_por_id,
                par_medicamentos_esperado=[medicamento_a, medicamento_b]
            )

            cand_efetiva = cand
            foi_corrigida = False
            desc_correcao = None

            if not val_coerencia.aprovado and val_coerencia.elegivel_para_correcao_limitada:
                cand_efetiva, desc_correcao = self.aplicar_correcao_limitada_com_evidencia(
                    candidata=cand,
                    validacao_inicial=val_coerencia,
                    premissa_texto=premissa
                )
                val_coerencia = ValidadorCoerenciaFontesDirecao.validar_relacao_candidata(
                    candidata=cand_efetiva,
                    spans_recuperados_por_id=spans_recuperados_por_id,
                    par_medicamentos_esperado=[medicamento_a, medicamento_b]
                )
                foi_corrigida = val_coerencia.aprovado

            # 3. Executar auditoria NLI sobre a afirmação candidata e a premissa (t60)
            try:
                informar_subetapa(f"verificando sustentação da evidência {numero}/{len(candidatas)}")
                res_nli = self.verificador_nli.verificar_candidata(
                    candidata=cand_efetiva, premissa_texto=premissa,
                    id_bula=id_bula, nome_arquivo=nome_arq, offsets_fonte=offsets
                )
            except Exception:
                # Erro do modelo nunca se torna conclusão reutilizável.
                return self.verificar_e_persistir_par(
                    medicamento_a, medicamento_b, candidatas, spans_recuperados_por_id,
                    simular_falha_tecnica=True
                )

            aprovada_final = (
                val_coerencia.aprovado
                and res_nli.verificacao.classificacao == ClassificacaoNLI.SUSTENTADA
                and self._fonte_autentica(span_info, cand_efetiva.mencao_literal)
            )

            if aprovada_final:
                status_cand_final = (
                    "CORRIGIDA_LIMITADA_APROVADA" if foi_corrigida else "VERIFICADA_APROVADA"
                )
                cand_efetiva.status_validacao = status_cand_final
                candidatas_aprovadas.append(cand_efetiva)
                evidencias_aprovadas.append(EvidenciaInteracao(
                    id_evidencia="evid_" + hashlib.sha256(
                        f"{chave_par}|{cand_efetiva.span_origem_id}|{cand_efetiva.mencao_literal}".encode("utf-8")
                    ).hexdigest(),
                    id_bula=id_bula,
                    nome_arquivo=nome_arq,
                    trecho_citado=cand_efetiva.mencao_literal,
                    sha256_fonte=hashlib.sha256((self.diretorio_txt / nome_arq).read_bytes()).hexdigest(),
                    nli_resultado=ClassificacaoNLI.SUSTENTADA,
                    score_confianca=res_nli.verificacao.score_confianca
                ))
            else:
                status_cand_final = "REJEITADA_AUDITORIA"
                cand_efetiva.status_validacao = status_cand_final

            # Atualizar status na tabela de candidatas (interacoes_documentadas)
            self._salvar_candidata_em_interacoes_documentadas(cand_efetiva, status_cand_final)

            itens_auditados.append(ItemCandidataAuditada(
                id_candidato=cand.id_candidato,
                status_validacao_inicial="CANDIDATA",
                status_validacao_final=status_cand_final,
                correcao_limitada_aplicada=foi_corrigida,
                descricao_correcao_limitada=desc_correcao,
                candidata_final=cand_efetiva,
                auditoria_nli=res_nli,
                auditoria_coerencia=val_coerencia
            ))

        # 4. Consolidar status do par e persistir em verificacoes_pares (Cache Nível 3)
        from src.verificacao.natureza_relato import natureza_relato
        positivas = [c for c in candidatas_aprovadas if natureza_relato(c.efeito_clinico) == 'interacao']
        limitadas = [c for c in candidatas_aprovadas if natureza_relato(c.efeito_clinico) == 'relato_limitado']
        selecionadas = positivas or limitadas
        if candidatas_aprovadas and not selecionadas:
            candidatas_aprovadas, evidencias_aprovadas = [], []
        elif selecionadas:
            evidencias_aprovadas = [ev for c, ev in zip(candidatas_aprovadas, evidencias_aprovadas) if c in selecionadas]
            candidatas_aprovadas = selecionadas
        if candidatas_aprovadas and evidencias_aprovadas:
            ordem = {"NAO_APLICAVEL": 0, "DESCONHECIDA": 1, "LEVE": 2, "MODERADA": 3, "GRAVE": 4}
            severidade_max = max((c.severidade_preliminar for c in candidatas_aprovadas), key=lambda s: ordem.get(s.value, 0))
            efeitos = {}
            for c in candidatas_aprovadas:
                efeitos.setdefault(normalizar_nome_medicamento(c.efeito_clinico), c.efeito_clinico)
            efeito_consolidado = "; ".join(efeitos.values())
            registro_par = VerificacaoParRegistro(
                chave_par=chave_par,
                medicamento_a_norm=min(med_a_norm, med_b_norm),
                medicamento_b_norm=max(med_a_norm, med_b_norm),
                status=StatusVerificacaoPar.INTERACAO_CONFIRMADA if positivas else StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA,
                severidade=severidade_max if positivas else SeveridadeInteracao.NAO_APLICAVEL,
                efeito_clinico=efeito_consolidado,
                motivo_inconclusivo=None,
                evidencias=evidencias_aprovadas,
                versao_regras_nli=self.verificador_nli.versao_modelo
            )
        else:
            registro_par = VerificacaoParRegistro(
                chave_par=chave_par,
                medicamento_a_norm=min(med_a_norm, med_b_norm),
                medicamento_b_norm=max(med_a_norm, med_b_norm),
                status=StatusVerificacaoPar.INCONCLUSIVO,
                severidade=SeveridadeInteracao.NAO_APLICAVEL,
                efeito_clinico=None,
                motivo_inconclusivo=MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL,
                evidencias=[],
                versao_regras_nli=self.verificador_nli.versao_modelo
            )

        self.caches.salvar_verificacao_par(registro_par)

        return ResultadoVerificacaoEPersistenciaPar(
            chave_par=chave_par,
            medicamento_a=medicamento_a,
            medicamento_b=medicamento_b,
            status_final_par=registro_par.status,
            severidade_final=registro_par.severidade,
            motivo_inconclusivo=registro_par.motivo_inconclusivo,
            persistido_em_verificacoes_pares=True,
            valido_para_reuso_cache_nivel_3=registro_par.is_valido_para_cache,
            total_candidatas_avaliadas=len(candidatas),
            total_candidatas_aprovadas=len(candidatas_aprovadas),
            total_candidatas_rejeitadas=len(candidatas) - len(candidatas_aprovadas),
            itens_auditados=itens_auditados
        )


def executar_homologacao_verificacao_e_persistencia(
    caminho_relatorio: Optional[Path] = RELATORIO_PADRAO_ETAPA_08
) -> Dict[str, Any]:
    """
    Executa a homologação completa das tarefas t60, t61 e t62 e grava o artefato JSON.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        banco = BancoSQLite(str(Path(tmp_dir) / "homologacao_etapa08.db"))
        caches = GerenciadorCaches(banco)
        pipeline_verif = PipelineVerificacaoFactualPersistencia(banco=banco, caches=caches)
        servico = ServicoEspecialistaCompartilhado(banco=banco, caches=caches)
        orquestrador = OrquestradorFluxosCachePreparoAnalise(servico=servico)

        # 1. Benchmark NLI em português nas 3 classes (t60)
        benchmark_nli = pipeline_verif.verificador_nli.avaliar_adequacao_portugues()

        # 2. Primeira execução para Etoricoxibe + Carbonato de Lítio: extrai candidatas -> verifica NLI/coerência -> persiste
        res_fluxo_1 = orquestrador.executar_fluxo_par("Etoricoxibe", "Carbonato de Lítio")
        dados_rag = servico.recuperador_rag.recuperar_para_lista_medicamentos(
            ["Etoricoxibe", "Carbonato de Lítio"],
            expandir_contexto_pai=True
        ).model_dump(mode="json")
        spans_map = {
            ev["span_id"]: ev
            for ev in dados_rag.get("evidencias_filtradas_lista_atual", [])
        }

        auditoria_par_real = pipeline_verif.verificar_e_persistir_par(
            medicamento_a="Etoricoxibe",
            medicamento_b="Carbonato de Lítio",
            candidatas=res_fluxo_1.resposta_especialista.relacoes_candidatas,
            spans_recuperados_por_id=spans_map
        )

        # 3. Repetição da consulta para o mesmo par -> atendida diretamente pelo banco (Cache Nível 3)
        res_fluxo_2_repetido = orquestrador.executar_fluxo_par("Carbonato de Lítio", "Etoricoxibe")

        # 4. Demonstração de correção limitada (direção invertida + restrição contextual) e rejeição de candidata inválida
        base_reparo = auditoria_par_real.itens_auditados[0].candidata_final
        span_id_real = base_reparo.span_origem_id
        span_exemplo = dict(spans_map[span_id_real])
        spans_map_reparo = {span_id_real: span_exemplo}

        cand_invertida_e_sem_restricao = base_reparo.model_copy(update={
            "id_candidato": "cand_reparo_01",
            "medicamento_principal": base_reparo.medicamento_interagente,
            "medicamento_interagente": base_reparo.medicamento_principal,
            "status_validacao": "CANDIDATA"
        })
        cand_invalida_alucinada = RelacaoExtraidaCandidata(
            id_candidato="cand_invalida_02",
            medicamento_principal="etoricoxibe",
            medicamento_interagente="carbonato de litio",
            mencao_literal="Trecho completamente inventado que não existe na bula original.",
            efeito_clinico="Reduz os níveis plasmáticos de lítio a zero.",
            severidade_preliminar=SeveridadeInteracao.GRAVE,
            span_origem_id="span_inexistente_999"
        )

        auditoria_mista = pipeline_verif.verificar_e_persistir_par(
            medicamento_a="Etoricoxibe",
            medicamento_b="Carbonato de Lítio",
            candidatas=[cand_invertida_e_sem_restricao, cand_invalida_alucinada],
            spans_recuperados_por_id=spans_map_reparo
        )

        relatorio = {
            "etapa": "Etapa 08 - Verificar fatos antes de persistir interações (t60, t61, t62)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "t60_benchmark_nli_portugues": benchmark_nli,
            "t61_t62_auditoria_par_real_e_reuso_banco": {
                "primeira_consulta_rota": res_fluxo_1.rota_acionada.value,
                "auditoria_antes_da_persistencia": auditoria_par_real.model_dump(mode="json"),
                "segunda_consulta_apos_persistencia": {
                    "rota_acionada": res_fluxo_2_repetido.rota_acionada.value,
                    "cache_nivel_3_hit": res_fluxo_2_repetido.cache_nivel_3_hit,
                    "origem_resolucao": res_fluxo_2_repetido.resposta_especialista.origem_resolucao,
                    "status_retornado": res_fluxo_2_repetido.resposta_especialista.status_cobertura_par.value
                }
            },
            "t61_t62_demonstracao_correcao_limitada_e_rejeicao": auditoria_mista.model_dump(mode="json")
        }

        if caminho_relatorio is not None:
            caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
            caminho_relatorio.write_text(
                json.dumps(relatorio, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )

        return relatorio


if __name__ == "__main__":
    rel = executar_homologacao_verificacao_e_persistencia()
    b = rel["t60_benchmark_nli_portugues"]
    r = rel["t61_t62_auditoria_par_real_e_reuso_banco"]
    m = rel["t61_t62_demonstracao_correcao_limitada_e_rejeicao"]
    print(f"t60 Benchmark NLI PT-BR: {b['acertos']}/{b['total_casos_avaliados']} (acurácia={b['acuracia_portugues']*100:.1f}%)")
    print(
        f"t62 Par Real: 1ª consulta={r['primeira_consulta_rota']} -> auditado={r['auditoria_antes_da_persistencia']['status_final_par']} "
        f"-> 2ª consulta={r['segunda_consulta_apos_persistencia']['rota_acionada']} (cache_hit={r['segunda_consulta_apos_persistencia']['cache_nivel_3_hit']})"
    )
    print(
        f"t61/t62 Misto (Reparo + Rejeição): avaliadas={m['total_candidatas_avaliadas']}, "
        f"aprovadas={m['total_candidatas_aprovadas']}, rejeitadas={m['total_candidatas_rejeitadas']}"
    )
