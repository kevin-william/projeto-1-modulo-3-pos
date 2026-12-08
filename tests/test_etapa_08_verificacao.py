"""
Testes automatizados da Etapa 08: Verificar fatos antes de persistir interações (t60, t61, t62).
Valida:
- t60: Verificação NLI sobre afirmações candidatas e premissas documentais em PT-BR
  nas três classes (`SUSTENTADA`, `CONTRADITA`, `NEUTRA`), vínculo com fontes exatas
  (`id_bula`, `nome_arquivo`, `span_id`, `offsets`) e registro da limitação
  estrutural (não recupera automaticamente dados descartados antes do RAG).
- t61: Validador determinístico de coerência, fontes, escopo da consulta, preservação de
  restrições contextuais e direção da relação (`medicamento_principal -> medicamento_interagente`).
- t62: Separação entre candidatos (`interacoes_documentadas`) e fatos verificados (`verificacoes_pares`),
  reparo limitado determinístico com suporte documental, tratamento de falta de suporte como
  `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`), erro técnico como `ERRO_TECNICO`
  (`is_valido_para_cache = False`) e atendimento de consulta repetida diretamente pelo Cache Nível 3.
"""

from pathlib import Path

from src.contracts.enums import (
    ClassificacaoNLI,
    MotivoInconclusivo,
    SeveridadeInteracao,
    StatusVerificacaoPar
)
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.verificacao.verificador_nli import VerificadorFactualNLI
from src.verificacao.validador_coerencia_direcao import (
    MotivoInvalidezCoerencia,
    ValidadorCoerenciaFontesDirecao
)
from src.verificacao.pipeline_verificacao_persistencia import (
    PipelineVerificacaoFactualPersistencia,
    executar_homologacao_verificacao_e_persistencia
)


def test_t60_verificador_nli_tres_classes_vinculo_fontes_e_limitacao():
    """
    Valida t60:
    1. Classifica corretamente exemplos controlados nas 3 classes (`SUSTENTADA`, `CONTRADITA`, `NEUTRA`).
    2. Registra versão de modelo/prompt e vínculo exato com a fonte documental.
    3. Documenta explicitamente a limitação estrutural (não recupera dados descartados antes do RAG).
    """
    verificador = VerificadorFactualNLI()
    benchmark = verificador.avaliar_adequacao_portugues()

    assert benchmark["total_casos_avaliados"] == 5
    assert benchmark["acertos"] == 5
    assert benchmark["acuracia_portugues"] == 1.0
    assert "NÃO recupera automaticamente" in benchmark["limitacao_pre_rag"]
    assert benchmark["versao_modelo_nli"]
    assert benchmark["versao_prompt_nli"]

    classes_obtidas = {c["id_caso"]: c["classe_obtida"] for c in benchmark["casos"]}
    assert classes_obtidas["nli_ctrl_01_sustentada_direta"] == ClassificacaoNLI.SUSTENTADA.value
    assert classes_obtidas["nli_ctrl_02_sustentada_por_classe"] == ClassificacaoNLI.SUSTENTADA.value
    assert classes_obtidas["nli_ctrl_03_neutra_ausencia_relato"] == ClassificacaoNLI.NEUTRA.value
    assert classes_obtidas["nli_ctrl_04_neutra_terceiro_nao_mencionado"] == ClassificacaoNLI.NEUTRA.value

    for caso in benchmark["casos"]:
        assert caso["id_bula"]
        assert caso["nome_arquivo"]
        assert caso["span_id"]
        assert len(caso["offsets"]) == 2
        assert caso["offsets"][1] > caso["offsets"][0]


def test_t61_validador_coerencia_fontes_escopo_restricoes_e_direcao():
    """
    Valida t61:
    1. Detecta nomes não resolvidos/placeholders (`NOMES_NAO_RESOLVIDOS`).
    2. Detecta referências inexistentes ou desancoradas (`REFERENCIA_INEXISTENTE_OU_DESANCORADA`).
    3. Detecta conclusões fora da cobertura da consulta (`CONCLUSAO_FORA_DE_COBERTURA`).
    4. Detecta perda de restrições contextuais condicionais (`PERDA_DE_RESTRICAO_CONTEXTUAL`).
    5. Detecta inversão da direção documental (`INVERSAO_DIRECAO_EVIDENCIA`).
    """
    # 1. Caso íntegro (todos os 5 checks aprovados)
    cand_integra = RelacaoExtraidaCandidata(
        id_candidato="cand_ok_01",
        medicamento_principal="etoricoxibe",
        medicamento_interagente="carbonato de litio",
        mencao_literal="os AINEs não seletivos e os inibidores seletivos da COX-2 podem aumentar os níveis plasmáticos de lítio",
        efeito_clinico="Aumento dos níveis plasmáticos de lítio na coadministração.",
        severidade_preliminar=SeveridadeInteracao.MODERADA,
        span_origem_id="span_etoricoxibe_litio"
    )
    spans_ok = {
        "span_etoricoxibe_litio": {
            "span_id": "span_etoricoxibe_litio",
            "id_bula": "bula_etoricoxibe",
            "nome_arquivo": "bula_etoricoxibe.txt",
            "texto_contexto_expandido": (
                "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos da COX-2 "
                "podem aumentar os níveis plasmáticos de lítio e reduzir a depuração renal."
            )
        }
    }
    res_integra = ValidadorCoerenciaFontesDirecao.validar_relacao_candidata(
        candidata=cand_integra,
        spans_recuperados_por_id=spans_ok,
        par_medicamentos_esperado=["etoricoxibe", "carbonato de litio"]
    )
    assert res_integra.aprovado is True
    assert res_integra.nomes_resolvidos_validos is True
    assert res_integra.referencia_fonte_valida is True
    assert res_integra.dentro_da_cobertura_rag is True
    assert res_integra.restricao_contextual_preservada is True
    assert res_integra.direcao_evidencia_preservada is True

    # 2. Caso com direção invertida + perda de restrição condicional ("em altas doses") -> elegível para reparo
    cand_invertida_sem_restricao = RelacaoExtraidaCandidata(
        id_candidato="cand_inv_02",
        medicamento_principal="varfarina",  # Invertido: a bula é de paracetamol
        medicamento_interagente="paracetamol",
        mencao_literal="O uso prolongado de paracetamol em altas doses pode potencializar o efeito anticoagulante da varfarina.",
        efeito_clinico="Potencialização do efeito anticoagulante.",
        severidade_preliminar=SeveridadeInteracao.GRAVE,
        span_origem_id="span_paracetamol_varfarina"
    )
    spans_restr = {
        "span_paracetamol_varfarina": {
            "span_id": "span_paracetamol_varfarina",
            "id_bula": "bula_paracetamol",
            "nome_arquivo": "bula_paracetamol.txt",
            "texto_contexto_expandido": (
                "O uso prolongado de paracetamol em altas doses pode potencializar o efeito anticoagulante da varfarina."
            )
        }
    }
    res_inv = ValidadorCoerenciaFontesDirecao.validar_relacao_candidata(
        candidata=cand_invertida_sem_restricao,
        spans_recuperados_por_id=spans_restr,
        par_medicamentos_esperado=["paracetamol", "varfarina"]
    )
    assert res_inv.aprovado is False
    assert res_inv.direcao_evidencia_preservada is False
    assert res_inv.restricao_contextual_preservada is False
    assert MotivoInvalidezCoerencia.INVERSAO_DIRECAO_EVIDENCIA in res_inv.motivos_reprovacao
    assert MotivoInvalidezCoerencia.PERDA_DE_RESTRICAO_CONTEXTUAL in res_inv.motivos_reprovacao
    assert res_inv.elegivel_para_correcao_limitada is True

    # 3. Caso com nome não resolvido, referência inexistente e fora do escopo
    cand_invalida = RelacaoExtraidaCandidata(
        id_candidato="cand_bad_03",
        medicamento_principal="desconhecido",
        medicamento_interagente="litio",
        mencao_literal="Texto inventado sem ancoragem.",
        efeito_clinico="Toxicidade por lítio.",
        severidade_preliminar=SeveridadeInteracao.GRAVE,
        span_origem_id="span_inexistente"
    )
    res_invalida = ValidadorCoerenciaFontesDirecao.validar_relacao_candidata(
        candidata=cand_invalida,
        spans_recuperados_por_id={},
        par_medicamentos_esperado=["dipirona", "omeprazol"]
    )
    assert res_invalida.aprovado is False
    assert res_invalida.nomes_resolvidos_validos is False
    assert res_invalida.referencia_fonte_valida is False
    assert res_invalida.elegivel_para_correcao_limitada is False


def test_t62_pipeline_verificacao_separacao_reparo_inconclusivo_erro_e_reuso_cache(tmp_path: Path):
    """
    Valida t62:
    1. Separação explícita entre candidatos (`interacoes_documentadas`) e fatos verificados (`verificacoes_pares`).
    2. Correção limitada determinística aplicada quando há suporte documental literal.
    3. Falta de suporte documental resulta em `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`).
    4. Falha técnica resulta em `ERRO_TECNICO` (`is_valido_para_cache = False`).
    5. Par real verificado na 1ª consulta atende a 2ª consulta diretamente pelo banco (`ROTA_CACHE_ANALISE_VALIDO`).
    """
    caminho_bd = tmp_path / "test_etapa_08_verificacao.db"
    banco = BancoSQLite(str(caminho_bd))
    caches = GerenciadorCaches(banco)
    pipeline = PipelineVerificacaoFactualPersistencia(banco=banco, caches=caches)

    # 1. Falta de suporte documental (NLI NEUTRA) -> INCONCLUSIVO (FALTA_DE_EVIDENCIA_DOCUMENTAL)
    cand_neutra = RelacaoExtraidaCandidata(
        id_candidato="cand_neutra_01",
        medicamento_principal="dipirona",
        medicamento_interagente="sinvastatina",
        mencao_literal="A dipirona é um analgésico e antitérmico indicado para dor e febre.",
        efeito_clinico="Rabdomiólise fulminante por competição enzimática.",
        severidade_preliminar=SeveridadeInteracao.GRAVE,
        span_origem_id="span_dipirona_geral"
    )
    res_neutra = pipeline.verificar_e_persistir_par(
        medicamento_a="dipirona",
        medicamento_b="sinvastatina",
        candidatas=[cand_neutra],
        spans_recuperados_por_id={
            "span_dipirona_geral": {
                "span_id": "span_dipirona_geral",
                "id_bula": "bula_dipirona",
                "nome_arquivo": "bula_dipirona.txt",
                "texto_contexto_expandido": "A dipirona é um analgésico e antitérmico indicado para dor e febre."
            }
        }
    )
    assert res_neutra.status_final_par == StatusVerificacaoPar.INCONCLUSIVO
    assert res_neutra.motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
    assert res_neutra.total_candidatas_aprovadas == 0
    assert res_neutra.total_candidatas_rejeitadas == 1

    # Verifica no SQLite que a candidata rejeitada ficou registrada em `interacoes_documentadas`
    # com status REJEITADA_AUDITORIA, separada de `verificacoes_pares`
    with banco.transacao() as conn:
        row_cand = conn.execute(
            "SELECT status_validacao FROM interacoes_documentadas WHERE id_relacao = ?",
            ("cand_neutra_01",)
        ).fetchone()
        assert row_cand is not None
        assert row_cand["status_validacao"] == "REJEITADA_AUDITORIA"

    verif_salva = caches.obter_verificacao_par("dipirona", "sinvastatina")
    assert verif_salva is not None
    assert verif_salva.status == StatusVerificacaoPar.INCONCLUSIVO
    assert verif_salva.motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL

    # 2. Falha técnica -> ERRO_TECNICO com is_valido_para_cache=False (não reaproveitado como conclusão)
    res_erro = pipeline.verificar_e_persistir_par(
        medicamento_a="amoxicilina",
        medicamento_b="ibuprofeno",
        candidatas=[],
        spans_recuperados_por_id={},
        simular_falha_tecnica=True
    )
    assert res_erro.status_final_par == StatusVerificacaoPar.ERRO_TECNICO
    assert res_erro.valido_para_reuso_cache_nivel_3 is False
    verif_erro = caches.obter_verificacao_par("amoxicilina", "ibuprofeno")
    assert verif_erro is not None
    assert verif_erro.status == StatusVerificacaoPar.ERRO_TECNICO
    assert verif_erro.is_valido_para_cache is False

    # 3. Homologação ponta a ponta: Par real verificado na 1ª consulta atende a 2ª pelo banco + reparo limitado
    relatorio = executar_homologacao_verificacao_e_persistencia(caminho_relatorio=None)
    fluxo = relatorio["t61_t62_auditoria_par_real_e_reuso_banco"]
    assert fluxo["primeira_consulta_rota"] == "ROTA_PREPARO_VALIDO_ANALISE_FALTANTE"
    assert fluxo["auditoria_antes_da_persistencia"]["status_final_par"] == StatusVerificacaoPar.INTERACAO_CONFIRMADA.value
    assert fluxo["segunda_consulta_apos_persistencia"]["rota_acionada"] == "ROTA_CACHE_ANALISE_VALIDO"
    assert fluxo["segunda_consulta_apos_persistencia"]["cache_nivel_3_hit"] is True

    misto = relatorio["t61_t62_demonstracao_correcao_limitada_e_rejeicao"]
    assert misto["total_candidatas_avaliadas"] == 2
    assert misto["total_candidatas_aprovadas"] == 1
    assert misto["total_candidatas_rejeitadas"] == 1
    assert misto["itens_auditados"][0]["correcao_limitada_aplicada"] is True
    assert misto["itens_auditados"][0]["status_validacao_final"] == "CORRIGIDA_LIMITADA_APROVADA"
    assert misto["itens_auditados"][1]["status_validacao_final"] == "REJEITADA_AUDITORIA"
