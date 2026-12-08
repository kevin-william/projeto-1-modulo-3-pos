"""
Suíte de Testes Automatizados da Etapa 05: Validar Índice Derivado e Recuperação Contextual.
Cobre as Tarefas t47, t52 e t54 do plano de projeto (`plano-projeto.html` e `projeto.txt`).
"""

import json
from pathlib import Path
import numpy as np
import pytest

from src.contracts.enums import StatusVerificacaoPar, MotivoInconclusivo
from src.preparo.indice_derivado_piloto import (
    IndiceDerivadoPiloto,
    GeradorEmbeddingsBula,
    StatusCoberturaFonte,
    DIRETORIO_INDICE_DERIVADO_PADRAO
)
from src.analise.diagnostico_recuperacao import (
    DiagnosticadorRecuperacaoRAG,
    TransformadorConsultaRAG,
    TecnicaTransformacaoConsulta,
    CAMINHO_RELATORIO_DIAGNOSTICO_PADRAO
)
from src.analise.recuperador_contextual import (
    RecuperadorEvidenciasContextuais,
    ModalidadeRecuperacao,
    AVISO_EPISTEMICO_PADRAO
)


def indice_historico_40():
    """Este módulo verifica o conjunto histórico; não depender do índice pessoal ativo."""
    from src.config import RAIZ_PROJETO
    return IndiceDerivadoPiloto(diretorio_indice=RAIZ_PROJETO / "data/indices_derivados/piloto_jev_v1")


# ==============================================================================
# TESTES DA TAREFA t47: Índice derivado do piloto após a triagem Jev
# ==============================================================================

def test_t47_gerador_embeddings_1024d_normalizado():
    """Garante que os vetores gerados possuem 1024 dimensões float32 e norma L2 unitária."""
    texto = "6. INTERAÇÕES MEDICAMENTOSAS: A administração concomitante de etoricoxibe e varfarina aumenta o INR."
    v1 = GeradorEmbeddingsBula.gerar_vetor(texto)
    v2 = GeradorEmbeddingsBula.gerar_vetor(texto)

    assert v1.shape == (1024,)
    assert v1.dtype == np.float32
    assert np.allclose(v1, v2)
    norma = float(np.linalg.norm(v1))
    assert abs(norma - 1.0) < 1e-5


def test_t47_indice_derivado_manifesto_e_proveniencia():
    """
    Valida que o índice derivado do piloto:
    1. Contém todas as 40 fontes do piloto no manifesto de cobertura (nenhum documento desaparece).
    2. Registra explicitamente os documentos sem seleção Jev (`SEM_SELECAO_JEV`) com caminho de leitura ampliada.
    3. Vincula cada span filho ao seu `bloco_pai`, offsets reversíveis e versões.
    4. Preserva intactos os 4 pares FAISS/JSON legados das 700 fontes.
    """
    indice = indice_historico_40()
    manifesto = indice.manifesto

    assert manifesto.total_fontes_piloto == 40
    assert manifesto.fontes_com_spans_indexados == 37
    assert manifesto.fontes_sem_selecao_jev == 3
    assert manifesto.total_chunks_indexados == len(indice.chunks)
    assert manifesto.chunks_subset_comum_700 + manifesto.chunks_subset_adicional_5260 == manifesto.total_chunks_indexados
    assert manifesto.indices_legados_preservados is True
    assert manifesto.taxa_compressao_global >= 0.70

    # Verificar que documentos sem seleção Jev NÃO desapareceram e têm caminho explícito de revisão/consulta ampliada
    sem_selecao = [
        f for f in manifesto.fontes
        if f.status_cobertura == StatusCoberturaFonte.SEM_SELECAO_JEV
    ]
    assert len(sem_selecao) == 3
    arquivos_sem_selecao = {f.nome_arquivo for f in sem_selecao}
    assert "100330126_MAXIDRATE_paciente.txt" in arquivos_sem_selecao
    assert "100330131_MUVINLAX_paciente.txt" in arquivos_sem_selecao
    assert "100330179_BROMIDRATO_DE_GALANTAMINA_paciente.txt" in arquivos_sem_selecao

    for reg in sem_selecao:
        assert reg.total_spans_indexados == 0
        assert "LEITURA_AMPLIADA_FONTE:" in reg.caminho_revisao_ou_consulta_ampliada
        assert reg.bula_irma_disponivel is not None
        assert reg.bula_irma_disponivel.endswith("_profissional.txt")

    # Verificar proveniência e vínculo pai-filho nos chunks indexados
    for chunk in indice.chunks[:50]:
        assert chunk.bloco_pai is not None and len(chunk.bloco_pai) > 0
        assert len(chunk.texto_bloco_pai) >= len(chunk.texto)
        assert chunk.offset_pai_inicio <= chunk.offset_inicio
        assert chunk.offset_pai_fim >= chunk.offset_fim
        assert len(chunk.sha256_fonte) == 64
        assert chunk.versao_segmentacao == "2.0.0"
        assert chunk.versao_politica_jev == "1.14.0"


# ==============================================================================
# TESTES DA TAREFA t52: Diagnóstico de falha real de recuperação e correção
# ==============================================================================

def test_t52_diagnostico_falha_real_antes_e_depois(tmp_path):
    """
    Comprova o diagnóstico de falha real de recuperação sobre fontes conhecidas antes da
    transformação de consulta e a correção após a transformação (Reescrita, Multi-Query e HyDE).
    """
    diag = DiagnosticadorRecuperacaoRAG(indice_derivado=indice_historico_40())
    relatorio = diag.executar_diagnostico_completo(caminho_saida=tmp_path / "diagnostico.json")

    assert CAMINHO_RELATORIO_DIAGNOSTICO_PADRAO.exists()
    assert relatorio.metricas_antes_transformacao["recall_at_1"] == 0.0
    assert relatorio.metricas_depois_transformacao["EXPANSAO_MULTI_QUERY"]["recall_at_1"] == 1.0
    assert relatorio.metricas_depois_transformacao["EXPANSAO_MULTI_QUERY"]["mrr"] == 1.0
    assert relatorio.metricas_depois_transformacao["REESCRITA_FARMACOLOGICA"]["recall_at_1"] == 1.0
    assert relatorio.metricas_depois_transformacao["HYDE_DOCUMENTO_HIPOTETICO"]["recall_at_3"] == 1.0

    # Validar cada caso diagnosticado individualmente
    for caso in relatorio.casos_diagnosticados:
        assert caso.encontrado_top1_antes is False
        assert caso.encontrado_top1_depois is True
        assert caso.rank_depois == 1
        assert len(caso.candidatos_retornados_antes) > 0
        assert len(caso.candidatos_retornados_depois) > 0
        assert caso.candidatos_retornados_depois[0].contem_evidencia_alvo is True


def test_t52_separacao_efeitos_conjunto_comum_700_fontes():
    """
    Garante que o relatório t52 separa rigorosamente os efeitos de filtro Jev, chunking
    e mudança de corpus no conjunto comum de 700 fontes, sem atribuir ao Jev diferenças
    causadas pelas 5.260 fontes adicionais.
    """
    diag = DiagnosticadorRecuperacaoRAG(indice_derivado=indice_historico_40())
    sep = diag.avaliar_separacao_efeitos_700_fontes()

    efeito_jev = sep["1_efeito_filtro_jev_no_subset_comum_700"]
    assert efeito_jev["total_bulas_subset_comum_700"] == 20
    assert efeito_jev["spans_indexados_apos_jev"] == 187
    assert efeito_jev["blocos_estruturais_antes_jev"] > efeito_jev["spans_indexados_apos_jev"]
    assert efeito_jev["taxa_compressao_subset_comum_700"] >= 0.75

    efeito_chunking = sep["2_efeito_chunking_nos_4_indices_faiss_legados_700"]
    estrategias = efeito_chunking["estrategias_faiss_legado"]
    for est in ("paragrafo", "fixo", "pequeno", "grande"):
        assert est in estrategias
        assert estrategias[est]["total_chunks_corpus_700"] > 0
        assert estrategias[est]["chunks_bula_etoricoxibe_profissional"] > 0

    efeito_corpus = sep["3_efeito_expansao_corpus_700_vs_5260"]
    assert efeito_corpus["bulas_piloto_no_subset_comum_700"] == 20
    assert efeito_corpus["bulas_piloto_no_subset_adicional_5260"] == 20
    assert efeito_corpus["chunks_derivados_no_subset_comum_700"] == 187
    assert efeito_corpus["chunks_derivados_no_subset_adicional_5260"] == 232


# ==============================================================================
# TESTES DA TAREFA t54: Recuperar evidência com contexto, filtro e cobertura
# ==============================================================================

def test_t54_recuperacao_com_expansao_pai_e_filtragem_lista_atual():
    """
    Valida que o recuperador contextual:
    1. Recupera spans filhos e expande pelo contexto pai (`EXPANSAO_CONTEXTO_PAI`).
    2. Filtra apenas pares da lista atual do usuário (`['etoricoxibe', 'carbonato de lítio']`).
    3. Isola menções a medicamentos de terceiros fora da lista (`mencoes_terceiros_filtradas`).
    """
    recuperador = RecuperadorEvidenciasContextuais(indice_derivado=indice_historico_40())
    resultado = recuperador.recuperar_para_lista_medicamentos(
        lista_medicamentos=["Etoricoxibe", "Carbonato de Lítio"],
        expandir_contexto_pai=True
    )

    assert len(resultado.pares_avaliados) == 1
    par = resultado.pares_avaliados[0]
    assert par.chave_par == "carbonato de litio__e__etoricoxibe"
    assert par.status_preliminar_cobertura == StatusVerificacaoPar.INTERACAO_CONFIRMADA
    assert ModalidadeRecuperacao.EXPANSAO_CONTEXTO_PAI in par.modalidades_acionadas
    assert len(par.evidencias_recuperadas) >= 1
    assert resultado.evidencias_descartadas_fora_da_lista > 0

    # Verificar que o contexto expandido pai é maior que o span filho e isola fármacos de terceiros
    ev = par.evidencias_recuperadas[0]
    assert len(ev.texto_contexto_expandido) > len(ev.texto_filho)
    assert "litio" in GeradorEmbeddingsBula._normalizar_texto(ev.texto_contexto_expandido)
    assert len(ev.mencoes_terceiros_filtradas) > 0
    assert "carbonato de litio" not in ev.mencoes_terceiros_filtradas
    assert "etoricoxibe" not in ev.mencoes_terceiros_filtradas


def test_t54_leitura_ampliada_para_documento_sem_selecao_jev():
    """
    Valida que quando o usuário consulta um medicamento cujo documento consta no manifesto
    como `SEM_SELECAO_JEV` (ex: `MAXIDRATE` / `100330126_MAXIDRATE_paciente.txt`), o serviço
    aciona automaticamente a leitura ampliada da fonte e bula irmã (`LEITURA_AMPLIADA_FONTE`).
    """
    recuperador = RecuperadorEvidenciasContextuais(indice_derivado=indice_historico_40())
    resultado = recuperador.recuperar_para_lista_medicamentos(
        lista_medicamentos=["Maxidrate", "Desloratadina"]
    )

    assert "100330126_MAXIDRATE_paciente.txt" in resultado.fontes_sem_selecao_jev_acionadas
    par = resultado.pares_avaliados[0]
    assert ModalidadeRecuperacao.LEITURA_AMPLIADA_FONTE in par.modalidades_acionadas
    # Como Maxidrate e Desloratadina não possuem interação cruzada documentada, deve ser INCONCLUSIVO
    # (nunca provando ausência de interação a partir da ausência de menção)
    assert par.status_preliminar_cobertura == StatusVerificacaoPar.INCONCLUSIVO
    assert par.motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
    assert par.aviso_epistemico == AVISO_EPISTEMICO_PADRAO


def test_t54_tratamento_cobertura_insuficiente_e_regra_epistemica():
    """
    Garante que:
    1. Medicamento sem documento no corpus retorna `INCONCLUSIVO` (`DOCUMENTO_NAO_ENCONTRADO`).
    2. Par com bulas presentes mas sem menção cruzada retorna `INCONCLUSIVO` (`FALTA_DE_EVIDENCIA_DOCUMENTAL`).
    3. Nenhuma ausência de trecho recuperado é tratada como prova de ausência de interação.
    """
    recuperador = RecuperadorEvidenciasContextuais(indice_derivado=indice_historico_40())

    # Caso A: Medicamento inexistente na base
    res_inexistente = recuperador.recuperar_para_lista_medicamentos(
        lista_medicamentos=["MedicamentoFicticioXYZ", "MedicamentoFicticioABC"],
        permitir_fallback_faiss_legado=False
    )
    par_inex = res_inexistente.pares_avaliados[0]
    assert par_inex.status_preliminar_cobertura == StatusVerificacaoPar.INCONCLUSIVO
    assert par_inex.motivo_inconclusivo == MotivoInconclusivo.DOCUMENTO_NAO_ENCONTRADO
    assert len(par_inex.limitacoes_cobertura) >= 1
    assert "Nenhuma ausência de trecho recuperado comprova ausência" in par_inex.aviso_epistemico

    # Caso B: Medicamentos presentes no piloto mas sem interação documentada entre si (Mupirocina tópica + Desloratadina)
    res_sem_interacao = recuperador.recuperar_para_lista_medicamentos(
        lista_medicamentos=["Mupirocina", "Desloratadina"]
    )
    par_sem = res_sem_interacao.pares_avaliados[0]
    assert par_sem.status_preliminar_cobertura == StatusVerificacaoPar.INCONCLUSIVO
    assert par_sem.motivo_inconclusivo == MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
    assert len(par_sem.fontes_consultadas) >= 2
    assert "Ausência de trecho não comprova ausência de interação" in " ".join(par_sem.limitacoes_cobertura)
