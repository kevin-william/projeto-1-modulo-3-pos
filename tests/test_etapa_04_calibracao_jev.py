"""
Testes automatizados da Etapa 04: Calibrar preparo Jev e homologar fronteiras.
Cobre as tarefas t55, t80, t56 e t57.
"""

from pathlib import Path
import pytest

from src.contracts.enums import (
    StatusPreparo,
    DecisaoJevClasse,
    TipoBula
)
from src.contracts.pipeline2a_preparo import SpanDocumental
from src.preparo.piloto_rotulagem import GeradorPilotoRotulagem, PilotoDataset, TXT_DIR_PADRAO
from src.analise.casos_avaliacao_e2e import construir_casos_avaliacao_20, CasoAvaliacaoE2E
from src.preparo.pipeline_preparo_jev import PipelinePreparoJev, ConfiguracaoPreparoJev, ResultadoPreparoBula
from src.preparo.homologador_preparo import HomologadorPreparoJev, RelatorioHomologacaoPreparo
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches


# ------------------------------------------------------------------------------
# Testes da Tarefa t55 (Piloto de 40 Bulas, Amostragem e Split sem Vazamento)
# ------------------------------------------------------------------------------

def test_piloto_amostragem_estratificada_e_split():
    """Valida se o gerador do piloto seleciona 40 bulas balanceadas sem vazamento."""
    gerador = GeradorPilotoRotulagem()
    if not TXT_DIR_PADRAO.exists():
        pytest.skip("Diretório de bulas TXT não acessível neste ambiente.")

    dataset = gerador.gerar_dataset_piloto()
    assert dataset.total_bulas == 40
    assert dataset.total_desenvolvimento == 24
    assert dataset.total_teste_reservado == 16

    # Validar proporção paciente / profissional
    pacientes = [b for b in dataset.bulas if b.tipo_bula == TipoBula.PACIENTE]
    profissionais = [b for b in dataset.bulas if b.tipo_bula == TipoBula.PROFISSIONAL]
    assert len(pacientes) == 20
    assert len(profissionais) == 20

    # Validar presença no FAISS legado
    no_faiss = [b for b in dataset.bulas if b.presente_no_faiss_legado]
    fora_faiss = [b for b in dataset.bulas if not b.presente_no_faiss_legado]
    assert len(no_faiss) == 20
    assert len(fora_faiss) == 20

    # Validar ausência de vazamento de princípios ativos entre dev e teste reservado
    set_dev = set(dataset.principios_ativos_dev)
    set_teste = set(dataset.principios_ativos_teste)
    intersecao = set_dev.intersection(set_teste)
    assert len(intersecao) == 0, f"Vazamento detectado entre splits: {intersecao}"


def test_piloto_rotulagem_ground_truth():
    """Valida se o dataset piloto possui evidências de ground truth anotadas com offsets."""
    gerador = GeradorPilotoRotulagem()
    if not TXT_DIR_PADRAO.exists():
        pytest.skip("Diretório de bulas TXT não acessível.")

    dataset = gerador.gerar_dataset_piloto()
    total_evidencias = sum(len(b.evidencias_esperadas) for b in dataset.bulas)
    assert total_evidencias > 50

    # Validar integridade das evidências
    for b in dataset.bulas:
        for evid in b.evidencias_esperadas:
            assert evid.id_evidencia.startswith("evid_")
            assert evid.offset_inicio < evid.offset_fim
            assert len(evid.texto) > 10
            assert evid.termo_chave in evid.texto.lower()


# ------------------------------------------------------------------------------
# Testes da Tarefa t80 (Matriz de Avaliação Ponta a Ponta com 20 Casos Canônicos)
# ------------------------------------------------------------------------------

def test_20_casos_avaliacao_e2e_cobertura():
    """Valida a matriz canônica de 20 casos cobrindo todas as dimensões do integrador."""
    casos = construir_casos_avaliacao_20()
    assert len(casos) == 20

    categorias = set(c.categoria for c in casos)
    categorias_esperadas = {
        "cadastro",
        "triagem_fronteiras",
        "recuperacao_rag",
        "nli_extracao",
        "caches_concorrencia",
        "falhas_inconclusivo"
    }
    assert categorias == categorias_esperadas

    # Validar distribuição dos casos
    cad = [c for c in casos if c.categoria == "cadastro"]
    tri = [c for c in casos if c.categoria == "triagem_fronteiras"]
    rag = [c for c in casos if c.categoria == "recuperacao_rag"]
    nli = [c for c in casos if c.categoria == "nli_extracao"]
    cac = [c for c in casos if c.categoria == "caches_concorrencia"]
    fal = [c for c in casos if c.categoria == "falhas_inconclusivo"]

    assert len(cad) == 4
    assert len(tri) == 4
    assert len(rag) == 4
    assert len(nli) == 3
    assert len(cac) == 3
    assert len(fal) == 2

    # Casos de cache de análise válida não devem disparar novas inferências
    for c in cac:
        assert c.deve_usar_cache is True
        assert c.deve_chamar_llm is False


# ------------------------------------------------------------------------------
# Testes da Tarefa t56 (Pipeline 2A: Jev, Refinamento e Expansão Bilateral)
# ------------------------------------------------------------------------------

def test_pipeline_preparo_jev_fluxo_completo():
    """Valida a execução do preparo com Jev em texto simulado, refinamento e compressão."""
    texto_simulado = (
        "IDENTIFICAÇÃO DO MEDICAMENTO\nEtoricoxibe 60mg\n\n"
        "1. PARA QUE ESTE MEDICAMENTO É INDICADO?\nIndicado para alívio de dor e inflamação osteoarticular.\n\n"
        "5. ONDE, COMO E POR QUANTO TEMPO POSSO GUARDAR ESTE MEDICAMENTO?\nConservar em temperatura ambiente de 15 a 30°C.\n\n"
        "6. INTERAÇÕES MEDICAMENTOSAS\n"
        "Varfarina: A administração concomitante de etoricoxibe com varfarina resulta em aumento do INR.\n\n"
        "Ácido acetilsalicílico: O uso concomitante aumenta o risco de úlcera gastrintestinal.\n\n"
        "DIZERES LEGAIS\nRegistro MS 1.0029.0226. Farmacêutico Responsável: Dr. Silva."
    )
    banco = BancoSQLite(":memory:")
    caches = GerenciadorCaches(banco)
    pipeline = PipelinePreparoJev(caches=caches)

    resultado = pipeline.executar_preparo(
        caminho_arquivo=Path("100290226_etoricoxibe_paciente.txt"),
        conteudo_original=texto_simulado
    )

    assert resultado.status == StatusPreparo.CONCLUIDO_VALIDO
    assert resultado.total_spans_aprovados >= 1
    assert resultado.total_spans_descartados >= 1
    assert resultado.taxa_compressao_texto >= 0.40

    # O texto concatenado dos aprovados deve conter as interações e descartar os dizeres legais
    texto_aprovado = " ".join(s.texto for s in resultado.spans_finais)
    assert "Varfarina" in texto_aprovado
    assert "Ácido acetilsalicílico" in texto_aprovado
    assert "Farmacêutico Responsável" not in texto_aprovado


def test_expansao_bilateral_de_fronteiras_semanticas():
    """Valida a expansão bilateral anexando o parágrafo precedente em trechos dependentes."""
    texto_com_dependencia = (
        "6. INTERAÇÕES MEDICAMENTOSAS\n"
        "6.1 Inibidores potentes da CYP3A4 como cetoconazol e itraconazol requerem cautela clínica.\n\n"
        "6.2 Estes fármacos aumentam a concentração plasmática por redução do metabolismo hepático."
    )
    # Forçar max_tamanho_bloco_refinamento=80 para que 6.1 e 6.2 sejam divididos em sub-spans distintos
    # e 6.2 precise acionar a pergunta continuidade_fronteira para recuperar 6.1 à esquerda
    pipeline = PipelinePreparoJev(config=ConfiguracaoPreparoJev(max_tamanho_bloco_refinamento=80))
    res = pipeline.executar_preparo(
        caminho_arquivo=Path("100290226_etoricoxibe_profissional.txt"),
        conteudo_original=texto_com_dependencia
    )
    assert res.status == StatusPreparo.CONCLUIDO_VALIDO
    assert len(res.spans_finais) >= 1
    # Verifica que o span de 6.2 expandiu sua fronteira à esquerda incluindo CYP3A4 de 6.1
    span_6_2 = [s for s in res.spans_finais if "6.2" in s.texto][0]
    assert "CYP3A4" in span_6_2.texto
    assert span_6_2.contexto_esquerda is not None


# ------------------------------------------------------------------------------
# Testes da Tarefa t57 (Homologação, Benchmark Comparativo e Gate de Qualidade)
# ------------------------------------------------------------------------------

def test_benchmark_comparativo_homologacao_portao_liberado(tmp_path):
    """Executa o benchmark formal entre as 3 estratégias no teste reservado e valida o portão."""
    homologador = HomologadorPreparoJev()
    if not homologador.caminho_piloto.exists() or not TXT_DIR_PADRAO.exists():
        pytest.skip("Dataset piloto ou diretório TXT não acessível.")

    relatorio = homologador.executar_homologacao(apenas_teste_reservado=True, caminho_relatorio=tmp_path / "homologacao.json")

    # 1. Validar estrutura do relatório
    assert len(relatorio.estrategias_avaliadas) == 3
    e1, e2, e3 = relatorio.estrategias_avaliadas

    # 2. Validar que a Estratégia 1 (Baseline Regex) perdeu evidências
    assert e1.recall_evidencias < 0.90, "Estratégia 1 não deveria ter 100% de recall por ignorar seções de advertência"

    # 3. Validar que a Estratégia 3 (Hierarquia + Expansão) superou os gates homologados
    assert e3.recall_evidencias >= 0.90
    assert e3.taxa_compressao_texto >= 0.50
    assert e3.atende_gate_qualidade is True
    assert relatorio.portao_liberado is True
