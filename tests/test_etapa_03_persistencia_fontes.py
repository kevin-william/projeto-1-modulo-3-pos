"""
Testes automatizados da Etapa 03: Preparar fontes, identidade e persistência.
Cobre as tarefas t45, t42, t46 e t50.
"""

from pathlib import Path
import numpy as np
import pytest

from src.contracts.enums import (
    StatusVerificacaoPar,
    MotivoInconclusivo,
    DecisaoJevClasse,
    StatusPreparo,
    ClassificacaoNLI,
    SeveridadeInteracao,
    TipoBula
)
from src.contracts.common import gerar_chave_par
from src.contracts.pipeline2a_preparo import ClassificacaoJevItem, PreparoBulaRegistro
from src.contracts.pipeline2b_analise import VerificacaoParRegistro, EvidenciaInteracao
from src.preparo.processador_texto import ProcessadorTextoBula
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.preparo.indices_faiss_legados import LeitorIndicesFaissLegados, DIRETORIO_INDICES_PADRAO


# ------------------------------------------------------------------------------
# Testes da Tarefa t45 (Processador de Texto, Identidade e Offsets)
# ------------------------------------------------------------------------------

def test_extrair_identidade_e_tipo_bula():
    caminho = Path("100290226_etoricoxibe_paciente.txt")
    meta = ProcessadorTextoBula.extrair_metadados_arquivo(caminho)
    assert meta.id_registro == "100290226"
    assert meta.nome_medicamento_inferido == "etoricoxibe"
    assert meta.tipo_bula == TipoBula.PACIENTE

    caminho_prof = Path("100431458_BEDOZE_profissional.txt")
    meta_prof = ProcessadorTextoBula.extrair_metadados_arquivo(caminho_prof)
    assert meta_prof.id_registro == "100431458"
    assert meta_prof.nome_medicamento_inferido == "BEDOZE"
    assert meta_prof.tipo_bula == TipoBula.PROFISSIONAL


def test_reversibilidade_de_offsets():
    texto_simulado = (
        "IDENTIFICAÇÃO DO MEDICAMENTO\nEtoricoxibe 60mg\n\n"
        "1. PARA QUE ESTE MEDICAMENTO É INDICADO?\nIndicado para tratamento da osteoartrite.\n\n"
        "6. INTERAÇÕES MEDICAMENTOSAS\nO uso com ácido acetilsalicílico aumenta o risco de sangramento gastrintestinal.\n\n"
        "8. QUAIS OS MALES QUE ESTE MEDICAMENTO PODE ME CAUSAR?\nPode causar cefaleia e tontura."
    )
    caminho = Path("100290226_etoricoxibe_paciente.txt")
    doc = ProcessadorTextoBula.processar_texto(caminho, conteudo_original=texto_simulado)

    assert doc.eh_valido is True
    assert len(doc.secoes) >= 3
    assert len(doc.spans) == len(doc.secoes)

    # Validar reversibilidade exata: o texto fatiado pelo offset deve ser IDÊNTICO ao span
    for span in doc.spans:
        slice_original = texto_simulado[span.offset_inicio:span.offset_fim]
        assert slice_original == span.texto
        assert span.offset_fim > span.offset_inicio


def test_identificacao_arquivo_corrompido_muito_curto():
    caminho = Path("103110084_FUROSEMIDA_paciente.txt")
    texto_curto = "Texto muito curto com menos de 100 caracteres."
    doc = ProcessadorTextoBula.processar_texto(caminho, conteudo_original=texto_curto)

    assert doc.eh_valido is False
    assert "DOCUMENTO_CORROMPIDO_OU_CURTO" in doc.motivo_invalidez
    assert doc.metadata.qualidade_valida is False


# ------------------------------------------------------------------------------
# Testes da Tarefa t42 (SQLite, Schema e Isolamento Multiusuário)
# ------------------------------------------------------------------------------

def test_sqlite_isolamento_multiusuario():
    banco = BancoSQLite(":memory:")
    
    # Usuário 1 cadastra Aspirina e Paracetamol
    banco.salvar_medicamentos_usuario("user_1", ["Aspirina", "Paracetamol"])
    
    # Usuário 2 cadastra Varfarina
    banco.salvar_medicamentos_usuario("user_2", ["Varfarina"])

    meds_user_1 = banco.obter_medicamentos_usuario("user_1")
    meds_user_2 = banco.obter_medicamentos_usuario("user_2")

    assert len(meds_user_1) == 2
    assert len(meds_user_2) == 1

    nomes_u1 = [m["nome_informado"] for m in meds_user_1]
    nomes_u2 = [m["nome_informado"] for m in meds_user_2]

    assert "Aspirina" in nomes_u1
    assert "Varfarina" not in nomes_u1
    assert "Varfarina" in nomes_u2


# ------------------------------------------------------------------------------
# Testes da Tarefa t46 (Três Caches e Controle de Concorrência)
# ------------------------------------------------------------------------------

def test_tres_caches_niveis():
    banco = BancoSQLite(":memory:")
    caches = GerenciadorCaches(banco)

    # 1. Cache Nível 1: Jev
    hash_ctx = caches.gerar_hash_contexto("Trecho sobre interacao com varfarina")
    item_jev = ClassificacaoJevItem(
        span_id="span_01",
        decisao=DecisaoJevClasse.RELEVANTE,
        probabilidade=0.97,
        motivo="Menção clara",
        tokens_consumidos=45
    )
    caches.salvar_classificacao_jev(item_jev, id_bula="100290226", hash_contexto=hash_ctx, pergunta_id="p1", versao_jev="jev-1.14.0")
    recup_jev = caches.obter_classificacao_jev(hash_ctx, pergunta_id="p1", versao_jev="jev-1.14.0")
    assert recup_jev is not None
    assert recup_jev.decisao == DecisaoJevClasse.RELEVANTE
    assert recup_jev.probabilidade == 0.97

    # 2. Cache Nível 2: Preparo de Bula
    preparo = PreparoBulaRegistro(
        id_preparo="prep_01",
        id_bula="100290226",
        nome_arquivo="100290226_etoricoxibe_paciente.txt",
        versao_segmentacao="blocos-v1",
        versao_politica_jev="jev-v1.0",
        status=StatusPreparo.CONCLUIDO_VALIDO,
        hash_manifesto_indice="hash_manifesto_abc"
    )
    caches.salvar_preparo_bula(preparo)
    recup_prep = caches.obter_preparo_bula("100290226", "blocos-v1", "jev-v1.0")
    assert recup_prep is not None
    assert recup_prep.status == StatusPreparo.CONCLUIDO_VALIDO

    # 3. Cache Nível 3: Análise de Par (Simétrica)
    chave = gerar_chave_par("Etoricoxibe", "Varfarina")
    reg_par = VerificacaoParRegistro(
        chave_par=chave,
        medicamento_a_norm="etoricoxibe",
        medicamento_b_norm="varfarina",
        status=StatusVerificacaoPar.INTERACAO_CONFIRMADA,
        severidade=SeveridadeInteracao.GRAVE,
        efeito_clinico="Hemorragia severa",

        evidencias=[
            EvidenciaInteracao(
                id_evidencia="evi_01",
                id_bula="100290226",
                nome_arquivo="100290226_etoricoxibe_paciente.txt",
                trecho_citado="Uso com varfarina aumenta tempo de protrombina.",
                nli_resultado=ClassificacaoNLI.SUSTENTADA
            )
        ]
    )
    caches.salvar_verificacao_par(reg_par)

    # Deve recuperar por busca em qualquer ordem (A/B e B/A)
    recup_direto = caches.obter_verificacao_par("Etoricoxibe", "Varfarina")
    recup_inverso = caches.obter_verificacao_par("Varfarina", "Etoricoxibe")
    assert recup_direto is not None
    assert recup_inverso is not None
    assert recup_direto.chave_par == recup_inverso.chave_par
    assert len(recup_direto.evidencias) == 1


def test_concorrencia_e_invalidacao_seletiva():
    banco = BancoSQLite(":memory:")
    caches = GerenciadorCaches(banco)

    # Primeira reserva: deve ter sucesso
    reservou_1 = caches.reservar_processamento_par("Clonazepam", "Fluoxetina")
    assert reservou_1 is True

    # Segunda tentativa concorrente para o mesmo par: deve falhar
    reservou_concorrente = caches.reservar_processamento_par("Fluoxetina", "Clonazepam")
    assert reservou_concorrente is False

    # Invalidação seletiva do par (testando também o alias invalidar_cache_par)
    invalido = caches.invalidar_cache_par("Clonazepam", "Fluoxetina")
    assert invalido is True

    # Após invalidação, nova reserva pode ocorrer
    nova_reserva = caches.reservar_processamento_par("Clonazepam", "Fluoxetina")
    assert nova_reserva is True

    # Invalidação global de todos os pares
    removidos = caches.invalidar_todos_os_pares()
    assert removidos == 1


# ------------------------------------------------------------------------------
# Testes da Tarefa t50 (Leitor dos 4 Índices FAISS Legados)
# ------------------------------------------------------------------------------

def test_inventario_indices_faiss_legados():
    leitor = LeitorIndicesFaissLegados()
    inventario = leitor.obter_inventario_indices()

    assert "paragrafo" in inventario
    assert "fixo" in inventario
    assert "pequeno" in inventario
    assert "grande" in inventario

    # Checar se os arquivos existem no caminho padrão
    assert inventario["paragrafo"]["existe_faiss"] is True
    assert inventario["paragrafo"]["existe_json"] is True
    assert inventario["paragrafo"]["dimensao_vetorial"] == 1024


def test_busca_vetorial_real_indice_paragrafo():
    leitor = LeitorIndicesFaissLegados()
    # Gerar vetor sintético de 1024 dimensões float32 (dimensão do bge-m3)
    vetor_consulta = np.random.randn(1024).astype(np.float32)
    
    resultados = leitor.buscar_por_vetor(vetor_consulta, estrategia="paragrafo", top_k=3)
    
    assert len(resultados) == 3
    for r in resultados:
        assert "posicao" in r
        assert "score" in r
        assert "arquivo_origem" in r
        assert "conteudo" in r
        assert len(r["conteudo"]) > 0
        assert r["estrategia"] == "paragrafo"


def test_busca_lexical_chunks_paragrafo():
    leitor = LeitorIndicesFaissLegados()
    resultados = leitor.buscar_por_termo_lexical("interações", estrategia="paragrafo", top_k=2)
    assert len(resultados) > 0
    assert "inter" in resultados[0]["conteudo"].lower()
