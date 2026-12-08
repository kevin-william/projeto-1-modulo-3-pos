from itertools import combinations
from types import SimpleNamespace
import pytest
from langchain_core.messages import AIMessage

from src.contracts.common import gerar_chave_par
from src.contracts.identidade_medicamento import mesma_identidade, fonte_compativel
from src.contracts.enums import StatusVerificacaoPar
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata, VerificacaoParRegistro
from src.contracts.pipeline1_user import ResultadoParConsulta, ConsultaInteracoesResponse
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches
from src.verificacao.verificador_nli import VerificadorFactualNLI
from src.verificacao.pipeline_verificacao_persistencia import PipelineVerificacaoFactualPersistencia
from src.verificacao.natureza_relato import natureza_relato
from src.analise.extrator_compartilhado import ExtratorCompartilhado
from src.analise.recuperador_contextual import RecuperadorEvidenciasContextuais
from src.preparo.indice_derivado_piloto import IndiceDerivadoPiloto
from src.integracao.tui_textual import ControladorFormularioTextual

MEDICAMENTOS = ['Azitromicina', 'Fluconazol', 'Hemifumarato de Quetiapina',
                'Metotrexato', 'Oxalato de Escitalopram', 'Tadalafila']


@pytest.mark.parametrize('a,b,esperado', [
    ('Oxalato de Escitalopram', 'escitalopram', True),
    ('Hemifumarato de Quetiapina', 'quetiapina', True),
    ('carbonato de lítio', 'lítio', True),
    ('escitalopram', 'citalopram', False),
    ('escitalopram', 'oxalato de outro medicamento', False),
])
def test_identidade_sem_confusao_de_substrings_e_sais(a, b, esperado):
    assert mesma_identidade(a, b) is esperado
    assert fonte_compativel(a, b) is esperado


def test_cobertura_nao_inclui_citalopram_e_mencao_nao_confunde_sal():
    indice = IndiceDerivadoPiloto.__new__(IndiceDerivadoPiloto)
    indice._manifesto = SimpleNamespace(fontes=[SimpleNamespace(medicamento_normalizado=n)
        for n in ['citalopram', 'oxalato de escitalopram', 'oxalato de outro']])
    assert [r.medicamento_normalizado for r in indice.obter_cobertura_medicamento('Oxalato de Escitalopram')] == ['oxalato de escitalopram']
    assert not RecuperadorEvidenciasContextuais._texto_menciona_medicamento_ou_classe('Bula de escitalopram.', 'citalopram')
    assert not RecuperadorEvidenciasContextuais._texto_menciona_medicamento_ou_classe('Oxalato de outro medicamento.', 'oxalato de escitalopram')
    assert not VerificadorFactualNLI(backend='dummy')._verificar_presenca_interagente_na_premissa('citalopram', 'escitalopram')[0]


def test_extracao_aceita_principio_ativo_sem_sal_sem_aceitar_outro_farmaco():
    import json
    texto = 'A administração concomitante de fluconazol e quetiapina é descrita no documento de teste.'
    c = RelacaoExtraidaCandidata(id_candidato='c', medicamento_principal='quetiapina', medicamento_interagente='Fluconazol',
        mencao_literal=texto, efeito_clinico='Afirmação sintética para testar identidade', span_origem_id='s')
    class Modelo:
        def invoke(self, mensagens):
            return AIMessage(content=json.dumps({'relacoes': [c.model_dump(mode='json')]}))
    saida = ExtratorCompartilhado(Modelo()).extrair([{'span_id':'s', 'texto':texto}], ['Hemifumarato de Quetiapina', 'Fluconazol'])
    assert saida[0].medicamento_principal == 'Hemifumarato de Quetiapina'


@pytest.mark.parametrize('texto', [
    'Não houve interações farmacocinéticas significativas entre fluconazol e azitromicina.',
    'Diminuição clinicamente insignificante de 18% na C máx da azitromicina.',
    'A coadministração de fluconazol e azitromicina não alterou a farmacocinética.',
])
def test_nli_sustentada_nao_confirma_interacao_relevante_quando_o_relato_a_nega(tmp_path, texto):
    nome = '123_fluconazol_profissional.txt'
    (tmp_path / nome).write_text(texto, encoding='utf-8')
    banco = BancoSQLite(tmp_path / 'auditoria.db')
    # Inferência injetada para isolar o erro: mesmo com entailment=1, o sentido não vira interação.
    nli = VerificadorFactualNLI(backend='transformers', inferencia=lambda *args: {'entailment':1., 'neutral':0., 'contradiction':0.})
    pipeline = PipelineVerificacaoFactualPersistencia(banco, diretorio_txt=tmp_path, verificador_nli=nli, modo_gerador='dummy')
    c = RelacaoExtraidaCandidata(id_candidato='c', medicamento_principal='Fluconazol', medicamento_interagente='Azitromicina',
        mencao_literal=texto, efeito_clinico=texto, span_origem_id='s')
    resultado = pipeline.verificar_e_persistir_par('Fluconazol', 'Azitromicina', [c], {'s':{
        'id_bula':'123', 'nome_arquivo':nome, 'texto':texto, 'offset_inicio':0, 'offset_fim':len(texto)}})
    assert resultado.status_final_par == StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA
    assert resultado.valido_para_reuso_cache_nivel_3


def test_ausencia_de_relato_e_ressalva_nao_viram_conclusao_de_seguranca():
    assert natureza_relato('Não foram relatadas interações.') == 'indeterminado'
    assert natureza_relato('Não houve interações significativas, porém há aumento de toxicidade em outra condição.') == 'indeterminado'
    assert natureza_relato('O uso concomitante aumenta a toxicidade.') == 'interacao'


def test_resumo_exibe_15_pares_sem_jargao_e_sem_repetir_citacoes():
    controle = ControladorFormularioTextual.__new__(ControladorFormularioTextual)
    resultados = [ResultadoParConsulta(chave_par=gerar_chave_par(a,b), medicamento_a=a, medicamento_b=b,
        status=StatusVerificacaoPar.INCONCLUSIVO) for a,b in combinations(MEDICAMENTOS, 2)]
    resultados[0].status = StatusVerificacaoPar.RELATO_SEM_RELEVANCIA_CLINICA
    resultados[0].descricao_interacao = 'Não houve interações farmacocinéticas significativas.; Não houve interações farmacocinéticas significativas.'
    controle.ultima_consulta = ConsultaInteracoesResponse.gerar_para_lista('c','ficticio',MEDICAMENTOS,resultados)
    texto = controle.renderizar_painel_textual()
    assert '15 de 15 combinações' in texto
    assert 'Interações documentadas: 0' in texto
    for numero,(a,b) in enumerate(combinations(MEDICAMENTOS,2),1):
        assert f'{numero}. {a} + {b}' in texto
    assert texto.count('Não houve interações farmacocinéticas significativas.') == 1
    assert 'NLI' not in texto and 'SUSTENTADA' not in texto
    assert 'combinação seja segura' in texto


def test_cache_antigo_nao_e_reusado_na_nova_regra(tmp_path):
    banco = BancoSQLite(tmp_path / 'cache.db');caches = GerenciadorCaches(banco)
    antigo = VerificacaoParRegistro(chave_par=gerar_chave_par('Azitromicina','Fluconazol'),
        medicamento_a_norm='azitromicina', medicamento_b_norm='fluconazol', status='INCONCLUSIVO', versao_pipeline='4.2.0:legado')
    caches.salvar_verificacao_par(antigo)
    assert caches.obter_verificacao_par('Azitromicina','Fluconazol') is None
