from types import SimpleNamespace
import hashlib
import json
import pytest
from langchain_core.messages import AIMessage
from src.analise.extrator_compartilhado import ExtratorCompartilhado
from src.verificacao.verificador_nli import VerificadorFactualNLI
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.contracts.enums import SeveridadeInteracao, TipoBula
from src.avaliacao.validacao_fluxo_v4 import avaliar_liberacao, hash_objeto


def test_ocr_reancora_so_espacos_sem_inventar_letras():
    fonte = "O lítio pode provocar toxi cidade com metronidazol."
    proposta = "O lítio pode provocar toxicidade com metronidazol."
    assert ExtratorCompartilhado.ancorar_citacao(fonte, proposta) == fonte
    assert ExtratorCompartilhado.ancorar_citacao(fonte, proposta.replace("pode", "não pode")) is None
    assert ExtratorCompartilhado.ancorar_citacao(fonte + " " + fonte, proposta) is None


def test_nli_nao_mistura_efeitos_de_medicamentos_vizinhos():
    citacao = "Atazanavir com omeprazol diminuiu a ASC em 94%."
    premissa = "Rilpivirina diminuiu a ASC. " + citacao + " Saquinavir com omeprazol aumentou a ASC."
    janela = VerificadorFactualNLI._janela_da_citacao(premissa, citacao)
    assert janela == citacao
    assert "Saquinavir" not in janela


def test_nli_preserva_antecedente_de_anafora():
    premissa = "O uso concomitante de ferro reduz a absorção de ciprofloxacino. O mesmo acontece com sucralfato."
    janela = VerificadorFactualNLI._janela_da_citacao(premissa, "O mesmo acontece com sucralfato.")
    assert "reduz a absorção" in janela


def test_indicacao_para_efeito_adverso_nao_vira_associacao():
    texto = "Maxidrate trata o ressecamento nasal. O alprazolam pode causar ressecamento nasal."
    class Modelo:
        def invoke(self, messages):
            c = RelacaoExtraidaCandidata(id_candidato="inventado", medicamento_principal="Maxidrate",
                medicamento_interagente="Alprazolam", mencao_literal="O alprazolam pode causar ressecamento nasal.",
                efeito_clinico="Pode causar ressecamento nasal", span_origem_id="s")
            return AIMessage(content=json.dumps({"relacoes": [c.model_dump(mode="json")]}))
    extrator = ExtratorCompartilhado(Modelo())
    assert extrator.extrair([{"span_id":"s", "texto":texto}], ["Maxidrate", "Alprazolam"]) == []
    assert extrator.ultima_execucao["rejeicoes"][0]["motivo"] == "SEM_CONTEXTO_DE_ASSOCIACAO"


def test_gravidade_nao_documentada_permanece_desconhecida():
    c = RelacaoExtraidaCandidata(id_candidato="c", medicamento_principal="A", medicamento_interagente="B",
        mencao_literal="A associação pode causar reações psicóticas.", efeito_clinico="Reações psicóticas",
        span_origem_id="s", severidade_preliminar="GRAVE")
    assert ExtratorCompartilhado.normalizar_severidade(c).severidade_preliminar == SeveridadeInteracao.DESCONHECIDA


def test_recuperacao_suplementar_preserva_offsets_e_fonte(tmp_path):
    from src.analise.recuperador_contextual import RecuperadorEvidenciasContextuais
    caminho = tmp_path / "000000001_captopril_profissional.txt"
    texto = "Estudo isolado.\n"*100 + "O uso concomitante de captopril e lítio pode aumentar a toxicidade do lítio.\n" + "Final. "*100
    caminho.write_text(texto, encoding="utf-8")
    r = RecuperadorEvidenciasContextuais.__new__(RecuperadorEvidenciasContextuais)
    r.diretorio_txt = tmp_path
    registro = SimpleNamespace(nome_arquivo=caminho.name, id_bula="1", medicamento="captopril",
        medicamento_normalizado="captopril", tipo_bula=TipoBula.PROFISSIONAL, presente_no_faiss_legado=False,
        versao_segmentacao="v", versao_politica_jev="v")
    encontrados = r.recuperar_janelas_da_fonte(registro, "carbonato de litio")
    assert encontrados and len(encontrados) <= 2
    for e in encontrados:
        assert e.texto_contexto_expandido == texto[e.offset_expandido_inicio:e.offset_expandido_fim]
        assert e.sha256_fonte == hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_dispensa_conciliacao_preserva_gate_de_qualidade():
    piloto = {"namespace":"jev-v4:api:x", "erros":0, "acuracia_classificacao":1,
              "casos":[{"recibo":{"id_local":str(i)}, "sha256_fonte":"a"*64, "acerto":True} for i in range(24)]}
    qualidade = {"sha256_piloto":hash_objeto(piloto), "recall_selecao":1, "recall_rag":1,
                 "precisao_extracao":1, "recall_extracao":1, "acuracia_nli":1, "recall_confirmacao":1,
                 "erros_criticos":0, "revisao_independente":True, "avaliacao_completa":True}
    assert avaliar_liberacao(piloto, {}, qualidade)["liberado"]
    qualidade["recall_extracao"] = .5
    assert not avaliar_liberacao(piloto, {"status":"CONCILIADO"}, qualidade)["liberado"]


@pytest.mark.parametrize("reparo_valido", [True, False])
def test_reparo_limitado_copia_fonte_sem_alterar_afirmacao(reparo_valido):
    texto = "O uso concomitante de etoricoxibe e lítio pode aumentar a toxicidade do lítio."
    class Modelo:
        def __init__(self): self.chamadas = 0
        def invoke(self, messages):
            self.chamadas += 1
            if self.chamadas == 1:
                c = RelacaoExtraidaCandidata(id_candidato="c", medicamento_principal="Etoricoxibe",
                    medicamento_interagente="Carbonato de lítio", mencao_literal="Citação que não existe.",
                    efeito_clinico="Pode aumentar a toxicidade do lítio.", span_origem_id="s")
                return AIMessage(content=json.dumps({"relacoes":[c.model_dump(mode="json")]}))
            return AIMessage(content=json.dumps({"mencao_literal":texto if reparo_valido else "Outra citação falsa."}))
    modelo = Modelo()
    r = ExtratorCompartilhado(modelo).extrair([{"span_id":"s", "texto":texto}])
    assert modelo.chamadas == 2
    assert bool(r) == reparo_valido
    if r:
        assert r[0].mencao_literal == texto
        assert r[0].efeito_clinico == "Pode aumentar a toxicidade do lítio."
        assert r[0].status_validacao == "CANDIDATA"


def test_nli_normaliza_nominal_sem_colar_citacao_na_hipotese():
    c = RelacaoExtraidaCandidata(id_candidato="c", medicamento_principal="A", medicamento_interagente="B",
        mencao_literal="Citação fonte exclusiva.", efeito_clinico="Redução das concentrações e da exposição.", span_origem_id="s")
    h = VerificadorFactualNLI._hipotese_da_candidata(c)
    assert "pode reduzir as concentrações e a exposição" in h
    assert c.mencao_literal not in h


def test_nli_resolve_interagente_sem_avancar_subsecao():
    fonte = ("Condições cardiovasculares: os efeitos podem causar bradicardia. "
             "O efeito pode ser importante com digoxina.\n"
             "Condições gastrintestinais: um outro medicamento aumenta o sangramento.")
    janela = VerificadorFactualNLI._janela_da_citacao(fonte, "os efeitos podem causar bradicardia.", interagente="Digoxina")
    assert "digoxina" in janela
    assert "gastrintestinais" not in janela
