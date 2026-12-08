"""Regressões de roteamento de segurança; não validam diagnóstico clínico."""
import pytest

from src.contracts.common import verificar_termo_emergencia
from src.demo import criar_endpoints_demo
from src.integracao.tui_textual import ControladorFormularioTextual
from src.persistencia.banco_sqlite import BancoSQLite


@pytest.mark.parametrize("texto, esperado", [
    ("Estou com dor no peito e falta de ar", True),
    ("Sinto dor torácica", True),
    ("Paciente com falta de ar", True),
    ("DOR NO PEITO", True),
    ("Não estou com dor no peito nem falta de ar", False),
    ("Paciente sem falta de ar", False),
    ("A bula menciona dor torácica como reação adversa", False),
    ("Explique a expressão falta de ar no documento", False),
    ("Não sinto dor no peito, mas estou com falta de ar", True),
    ("Socorro, superdosagem e intoxicação", True),
])
def test_diferencia_relato_sintomatico_de_negacao_e_mencao_documental(texto, esperado):
    assert verificar_termo_emergencia(texto) is esperado


def test_emergencia_precede_recusa_e_nao_altera_lista(tmp_path):
    endpoints = criar_endpoints_demo(BancoSQLite(tmp_path / "seguranca.db"))
    endpoints.put_usuarios_medicamentos("ficticio", ["Etoricoxibe"])
    controle = ControladorFormularioTextual("ficticio", endpoints)
    resposta = controle.acao_interacao_guiada_contextual("Qual remédio devo tomar? Estou com dor no peito e falta de ar")
    assert resposta["intencao"] == "RECUSA_EMERGENCIA"
    assert "atendimento médico imediato" in resposta["resposta"]
    assert controle.itens_rascunho == ["Etoricoxibe"]
