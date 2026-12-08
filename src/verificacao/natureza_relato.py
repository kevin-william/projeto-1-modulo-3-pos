"""Distingue o sentido da afirmação de sua sustentação textual (NLI)."""
import re
from src.contracts.common import normalizar_nome_medicamento


def natureza_relato(afirmacao):
    texto = normalizar_nome_medicamento(afirmacao)
    if re.search(r'nao foram relatad|nao foi estudad|nao ha estudos|nao existem dados|dados insuficientes', texto):
        return 'indeterminado'
    limitado = bool(re.search(
        r'nao (?:houve|ha|ocorreram|foram observadas).{0,35}interac|'
        r'nenhuma interacao.{0,55}significativ|'
        r'clinicamente (?:insignificante|nao significativ)|'
        r'nao alterou.{0,40}farmacocinetica|'
        r'nao (?:foi|foram) alterad.{0,40}(?:exposicao|farmacocinetica)|'
        r'ausencia de interacoes? (?:farmacocineticas? )?significativ', texto))
    if limitado:
        # Uma afirmação com ressalva pode conter achados de sentidos diferentes.
        return 'indeterminado' if re.search(r'\b(?:mas|porem|entretanto|contudo)\b', texto) else 'relato_limitado'
    return 'interacao'
