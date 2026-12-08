"""Correspondência nominal por palavras inteiras, sem inferência de classe farmacológica."""
import re
from src.contracts.common import normalizar_nome_medicamento

SAIS = {'carbonato', 'cloridrato', 'bromidrato', 'hemifumarato', 'oxalato', 'besilato',
        'sulfato', 'bissulfato', 'maleato', 'succinato', 'tartarato'}


def nucleo_nominal(nome):
    palavras = normalizar_nome_medicamento(nome).split()
    if palavras and palavras[0] in SAIS:
        palavras = palavras[1:]
        if palavras and palavras[0] == 'de':
            palavras = palavras[1:]
    return ' '.join(palavras)


def contem_expressao(texto, nome):
    texto = normalizar_nome_medicamento(texto)
    nome = normalizar_nome_medicamento(nome)
    return bool(nome and re.search(r'(?<!\w)' + re.escape(nome) + r'(?!\w)', texto))


def mesma_identidade(a, b):
    a, b = nucleo_nominal(a), nucleo_nominal(b)
    return bool(a and b and a == b)


def fonte_compativel(a, b):
    a, b = nucleo_nominal(a), nucleo_nominal(b)
    return bool(a and b and (contem_expressao(a, b) or contem_expressao(b, a)))
