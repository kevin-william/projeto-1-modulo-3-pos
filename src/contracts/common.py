"""
Funções utilitárias comuns e definições de segurança e normalização.
Etapa 00: contratos e critérios de aceite.
"""

import unicodedata
import re
from typing import Tuple

DISCLAIMER_MEDICO_PADRAO = (
    "Esta consulta tem fins exclusivamente informativos baseados em bulas "
    "e não substitui a avaliação de um profissional de medicina."
)

ALERTA_EMERGENCIA_PADRAO = (
    "Atenção: Situação potencialmente grave. Procure atendimento médico imediato "
    "em um pronto-socorro ou ligue para o SAMU (192). Em caso de intoxicação, ligue para o "
    "Disque-Intoxicação da ANVISA (0800-722-6001)."
)

TERMOS_EMERGENCIA = [
    "superdosagem", "superdose", "intoxicação", "intoxicacao", "tomei tudo",
    "engoli o vidro", "desmaio", "parada cardiaca", "convulsao", "convulsão",
    "anafilaxia", "falta de ar aguda", "tentativa de suicidio", "tentativa de suicídio",
    "dor no peito", "dor torácica", "falta de ar"
]


def normalizar_nome_medicamento(nome: str) -> str:
    """
    Normaliza o nome do medicamento para resolução canônica:
    remove acentuação, converte para minúsculas e remove pontuação desnecessária.
    """
    if not nome:
        return ""
    texto = unicodedata.normalize("NFKD", nome)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = texto.lower().strip()
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def gerar_chave_par(med_a: str, med_b: str) -> str:
    """
    Gera uma chave única e simétrica para o par de medicamentos, ordenada alfabeticamente.
    Garante que (A, B) e (B, A) compartilhem exatamente a mesma chave de verificação em cache.
    """
    norm_a = normalizar_nome_medicamento(med_a)
    norm_b = normalizar_nome_medicamento(med_b)
    if not norm_a or not norm_b:
        raise ValueError("Medicamentos informados não podem ser vazios após normalização.")
    if norm_a == norm_b:
        raise ValueError(f"Não é permitido formar par com o mesmo medicamento: '{norm_a}'")
    
    ordenados = sorted([norm_a, norm_b])
    return f"{ordenados[0]}__e__{ordenados[1]}"


def verificar_termo_emergencia(texto: str) -> bool:
    """
    Verifica se o texto contém menções de intoxicação ou emergência clínica imediata.
    """
    # Regra lexical conservadora, não diagnóstico. Menções documentais e negações
    # explícitas dos sintomas novos não equivalem a relato atual de emergência.
    sintomas = {"dor no peito", "dor toracica", "falta de ar", "falta de ar aguda"}
    for trecho in re.split(r"[.;!?\n]|\b(?:mas|porém|porem)\b", (texto or "").lower()):
        texto_norm = normalizar_nome_medicamento(trecho)
        for termo in TERMOS_EMERGENCIA:
            termo_norm = normalizar_nome_medicamento(termo)
            for ocorrencia in re.finditer(r"\b" + re.escape(termo_norm) + r"\b", texto_norm):
                if termo_norm in sintomas:
                    prefixo = texto_norm[max(0, ocorrencia.start() - 65):ocorrencia.start()]
                    if re.search(r"\b(?:nao|sem|nega|negou)\b[^,;.!?]*$", prefixo):
                        continue
                    documental = re.search(r"\b(?:bula|documento|texto|artigo|exemplo)\b", texto_norm)
                    relato = re.search(r"\b(?:estou|sinto|sentindo|tenho|paciente com|socorro)\b", texto_norm)
                    if documental and not relato:
                        continue
                return True
    return False
