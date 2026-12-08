"""
Parsers de saída com reparo determinístico limitado para a Etapa 02 (t21).
Garante que erros de sintaxe ou de API não se transformem em conclusões documentais errôneas.
"""

import json
import re
from typing import Any, Dict, Optional, Union
from pydantic import ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser

from src.contracts.enums import SeveridadeInteracao
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata


class ParsingRelacaoError(OutputParserException):
    """Exceção levantada quando a resposta do modelo não puder ser convertida em uma relação válida."""
    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output


class ExtracaoInteracoesParser(BaseOutputParser[RelacaoExtraidaCandidata]):
    """
    Parser com reparo limitado para extração de relações de interação.
    Remove fences markdown (```json ... ```), espaços residuais e normaliza enums antes de validar via Pydantic.
    """

    def parse(self, text: str) -> RelacaoExtraidaCandidata:
        texto_limpo = self._reparar_texto_json(text)
        try:
            dados = json.loads(texto_limpo)
        except json.JSONDecodeError as e:
            raise ParsingRelacaoError(
                f"Falha ao decodificar JSON gerado pelo modelo: {str(e)}",
                raw_output=text
            ) from e

        # Reparo de severidade caso venha em formato informal
        if "severidade_preliminar" in dados:
            sev_str = str(dados["severidade_preliminar"]).upper().strip()
            if "GRAV" in sev_str or "ALT" in sev_str or "SEVER" in sev_str:
                dados["severidade_preliminar"] = SeveridadeInteracao.GRAVE
            elif "MODER" in sev_str or "MED" in sev_str:
                dados["severidade_preliminar"] = SeveridadeInteracao.MODERADA
            elif "LEV" in sev_str or "BAIX" in sev_str:
                dados["severidade_preliminar"] = SeveridadeInteracao.LEVE
            elif sev_str not in SeveridadeInteracao.__members__:
                dados["severidade_preliminar"] = SeveridadeInteracao.DESCONHECIDA

        try:
            return RelacaoExtraidaCandidata.model_validate(dados)
        except ValidationError as e:
            raise ParsingRelacaoError(
                f"Estrutura JSON incompatível com RelacaoExtraidaCandidata: {str(e)}",
                raw_output=text
            ) from e

    def _reparar_texto_json(self, text: str) -> str:
        """Aplica reparo determinístico em markdown fences e espaços residuais."""
        texto = text.strip()
        # Remove delimitadores de bloco ```json e ```
        padrao_fence = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
        match = padrao_fence.match(texto)
        if match:
            texto = match.group(1).strip()
        
        # Se houver texto livre antes ou depois do primeiro { e último }
        inicio = texto.find("{")
        fim = texto.rfind("}")
        if inicio != -1 and fim != -1 and fim >= inicio:
            texto = texto[inicio:fim + 1]
            
        return texto
