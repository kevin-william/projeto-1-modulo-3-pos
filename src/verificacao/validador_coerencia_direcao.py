"""
Validador Determinístico de Coerência Lógica, Fontes Documentais, Restrições Contextuais
e Direção da Evidência.
Atende à Tarefa t61 da Etapa 08 e à Competência 5 de `projeto.txt`.

Complementa o verificador NLI (`t60`) checando deterministicamente 5 invariantes de domínio:
1. Nomes de medicamentos resolvidos e distintos (`NOMES_NAO_RESOLVIDOS`).
2. Existência da referência documental (`span_origem_id`) e ancoragem literal da citação
   no span recuperado (`REFERENCIA_INEXISTENTE_OU_DESANCORADA`).
3. Conclusão estritamente dentro da cobertura dos medicamentos avaliados (`CONCLUSAO_FORA_DE_COBERTURA`).
4. Preservação de restrições contextuais críticas da premissa, como faixa de dose ou população
   específica (`PERDA_DE_RESTRICAO_CONTEXTUAL`).
5. Preservação da direção documental da evidência: `medicamento_principal` deve corresponder
   ao titular da bula de origem (`INVERSAO_DIRECAO_EVIDENCIA`).
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.verificacao.verificador_nli import VerificadorFactualNLI


class MotivoInvalidezCoerencia(str, Enum):
    """Motivos determinísticos de reprovação ou reparo na Tarefa t61."""
    NOMES_NAO_RESOLVIDOS = "NOMES_NAO_RESOLVIDOS"
    REFERENCIA_INEXISTENTE_OU_DESANCORADA = "REFERENCIA_INEXISTENTE_OU_DESANCORADA"
    CONCLUSAO_FORA_DE_COBERTURA = "CONCLUSAO_FORA_DE_COBERTURA"
    PERDA_DE_RESTRICAO_CONTEXTUAL = "PERDA_DE_RESTRICAO_CONTEXTUAL"
    INVERSAO_DIRECAO_EVIDENCIA = "INVERSAO_DIRECAO_EVIDENCIA"


NOMES_PLACEHOLDER_INVALIDOS = frozenset({
    "desconhecido",
    "nao identificado",
    "medicamento x",
    "substancia x",
    "outro medicamento",
    "qualquer medicamento",
    "nenhum",
    "n a",
    "null",
    "none"
})

PADROES_RESTRICAO_CONDICIONAL = [
    (re.compile(r"\bem\s+altas\s+doses\b", re.IGNORECASE), "em altas doses"),
    (re.compile(r"\bdoses\s+elevadas\b", re.IGNORECASE), "doses elevadas"),
    (re.compile(r"\binsufici[eê]ncia\s+renal\s+grave\b", re.IGNORECASE), "insuficiência renal grave"),
    (re.compile(r"\binsufici[eê]ncia\s+hep[aá]tica\s+grave\b", re.IGNORECASE), "insuficiência hepática grave"),
    (re.compile(r"\bpacientes\s+idosos\b", re.IGNORECASE), "pacientes idosos"),
    (re.compile(r"\badministra[cç][aã]o\s+intravenosa\b", re.IGNORECASE), "administração intravenosa")
]


class ResultadoValidacaoCoerenciaDirecao(BaseModel):
    """Contrato estruturado do auditor de coerência lógica, fontes e direção (`t61`)."""
    id_candidato: str
    aprovado: bool
    nomes_resolvidos_validos: bool
    referencia_fonte_valida: bool
    dentro_da_cobertura_rag: bool
    restricao_contextual_preservada: bool
    direcao_evidencia_preservada: bool
    direcao_documental_formatada: str
    chave_par_canonica: Optional[str] = None
    motivos_reprovacao: List[MotivoInvalidezCoerencia] = Field(default_factory=list)
    detalhes_auditoria: List[str] = Field(default_factory=list)
    elegivel_para_correcao_limitada: bool = False


class ValidadorCoerenciaFontesDirecao:
    """
    Valida coerência lógica, ancoragem na fonte, restrições contextuais e direção da
    relação extraída (`t61`).
    """

    @classmethod
    def validar_relacao_candidata(
        cls,
        candidata: RelacaoExtraidaCandidata,
        spans_recuperados_por_id: Dict[str, Dict[str, Any]],
        par_medicamentos_esperado: Optional[List[str]] = None
    ) -> ResultadoValidacaoCoerenciaDirecao:
        motivos: List[MotivoInvalidezCoerencia] = []
        detalhes: List[str] = []

        principal_norm = normalizar_nome_medicamento(candidata.medicamento_principal)
        interagente_norm = normalizar_nome_medicamento(candidata.medicamento_interagente)

        # 1. Checar nomes resolvidos e distintos
        nomes_ok = True
        if (
            not principal_norm
            or not interagente_norm
            or len(principal_norm) < 3
            or len(interagente_norm) < 3
            or principal_norm in NOMES_PLACEHOLDER_INVALIDOS
            or interagente_norm in NOMES_PLACEHOLDER_INVALIDOS
            or principal_norm == interagente_norm
        ):
            nomes_ok = False
            motivos.append(MotivoInvalidezCoerencia.NOMES_NAO_RESOLVIDOS)
            detalhes.append(
                f"Nomes inválidos, idênticos ou não resolvidos: principal='{candidata.medicamento_principal}', "
                f"interagente='{candidata.medicamento_interagente}'."
            )

        chave_par: Optional[str] = None
        if nomes_ok:
            try:
                chave_par = gerar_chave_par(principal_norm, interagente_norm)
            except ValueError:
                nomes_ok = False
                motivos.append(MotivoInvalidezCoerencia.NOMES_NAO_RESOLVIDOS)

        # 2. Checar existência da referência documental e ancoragem da citação
        span_info = spans_recuperados_por_id.get(candidata.span_origem_id)
        ref_ok = True
        premissa_texto = ""
        nome_arquivo_fonte = ""

        if span_info is None:
            ref_ok = False
            motivos.append(MotivoInvalidezCoerencia.REFERENCIA_INEXISTENTE_OU_DESANCORADA)
            detalhes.append(
                f"Span de origem '{candidata.span_origem_id}' não existe no conjunto de spans recuperados."
            )
        else:
            premissa_texto = (
                span_info.get("texto_contexto_expandido")
                or span_info.get("texto_span_filho")
                or span_info.get("texto")
                or ""
            )
            nome_arquivo_fonte = span_info.get("nome_arquivo", "")
            citacao_norm = normalizar_nome_medicamento(candidata.mencao_literal)
            premissa_norm = normalizar_nome_medicamento(premissa_texto)

            # Verificar se a citação está ancorada na premissa (como substring ou alta sobreposição de palavras)
            if not citacao_norm or len(citacao_norm) < 8:
                ref_ok = False
                motivos.append(MotivoInvalidezCoerencia.REFERENCIA_INEXISTENTE_OU_DESANCORADA)
                detalhes.append("Menção literal vazia ou excessivamente curta.")
            elif " ".join(candidata.mencao_literal.split()) not in " ".join(premissa_texto.split()):
                ref_ok = False
                motivos.append(MotivoInvalidezCoerencia.REFERENCIA_INEXISTENTE_OU_DESANCORADA)
                detalhes.append("Citação não corresponde literalmente à fonte; sobreposição parcial não valida evidência.")

        # 3. Checar conclusão dentro da cobertura do par avaliado
        cobertura_ok = True
        if par_medicamentos_esperado and len(par_medicamentos_esperado) >= 2 and nomes_ok:
            chave_esperada = gerar_chave_par(par_medicamentos_esperado[0], par_medicamentos_esperado[1])
            if chave_par != chave_esperada:
                cobertura_ok = False
                motivos.append(MotivoInvalidezCoerencia.CONCLUSAO_FORA_DE_COBERTURA)
                detalhes.append(
                    f"Par extraído ('{chave_par}') diverge do par em análise ('{chave_esperada}'): "
                    "vazamento de medicamento de terceiro fora da cobertura."
                )

        if premissa_texto and cobertura_ok and nomes_ok:
            verif_nli = VerificadorFactualNLI()
            tem_inter, _ = verif_nli._verificar_presenca_interagente_na_premissa(
                interagente_norm,
                normalizar_nome_medicamento(premissa_texto)
            )
            if not tem_inter:
                cobertura_ok = False
                motivos.append(MotivoInvalidezCoerencia.CONCLUSAO_FORA_DE_COBERTURA)
                detalhes.append(
                    f"O interagente '{candidata.medicamento_interagente}' (ou sua classe) não possui "
                    f"cobertura no span '{candidata.span_origem_id}'."
                )

        # 4. Checar preservação de restrição contextual condicional
        restricao_ok = True
        if premissa_texto:
            try:
                contexto_restricoes = VerificadorFactualNLI._janela_da_citacao(premissa_texto, candidata.mencao_literal)
            except ValueError:
                contexto_restricoes = premissa_texto
            texto_combinado_candidata = candidata.efeito_clinico
            combinado_norm = normalizar_nome_medicamento(texto_combinado_candidata)
            for padrao_re, descricao_restricao in PADROES_RESTRICAO_CONDICIONAL:
                if padrao_re.search(contexto_restricoes):
                    restr_norm = normalizar_nome_medicamento(descricao_restricao)
                    if restr_norm not in combinado_norm:
                        restricao_ok = False
                        motivos.append(MotivoInvalidezCoerencia.PERDA_DE_RESTRICAO_CONTEXTUAL)
                        detalhes.append(
                            f"Perda de restrição contextual crítica presente na premissa: '{descricao_restricao}'."
                        )

        # 5. Checar direção da evidência (medicamento_principal deve ser o titular da bula fonte)
        direcao_ok = True
        if nome_arquivo_fonte and nomes_ok:
            arq_norm = normalizar_nome_medicamento(nome_arquivo_fonte)
            tokens_princ = VerificadorFactualNLI._tokens_nucleares_medicamento(principal_norm)
            tokens_inter = VerificadorFactualNLI._tokens_nucleares_medicamento(interagente_norm)

            from src.contracts.identidade_medicamento import contem_expressao
            princ_na_fonte = any(contem_expressao(arq_norm, t) for t in tokens_princ)
            inter_na_fonte = any(contem_expressao(arq_norm, t) for t in tokens_inter)

            if not princ_na_fonte and inter_na_fonte:
                direcao_ok = False
                motivos.append(MotivoInvalidezCoerencia.INVERSAO_DIRECAO_EVIDENCIA)
                detalhes.append(
                    f"Direção invertida: a bula fonte '{nome_arquivo_fonte}' pertence a "
                    f"'{candidata.medicamento_interagente}', mas '{candidata.medicamento_principal}' "
                    "foi marcado como medicamento principal."
                )

        aprovado = (
            nomes_ok
            and ref_ok
            and cobertura_ok
            and restricao_ok
            and direcao_ok
        )

        # É elegível para correção limitada determinística quando a falha é apenas inversão de direção
        # ou perda de restrição contextual que pode ser restaurada literalmente do span recuperado
        motivos_reparaveis = {
            MotivoInvalidezCoerencia.INVERSAO_DIRECAO_EVIDENCIA,
            MotivoInvalidezCoerencia.PERDA_DE_RESTRICAO_CONTEXTUAL
        }
        elegivel_reparo = (
            not aprovado
            and nomes_ok
            and ref_ok
            and cobertura_ok
            and all(m in motivos_reparaveis for m in motivos)
        )

        if not detalhes:
            detalhes.append(
                "Todos os 5 critérios determinísticos (nomes, referência, cobertura, restrições e direção) aprovados."
            )

        return ResultadoValidacaoCoerenciaDirecao(
            id_candidato=candidata.id_candidato,
            aprovado=aprovado,
            nomes_resolvidos_validos=nomes_ok,
            referencia_fonte_valida=ref_ok,
            dentro_da_cobertura_rag=cobertura_ok,
            restricao_contextual_preservada=restricao_ok,
            direcao_evidencia_preservada=direcao_ok,
            direcao_documental_formatada=f"Bula[{principal_norm}] -> cita[{interagente_norm}]",
            chave_par_canonica=chave_par,
            motivos_reprovacao=motivos,
            detalhes_auditoria=detalhes,
            elegivel_para_correcao_limitada=elegivel_reparo
        )
