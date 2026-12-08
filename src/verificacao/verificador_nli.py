"""
Verificador de Inferência de Linguagem Natural (NLI) sobre Afirmações e Evidências Documentais.
Verificador Factual NLI em Português para Interações Medicamentosas.

Responsabilidades:
1. Relacionar cada afirmação candidata (`hipotese_texto` de `RelacaoExtraidaCandidata`) à
   premissa documental recuperada (`premissa_texto` do span expandido pelo bloco pai),
   classificando em:
   - `SUSTENTADA` (Entailment): a premissa comprova documentalmente a relação e o efeito clínico.
   - `CONTRADITA` (Contradiction): a premissa nega explicitamente a interação ou afirma o oposto.
   - `NEUTRA` (Neutral): a premissa não menciona o fármaco/classe interagente ou não sustenta o efeito afirmado.
2. Registrar modelo/prompt versionados (`versao_modelo_nli`, `versao_prompt_nli`), medir a
   adequação em língua portuguesa sobre casos controlados das 3 classes com vínculos exatos às
   bulas e explicitar o limite arquitetural: o verificador NLI avalia apenas as premissas
   entregues pelo RAG e NÃO recupera automaticamente informações descartadas antes do RAG.
"""

import re
import os
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from src.contracts.common import normalizar_nome_medicamento
from src.contracts.enums import ClassificacaoNLI, SeveridadeInteracao
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata, VerificacaoNLIItem


VERSAO_MODELO_NLI = "dummy-heuristico-ptbr-v2"
VERSAO_PROMPT_NLI = "prompt-nli-citacao-v4.2"

LIMITACAO_ARQUITETURAL_NLI_PRE_RAG = (
    "O verificador NLI opera exclusivamente sobre as premissas documentais entregues pela "
    "camada de recuperação contextual (RAG) e NÃO recupera automaticamente trechos que tenham "
    "sido descartados na etapa anterior de triagem Jev (Pipeline 2A). Por isso, a calibração "
    "conservadora de Recall na Etapa 04 (100% de preservação no teste reservado) e o caminho "
    "de leitura ampliada para fontes SEM_SELECAO_JEV na Etapa 05 são pré-requisitos obrigatórios."
)

SINONIMOS_CLASSE_FARMACOLOGICA_NLI: Dict[str, List[str]] = {
    "captopril": ["inibidores da eca", "inibidor da eca", "eca"],
    "enalapril": ["inibidores da eca", "inibidor da eca", "eca"],
    "lisinopril": ["inibidores da eca", "inibidor da eca", "eca"],
    "losartana": ["bloqueadores de receptores de angiotensina", "bra", "antagonistas da angiotensina"],
    "candesartana": ["bloqueadores de receptores de angiotensina", "bra", "inibidores da eca"],
    "etoricoxibe": ["aines", "anti-inflamatorios nao esteroides", "inibidores seletivos da cox-2", "cox-2"],
    "ibuprofeno": ["aines", "anti-inflamatorios nao esteroides"],
    "carbonato de litio": ["litio"],
    "varfarina": ["anticoagulantes orais", "anticoagulantes", "cumarinicos", "inr"],
    "acido acetilsalicilico": ["aas", "salicilatos", "aspirina"]
}


class CasoControleNLIPortugues(BaseModel):
    """Caso controlado em português com vínculo exato à fonte documental para avaliação NLI (`t60`)."""
    id_caso: str
    classe_esperada: ClassificacaoNLI
    id_bula: str
    nome_arquivo: str
    span_id: str
    offsets: List[int]
    premissa_documental: str
    candidata_avaliada: RelacaoExtraidaCandidata
    explicacao_ouro: str


class ResultadoAuditoriaNLIDetalhado(BaseModel):
    """Contrato estendido combinando `VerificacaoNLIItem` com metadados de versão e vínculo."""
    verificacao: VerificacaoNLIItem
    id_bula: str
    nome_arquivo: str
    span_origem_id: str
    offsets_fonte: List[int] = Field(default_factory=lambda: [0, 0])
    versao_modelo_nli: str = VERSAO_MODELO_NLI
    versao_prompt_nli: str = VERSAO_PROMPT_NLI
    correspondencia_por_classe_farmacologica: bool = False
    limitacao_pre_rag: str = LIMITACAO_ARQUITETURAL_NLI_PRE_RAG


def construir_prompt_nli() -> ChatPromptTemplate:
    """
    Constrói o `ChatPromptTemplate` formal de auditoria NLI em língua portuguesa.
    """
    system_msg = (
        f"[AUDITOR NLI DE CONSISTÊNCIA FACTUAL - {VERSAO_PROMPT_NLI}]\n"
        "Você é um auditor clínico-documental de Inferência de Linguagem Natural (NLI) em português.\n"
        "Sua única função é comparar uma PREMISSA (trecho literal extraído de uma bula da ANVISA) "
        "com uma HIPÓTESE (afirmação candidata de interação medicamentosa) e classificar em:\n"
        "- `SUSTENTADA`: a premissa sustenta diretamente a interação entre os medicamentos (inclusive "
        "quando citada pela classe farmacológica comprovada) e o efeito clínico descrito.\n"
        "- `CONTRADITA`: a premissa afirma o oposto do efeito ou da relação descrita na hipótese.\n"
        "- `NEUTRA`: faltam evidências para a hipótese, inclusive quando há apenas ausência de relatos; "
        "ausência de relatos não prova ausência de interação. Propriedades isoladas não sustentam associação."
    )
    return ChatPromptTemplate.from_messages([
        ("system", system_msg),
        (
            "human",
            "ID Candidato: {id_candidato}\n"
            "Medicamento Principal: {medicamento_principal}\n"
            "Medicamento Interagente: {medicamento_interagente}\n"
            "PREMISSA DOCUMENTAL (Bula {nome_arquivo}, span {span_id}):\n{premissa_texto}\n\n"
            "HIPÓTESE CANDIDATA:\n{hipotese_texto}"
        )
    ])


class VerificadorFactualNLI:
    """
    Motor de verificação NLI em língua portuguesa que classifica pares (Premissa, Hipótese)
    em `SUSTENTADA`, `CONTRADITA` ou `NEUTRA` com justificativa auditável (`t60`).
    """

    PADRAO_NEGACAO_INTERACAO = re.compile(
        r"(n[aã]o\s+foram\s+relatadas\s+intera[cç][oõ]es|"
        r"n[aã]o\s+h[aá]\s+intera[cç][oõ]es\s+conhecidas|"
        r"n[aã]o\s+apresentou\s+intera[cç][aã]o\s+clinicamente\s+significativa|"
        r"aus[eê]ncia\s+de\s+intera[cç][aã]o\s+medicamentosa|"
        r"n[aã]o\s+interfere\s+na\s+farmacocin[eé]tica)",
        re.IGNORECASE
    )

    PADRAO_AFIRMACAO_INTERACAO_HIPOTESE = re.compile(
        r"(aumenta|reduz|potencializa|diminui|risco|toxicidade|intera[cç][aã]o\s+documentada|"
        r"hipercalemia|hipotens[aã]o|sangramento|hemorragia|contraindicad|monitoramento)",
        re.IGNORECASE
    )

    def __init__(
        self,
        versao_modelo: str = VERSAO_MODELO_NLI,
        backend: Optional[str] = None,
        inferencia: Optional[Any] = None,
        modo_dummy: Optional[Union[bool, str]] = None,
        env: Optional[Any] = None
    ):
        ambiente = env if env is not None else os.environ
        if backend is not None:
            if not isinstance(backend, str) or not backend.strip():
                raise ValueError("Argumento explícito para backend NLI não pode ser vazio.")
            b_norm = backend.strip().lower()
            if b_norm not in ("dummy", "transformers"):
                raise ValueError(f"NLI_BACKEND deve ser dummy ou transformers, recebido: '{backend}'.")
            self.backend = b_norm
        elif modo_dummy is not None:
            if isinstance(modo_dummy, str):
                s = modo_dummy.strip().lower()
                if s in ("true", "1", "dummy"):
                    self.backend = "dummy"
                elif s in ("false", "0", "transformers", "real"):
                    self.backend = "transformers"
                else:
                    raise ValueError(f"Valor inválido para modo_dummy NLI: '{modo_dummy}'.")
            elif isinstance(modo_dummy, bool):
                self.backend = "dummy" if modo_dummy else "transformers"
            else:
                raise ValueError(f"Tipo inválido para modo_dummy NLI: {type(modo_dummy)}")
        else:
            from src.config import resolver_configuracao
            cfg = resolver_configuracao(env=env)
            self.backend = cfg.modo_nli

        if self.backend not in ("dummy", "transformers"):
            raise ValueError("NLI_BACKEND deve ser dummy ou transformers.")

        self.modelo = (ambiente.get("NLI_MODEL") or "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli").strip()
        self.revisao = (ambiente.get("NLI_REVISION") or "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c").strip()
        self.versao_modelo = versao_modelo if self.backend == "dummy" else f"{self.modelo}@{self.revisao}"
        self.inferencia = inferencia
        self.prompt_nli = construir_prompt_nli()

    @property
    def tipo_adaptador(self) -> str:
        return self.backend

    @property
    def modo_dummy(self) -> bool:
        return self.backend == "dummy"

    @staticmethod
    @lru_cache(maxsize=2)
    def _carregar_modelo(modelo, revisao):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from src.config import RAIZ_PROJETO
        cache = str(RAIZ_PROJETO / "data/modelos")
        tokenizer = AutoTokenizer.from_pretrained(modelo, revision=revisao, cache_dir=cache, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(modelo, revision=revisao, cache_dir=cache)
        model.eval()
        return tokenizer, model

    def _inferir(self, premissa, hipotese):
        if self.inferencia:
            return self.inferencia(premissa, hipotese)
        import torch
        tokenizer, model = self._carregar_modelo(self.modelo, self.revisao)
        entrada = tokenizer(premissa, hipotese, return_tensors="pt", truncation=False)
        if entrada["input_ids"].shape[1] > min(tokenizer.model_max_length, model.config.max_position_embeddings):
            raise ValueError("Premissa NLI excede a janela; forneça sentença contextual completa menor.")
        with torch.inference_mode():
            scores = model(**entrada).logits.softmax(dim=-1)[0].tolist()
        labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
        if not all(k in labels for k in ("entailment", "neutral", "contradiction")):
            raise ValueError("Modelo NLI sem mapeamento explícito das três classes.")
        return {k: scores[labels[k]] for k in labels}

    @staticmethod
    def _janela_da_citacao(premissa, citacao, hipotese=None, interagente=None):
        """Unidades completas ao redor da citação, sem cortar a evidência para caber."""
        texto, cit = " ".join(premissa.split()), " ".join(citacao.split())
        inicio = texto.find(cit)
        if not cit or inicio < 0:
            raise ValueError("Citação não encontrada na premissa NLI.")
        frases = list(re.finditer(r"[^.!?]+(?:[.!?]|$)", texto))
        indices = [i for i, m in enumerate(frases) if m.end() > inicio and m.start() < inicio + len(cit)]
        if not indices:
            raise ValueError("Unidade documental NLI não encontrada.")
        a, b = min(indices), max(indices)
        # Só expandir para resolver anáfora: frases vizinhas podem pertencer a outro par.
        nuclear = texto[frases[a].start():frases[b].end()].strip()
        if (a > 0 and re.match(r"(?i)^(o mesmo|essa|esse|esses|essas|tais|isso|isto)\b", nuclear)
                and frases[b].end() - frases[a-1].start() <= 1200):
            a -= 1
        janela = texto[frases[a].start():frases[b].end()].strip()
        # Hipóteses compostas precisam das frases do mesmo parágrafo, sem atravessar
        # cabeçalhos de outros fármacos em tabelas de interações.
        termos = VerificadorFactualNLI._tokens_nucleares_medicamento(interagente or "")
        falta_interagente = bool(termos) and not any(t in normalizar_nome_medicamento(janela) for t in termos)
        if ((hipotese and ";" in hipotese) or falta_interagente) and "\n" in premissa:
            for paragrafo in re.split(r"\n[ \t]*\n|\n(?=[ \t]*[A-ZÀ-Ý][^\n:]{2,70}:[ \t])", premissa):
                normal = " ".join(paragrafo.split())
                cabecalhos = re.findall(r"(?m)^[ \t]*[A-ZÀ-Ý][a-zà-ÿ-]+[ \t]*$", paragrafo)
                menciona_interagente = not falta_interagente or any(t in normalizar_nome_medicamento(normal) for t in termos)
                if cit in normal and len(normal) <= 1200 and not cabecalhos and menciona_interagente:
                    janela = normal
                    break
        # O título documental dá sentido a itens elípticos de contraindicações.
        offset = 0
        titulo_ativo = None
        for linha in premissa.splitlines(keepends=True):
            if " ".join(premissa[:offset].split()).find(cit) >= 0:
                break
            if re.fullmatch(r"[ \t]*\d+\.[ \t]+[A-ZÁÉÍÓÚÂÊÔÃÕÇ /–-]+[ \t]*", linha.strip()):
                titulo_ativo = linha.strip()
            offset += len(linha)
        if titulo_ativo and "CONTRAINDICAÇÕES" in titulo_ativo and "CONTRAINDICAÇÕES" not in janela:
            janela = titulo_ativo + " " + janela
        return janela

    @staticmethod
    def _hipotese_da_candidata(candidata):
        efeito = candidata.efeito_clinico.strip().rstrip(".")
        par = f"{candidata.medicamento_principal} com {candidata.medicamento_interagente}"
        if re.fullmatch(r"administra[çc][aã]o concomitante contraindicada", efeito, re.I):
            return f"A administração concomitante de {par} é contraindicada."
        substituicoes = {"do":"o", "dos":"os", "da":"a", "das":"as", "de":""}
        m = re.match(r"(?i)^(aumento|redu[çc][aã]o|diminui[çc][aã]o) (do|dos|da|das|de) (.+)$", efeito)
        if m:
            verbo = "aumentar" if m[1].lower() == "aumento" else "reduzir"
            complemento = (substituicoes[m[2].lower()] + " " + m[3]).strip()
            complemento = re.sub(r"\be (do|dos|da|das)\b", lambda x:"e " + substituicoes[x[1]], complemento)
            return f"O uso concomitante de {par} pode {verbo} {complemento}."
        return candidata.efeito_clinico

    @staticmethod
    def _tokens_nucleares_medicamento(nome: str) -> List[str]:
        norm = normalizar_nome_medicamento(nome)
        ignorar = {
            "carbonato", "cloridrato", "sulfato", "cilexetila", "sodico", "sodica",
            "potassica", "potassico", "bissulfato", "maleato", "succinato", "tartarato",
            "de", "da", "do", "com", "oxalato", "hemifumarato", "besilato", "bromidrato"
        }
        return [t for t in norm.split() if len(t) >= 4 and t not in ignorar]

    def _verificar_presenca_interagente_na_premissa(
        self,
        medicamento_interagente: str,
        premissa_norm: str
    ) -> Tuple[bool, bool]:
        """
        Retorna `(encontrou_mencao, foi_por_classe_farmacologica)`.
        """
        tokens_med = self._tokens_nucleares_medicamento(medicamento_interagente)
        from src.contracts.identidade_medicamento import contem_expressao
        if any(contem_expressao(premissa_norm, tok) for tok in tokens_med):
            return True, False

        med_norm = normalizar_nome_medicamento(medicamento_interagente)
        for chave_med, classes in SINONIMOS_CLASSE_FARMACOLOGICA_NLI.items():
            if chave_med in med_norm or any(t == chave_med for t in tokens_med):
                if any(normalizar_nome_medicamento(cl) in premissa_norm for cl in classes):
                    return True, True

        return False, False

    def verificar_candidata(
        self,
        candidata: RelacaoExtraidaCandidata,
        premissa_texto: str,
        id_bula: str = "desconhecido",
        nome_arquivo: str = "desconhecido.txt",
        offsets_fonte: Optional[List[int]] = None
    ) -> ResultadoAuditoriaNLIDetalhado:
        """
        Executa a checagem NLI entre a `premissa_texto` recuperada da bula e a `candidata` extraída.
        """
        if self.backend == "transformers":
            # Não inserir a citação na hipótese: isso favoreceria aprovação por cópia lexical.
            hipotese = self._hipotese_da_candidata(candidata)
            premissa_modelo = self._janela_da_citacao(premissa_texto, candidata.mencao_literal, hipotese, candidata.medicamento_interagente)
            # Metadado vinculado pelo backend, sem usar o nome principal proposto pelo gerador.
            if nome_arquivo != "desconhecido.txt" and re.match(r"^\d+_", Path(nome_arquivo).name):
                titular = re.sub(r"^\d+_", "", Path(nome_arquivo).stem)
                titular = re.sub(r"_(paciente|profissional)$", "", titular).replace("_", " ")
                premissa_modelo = f"Trecho da bula de {titular}: {premissa_modelo}"
            scores = self._inferir(premissa_modelo, hipotese)
            label = max(scores, key=scores.get)
            classe = {"entailment": ClassificacaoNLI.SUSTENTADA,
                      "neutral": ClassificacaoNLI.NEUTRA,
                      "contradiction": ClassificacaoNLI.CONTRADITA}[label]
            if classe == ClassificacaoNLI.SUSTENTADA and scores[label] < float(os.getenv("NLI_THRESHOLD", "0.75")):
                classe = ClassificacaoNLI.NEUTRA
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=VerificacaoNLIItem(
                    id_candidato=candidata.id_candidato, premissa_texto=premissa_modelo,
                    hipotese_texto=hipotese, classificacao=classe, score_confianca=scores[label],
                    justificativa_coerencia=f"Inferência {self.versao_modelo}; probabilidades={scores}"
                ), id_bula=id_bula, nome_arquivo=nome_arquivo, span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0], versao_modelo_nli=self.versao_modelo
            )
        premissa_limpa = (premissa_texto or "").strip()
        premissa_norm = normalizar_nome_medicamento(premissa_limpa)
        hipotese_texto = (
            f"O medicamento {candidata.medicamento_principal} interage com "
            f"{candidata.medicamento_interagente}: {candidata.efeito_clinico} "
            f"(citação: {candidata.mencao_literal})"
        )
        hipotese_norm = normalizar_nome_medicamento(hipotese_texto)

        if not premissa_limpa:
            item = VerificacaoNLIItem(
                id_candidato=candidata.id_candidato,
                premissa_texto="",
                hipotese_texto=hipotese_texto,
                classificacao=ClassificacaoNLI.NEUTRA,
                score_confianca=0.99,
                justificativa_coerencia="Premissa documental vazia; impossível sustentar a hipótese."
            )
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=item,
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0]
            )

        # 1. Checar CONTRADIÇÃO explícita: premissa nega interações ou nega efeito enquanto hipótese afirma risco
        premissa_nega = bool(self.PADRAO_NEGACAO_INTERACAO.search(premissa_limpa))
        hipotese_afirma = bool(self.PADRAO_AFIRMACAO_INTERACAO_HIPOTESE.search(hipotese_texto))
        ausencia_de_relato = bool(re.search(r"n[aã]o foram relatadas", premissa_limpa, re.IGNORECASE))
        if ausencia_de_relato:
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=VerificacaoNLIItem(id_candidato=candidata.id_candidato, premissa_texto=premissa_limpa,
                    hipotese_texto=hipotese_texto, classificacao=ClassificacaoNLI.NEUTRA, score_confianca=0.0,
                    justificativa_coerencia="Dummy: ausência de relatos não comprova ausência de interação."),
                id_bula=id_bula, nome_arquivo=nome_arquivo, span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0])
        if premissa_nega and hipotese_afirma:
            item = VerificacaoNLIItem(
                id_candidato=candidata.id_candidato,
                premissa_texto=premissa_limpa,
                hipotese_texto=hipotese_texto,
                classificacao=ClassificacaoNLI.CONTRADITA,
                score_confianca=0.97,
                justificativa_coerencia=(
                    "CONTRADIÇÃO FACTUAL: A premissa documental declara explicitamente ausência de "
                    "interação medicamentosa, contradizendo a hipótese de interação adversa."
                )
            )
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=item,
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0]
            )

        # Checar contradição direcional de efeito (ex.: premissa diz "aumentar os níveis" e hipótese diz "reduzir drasticamente os níveis")
        if (
            ("aumentar os niveis" in premissa_norm or "aumento dos niveis" in premissa_norm)
            and ("reduz os niveis" in hipotese_norm or "diminui os niveis" in hipotese_norm or "queda dos niveis" in hipotese_norm)
            and "aument" not in normalizar_nome_medicamento(candidata.efeito_clinico)
        ):
            item = VerificacaoNLIItem(
                id_candidato=candidata.id_candidato,
                premissa_texto=premissa_limpa,
                hipotese_texto=hipotese_texto,
                classificacao=ClassificacaoNLI.CONTRADITA,
                score_confianca=0.95,
                justificativa_coerencia=(
                    "CONTRADIÇÃO DE EFEITO CLÍNICO: A premissa descreve aumento dos níveis plasmáticos, "
                    "mas a hipótese afirma redução/queda dos níveis."
                )
            )
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=item,
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0]
            )

        # 2. Verificar se o medicamento interagente (ou sua classe farmacológica) consta na premissa
        tem_interagente, por_classe = self._verificar_presenca_interagente_na_premissa(
            candidata.medicamento_interagente,
            premissa_norm
        )
        if not tem_interagente:
            item = VerificacaoNLIItem(
                id_candidato=candidata.id_candidato,
                premissa_texto=premissa_limpa,
                hipotese_texto=hipotese_texto,
                classificacao=ClassificacaoNLI.NEUTRA,
                score_confianca=0.94,
                justificativa_coerencia=(
                    f"NEUTRALIDADE DOCUMENTAL: A premissa não menciona '{candidata.medicamento_interagente}' "
                    "nem sua classe terapêutica; a hipótese extrapola o conteúdo do trecho."
                )
            )
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=item,
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0]
            )

        # 3. Verificar sobreposição semântica do efeito clínico com a premissa
        efeito_norm = normalizar_nome_medicamento(candidata.efeito_clinico)
        tokens_efeito = [
            t for t in efeito_norm.split()
            if len(t) >= 5 and t not in ("interacao", "documentada", "entre", "medicamento", "quando", "administrado")
        ]
        tokens_cobertos = [t for t in tokens_efeito if t[:5] in premissa_norm]
        taxa_sobreposicao = (len(tokens_cobertos) / len(tokens_efeito)) if tokens_efeito else 0.0

        if taxa_sobreposicao >= 0.25:
            item = VerificacaoNLIItem(
                id_candidato=candidata.id_candidato,
                premissa_texto=premissa_limpa,
                hipotese_texto=hipotese_texto,
                classificacao=ClassificacaoNLI.SUSTENTADA,
                score_confianca=round(min(0.99, 0.85 + 0.14 * taxa_sobreposicao), 4),
                justificativa_coerencia=(
                    "SUSTENTAÇÃO FACTUAL CONFIRMADA: O interagente "
                    f"({'por classe farmacológica' if por_classe else 'por menção direta'}) e os "
                    f"efeitos clínicos ({', '.join(tokens_cobertos[:5])}) estão literalmente ancorados na premissa."
                )
            )
            return ResultadoAuditoriaNLIDetalhado(
                verificacao=item,
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                span_origem_id=candidata.span_origem_id,
                offsets_fonte=offsets_fonte or [0, 0],
                correspondencia_por_classe_farmacologica=por_classe
            )

        item = VerificacaoNLIItem(
            id_candidato=candidata.id_candidato,
            premissa_texto=premissa_limpa,
            hipotese_texto=hipotese_texto,
            classificacao=ClassificacaoNLI.NEUTRA,
            score_confianca=0.88,
            justificativa_coerencia=(
                "NEUTRALIDADE POR EFEITO NÃO SUPORTADO: Embora o medicamento seja citado, "
                "o efeito clínico afirmado na hipótese não encontra respaldo lexical/semântico na premissa."
            )
        )
        return ResultadoAuditoriaNLIDetalhado(
            verificacao=item,
            id_bula=id_bula,
            nome_arquivo=nome_arquivo,
            span_origem_id=candidata.span_origem_id,
            offsets_fonte=offsets_fonte or [0, 0],
            correspondencia_por_classe_farmacologica=por_classe
        )

    @classmethod
    def obter_casos_controle_portugues(cls) -> List[CasoControleNLIPortugues]:
        """
        Retorna os casos controlados em português cobrindo as 3 classes NLI (`SUSTENTADA`,
        `CONTRADITA`, `NEUTRA`) com vínculos exatos às bulas do acervo (`t60`).
        """
        return [
            CasoControleNLIPortugues(
                id_caso="nli_ctrl_01_sustentada_direta",
                classe_esperada=ClassificacaoNLI.SUSTENTADA,
                id_bula="100290226_profissional",
                nome_arquivo="100290226_etoricoxibe_profissional.txt",
                span_id="100290226_profissional_span_100290226_006_p7",
                offsets=[51788, 52658],
                premissa_documental=(
                    "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos "
                    "da COX-2 podem aumentar os níveis plasmáticos de lítio. Essa interação deve "
                    "ser considerada quando etoricoxibe for administrado concomitantemente com lítio."
                ),
                candidata_avaliada=RelacaoExtraidaCandidata(
                    id_candidato="cand_ctrl_01",
                    medicamento_principal="etoricoxibe",
                    medicamento_interagente="carbonato de litio",
                    mencao_literal=(
                        "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos "
                        "da COX-2 podem aumentar os níveis plasmáticos de lítio."
                    ),
                    efeito_clinico="Aumento dos níveis plasmáticos de lítio quando administrado concomitantemente com etoricoxibe.",
                    severidade_preliminar=SeveridadeInteracao.MODERADA,
                    span_origem_id="100290226_profissional_span_100290226_006_p7"
                ),
                explicacao_ouro="Sustentação direta: o trecho da Seção 6 da bula de Etoricoxibe afirma literalmente o aumento dos níveis plasmáticos de lítio."
            ),
            CasoControleNLIPortugues(
                id_caso="nli_ctrl_02_sustentada_por_classe",
                classe_esperada=ClassificacaoNLI.SUSTENTADA,
                id_bula="100330177_profissional",
                nome_arquivo="100330177_CANDESARTANA_CILEXETILA_HIDROCLOROTIAZIDA_profissional.txt",
                span_id="100330177_profissional_span_100330177_006_p1",
                offsets=[25372, 25489],
                premissa_documental=(
                    "O uso combinado de inibidores da ECA, bloqueadores de receptores de angiotensina II "
                    "ou alisquireno está associado com maior risco de hipotensão, hipercalemia e "
                    "alterações na função renal."
                ),
                candidata_avaliada=RelacaoExtraidaCandidata(
                    id_candidato="cand_ctrl_02",
                    medicamento_principal="candesartana cilexetila hidroclorotiazida",
                    medicamento_interagente="captopril",
                    mencao_literal=(
                        "O uso combinado de inibidores da ECA, bloqueadores de receptores de angiotensina II "
                        "ou alisquireno está associado com maior risco de hipotensão, hipercalemia e alterações na função renal."
                    ),
                    efeito_clinico="Maior risco de hipotensão, hipercalemia e alterações na função renal.",
                    severidade_preliminar=SeveridadeInteracao.GRAVE,
                    span_origem_id="100330177_profissional_span_100330177_006_p1"
                ),
                explicacao_ouro="Sustentação por classe farmacológica: Captopril é inibidor da ECA e o efeito clínico está literalmente expresso na premissa."
            ),
            CasoControleNLIPortugues(
                id_caso="nli_ctrl_03_neutra_ausencia_relato",
                classe_esperada=ClassificacaoNLI.NEUTRA,
                id_bula="100630269_profissional",
                nome_arquivo="100630269_mupirocina_profissional.txt",
                span_id="100630269_profissional_span_100630269_006_p1",
                offsets=[10739, 10812],
                premissa_documental="Não foram relatadas interações medicamentosas com o uso da mupirocina.",
                candidata_avaliada=RelacaoExtraidaCandidata(
                    id_candidato="cand_ctrl_03",
                    medicamento_principal="mupirocina",
                    medicamento_interagente="desloratadina",
                    mencao_literal="Não foram relatadas interações medicamentosas com o uso da mupirocina.",
                    efeito_clinico="Aumenta o risco de toxicidade sistêmica grave quando usada com desloratadina.",
                    severidade_preliminar=SeveridadeInteracao.GRAVE,
                    span_origem_id="100630269_profissional_span_100630269_006_p1"
                ),
                explicacao_ouro="Ausência de relatos não nega a possibilidade de interação: hipótese não sustentada, neutra."
            ),
            CasoControleNLIPortugues(
                id_caso="nli_ctrl_04_neutra_terceiro_nao_mencionado",
                classe_esperada=ClassificacaoNLI.NEUTRA,
                id_bula="100290226_profissional",
                nome_arquivo="100290226_etoricoxibe_profissional.txt",
                span_id="100290226_profissional_span_100290226_006_p7",
                offsets=[51788, 52658],
                premissa_documental=(
                    "Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos "
                    "da COX-2 podem aumentar os níveis plasmáticos de lítio."
                ),
                candidata_avaliada=RelacaoExtraidaCandidata(
                    id_candidato="cand_ctrl_04",
                    medicamento_principal="etoricoxibe",
                    medicamento_interagente="metformina",
                    mencao_literal="Lítio: relatos sugerem que os AINEs não seletivos e os inibidores seletivos da COX-2 podem aumentar os níveis plasmáticos de lítio.",
                    efeito_clinico="Acidose láctica severa por interação com metformina.",
                    severidade_preliminar=SeveridadeInteracao.GRAVE,
                    span_origem_id="100290226_profissional_span_100290226_006_p7"
                ),
                explicacao_ouro="Neutralidade: a premissa trata exclusivamente de Lítio e não faz qualquer menção à Metformina."
            )
        ]

    def avaliar_adequacao_portugues(self) -> Dict[str, Any]:
        """Executa o benchmark controlado das 3 classes NLI em português (`t60`)."""
        casos = self.obter_casos_controle_portugues()
        base = casos[0]
        casos.append(base.model_copy(update={
            "id_caso": "nli_ctrl_05_contradita_direcao",
            "classe_esperada": ClassificacaoNLI.CONTRADITA,
            "candidata_avaliada": base.candidata_avaliada.model_copy(update={
                "id_candidato": "cand_ctrl_05", "efeito_clinico": "O uso de etoricoxibe reduz os níveis plasmáticos de lítio."}),
            "explicacao_ouro": "A premissa descreve aumento dos níveis, não redução."
        }))
        resultados = []
        acertos = 0
        for caso in casos:
            res = self.verificar_candidata(
                candidata=caso.candidata_avaliada,
                premissa_texto=caso.premissa_documental,
                id_bula=caso.id_bula,
                nome_arquivo=caso.nome_arquivo,
                offsets_fonte=caso.offsets
            )
            acertou = (res.verificacao.classificacao == caso.classe_esperada)
            if acertou:
                acertos += 1
            resultados.append({
                "id_caso": caso.id_caso,
                "id_bula": caso.id_bula,
                "nome_arquivo": caso.nome_arquivo,
                "span_id": caso.span_id,
                "offsets": caso.offsets,
                "classe_esperada": caso.classe_esperada.value,
                "classe_obtida": res.verificacao.classificacao.value,
                "score_confianca": res.verificacao.score_confianca,
                "acertou": acertou,
                "justificativa": res.verificacao.justificativa_coerencia
            })

        return {
            "versao_modelo_nli": self.versao_modelo,
            "versao_prompt_nli": VERSAO_PROMPT_NLI,
            "total_casos_avaliados": len(casos),
            "acertos": acertos,
            "acuracia_portugues": round(acertos / len(casos), 4) if casos else 0.0,
            "limitacao_pre_rag": LIMITACAO_ARQUITETURAL_NLI_PRE_RAG,
            "casos": resultados
        }
