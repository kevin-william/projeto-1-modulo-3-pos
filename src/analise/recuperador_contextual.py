"""
Serviço de Recuperação Contextual de Evidências, Expansão Pai e Cobertura Documental.
Atende à Tarefa t54 da Etapa 05 (Validar índice derivado e recuperação contextual).

Responsabilidades:
1. Recuperar spans filhos do índice FAISS derivado (`IndiceDerivadoPiloto`) aplicando
   transformação de consulta (`TransformadorConsultaRAG`) homologada na Tarefa t52.
2. Expandir cada span filho por fonte, offsets exatos e contexto pai (`bloco_pai`),
   reconstruindo janelas completas diretamente do índice ou do arquivo TXT original.
3. Distinguir explicitamente no contrato de saída:
   - `BUSCA_VETORIAL_DERIVADA`: recuperação direta do span filho no índice derivado
   - `EXPANSAO_CONTEXTO_PAI`: span filho expandido até o bloco pai / fronteiras bilaterais
   - `LEITURA_AMPLIADA_FONTE`: leitura ampliada da fonte original ou bula irmã quando o
     manifesto registra `SEM_SELECAO_JEV` ou exige revisão complementar
   - `FALLBACK_FAISS_LEGADO`: consulta de fallback nos 4 índices FAISS legados das 700 fontes
4. Filtrar os resultados estritamente pelos pares da lista atual de medicamentos do usuário,
   descartando ou isolando menções a fármacos de terceiros fora da lista ativa.
5. Garantir segurança epistêmica: nenhuma ausência de trecho recuperado comprova ausência
   de interação (`StatusVerificacaoPar.INCONCLUSIVO` / `FALTA_DE_EVIDENCIA_DOCUMENTAL`).
"""

from enum import Enum
from itertools import combinations
from pathlib import Path
import re
import unicodedata
import hashlib
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from src.contracts.enums import (
    StatusVerificacaoPar,
    MotivoInconclusivo
)
from src.contracts.common import (
    gerar_chave_par,
    normalizar_nome_medicamento
)
from src.preparo.piloto_rotulagem import TXT_DIR_PADRAO
from src.preparo.processador_texto import ProcessadorTextoBula
from src.preparo.indice_derivado_piloto import (
    IndiceDerivadoPiloto,
    StatusCoberturaFonte,
    RegistroCoberturaFonte,
    GeradorEmbeddingsBula
)
from src.preparo.indices_faiss_legados import LeitorIndicesFaissLegados
from src.analise.diagnostico_recuperacao import (
    DiagnosticadorRecuperacaoRAG,
    TecnicaTransformacaoConsulta
)


AVISO_EPISTEMICO_PADRAO = (
    "Nenhuma ausência de trecho recuperado comprova ausência farmacológica de interação; "
    "indica exclusivamente ausência de menção explícita nos trechos documentais avaliados."
)


class ModalidadeRecuperacao(str, Enum):
    """Distingue a origem e o mecanismo de obtenção de cada evidência documental."""
    BUSCA_VETORIAL_DERIVADA = "BUSCA_VETORIAL_DERIVADA"
    EXPANSAO_CONTEXTO_PAI = "EXPANSAO_CONTEXTO_PAI"
    LEITURA_AMPLIADA_FONTE = "LEITURA_AMPLIADA_FONTE"
    FALLBACK_FAISS_LEGADO = "FALLBACK_FAISS_LEGADO"


class EvidenciaContextualRecuperada(BaseModel):
    """Evidência recuperada com proveniência completa, offsets filhos/pais e modalidade explícita."""
    id_evidencia: str
    modalidade_recuperacao: ModalidadeRecuperacao
    span_id: str
    id_bula: str
    nome_arquivo: str
    medicamento_fonte: str
    medicamento_fonte_norm: str
    tipo_bula: str
    offset_filho_inicio: int
    offset_filho_fim: int
    texto_filho: str
    bloco_pai_id: Optional[str] = None
    offset_expandido_inicio: int
    offset_expandido_fim: int
    texto_contexto_expandido: str
    titulo_secao: Optional[str] = None
    score_busca: float
    presente_no_faiss_legado: bool
    sha256_fonte: str
    versao_segmentacao: str
    versao_politica_jev: str
    pares_lista_atual_relacionados: List[str] = Field(default_factory=list)
    mencoes_terceiros_filtradas: List[str] = Field(
        default_factory=list,
        description="Outros medicamentos citados no mesmo bloco que NÃO pertencem à lista atual do usuário"
    )


class CoberturaParRecuperacao(BaseModel):
    """Resultado de recuperação e cobertura documental para um par específico da lista atual."""
    chave_par: str
    medicamento_a_norm: str
    medicamento_b_norm: str
    status_preliminar_cobertura: StatusVerificacaoPar
    motivo_inconclusivo: Optional[MotivoInconclusivo] = None
    fontes_consultadas: List[str] = Field(default_factory=list)
    modalidades_acionadas: List[ModalidadeRecuperacao] = Field(default_factory=list)
    evidencias_recuperadas: List[EvidenciaContextualRecuperada] = Field(default_factory=list)
    limitacoes_cobertura: List[str] = Field(default_factory=list)
    aviso_epistemico: str = AVISO_EPISTEMICO_PADRAO


class ResultadoRecuperacaoContextualLista(BaseModel):
    """Retorno consolidado da Tarefa t54 para a lista atual de medicamentos do usuário."""
    lista_medicamentos_atuais: List[str]
    lista_medicamentos_normalizados: List[str]
    pares_avaliados: List[CoberturaParRecuperacao]
    evidencias_filtradas_lista_atual: List[EvidenciaContextualRecuperada]
    evidencias_descartadas_fora_da_lista: int = 0
    fontes_sem_selecao_jev_acionadas: List[str] = Field(default_factory=list)
    fallbacks_faiss_legado_acionados: int = 0
    tecnica_transformacao_consulta: TecnicaTransformacaoConsulta = (
        TecnicaTransformacaoConsulta.EXPANSAO_MULTI_QUERY
    )


class RecuperadorEvidenciasContextuais:
    """
    Serviço compartilhado de recuperação contextual (Pipeline 2B / Especialista RAG):
    - Consulta o índice FAISS derivado do piloto com transformação de consulta
    - Expande filhos até o contexto pai ou lê offsets direto da fonte TXT
    - Aciona leitura ampliada de fonte quando o manifesto indica `SEM_SELECAO_JEV`
    - Aciona fallback no FAISS legado de 700 fontes quando aplicável
    - Filtra resultados estritamente pelos pares da lista atual do usuário
    """

    # Vocabulário conhecido de fármacos de referência para identificar menções a terceiros fora da lista
    FARMACOS_CONHECIDOS_REFERENCIA = (
        "varfarina", "rifampicina", "metotrexato", "litio", "acido acetilsalicilico",
        "etinilestradiol", "digoxina", "prednisona", "cetoconazol", "paroxetina",
        "fluoxetina", "fluvoxamina", "quinidina", "amitriptilina", "tizanidina",
        "teofilina", "cafeina", "probenecida", "omeprazol", "duloxetina",
        "clopidogrel", "diazepam", "voriconazol", "claritromicina", "rilpivirina",
        "carbamazepina", "ciclosporina", "sirolimo", "tensirolimo", "everolimo",
        "anlodipino", "clonazepam", "dissulfiram", "secnidazol", "captopril",
        "candesartana", "hidroclorotiazida", "etoricoxibe", "ciprofloxacino",
        "desloratadina", "galantamina", "mupirocina", "aciclovir", "quetiapina"
    )

    SINONIMOS_E_CLASSES_MEDICAMENTOS: Dict[str, Tuple[str, ...]] = {
        "varfarina": ("varfarina", "anticoagulantes orais", "anticoagulante", "marevan"),
        "acido acetilsalicilico": ("acido acetilsalicilico", "aspirina", "aas", "antiplaquetaria", "aines"),
        "captopril": ("captopril", "inibidores da eca", "inibidores da enzima conversora de angiotensina"),
        "candesartana cilexetila hidroclorotiazida": (
            "candesartana", "hidroclorotiazida", "bloqueadores do receptor de angiotensina",
            "bras", "diureticos", "diuretico"
        ),
        "hidroclorotiazida": ("hidroclorotiazida", "diureticos", "diuretico tiazidico"),
        "carbonato de litio": ("litio", "carbonato de litio"),
        "litio": ("litio", "carbonato de litio"),
        "cloridrato de ciprofloxacino": ("ciprofloxacino", "cloridrato de ciprofloxacino", "quinolonas"),
        "cloridrato de amitriptilina": ("amitriptilina", "cloridrato de amitriptilina", "antidepressivos triciclicos"),
        "bromidrato de galantamina": ("galantamina", "bromidrato de galantamina", "inibidores da colinesterase"),
        "besilato de anlodipino": ("anlodipino", "besilato de anlodipino"),
        "hemifumarato de quetiapina": ("quetiapina", "hemifumarato de quetiapina", "neurolepticos", "antipsicoticos"),
        "anticoncepcional oral": ("anticoncepcionais orais", "anticoncepcional oral", "etinilestradiol", "noretisterona"),
        "dissulfiram": ("dissulfiram", "antietanol"),
        "diazepam": ("diazepam", "benzodiazepinicos"),
        "clonazepam": ("clonazepam", "benzodiazepinicos"),
    }

    def __init__(
        self,
        indice_derivado: Optional[IndiceDerivadoPiloto] = None,
        diagnosticador_rag: Optional[DiagnosticadorRecuperacaoRAG] = None,
        leitor_faiss_legado: Optional[LeitorIndicesFaissLegados] = None,
        diretorio_txt: Path = TXT_DIR_PADRAO
    ):
        self.indice = indice_derivado or IndiceDerivadoPiloto()
        self.indice.carregar()
        self.leitor_legado = leitor_faiss_legado or LeitorIndicesFaissLegados()
        self.diagnosticador = diagnosticador_rag or DiagnosticadorRecuperacaoRAG(
            indice_derivado=self.indice,
            leitor_faiss_legado=self.leitor_legado
        )
        self.diretorio_txt = diretorio_txt

    @classmethod
    def _obter_termos_busca_medicamento(cls, med_norm: str) -> List[str]:
        """Retorna o nome normalizado, núcleo do princípio ativo e termos de classe equivalentes."""
        termos: List[str] = [med_norm]
        for chave, sinonimos in cls.SINONIMOS_E_CLASSES_MEDICAMENTOS.items():
            from src.contracts.identidade_medicamento import fonte_compativel
            if fonte_compativel(chave, med_norm):
                termos.extend(sinonimos)

        # Extrair palavra principal quando precedida de sal (ex: 'cloridrato de X' -> 'X')
        partes = [
            p for p in med_norm.split()
            if p not in ("cloridrato", "bromidrato", "besilato", "hemifumarato", "oxalato", "carbonato", "de", "da", "do")
            and len(p) >= 4
        ]
        termos.extend(partes)
        # Remover duplicatas mantendo ordem
        vistos: Set[str] = set()
        unicos: List[str] = []
        for t in termos:
            tn = GeradorEmbeddingsBula._normalizar_texto(t)
            if tn and tn not in vistos:
                vistos.add(tn)
                unicos.append(tn)
        return unicos

    @classmethod
    def _texto_menciona_medicamento_ou_classe(cls, texto: str, med_norm: str) -> bool:
        """Verifica se o texto expandido menciona o medicamento ou sua classe farmacológica direta."""
        texto_norm = GeradorEmbeddingsBula._normalizar_texto(texto)
        termos = cls._obter_termos_busca_medicamento(med_norm)
        from src.contracts.identidade_medicamento import contem_expressao
        return any(contem_expressao(texto_norm, t) for t in termos)

    @classmethod
    def _identificar_mencoes_terceiros(
        cls,
        texto: str,
        lista_atual_norm: List[str]
    ) -> List[str]:
        """
        Identifica medicamentos citados no texto que NÃO fazem parte da lista atual do usuário,
        para que sejam isolados e nunca vazem como pares ativos na resposta final.
        """
        texto_norm = GeradorEmbeddingsBula._normalizar_texto(texto)
        termos_lista_atual: Set[str] = set()
        for m in lista_atual_norm:
            termos_lista_atual.update(cls._obter_termos_busca_medicamento(m))

        terceiros: List[str] = []
        for farmaco in cls.FARMACOS_CONHECIDOS_REFERENCIA:
            if farmaco in texto_norm:
                if not any(farmaco in t or t in farmaco for t in termos_lista_atual):
                    terceiros.append(farmaco)
        return sorted(set(terceiros))

    def expandir_span_por_fonte_e_contexto_pai(
        self,
        item_chunk: Dict[str, Any],
        expandir_contexto_pai: bool = True
    ) -> Tuple[int, int, str, ModalidadeRecuperacao]:
        """
        Expande um span filho recuperado do índice derivado usando o `texto_bloco_pai`
        ou releitura por offsets no arquivo TXT original da fonte.
        """
        if not expandir_contexto_pai:
            return (
                item_chunk["offset_inicio"],
                item_chunk["offset_fim"],
                item_chunk["texto"],
                ModalidadeRecuperacao.BUSCA_VETORIAL_DERIVADA
            )

        ini_pai = item_chunk.get("offset_pai_inicio", item_chunk["offset_inicio"])
        fim_pai = item_chunk.get("offset_pai_fim", item_chunk["offset_fim"])
        txt_pai = item_chunk.get("texto_bloco_pai") or ""

        # Se o arquivo original existir na base local, validar/extrair por offset exato
        caminho_fonte = self.diretorio_txt / item_chunk["nome_arquivo"]
        if caminho_fonte.exists() and fim_pai > ini_pai:
            try:
                conteudo = caminho_fonte.read_text(encoding="utf-8", errors="replace")
                if fim_pai <= len(conteudo):
                    txt_pai = conteudo[ini_pai:fim_pai]
            except Exception:
                pass

        if not txt_pai:
            txt_pai = item_chunk["texto"]

        modalidade = (
            ModalidadeRecuperacao.EXPANSAO_CONTEXTO_PAI
            if (fim_pai - ini_pai) > (item_chunk["offset_fim"] - item_chunk["offset_inicio"])
            else ModalidadeRecuperacao.BUSCA_VETORIAL_DERIVADA
        )
        return ini_pai, fim_pai, txt_pai, modalidade

    def executar_leitura_ampliada_fonte(
        self,
        registro_cobertura: RegistroCoberturaFonte,
        outro_med_norm: str
    ) -> List[EvidenciaContextualRecuperada]:
        """
        Acionado quando um documento consta no manifesto como `SEM_SELECAO_JEV` (nenhum span
        indexado no FAISS derivado) ou requer revisão ampliada: lê a fonte original e/ou sua
        bula irmã profissional para garantir que o documento jamais desapareça silenciosamente.
        """
        evidencias_ampliadas: List[EvidenciaContextualRecuperada] = []
        arquivos_para_ler = [registro_cobertura.nome_arquivo]
        if registro_cobertura.bula_irma_disponivel:
            arquivos_para_ler.append(registro_cobertura.bula_irma_disponivel)

        for idx_arq, nome_arq in enumerate(arquivos_para_ler):
            caminho = self.diretorio_txt / nome_arq
            if not caminho.exists():
                continue

            doc = ProcessadorTextoBula.processar_texto(caminho)
            if not doc.eh_valido:
                continue

            # Procurar seção de interações ou menção ao outro medicamento/classe
            for sp in doc.spans:
                titulo_lower = (sp.titulo_secao or "").lower()
                menciona_outro = self._texto_menciona_medicamento_ou_classe(sp.texto, outro_med_norm)
                eh_secao_interacao = "intera" in titulo_lower or "interações medicamentosas" in sp.texto.lower()

                if menciona_outro or eh_secao_interacao:
                    evidencias_ampliadas.append(EvidenciaContextualRecuperada(
                        id_evidencia=f"evid_ampliada_{doc.metadata.id_registro}_{idx_arq}_{sp.span_id}",
                        modalidade_recuperacao=ModalidadeRecuperacao.LEITURA_AMPLIADA_FONTE,
                        span_id=sp.span_id,
                        id_bula=doc.metadata.id_registro,
                        nome_arquivo=nome_arq,
                        medicamento_fonte=registro_cobertura.medicamento,
                        medicamento_fonte_norm=registro_cobertura.medicamento_normalizado,
                        tipo_bula=doc.metadata.tipo_bula.value,
                        offset_filho_inicio=sp.offset_inicio,
                        offset_filho_fim=sp.offset_inicio + min(len(sp.texto), 600),
                        texto_filho=sp.texto[:600],
                        bloco_pai_id=sp.span_id,
                        offset_expandido_inicio=sp.offset_inicio,
                        offset_expandido_fim=sp.offset_inicio + min(len(sp.texto), 2400),
                        texto_contexto_expandido=sp.texto[:2400],
                        titulo_secao=sp.titulo_secao,
                        score_busca=0.50 if menciona_outro else 0.35,
                        presente_no_faiss_legado=registro_cobertura.presente_no_faiss_legado,
                        sha256_fonte=doc.metadata.sha256_hash,
                        versao_segmentacao=registro_cobertura.versao_segmentacao,
                        versao_politica_jev=registro_cobertura.versao_politica_jev,
                        pares_lista_atual_relacionados=[
                            gerar_chave_par(registro_cobertura.medicamento_normalizado, outro_med_norm)
                        ],
                        mencoes_terceiros_filtradas=[]
                    ))

        return evidencias_ampliadas

    def recuperar_janelas_da_fonte(self, registro, outro_med_norm, max_janelas=2):
        """Complemento lexical limitado por par; não depende do gabarito nem de termos do efeito."""
        caminho = (self.diretorio_txt / registro.nome_arquivo).resolve()
        if caminho.parent != self.diretorio_txt.resolve() or not caminho.is_file():
            return []
        texto = caminho.read_text(encoding="utf-8", errors="ignore")
        normal, mapa = [], []
        for i, char in enumerate(texto):
            for ch in unicodedata.normalize("NFD", char.lower()):
                if unicodedata.category(ch) != "Mn":
                    normal.append(ch)
                    mapa.append(i)
        normal = "".join(normal)
        candidatos = []
        for termo in self._obter_termos_busca_medicamento(outro_med_norm):
            padrao = r"(?<!\w)" + re.escape(termo).replace(r"\ ", r"\s+") + r"(?!\w)"
            for m in re.finditer(padrao, normal):
                posicao = mapa[m.start()]
                ini, fim = max(0, posicao - 650), min(len(texto), posicao + 1750)
                trecho = texto[ini:fim]
                entorno = normal[max(0, m.start()-200):m.end()+650]
                score = (2 * bool(re.search(r"concomitant|simult|associa|intera", entorno))
                         + 2 * ("%" in entorno) + bool(re.search(r"risco|toxic|absor|exposi", entorno)))
                candidatos.append((score, ini, fim, trecho))
        escolhidos = []
        for score, ini, fim, trecho in sorted(candidatos, key=lambda x:(-x[0], x[1])):
            if any(max(0, min(fim,b)-max(ini,a)) > .65 * min(fim-ini,b-a) for a,b in escolhidos):
                continue
            escolhidos.append((ini, fim))
            if len(escolhidos) == max_janelas:
                break
        resultado = []
        for ini, fim in escolhidos:
            ident = hashlib.sha256((registro.nome_arquivo + str(ini) + str(fim)).encode()).hexdigest()[:20]
            resultado.append(EvidenciaContextualRecuperada(
                id_evidencia="evid_lexical_" + ident, span_id="lexical_" + ident,
                modalidade_recuperacao=ModalidadeRecuperacao.LEITURA_AMPLIADA_FONTE,
                id_bula=registro.id_bula, nome_arquivo=registro.nome_arquivo,
                medicamento_fonte=registro.medicamento, medicamento_fonte_norm=registro.medicamento_normalizado,
                tipo_bula=registro.tipo_bula.value, offset_filho_inicio=ini, offset_filho_fim=fim,
                texto_filho=texto[ini:fim], offset_expandido_inicio=ini, offset_expandido_fim=fim,
                texto_contexto_expandido=texto[ini:fim], score_busca=.5,
                presente_no_faiss_legado=registro.presente_no_faiss_legado,
                sha256_fonte=hashlib.sha256(caminho.read_bytes()).hexdigest(),
                versao_segmentacao=registro.versao_segmentacao, versao_politica_jev=registro.versao_politica_jev,
                pares_lista_atual_relacionados=[gerar_chave_par(registro.medicamento_normalizado,outro_med_norm)]))
        return resultado

    def executar_fallback_faiss_legado(
        self,
        med_a_norm: str,
        med_b_norm: str,
        top_k: int = 3
    ) -> List[EvidenciaContextualRecuperada]:
        """
        Consulta os 4 índices FAISS legados de 700 fontes como fallback explícito quando
        um medicamento não está no piloto derivado de 40 bulas mas pode estar no acervo legado.
        """
        evidencias_fallback: List[EvidenciaContextualRecuperada] = []
        for med_foco, med_outro in ((med_a_norm, med_b_norm), (med_b_norm, med_a_norm)):
            try:
                hits = self.leitor_legado.buscar_por_termo_lexical(
                    termo=med_foco,
                    estrategia="paragrafo",
                    top_k=top_k * 3
                )
            except Exception:
                hits = []

            for h in hits:
                arq = h["arquivo_origem"]
                if med_foco.replace(" ", "_") not in arq.lower():
                    continue
                conteudo = h["conteudo"]
                if self._texto_menciona_medicamento_ou_classe(conteudo, med_outro) or "intera" in conteudo.lower():
                    evidencias_fallback.append(EvidenciaContextualRecuperada(
                        id_evidencia=f"evid_fallback_legado_{h['posicao']}",
                        modalidade_recuperacao=ModalidadeRecuperacao.FALLBACK_FAISS_LEGADO,
                        span_id=f"faiss_legado_paragrafo_{h['posicao']}",
                        id_bula=arq.split("_")[0] if "_" in arq else "legado",
                        nome_arquivo=arq,
                        medicamento_fonte=med_foco.upper(),
                        medicamento_fonte_norm=med_foco,
                        tipo_bula="profissional" if "profissional" in arq.lower() else "paciente",
                        offset_filho_inicio=0,
                        offset_filho_fim=len(conteudo),
                        texto_filho=conteudo[:500],
                        bloco_pai_id="faiss_legado_paragrafo",
                        offset_expandido_inicio=0,
                        offset_expandido_fim=len(conteudo),
                        texto_contexto_expandido=conteudo,
                        titulo_secao="Recuperado via Fallback FAISS Legado (700 fontes)",
                        score_busca=float(h["score"]),
                        presente_no_faiss_legado=True,
                        sha256_fonte="0" * 64,
                        versao_segmentacao="legado-v1",
                        versao_politica_jev="sem-jev-legado",
                        pares_lista_atual_relacionados=[gerar_chave_par(med_a_norm, med_b_norm)],
                        mencoes_terceiros_filtradas=[]
                    ))
                    if len(evidencias_fallback) >= top_k:
                        break

        return evidencias_fallback

    def recuperar_para_lista_medicamentos(
        self,
        lista_medicamentos: List[str],
        tecnica_transformacao: TecnicaTransformacaoConsulta = (
            TecnicaTransformacaoConsulta.EXPANSAO_MULTI_QUERY
        ),
        expandir_contexto_pai: bool = True,
        permitir_fallback_faiss_legado: bool = True,
        top_k_por_par: int = 5
    ) -> ResultadoRecuperacaoContextualLista:
        """
        Recupera evidências contextuais para todos os pares formados pela lista atual de
        medicamentos do usuário:
        - Filtra estritamente pelos pares da lista atual
        - Expande contexto pai por fonte/offset
        - Aciona leitura ampliada em documentos `SEM_SELECAO_JEV`
        - Trata cobertura insuficiente com `StatusVerificacaoPar.INCONCLUSIVO`, sem jamais
          equiparar ausência de trecho recuperado a prova de ausência de interação.
        """
        meds_norm_unicos: List[str] = []
        for m in lista_medicamentos:
            mn = normalizar_nome_medicamento(m)
            if mn and mn not in meds_norm_unicos:
                meds_norm_unicos.append(mn)

        pares_avaliados: List[CoberturaParRecuperacao] = []
        todas_evidencias_filtradas: Dict[str, EvidenciaContextualRecuperada] = {}
        evidencias_descartadas_fora_lista = 0
        fontes_sem_selecao_acionadas: Set[str] = set()
        fallbacks_acionados = 0

        for med_a, med_b in combinations(meds_norm_unicos, 2):
            chave_par = gerar_chave_par(med_a, med_b)
            cob_a = self.indice.obter_cobertura_medicamento(med_a)
            cob_b = self.indice.obter_cobertura_medicamento(med_b)

            fontes_consultadas: List[str] = [r.nome_arquivo for r in (cob_a + cob_b)]
            modalidades_par: Set[ModalidadeRecuperacao] = set()
            limitacoes_par: List[str] = []
            evidencias_par: List[EvidenciaContextualRecuperada] = []

            # 1. Verificar se algum documento no manifesto está como DOCUMENTO_INVALIDO
            invalidos = [
                r for r in (cob_a + cob_b)
                if r.status_cobertura == StatusCoberturaFonte.DOCUMENTO_INVALIDO
            ]
            if invalidos:
                for inv in invalidos:
                    limitacoes_par.append(
                        f"Documento '{inv.nome_arquivo}' marcado como inválido/corrompido no manifesto."
                    )

            # 2. Verificar documentos registrados como SEM_SELECAO_JEV (não desaparecem!)
            sem_selecao = [
                r for r in (cob_a + cob_b)
                if r.status_cobertura == StatusCoberturaFonte.SEM_SELECAO_JEV
            ]
            for reg_sem in sem_selecao:
                fontes_sem_selecao_acionadas.add(reg_sem.nome_arquivo)
                outro_med = med_b if reg_sem in cob_a else med_a
                evids_amp = self.executar_leitura_ampliada_fonte(reg_sem, outro_med)
                if evids_amp:
                    modalidades_par.add(ModalidadeRecuperacao.LEITURA_AMPLIADA_FONTE)
                    evidencias_par.extend(evids_amp)
                limitacoes_par.append(
                    f"Fonte '{reg_sem.nome_arquivo}' registrada com SEM_SELECAO_JEV no manifesto; "
                    f"acionado caminho '{reg_sem.caminho_revisao_ou_consulta_ampliada}'."
                )

            # 3. Buscar no índice vetorial derivado para o par (med_a, med_b)
            termos_a = " ".join(self._obter_termos_busca_medicamento(med_a)[:3])
            termos_b = " ".join(self._obter_termos_busca_medicamento(med_b)[:3])
            consulta_par = f"interação medicamentosa administração concomitante {med_a} {termos_a} com {med_b} {termos_b}"

            candidatos_brutos, _ = self.diagnosticador.executar_busca_com_tecnica(
                consulta=consulta_par,
                tecnica=tecnica_transformacao,
                top_k=top_k_por_par * 3,
                filtro_medicamentos_norm=[med_a, med_b]
            )

            for cand in candidatos_brutos:
                ini_exp, fim_exp, txt_exp, mod_exp = self.expandir_span_por_fonte_e_contexto_pai(
                    cand,
                    expandir_contexto_pai=expandir_contexto_pai
                )
                med_fonte_norm = cand["medicamento_normalizado"]
                # Determinar qual é o outro medicamento do par que deve ser verificado no texto
                from src.contracts.identidade_medicamento import fonte_compativel
                eh_fonte_a = fonte_compativel(med_a, med_fonte_norm)
                outro_med_alvo = med_b if eh_fonte_a else med_a

                # Filtragem estrita: o span filho ou seu bloco pai expandido menciona o outro medicamento/classe do par?
                menciona_no_filho = self._texto_menciona_medicamento_ou_classe(cand["texto"], outro_med_alvo)
                menciona_no_pai = self._texto_menciona_medicamento_ou_classe(txt_exp, outro_med_alvo)

                if not (menciona_no_filho or menciona_no_pai):
                    # Span pertence à bula de med_a ou med_b, mas fala apenas de outros medicamentos fora deste par
                    evidencias_descartadas_fora_lista += 1
                    continue

                mod_efetiva = (
                    ModalidadeRecuperacao.BUSCA_VETORIAL_DERIVADA
                    if menciona_no_filho and not expandir_contexto_pai
                    else mod_exp
                )
                modalidades_par.add(mod_efetiva)

                terceiros = self._identificar_mencoes_terceiros(
                    txt_exp,
                    lista_atual_norm=meds_norm_unicos
                )

                evid = EvidenciaContextualRecuperada(
                    id_evidencia=f"evid_{cand['span_id']}",
                    modalidade_recuperacao=mod_efetiva,
                    span_id=cand["span_id"],
                    id_bula=cand["id_bula"],
                    nome_arquivo=cand["nome_arquivo"],
                    medicamento_fonte=cand["medicamento"],
                    medicamento_fonte_norm=med_fonte_norm,
                    tipo_bula=cand["tipo_bula"],
                    offset_filho_inicio=cand["offset_inicio"],
                    offset_filho_fim=cand["offset_fim"],
                    texto_filho=cand["texto"],
                    bloco_pai_id=cand.get("bloco_pai"),
                    offset_expandido_inicio=ini_exp,
                    offset_expandido_fim=fim_exp,
                    texto_contexto_expandido=txt_exp,
                    titulo_secao=cand.get("titulo_secao"),
                    score_busca=cand["score"],
                    presente_no_faiss_legado=cand["presente_no_faiss_legado"],
                    sha256_fonte=cand["sha256_fonte"],
                    versao_segmentacao=cand["versao_segmentacao"],
                    versao_politica_jev=cand["versao_politica_jev"],
                    pares_lista_atual_relacionados=[chave_par],
                    mencoes_terceiros_filtradas=terceiros
                )
                evidencias_par.append(evid)
                if len(evidencias_par) >= top_k_por_par:
                    break

            # 4. Se uma das fontes não está no piloto derivado, tentar fallback no FAISS legado (700 fontes)
            if (not cob_a or not cob_b) and permitir_fallback_faiss_legado:
                evids_fb = self.executar_fallback_faiss_legado(med_a, med_b, top_k=2)
                if evids_fb:
                    fallbacks_acionados += 1
                    modalidades_par.add(ModalidadeRecuperacao.FALLBACK_FAISS_LEGADO)
                    evidencias_par.extend(evids_fb)
                    for efb in evids_fb:
                        if efb.nome_arquivo not in fontes_consultadas:
                            fontes_consultadas.append(efb.nome_arquivo)

            # Pais repetidos não devem consumir a janela inteira de recuperação.
            unicas = {}
            for evid in evidencias_par:
                unicas.setdefault((evid.nome_arquivo, evid.offset_expandido_inicio, evid.offset_expandido_fim), evid)
            evidencias_par = list(unicas.values())
            # Recuperação suplementar por nome do par em fontes conhecidas, inclusive fora da seção indexada.
            for registro in cob_a + cob_b:
                if registro.status_cobertura in (StatusCoberturaFonte.DOCUMENTO_INVALIDO, StatusCoberturaFonte.ARQUIVO_AUSENTE):
                    continue
                outro = med_b if registro in cob_a else med_a
                suplementares = self.recuperar_janelas_da_fonte(registro, outro)
                for evid in suplementares:
                    chave = (evid.nome_arquivo, evid.offset_expandido_inicio, evid.offset_expandido_fim)
                    if chave not in unicas:
                        unicas[chave] = evid
                        evidencias_par.append(evid)
                        modalidades_par.add(ModalidadeRecuperacao.LEITURA_AMPLIADA_FONTE)

            # 5. Determinar status preliminar de cobertura respeitando a regra epistêmica:
            # "nenhuma ausência de trecho comprova ausência de interação"
            if invalidos and not evidencias_par:
                status_cob = StatusVerificacaoPar.INCONCLUSIVO
                motivo_inc = MotivoInconclusivo.DOCUMENTO_CORROMPIDO_OU_CURTO
            elif not cob_a and not cob_b and not evidencias_par:
                status_cob = StatusVerificacaoPar.INCONCLUSIVO
                motivo_inc = MotivoInconclusivo.DOCUMENTO_NAO_ENCONTRADO
                limitacoes_par.append(
                    f"Nenhuma bula encontrada no manifesto do piloto nem no fallback legado para o par ({med_a}, {med_b})."
                )
            elif not cob_a or not cob_b:
                # Um dos medicamentos não tem bula própria no manifesto
                ausente = med_a if not cob_a else med_b
                limitacoes_par.append(
                    f"Cobertura unilateral: o item '{ausente}' não possui bula própria indexada no piloto; "
                    f"a verificação apoiou-se na bula do outro item do par."
                )
                if evidencias_par:
                    status_cob = StatusVerificacaoPar.INTERACAO_CONFIRMADA
                    motivo_inc = None
                else:
                    status_cob = StatusVerificacaoPar.INCONCLUSIVO
                    motivo_inc = MotivoInconclusivo.DOCUMENTO_NAO_ENCONTRADO
            elif evidencias_par:
                # Possui evidência documental direta relacionando o par (candidata à validação NLI na Pipeline 2B)
                evid_direta = any(
                    self._texto_menciona_medicamento_ou_classe(
                        ev.texto_contexto_expandido,
                        med_b if (med_a in ev.medicamento_fonte_norm or ev.medicamento_fonte_norm in med_a) else med_a
                    )
                    for ev in evidencias_par
                )
                if evid_direta:
                    status_cob = StatusVerificacaoPar.INTERACAO_CONFIRMADA
                    motivo_inc = None
                else:
                    status_cob = StatusVerificacaoPar.INCONCLUSIVO
                    motivo_inc = MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
                    limitacoes_par.append(
                        f"Leitura ampliada realizada para ({med_a}, {med_b}), mas não há menção "
                        f"cruzada explícita entre os dois medicamentos nos trechos avaliados."
                    )
            else:
                # Ambos têm bula no manifesto, mas nenhum trecho menciona o outro medicamento do par
                status_cob = StatusVerificacaoPar.INCONCLUSIVO
                motivo_inc = MotivoInconclusivo.FALTA_DE_EVIDENCIA_DOCUMENTAL
                limitacoes_par.append(
                    f"As bulas de '{med_a}' e '{med_b}' foram consultadas, porém nenhum trecho "
                    f"documenta interação direta entre ambos. Ausência de trecho não comprova ausência de interação."
                )

            for ev in evidencias_par:
                if ev.id_evidencia not in todas_evidencias_filtradas:
                    todas_evidencias_filtradas[ev.id_evidencia] = ev
                elif chave_par not in todas_evidencias_filtradas[ev.id_evidencia].pares_lista_atual_relacionados:
                    todas_evidencias_filtradas[ev.id_evidencia].pares_lista_atual_relacionados.append(chave_par)

            pares_avaliados.append(CoberturaParRecuperacao(
                chave_par=chave_par,
                medicamento_a_norm=min(med_a, med_b),
                medicamento_b_norm=max(med_a, med_b),
                status_preliminar_cobertura=status_cob,
                motivo_inconclusivo=motivo_inc,
                fontes_consultadas=sorted(set(fontes_consultadas)),
                modalidades_acionadas=sorted(modalidades_par, key=lambda m: m.value),
                evidencias_recuperadas=evidencias_par,
                limitacoes_cobertura=limitacoes_par,
                aviso_epistemico=AVISO_EPISTEMICO_PADRAO
            ))

        return ResultadoRecuperacaoContextualLista(
            lista_medicamentos_atuais=lista_medicamentos,
            lista_medicamentos_normalizados=meds_norm_unicos,
            pares_avaliados=pares_avaliados,
            evidencias_filtradas_lista_atual=list(todas_evidencias_filtradas.values()),
            evidencias_descartadas_fora_da_lista=evidencias_descartadas_fora_lista,
            fontes_sem_selecao_jev_acionadas=sorted(fontes_sem_selecao_acionadas),
            fallbacks_faiss_legado_acionados=fallbacks_acionados,
            tecnica_transformacao_consulta=tecnica_transformacao
        )
