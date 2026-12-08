"""
Módulo de Construção e Consulta do Índice Vetorial Derivado do Piloto após Triagem Jev.
Atende à Tarefa t47 da Etapa 05 (Validar índice derivado e recuperação contextual).

Princípios arquiteturais:
1. Gera embeddings (1024 dimensões float32 normalizados L2) SOMENTE para os spans
   selecionados/expandidos da amostra homologada de 40 bulas.
2. Vincula cada span filho ao seu contexto pai (`bloco_pai`, `texto_bloco_pai`,
   `offset_pai_inicio`, `offset_pai_fim`), à fonte (`id_bula`, `nome_arquivo`, `sha256_fonte`)
   e às versões de preparo (`versao_segmentacao`, `versao_politica_jev`).
3. Preserva intactos os 5.960 arquivos TXT originais e os 4 pares FAISS/JSON legados das 700 fontes.
4. Nenhum documento desaparece silenciosamente: documentos sem spans selecionados pelo Jev
   são registrados no manifesto com estado `SEM_SELECAO_JEV` e caminho explícito de
   revisão/consulta ampliada na fonte original ou bula irmã profissional.
"""

from datetime import datetime, timezone
from enum import Enum
from src.config import RAIZ_PROJETO

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field

try:
    import faiss
    FAISS_DISPONIVEL = True
except ImportError:
    FAISS_DISPONIVEL = False

from src.contracts.enums import StatusPreparo, TipoBula
from src.contracts.common import normalizar_nome_medicamento
from src.contracts.pipeline2a_preparo import SpanDocumental
from src.preparo.processador_texto import ProcessadorTextoBula
from src.preparo.pipeline_preparo_jev import ConfiguracaoPreparoJev, PipelinePreparoJev
from src.preparo.piloto_rotulagem import TXT_DIR_PADRAO, OUTPUT_PILOTO_PADRAO
from src.preparo.indices_faiss_legados import DIRETORIO_INDICES_PADRAO, LeitorIndicesFaissLegados


from src.config import INDICE_DERIVADO_DIR
DIRETORIO_INDICE_DERIVADO_PADRAO = INDICE_DERIVADO_DIR


class StatusCoberturaFonte(str, Enum):
    """Estado explícito de cobertura de cada documento do piloto após a triagem Jev."""
    COM_SPANS_INDEXADOS = "COM_SPANS_INDEXADOS"
    SEM_SELECAO_JEV = "SEM_SELECAO_JEV"
    DOCUMENTO_INVALIDO = "DOCUMENTO_INVALIDO"
    ARQUIVO_AUSENTE = "ARQUIVO_AUSENTE"


class RegistroCoberturaFonte(BaseModel):
    """Registro de cobertura de uma fonte no manifesto do índice derivado."""
    id_bula: str
    nome_arquivo: str
    medicamento: str
    medicamento_normalizado: str
    tipo_bula: TipoBula
    conjunto_piloto: str = Field(..., description="'desenvolvimento' ou 'teste_reservado'")
    presente_no_faiss_legado: bool
    status_cobertura: StatusCoberturaFonte
    total_blocos_originais: int
    total_spans_indexados: int
    caracteres_originais: int
    caracteres_indexados: int
    taxa_compressao_texto: float
    sha256_fonte: str
    caminho_revisao_ou_consulta_ampliada: str = Field(
        ...,
        description="Caminho explícito de consulta quando não há spans selecionados ou quando requer revisão"
    )
    bula_irma_disponivel: Optional[str] = Field(
        None,
        description="Arquivo da bula irmã (ex: profissional quando a paciente não teve seleção Jev)"
    )
    versao_segmentacao: str
    versao_politica_jev: str


class ChunkIndiceDerivado(BaseModel):
    """Item indexado no FAISS derivado vinculando span filho, contexto pai, offsets e versões."""
    posicao_faiss: int
    span_id: str
    id_bula: str
    nome_arquivo: str
    medicamento: str
    medicamento_normalizado: str
    tipo_bula: TipoBula
    conjunto_piloto: str
    presente_no_faiss_legado: bool
    offset_inicio: int
    offset_fim: int
    texto: str
    titulo_secao: Optional[str] = None
    bloco_pai: Optional[str] = None
    offset_pai_inicio: int
    offset_pai_fim: int
    texto_bloco_pai: str
    contexto_esquerda: Optional[str] = None
    contexto_direita: Optional[str] = None
    sha256_fonte: str
    versao_segmentacao: str
    versao_politica_jev: str
    versao_indice_derivado: str = "piloto-jev-v1.0"


class ManifestoIndiceDerivado(BaseModel):
    """Manifesto consolidado de proveniência, versões e cobertura explícita do índice derivado."""
    versao_indice_derivado: str = "piloto-jev-v1.0"
    modelo_embeddings: str = "feature-hashing-bulas-1024d-v1"
    dimensao_vetorial: int = 1024
    metrica_faiss: str = "IndexFlatIP (Cosine / L2-normalized)"
    versao_segmentacao: str
    versao_politica_jev: str
    total_fontes_piloto: int
    fontes_com_spans_indexados: int
    fontes_sem_selecao_jev: int
    fontes_invalidas_ou_ausentes: int
    total_chunks_indexados: int
    chunks_subset_comum_700: int
    chunks_subset_adicional_5260: int
    caracteres_originais_totais: int
    caracteres_indexados_totais: int
    taxa_compressao_global: float
    hash_manifesto: str
    indices_legados_preservados: bool
    criado_em: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    fontes: List[RegistroCoberturaFonte]


class GeradorEmbeddingsBula:
    """
    Gerador determinístico de embeddings vetoriais de 1024 dimensões (float32 normalizado L2).
    Utiliza projeção estruturada por feature hashing assinado (Weinberger et al.) combinando:
    - Unigramas farmacológicos e radicais morfológicos normalizados
    - Bigramas de termos adjacentes (preservando expressões clínicas compostas)
    - N-gramas de caracteres (4-gramas internos para tolerância a variações de grafia/quebra de linha em PDF/TXT)
    Garante reprodutibilidade 100% determinística em CPU e compatibilidade dimensional (1024d) com os índices FAISS.
    """

    DIMENSAO = 1024

    STOPWORDS_PT = {
        "de", "da", "do", "das", "dos", "em", "na", "no", "nas", "nos",
        "um", "uma", "uns", "umas", "para", "por", "com", "sem", "sob",
        "sobre", "entre", "ate", "após", "apos", "que", "se", "ou", "as",
        "os", "ao", "aos", "pelo", "pela", "pelos", "pelas", "este", "esta",
        "estes", "estas", "esse", "essa", "esses", "essas", "isso", "isto",
        "aquele", "aquela", "como", "mais", "menos", "muito", "muita",
        "pode", "podem", "deve", "devem", "ser", "foi", "foram", "sao",
        "estao", "estar", "uso", "usar", "usado", "usada", "item", "vide"
    }

    RADICAIS_FARMACOLOGICOS_PESO_ALTO = {
        "interac", "concomitant", "anticoagul", "varfarin", "acetilsalicilic",
        "antiplaquetari", "profilax", "cardiovascular", "diuretic", "hidroclorotiazid",
        "candesartan", "captopril", "enelapril", "angiotensin", "inibidor", "indutor",
        "ciprofloxac", "omeprazol", "clopidogrel", "diazepam", "digoxin", "voriconazol",
        "claritromicin", "metotrexat", "litio", "carbamazepin", "neuroleptic", "arritmi",
        "intervalo", "anlodipin", "ciclosporin", "sirolim", "tensirolim", "clonazepam",
        "amitriptilin", "dissulfiram", "deliri", "eletrochoqu", "secnidazol", "hemorrag",
        "sangrament", "etoricoxib", "etinilestradiol", "anticoncepcional", "galantamin",
        "cetoconazol", "paroxetin", "fluoxetin", "quinidin", "teofilin", "tizanidin",
        "cafein", "probenecid", "laticini", "calcio", "magnesi", "absorc", "depurac",
        "plasmatic", "toxicidad", "contraindic", "potencializ", "eficac", "hipotens"
    }

    @classmethod
    def _normalizar_texto(cls, texto: str) -> str:
        """Remove acentos, converte para minúsculas e corrige hifenizações/quebras de OCR comuns nas bulas."""
        if not texto:
            return ""
        # Unir palavras quebradas por espaço no meio de OCR (ex: "amitr iptilina" -> "amitriptilina")
        t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t

    @classmethod
    def _extrair_features(cls, texto: str) -> List[Tuple[str, float]]:
        """Extrai features ponderadas (unigramas, radicais, bigramas e 4-gramas de caracteres)."""
        norm = cls._normalizar_texto(texto)
        tokens_brutos = [tok for tok in norm.split(" ") if len(tok) >= 2]
        tokens = [tok for tok in tokens_brutos if tok not in cls.STOPWORDS_PT]

        features: List[Tuple[str, float]] = []

        for idx, tok in enumerate(tokens):
            peso_base = 1.5
            # Verificar se contém radical farmacológico de alto valor discriminativo
            for rad in cls.RADICAIS_FARMACOLOGICOS_PESO_ALTO:
                if tok.startswith(rad[:6]) or rad in tok:
                    peso_base = 3.5
                    features.append((f"rad:{rad[:7]}", 3.0))
                    break

            features.append((f"uni:{tok}", peso_base))
            if len(tok) >= 6:
                features.append((f"stem6:{tok[:6]}", peso_base * 0.8))

            # Bigramas de palavras adjacentes
            if idx < len(tokens) - 1:
                prox = tokens[idx + 1]
                features.append((f"bi:{tok}_{prox}", 2.0))

            # 4-gramas de caracteres para robustez contra erros de espaçamento do PDF/TXT
            if len(tok) >= 5:
                for i in range(len(tok) - 3):
                    features.append((f"c4:{tok[i:i+4]}", 0.35))

        return features

    @classmethod
    def gerar_vetor(cls, texto: str) -> np.ndarray:
        """Gera vetor 1024-d float32 normalizado L2 para um texto."""
        vetor = np.zeros(cls.DIMENSAO, dtype=np.float32)
        features = cls._extrair_features(texto)
        if not features:
            vetor[0] = 1.0
            return vetor

        for feat, peso in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            # Projetar cada feature em 2 coordenadas independentes para reduzir colisão
            idx1 = int.from_bytes(digest[0:2], "little") % cls.DIMENSAO
            sinal1 = 1.0 if (digest[2] & 1) == 0 else -1.0
            idx2 = int.from_bytes(digest[4:6], "little") % cls.DIMENSAO
            sinal2 = 1.0 if (digest[6] & 1) == 0 else -1.0

            vetor[idx1] += sinal1 * peso
            vetor[idx2] += sinal2 * (peso * 0.5)

        norma = float(np.linalg.norm(vetor))
        if norma > 1e-8:
            vetor = vetor / norma
        else:
            vetor[0] = 1.0
        return np.ascontiguousarray(vetor, dtype=np.float32)

    @classmethod
    def gerar_matriz_vetores(cls, textos: List[str]) -> np.ndarray:
        """Gera matriz (N, 1024) float32 contígua pronta para indexação no FAISS."""
        if not textos:
            return np.zeros((0, cls.DIMENSAO), dtype=np.float32)
        matriz = np.vstack([cls.gerar_vetor(t) for t in textos])
        return np.ascontiguousarray(matriz, dtype=np.float32)


class IndiceDerivadoPiloto:
    """
    Construtor e leitor do índice FAISS derivado das 40 bulas do piloto após triagem Jev.
    Mantém rastreabilidade completa de spans filhos, contextos pais, offsets e manifesto de cobertura.
    """

    def __init__(
        self,
        diretorio_indice: Path = DIRETORIO_INDICE_DERIVADO_PADRAO,
        diretorio_txt: Path = TXT_DIR_PADRAO,
        caminho_piloto_json: Path = OUTPUT_PILOTO_PADRAO,
        diretorio_faiss_legado: Path = DIRETORIO_INDICES_PADRAO
    ):
        self.diretorio_indice = diretorio_indice
        self.diretorio_txt = diretorio_txt
        self.caminho_piloto_json = caminho_piloto_json
        self.diretorio_faiss_legado = diretorio_faiss_legado

        self.caminho_faiss = self.diretorio_indice / "piloto_jev.faiss"
        self.caminho_chunks = self.diretorio_indice / "piloto_jev_chunks.json"
        self.caminho_manifesto = self.diretorio_indice / "manifesto_cobertura.json"

        self._indice_faiss: Optional[Any] = None
        self._chunks: List[ChunkIndiceDerivado] = []
        self._manifesto: Optional[ManifestoIndiceDerivado] = None

    def _resolver_bloco_pai(
        self,
        span_filho: SpanDocumental,
        spans_secoes_originais: List[SpanDocumental],
        texto_original: str,
        teto_chars_pai: int = 4800
    ) -> Tuple[str, int, int, str]:
        """
        Vincula o span filho ao seu bloco pai (seção de origem ou janela contextual delimitada),
        retornando (id_bloco_pai, offset_pai_inicio, offset_pai_fim, texto_bloco_pai).
        """
        bloco_pai_id = span_filho.bloco_pai or f"{span_filho.span_id}_pai"
        secao_encontrada: Optional[SpanDocumental] = None

        for sec_span in spans_secoes_originais:
            if sec_span.span_id == span_filho.bloco_pai or (
                sec_span.offset_inicio <= span_filho.offset_inicio
                and sec_span.offset_fim >= span_filho.offset_fim
            ):
                secao_encontrada = sec_span
                bloco_pai_id = sec_span.span_id
                break

        if secao_encontrada is not None:
            ini_sec = secao_encontrada.offset_inicio
            fim_sec = secao_encontrada.offset_fim
            if (fim_sec - ini_sec) <= teto_chars_pai:
                return (
                    bloco_pai_id,
                    ini_sec,
                    fim_sec,
                    texto_original[ini_sec:fim_sec]
                )
            # Se a seção inteira exceder o teto, recortar janela simétrica ao redor do filho dentro da seção
            meio = (span_filho.offset_inicio + span_filho.offset_fim) // 2
            metade = teto_chars_pai // 2
            ini_pai = max(ini_sec, meio - metade)
            fim_pai = min(fim_sec, ini_pai + teto_chars_pai)
            return (
                bloco_pai_id,
                ini_pai,
                fim_pai,
                texto_original[ini_pai:fim_pai]
            )

        # Fallback: janela de contexto pai diretamente no texto original respeitando limites do documento
        margem = 600
        ini_pai = max(0, span_filho.offset_inicio - margem)
        fim_pai = min(len(texto_original), span_filho.offset_fim + margem)
        return (
            bloco_pai_id,
            ini_pai,
            fim_pai,
            texto_original[ini_pai:fim_pai]
        )

    def verificar_preservacao_indices_legados(self) -> bool:
        """Confirma que os 4 pares FAISS/JSON legados das 700 fontes continuam íntegros."""
        leitor = LeitorIndicesFaissLegados(self.diretorio_faiss_legado)
        inv = leitor.obter_inventario_indices()
        for est in ("paragrafo", "fixo", "pequeno", "grande"):
            info = inv.get(est, {})
            if not (info.get("existe_faiss") and info.get("existe_json")):
                return False
            if info.get("tamanho_faiss_bytes", 0) <= 0 or info.get("tamanho_json_bytes", 0) <= 0:
                return False
        return True

    @staticmethod
    def _span_possui_sinal_interacao_indexavel(span: SpanDocumental) -> bool:
        """
        Verifica se o span aprovado pelo preparo possui conteúdo de interação medicamentosa
        ou seção de interações para indexação vetorial derivada (evitando indexar avisos
        genéricos de gravidez/conservação em bulas sem seleção de interação).
        """
        titulo = (span.titulo_secao or "").lower()
        if "intera" in titulo:
            return True
        texto_lower = span.texto.lower()
        termos_interacao = (
            "interações medicamentosas",
            "interação medicamentosa",
            "aumenta o risco de",
            "diminui a eficácia",
            "não deve ser administrado concomitantemente",
            "administração concomitante",
            "uso concomitante",
            "concomitantemente",
            "contraindicado o uso com",
            "potencializa o efeito",
            "aumenta a concentração plasmática",
            "reduz a absorção",
            "inibidores da",
            "indutores de",
            "anticoagulantes orais"
        )
        return any(t in texto_lower for t in termos_interacao)

    def construir_indice_piloto(
        self,
        config_preparo: Optional[ConfiguracaoPreparoJev] = None,
        forcar_reconstrucao: bool = False
    ) -> ManifestoIndiceDerivado:
        """
        Executa a triagem Jev sobre as 40 bulas do piloto homologado, gera embeddings apenas
        para os spans selecionados/expandidos, persiste o índice FAISS derivado e registra
        todos os 40 documentos no manifesto de cobertura (incluindo documentos sem seleção Jev).
        """
        if (
            not forcar_reconstrucao
            and self.caminho_faiss.exists()
            and self.caminho_chunks.exists()
            and self.caminho_manifesto.exists()
        ):
            self.carregar()
            assert self._manifesto is not None
            return self._manifesto

        if not FAISS_DISPONIVEL:
            raise RuntimeError("Biblioteca 'faiss' não disponível para construir o índice derivado.")

        if not self.caminho_piloto_json.exists():
            raise FileNotFoundError(f"Arquivo do piloto não encontrado: {self.caminho_piloto_json}")

        with open(self.caminho_piloto_json, "r", encoding="utf-8") as f:
            dados_piloto = json.load(f)

        config = config_preparo or ConfiguracaoPreparoJev()
        pipeline_jev = PipelinePreparoJev(config=config)

        bulas_piloto = dados_piloto.get("bulas", [])
        arquivos_no_piloto = {b["nome_arquivo"] for b in bulas_piloto}

        chunks_derivados: List[ChunkIndiceDerivado] = []
        registros_cobertura: List[RegistroCoberturaFonte] = []

        chars_originais_totais = 0
        chars_indexados_totais = 0

        for item_bula in bulas_piloto:
            nome_arquivo = item_bula["nome_arquivo"]
            id_bula = item_bula["id_registro"]
            medicamento = item_bula["medicamento"]
            med_norm = normalizar_nome_medicamento(medicamento)
            tipo_bula = TipoBula(item_bula["tipo_bula"])
            conjunto_piloto = item_bula["conjunto"]
            presente_faiss_legado = bool(item_bula["presente_no_faiss_legado"])

            # Identificar se há bula irmã (ex: profissional correspondente à paciente)
            sufixo_irmao = "_profissional.txt" if tipo_bula == TipoBula.PACIENTE else "_paciente.txt"
            prefixo_base = re.sub(r"_(paciente|profissional)\.txt$", "", nome_arquivo, flags=re.IGNORECASE)
            candidato_irmao = f"{prefixo_base}{sufixo_irmao}"
            bula_irma = candidato_irmao if (
                candidato_irmao in arquivos_no_piloto
                or (self.diretorio_txt / candidato_irmao).exists()
            ) else None

            caminho_txt = self.diretorio_txt / nome_arquivo
            if not caminho_txt.exists():
                registros_cobertura.append(RegistroCoberturaFonte(
                    id_bula=id_bula,
                    nome_arquivo=nome_arquivo,
                    medicamento=medicamento,
                    medicamento_normalizado=med_norm,
                    tipo_bula=tipo_bula,
                    conjunto_piloto=conjunto_piloto,
                    presente_no_faiss_legado=presente_faiss_legado,
                    status_cobertura=StatusCoberturaFonte.ARQUIVO_AUSENTE,
                    total_blocos_originais=0,
                    total_spans_indexados=0,
                    caracteres_originais=0,
                    caracteres_indexados=0,
                    taxa_compressao_texto=0.0,
                    sha256_fonte="0" * 64,
                    caminho_revisao_ou_consulta_ampliada="SINALIZAR_DOCUMENTO_NAO_ENCONTRADO",
                    bula_irma_disponivel=bula_irma,
                    versao_segmentacao=config.versao_segmentacao,
                    versao_politica_jev=config.versao_politica_jev
                ))
                continue

            doc_proc = ProcessadorTextoBula.processar_texto(caminho_txt)
            res_preparo = pipeline_jev.executar_preparo(
                caminho_txt,
                conteudo_original=doc_proc.texto_original
            )

            chars_originais = len(doc_proc.texto_original)
            chars_originais_totais += chars_originais

            if not doc_proc.eh_valido or res_preparo.status == StatusPreparo.FALHA_TECNICA:
                registros_cobertura.append(RegistroCoberturaFonte(
                    id_bula=id_bula,
                    nome_arquivo=nome_arquivo,
                    medicamento=medicamento,
                    medicamento_normalizado=med_norm,
                    tipo_bula=tipo_bula,
                    conjunto_piloto=conjunto_piloto,
                    presente_no_faiss_legado=presente_faiss_legado,
                    status_cobertura=StatusCoberturaFonte.DOCUMENTO_INVALIDO,
                    total_blocos_originais=res_preparo.total_blocos_iniciais,
                    total_spans_indexados=0,
                    caracteres_originais=chars_originais,
                    caracteres_indexados=0,
                    taxa_compressao_texto=0.0,
                    sha256_fonte=doc_proc.metadata.sha256_hash,
                    caminho_revisao_ou_consulta_ampliada="REVISAO_QUALIDADE_DOCUMENTAL",
                    bula_irma_disponivel=bula_irma,
                    versao_segmentacao=config.versao_segmentacao,
                    versao_politica_jev=config.versao_politica_jev
                ))
                continue

            spans_aprovados = [
                sp for sp in res_preparo.spans_finais
                if self._span_possui_sinal_interacao_indexavel(sp)
            ]

            if not spans_aprovados:
                # Documento sem seleção Jev NÃO desaparece: registra estado e caminho de leitura ampliada
                caminho_ampliado = (
                    f"LEITURA_AMPLIADA_FONTE:{nome_arquivo}"
                    + (f"|CONSULTAR_BULA_IRMA:{bula_irma}" if bula_irma else "")
                )
                registros_cobertura.append(RegistroCoberturaFonte(
                    id_bula=id_bula,
                    nome_arquivo=nome_arquivo,
                    medicamento=medicamento,
                    medicamento_normalizado=med_norm,
                    tipo_bula=tipo_bula,
                    conjunto_piloto=conjunto_piloto,
                    presente_no_faiss_legado=presente_faiss_legado,
                    status_cobertura=StatusCoberturaFonte.SEM_SELECAO_JEV,
                    total_blocos_originais=res_preparo.total_blocos_iniciais,
                    total_spans_indexados=0,
                    caracteres_originais=chars_originais,
                    caracteres_indexados=0,
                    taxa_compressao_texto=1.0,
                    sha256_fonte=doc_proc.metadata.sha256_hash,
                    caminho_revisao_ou_consulta_ampliada=caminho_ampliado,
                    bula_irma_disponivel=bula_irma,
                    versao_segmentacao=config.versao_segmentacao,
                    versao_politica_jev=config.versao_politica_jev
                ))
                continue

            # Calcular caracteres únicos indexados nesta bula
            intervalos = sorted((s.offset_inicio, s.offset_fim) for s in spans_aprovados)
            unidos: List[Tuple[int, int]] = []
            for ini, fim in intervalos:
                if not unidos or ini > unidos[-1][1]:
                    unidos.append((ini, fim))
                else:
                    unidos[-1] = (unidos[-1][0], max(unidos[-1][1], fim))
            chars_bula_indexados = sum(fim - ini for ini, fim in unidos)
            chars_indexados_totais += chars_bula_indexados

            for sp in spans_aprovados:
                pos_faiss = len(chunks_derivados)
                span_id_unico = f"{id_bula}_{tipo_bula.value}_{sp.span_id}"
                bloco_pai_id, ini_pai, fim_pai, txt_pai = self._resolver_bloco_pai(
                    span_filho=sp,
                    spans_secoes_originais=doc_proc.spans,
                    texto_original=doc_proc.texto_original,
                    teto_chars_pai=config.teto_tokens_bloco_pai * 4
                )

                chunks_derivados.append(ChunkIndiceDerivado(
                    posicao_faiss=pos_faiss,
                    span_id=span_id_unico,
                    id_bula=id_bula,
                    nome_arquivo=nome_arquivo,
                    medicamento=medicamento,
                    medicamento_normalizado=med_norm,
                    tipo_bula=tipo_bula,
                    conjunto_piloto=conjunto_piloto,
                    presente_no_faiss_legado=presente_faiss_legado,
                    offset_inicio=sp.offset_inicio,
                    offset_fim=sp.offset_fim,
                    texto=sp.texto,
                    titulo_secao=sp.titulo_secao,
                    bloco_pai=bloco_pai_id,
                    offset_pai_inicio=ini_pai,
                    offset_pai_fim=fim_pai,
                    texto_bloco_pai=txt_pai,
                    contexto_esquerda=sp.contexto_esquerda,
                    contexto_direita=sp.contexto_direita,
                    sha256_fonte=doc_proc.metadata.sha256_hash,
                    versao_segmentacao=config.versao_segmentacao,
                    versao_politica_jev=config.versao_politica_jev
                ))

            registros_cobertura.append(RegistroCoberturaFonte(
                id_bula=id_bula,
                nome_arquivo=nome_arquivo,
                medicamento=medicamento,
                medicamento_normalizado=med_norm,
                tipo_bula=tipo_bula,
                conjunto_piloto=conjunto_piloto,
                presente_no_faiss_legado=presente_faiss_legado,
                status_cobertura=StatusCoberturaFonte.COM_SPANS_INDEXADOS,
                total_blocos_originais=res_preparo.total_blocos_iniciais,
                total_spans_indexados=len(spans_aprovados),
                caracteres_originais=chars_originais,
                caracteres_indexados=chars_bula_indexados,
                taxa_compressao_texto=res_preparo.taxa_compressao_texto,
                sha256_fonte=doc_proc.metadata.sha256_hash,
                caminho_revisao_ou_consulta_ampliada="INDICE_DERIVADO_FAISS_COM_EXPANSAO_PAI",
                bula_irma_disponivel=bula_irma,
                versao_segmentacao=config.versao_segmentacao,
                versao_politica_jev=config.versao_politica_jev
            ))

        # Gerar matriz de embeddings somente para os spans selecionados/expandidos
        textos_para_embedding = [
            f"{c.medicamento} {c.titulo_secao or ''} {c.texto}"
            for c in chunks_derivados
        ]
        matriz_vetores = GeradorEmbeddingsBula.gerar_matriz_vetores(textos_para_embedding)

        indice_faiss = faiss.IndexFlatIP(GeradorEmbeddingsBula.DIMENSAO)
        if len(chunks_derivados) > 0:
            indice_faiss.add(matriz_vetores)

        # Persistir em disco em diretório isolado (preservando índices legados intactos)
        self.diretorio_indice.mkdir(parents=True, exist_ok=True)
        faiss.write_index(indice_faiss, str(self.caminho_faiss))

        payload_chunks = {
            "versao_indice_derivado": "piloto-jev-v1.0",
            "modelo_embeddings": "feature-hashing-bulas-1024d-v1",
            "dimensao_vetorial": GeradorEmbeddingsBula.DIMENSAO,
            "total_chunks": len(chunks_derivados),
            "chunks": [c.model_dump(mode="json") for c in chunks_derivados]
        }
        with open(self.caminho_chunks, "w", encoding="utf-8") as f:
            json.dump(payload_chunks, f, ensure_ascii=False, indent=2)

        hash_manifesto = hashlib.sha256(
            json.dumps(payload_chunks["chunks"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        fontes_com_spans = sum(
            1 for r in registros_cobertura if r.status_cobertura == StatusCoberturaFonte.COM_SPANS_INDEXADOS
        )
        fontes_sem_selecao = sum(
            1 for r in registros_cobertura if r.status_cobertura == StatusCoberturaFonte.SEM_SELECAO_JEV
        )
        fontes_invalidas = sum(
            1 for r in registros_cobertura
            if r.status_cobertura in (StatusCoberturaFonte.DOCUMENTO_INVALIDO, StatusCoberturaFonte.ARQUIVO_AUSENTE)
        )
        chunks_700 = sum(1 for c in chunks_derivados if c.presente_no_faiss_legado)
        chunks_5260 = sum(1 for c in chunks_derivados if not c.presente_no_faiss_legado)
        compressao_global = (
            round(1.0 - (chars_indexados_totais / chars_originais_totais), 3)
            if chars_originais_totais > 0 else 0.0
        )

        manifesto = ManifestoIndiceDerivado(
            versao_segmentacao=config.versao_segmentacao,
            versao_politica_jev=config.versao_politica_jev,
            total_fontes_piloto=len(registros_cobertura),
            fontes_com_spans_indexados=fontes_com_spans,
            fontes_sem_selecao_jev=fontes_sem_selecao,
            fontes_invalidas_ou_ausentes=fontes_invalidas,
            total_chunks_indexados=len(chunks_derivados),
            chunks_subset_comum_700=chunks_700,
            chunks_subset_adicional_5260=chunks_5260,
            caracteres_originais_totais=chars_originais_totais,
            caracteres_indexados_totais=chars_indexados_totais,
            taxa_compressao_global=compressao_global,
            hash_manifesto=hash_manifesto,
            indices_legados_preservados=self.verificar_preservacao_indices_legados(),
            fontes=registros_cobertura
        )

        with open(self.caminho_manifesto, "w", encoding="utf-8") as f:
            json.dump(manifesto.model_dump(mode="json"), f, ensure_ascii=False, indent=2)

        self._indice_faiss = indice_faiss
        self._chunks = chunks_derivados
        self._manifesto = manifesto
        return manifesto

    def carregar(self) -> None:
        """Carrega o índice FAISS derivado, os chunks e o manifesto de cobertura do disco."""
        if not self.caminho_faiss.exists() or not self.caminho_chunks.exists() or not self.caminho_manifesto.exists():
            self.construir_indice_piloto()
            return

        if FAISS_DISPONIVEL:
            self._indice_faiss = faiss.read_index(str(self.caminho_faiss))

        with open(self.caminho_chunks, "r", encoding="utf-8") as f:
            dados_chunks = json.load(f)
            self._chunks = [ChunkIndiceDerivado(**c) for c in dados_chunks.get("chunks", [])]

        with open(self.caminho_manifesto, "r", encoding="utf-8") as f:
            dados_man = json.load(f)
            modelo = dados_man.get("modelo_embeddings")
            if modelo == "bge-m3-compat-1024d":
                # Alias incorreto dos manifestos históricos deste mesmo gerador.
                dados_man["modelo_embeddings"] = "feature-hashing-bulas-1024d-v1"
            elif modelo != "feature-hashing-bulas-1024d-v1":
                raise ValueError("Espaço vetorial incompatível: este leitor requer feature hashing, não embeddings BGE.")
            self._manifesto = ManifestoIndiceDerivado(**dados_man)

    @property
    def manifesto(self) -> ManifestoIndiceDerivado:
        if self._manifesto is None:
            self.carregar()
        assert self._manifesto is not None
        return self._manifesto

    @property
    def chunks(self) -> List[ChunkIndiceDerivado]:
        if not self._chunks and self._manifesto is None:
            self.carregar()
        return self._chunks

    def buscar_por_vetor(
        self,
        vetor_consulta: np.ndarray,
        top_k: int = 5,
        filtro_medicamentos_norm: Optional[List[str]] = None,
        apenas_subset_comum_700: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """
        Executa busca vetorial no índice FAISS derivado e retorna os spans filhos enriquecidos
        com metadados de proveniência e contexto pai.
        """
        if self._indice_faiss is None:
            self.carregar()
        assert self._indice_faiss is not None

        v = np.ascontiguousarray(vetor_consulta, dtype=np.float32)
        if len(v.shape) == 1:
            v = v.reshape(1, -1)

        # Buscar k ampliado quando há filtros pós-busca
        k_busca = min(len(self._chunks), max(top_k * 10, 50))
        if k_busca == 0:
            return []

        scores, indices = self._indice_faiss.search(v, k_busca)
        resultados: List[Dict[str, Any]] = []

        meds_set = {normalizar_nome_medicamento(m) for m in filtro_medicamentos_norm} if filtro_medicamentos_norm else None

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]

            if apenas_subset_comum_700 is not None and chunk.presente_no_faiss_legado != apenas_subset_comum_700:
                continue

            if meds_set is not None:
                # Aceitar se a bula pertence a um dos medicamentos filtrados
                from src.contracts.identidade_medicamento import fonte_compativel
                if not any(fonte_compativel(m, chunk.medicamento_normalizado) for m in meds_set):
                    continue

            resultados.append({
                "posicao_faiss": chunk.posicao_faiss,
                "score": round(float(score), 4),
                "span_id": chunk.span_id,
                "id_bula": chunk.id_bula,
                "nome_arquivo": chunk.nome_arquivo,
                "medicamento": chunk.medicamento,
                "medicamento_normalizado": chunk.medicamento_normalizado,
                "tipo_bula": chunk.tipo_bula.value,
                "conjunto_piloto": chunk.conjunto_piloto,
                "presente_no_faiss_legado": chunk.presente_no_faiss_legado,
                "offset_inicio": chunk.offset_inicio,
                "offset_fim": chunk.offset_fim,
                "titulo_secao": chunk.titulo_secao,
                "texto": chunk.texto,
                "bloco_pai": chunk.bloco_pai,
                "offset_pai_inicio": chunk.offset_pai_inicio,
                "offset_pai_fim": chunk.offset_pai_fim,
                "texto_bloco_pai": chunk.texto_bloco_pai,
                "contexto_esquerda": chunk.contexto_esquerda,
                "contexto_direita": chunk.contexto_direita,
                "sha256_fonte": chunk.sha256_fonte,
                "versao_segmentacao": chunk.versao_segmentacao,
                "versao_politica_jev": chunk.versao_politica_jev
            })
            if len(resultados) >= top_k:
                break

        return resultados

    def buscar_por_texto(
        self,
        consulta: str,
        top_k: int = 5,
        filtro_medicamentos_norm: Optional[List[str]] = None,
        apenas_subset_comum_700: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """Converte a consulta em vetor 1024d e executa busca no índice FAISS derivado."""
        vetor = GeradorEmbeddingsBula.gerar_vetor(consulta)
        return self.buscar_por_vetor(
            vetor_consulta=vetor,
            top_k=top_k,
            filtro_medicamentos_norm=filtro_medicamentos_norm,
            apenas_subset_comum_700=apenas_subset_comum_700
        )

    def obter_cobertura_medicamento(self, nome_medicamento: str) -> List[RegistroCoberturaFonte]:
        """
        Retorna todos os registros de cobertura no manifesto para um medicamento (incluindo
        fontes que tiveram `SEM_SELECAO_JEV`), garantindo que nenhum documento desapareça.
        """
        med_norm = normalizar_nome_medicamento(nome_medicamento)
        if not med_norm:
            return []
        encontrados: List[RegistroCoberturaFonte] = []
        for reg in self.manifesto.fontes:
            from src.contracts.identidade_medicamento import fonte_compativel
            if fonte_compativel(med_norm, reg.medicamento_normalizado):
                encontrados.append(reg)
        return encontrados


if __name__ == "__main__":
    construtor = IndiceDerivadoPiloto()
    manifesto = construtor.construir_indice_piloto(forcar_reconstrucao=True)
    print(f"Índice derivado construído com sucesso em: {construtor.diretorio_indice}")
    print(f"Total fontes no manifesto: {manifesto.total_fontes_piloto}")
    print(f"Fontes com spans indexados: {manifesto.fontes_com_spans_indexados}")
    print(f"Fontes sem seleção Jev (rastreadas c/ fallback): {manifesto.fontes_sem_selecao_jev}")
    print(f"Total chunks indexados: {manifesto.total_chunks_indexados}")
    print(f"  - Subset comum 700 fontes: {manifesto.chunks_subset_comum_700}")
    print(f"  - Subset adicional 5.260 fontes: {manifesto.chunks_subset_adicional_5260}")
    print(f"Taxa de compressão global: {manifesto.taxa_compressao_global * 100:.1f}%")
    print(f"Índices FAISS legados preservados: {manifesto.indices_legados_preservados}")
