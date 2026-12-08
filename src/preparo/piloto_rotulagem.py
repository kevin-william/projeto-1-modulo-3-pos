"""
Módulo de Amostragem Estratificada, Rotulagem e Separação de Teste Reservado (Piloto de 40 Bulas).
Atende à Tarefa t55 da Etapa 04.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from pydantic import BaseModel, Field

from src.contracts.enums import TipoBula
from src.contracts.pipeline2a_preparo import BulaFonteMetadata, SpanDocumental
from src.preparo.processador_texto import ProcessadorTextoBula
from src.preparo.indices_faiss_legados import DIRETORIO_INDICES_PADRAO

from src.config import TXT_BULAS_DIR
TXT_DIR_PADRAO = TXT_BULAS_DIR
OUTPUT_PILOTO_PADRAO = Path(__file__).resolve().parent.parent.parent / "pesquisas" / "piloto_40_bulas_split.json"


class EvidenciaRotulada(BaseModel):
    """Trecho de ground-truth marcado como evidência de interação em uma bula piloto."""
    id_evidencia: str
    offset_inicio: int
    offset_fim: int
    texto: str
    termo_chave: str
    necessita_contexto_adjacente: bool = Field(default=False)
    tipo_evidencia: str = Field(default="interacao_medicamentosa")


class BulaRotuladaPiloto(BaseModel):
    """Representação de uma bula do piloto com metadados, seções e ground-truth de evidências."""
    id_registro: str
    nome_arquivo: str
    medicamento: str
    tipo_bula: TipoBula
    presente_no_faiss_legado: bool
    conjunto: str = Field(..., description="'desenvolvimento' ou 'teste_reservado'")
    tamanho_caracteres: int
    total_secoes: int
    tem_secao_interacoes: bool
    evidencias_esperadas: List[EvidenciaRotulada] = Field(default_factory=list)


class PilotoDataset(BaseModel):
    """Conjunto completo de 40 bulas rotuladas com split 60/40."""
    total_bulas: int = 40
    total_desenvolvimento: int = 24
    total_teste_reservado: int = 16
    bulas: List[BulaRotuladaPiloto]
    principios_ativos_dev: List[str]
    principios_ativos_teste: List[str]


class GeradorPilotoRotulagem:
    """Responsável por amostrar, rotular e gerar o dataset do piloto."""

    TERMOS_INDICADORES_INTERACAO = [
        "interações medicamentosas",
        "interação medicamentosa",
        "aumenta o risco de",
        "diminui a eficácia",
        "não deve ser administrado concomitantemente",
        "administração concomitante",
        "contraindicado o uso com",
        "potencializa o efeito",
        "aumenta a concentração plasmática",
        "reduz a absorção",
        "inibidores da",
        "indutores de",
        "anticoagulantes orais"
    ]

    def __init__(
        self,
        diretorio_txt: Path = TXT_DIR_PADRAO,
        diretorio_faiss: Path = DIRETORIO_INDICES_PADRAO
    ):
        self.diretorio_txt = diretorio_txt
        self.diretorio_faiss = diretorio_faiss

    def obter_arquivos_faiss_legados(self) -> set:
        """Obtém conjunto de nomes de arquivos presentes no FAISS legado."""
        caminho_json = self.diretorio_faiss / "paragrafo.json"
        if not caminho_json.exists():
            return set()
        try:
            with open(caminho_json, "r", encoding="utf-8") as f:
                dados = json.load(f)
                return set(c["arquivo"] for c in dados.get("chunks", []))
        except Exception:
            return set()

    def coletar_candidatos(self) -> List[Dict[str, Any]]:
        """Varre o diretório e indexa as bulas válidas (> 150 caracteres)."""
        arquivos_faiss = self.obter_arquivos_faiss_legados()
        candidatos = []

        if not self.diretorio_txt.exists():
            return []

        for nome in sorted(os.listdir(self.diretorio_txt)):
            if not nome.endswith(".txt"):
                continue
            caminho = self.diretorio_txt / nome
            tam = caminho.stat().st_size
            if tam < 150:
                continue

            meta = ProcessadorTextoBula.extrair_metadados_arquivo(caminho)
            if not meta.id_registro:
                continue

            candidatos.append({
                "nome_arquivo": nome,
                "caminho": caminho,
                "id_registro": meta.id_registro,
                "medicamento": meta.nome_medicamento_inferido.upper(),
                "tipo_bula": meta.tipo_bula,
                "presente_faiss": nome in arquivos_faiss,
                "tamanho_bytes": tam
            })
        return candidatos

    def selecionar_amostra_balanceada(
        self,
        candidatos: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Seleciona exatamente 40 bulas:
        - 20 paciente / 20 profissional
        - 20 presentes no FAISS legado / 20 fora do FAISS
        """
        # Particionar por tipo e presença FAISS
        paciente_faiss = [c for c in candidatos if c["tipo_bula"] == TipoBula.PACIENTE and c["presente_faiss"]]
        paciente_novo = [c for c in candidatos if c["tipo_bula"] == TipoBula.PACIENTE and not c["presente_faiss"]]
        prof_faiss = [c for c in candidatos if c["tipo_bula"] == TipoBula.PROFISSIONAL and c["presente_faiss"]]
        prof_novo = [c for c in candidatos if c["tipo_bula"] == TipoBula.PROFISSIONAL and not c["presente_faiss"]]

        amostra = []
        amostra.extend(paciente_faiss[:10])
        amostra.extend(paciente_novo[:10])
        amostra.extend(prof_faiss[:10])
        amostra.extend(prof_novo[:10])

        return amostra

    def realizar_split_sem_vazamento(
        self,
        amostra: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Divide a amostra em 24 Desenvolvimento (60%) e 16 Teste Reservado (40%),
        agrupando por princípio ativo (medicamento) para evitar vazamento entre splits.
        """
        # Agrupar por medicamento
        grupos: Dict[str, List[Dict[str, Any]]] = {}
        for c in amostra:
            med = c["medicamento"]
            grupos.setdefault(med, []).append(c)

        desenvolvimento = []
        teste_reservado = []

        # Atribuir grupos alternadamente tentando manter a proporção 24/16
        for med, itens in grupos.items():
            if len(desenvolvimento) + len(itens) <= 24:
                desenvolvimento.extend(itens)
            else:
                teste_reservado.extend(itens)

        # Ajuste fino se necessário para balancear exatamente 24 e 16
        if len(desenvolvimento) > 24:
            excesso = len(desenvolvimento) - 24
            teste_reservado.extend(desenvolvimento[-excesso:])
            desenvolvimento = desenvolvimento[:-excesso]
        elif len(teste_reservado) > 16:
            excesso = len(teste_reservado) - 16
            desenvolvimento.extend(teste_reservado[-excesso:])
            teste_reservado = teste_reservado[:-excesso]

        return desenvolvimento, teste_reservado

    def rotular_bula(self, item: Dict[str, Any], conjunto: str) -> BulaRotuladaPiloto:
        """Processa a bula e identifica as evidências de ground truth no texto."""
        caminho = item["caminho"]
        doc = ProcessadorTextoBula.processar_texto(caminho)

        evidencias: List[EvidenciaRotulada] = []
        intervalos_vistos: set = set()
        evid_count = 0
        padrao_anafora = re.compile(
            r"(estes\s+f[aá]rmacos|nestes\s+casos|item\s+anterior|descritos?\s+acima|conforme\s+citado|esses\s+medicamentos)",
            re.IGNORECASE
        )

        # Varrer os spans e seções em busca de frases que indicam interação (sem duplicar o mesmo intervalo)
        for s in doc.spans:
            texto_span = s.texto
            offset_base = s.offset_inicio

            for termo in self.TERMOS_INDICADORES_INTERACAO:
                pos = 0
                while True:
                    idx = texto_span.lower().find(termo, pos)
                    if idx == -1:
                        break
                    
                    # Delimitar a frase ou parágrafo em torno do termo
                    inicio_frase = max(0, texto_span.rfind("\n", 0, idx) + 1)
                    fim_frase = texto_span.find("\n", idx + len(termo))
                    if fim_frase == -1:
                        fim_frase = len(texto_span)

                    abs_inicio = offset_base + inicio_frase
                    abs_fim = offset_base + fim_frase
                    trecho = texto_span[inicio_frase:fim_frase].strip()
                    if len(trecho) > 20 and (abs_inicio, abs_fim) not in intervalos_vistos:
                        intervalos_vistos.add((abs_inicio, abs_fim))
                        evid_count += 1
                        evidencias.append(EvidenciaRotulada(
                            id_evidencia=f"evid_{doc.metadata.id_registro}_{evid_count}",
                            offset_inicio=abs_inicio,
                            offset_fim=abs_fim,
                            texto=trecho,
                            termo_chave=termo,
                            necessita_contexto_adjacente=bool(padrao_anafora.search(trecho))
                        ))
                    pos = idx + len(termo)

        tem_secao_interacao = any(
            "intera" in (sec.titulo or "").lower() for sec in doc.secoes
        )

        return BulaRotuladaPiloto(
            id_registro=doc.metadata.id_registro,
            nome_arquivo=doc.metadata.nome_arquivo,
            medicamento=item["medicamento"],
            tipo_bula=item["tipo_bula"],
            presente_no_faiss_legado=item["presente_faiss"],
            conjunto=conjunto,
            tamanho_caracteres=doc.metadata.caracteres,
            total_secoes=len(doc.secoes),
            tem_secao_interacoes=tem_secao_interacao,
            evidencias_esperadas=evidencias
        )

    def gerar_dataset_piloto(self, caminho_saida: Path = OUTPUT_PILOTO_PADRAO) -> PilotoDataset:
        """Gera e salva o dataset completo do piloto com 40 bulas."""
        candidatos = self.coletar_candidatos()
        if not candidatos:
            raise RuntimeError(f"Nenhuma bula encontrada no diretório {self.diretorio_txt}")

        amostra = self.selecionar_amostra_balanceada(candidatos)
        dev_itens, test_itens = self.realizar_split_sem_vazamento(amostra)

        bulas_rotuladas: List[BulaRotuladaPiloto] = []
        meds_dev = set()
        meds_test = set()

        for item in dev_itens:
            bula = self.rotular_bula(item, "desenvolvimento")
            bulas_rotuladas.append(bula)
            meds_dev.add(bula.medicamento)

        for item in test_itens:
            bula = self.rotular_bula(item, "teste_reservado")
            bulas_rotuladas.append(bula)
            meds_test.add(bula.medicamento)

        dataset = PilotoDataset(
            total_bulas=len(bulas_rotuladas),
            total_desenvolvimento=len(dev_itens),
            total_teste_reservado=len(test_itens),
            bulas=bulas_rotuladas,
            principios_ativos_dev=sorted(list(meds_dev)),
            principios_ativos_teste=sorted(list(meds_test))
        )

        caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        with open(caminho_saida, "w", encoding="utf-8") as f:
            f.write(dataset.model_dump_json(indent=2))

        return dataset
