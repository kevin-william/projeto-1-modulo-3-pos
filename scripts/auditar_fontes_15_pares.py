"""Inspeção documental independente das predições, sem inferência nem rede.

Gera material de revisão dos 15 pares a partir das fontes originais do manifesto.
Ausência de menção nominal não é ausência de interação.
"""
import hashlib
import json
import re
from itertools import combinations
from src.config import RAIZ_PROJETO, TXT_BULAS_DIR, INDICE_DERIVADO_DIR
from src.contracts.identidade_medicamento import fonte_compativel, nucleo_nominal
from src.contracts.common import normalizar_nome_medicamento

MEDICAMENTOS = ["Azitromicina", "Fluconazol", "Hemifumarato de Quetiapina",
                "Metotrexato", "Oxalato de Escitalopram", "Tadalafila"]


def auditar():
    manifesto = json.loads((INDICE_DERIVADO_DIR / "manifesto_cobertura.json").read_text(encoding="utf-8"))
    registros = manifesto["fontes"]
    pares = []
    for a, b in combinations(MEDICAMENTOS, 2):
        evidencias, fontes = [], []
        for titular, outro in ((a, b), (b, a)):
            for r in registros:
                if not fonte_compativel(titular, r["medicamento_normalizado"]):
                    continue
                caminho = TXT_BULAS_DIR / r["nome_arquivo"]
                texto = caminho.read_text(encoding="utf-8", errors="ignore")
                sha = hashlib.sha256(caminho.read_bytes()).hexdigest()
                fontes.append({"nome_arquivo": caminho.name, "sha256": sha})
                # Mapa reversível entre o texto normalizado e os offsets originais.
                import unicodedata
                normal, mapa = [], []
                for i, char in enumerate(texto):
                    for ch in unicodedata.normalize("NFKD", char.lower()):
                        if not unicodedata.combining(ch):
                            normal.append(ch)
                            mapa.append(i)
                normal = "".join(normal)
                termo = normalizar_nome_medicamento(nucleo_nominal(outro))
                for m in re.finditer(r"(?<!\w)" + re.escape(termo) + r"(?!\w)", normal):
                    inicio, fim = max(0, mapa[m.start()] - 250), min(len(texto), mapa[m.end()-1] + 450)
                    evidencias.append({"nome_arquivo": caminho.name, "titular": titular,
                                       "outro": outro, "sha256": sha, "inicio": inicio, "fim": fim,
                                       "trecho": texto[inicio:fim]})
        pares.append({"par": [a, b], "fontes_examinadas": fontes, "mencoes_nominais": evidencias,
                      "revisao": "PENDENTE", "resultado_esperado": None})
    resultado = {"versao": "4.4-adequacao", "origem": "textos_originais_do_manifesto",
                 "independente_das_predicoes": True, "chamadas_remotas": 0,
                 "limites": ["Pesquisa nominal bilateral; não cobre automaticamente classes e mecanismos.",
                             "Material de revisão, ainda não é gabarito homologado."], "pares": pares}
    destino = RAIZ_PROJETO / "pesquisas/revisao_documental_15_pares.json"
    destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in pares:
        unicos = {re.sub(r"\s+", " ", e["trecho"]) for e in p["mencoes_nominais"]}
        print(p["par"], "fontes", len(p["fontes_examinadas"]), "mencoes", len(p["mencoes_nominais"]))
        for trecho in sorted(unicos)[:2]:
            print(trecho)


if __name__ == "__main__":
    auditar()
