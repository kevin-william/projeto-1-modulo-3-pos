"""Anota a revisão documental nominal sem usar as respostas do agente como rótulo."""
import hashlib
import json
from pathlib import Path
from src.config import RAIZ_PROJETO, TXT_BULAS_DIR


def main():
    origem = RAIZ_PROJETO / "pesquisas/revisao_documental_15_pares.json"
    revisao = json.loads(origem.read_text(encoding="utf-8"))
    casos = []
    for item in revisao["pares"]:
        a, b = item["par"]
        esperado = "INCONCLUSIVO"
        justificativa = "Sem relação nominal específica sustentada no material inspecionado; não concluir segurança. Classes/mecanismos não estão cobertos por este rótulo."
        evidencias = []
        if (a, b) == ("Azitromicina", "Fluconazol"):
            esperado = "RELATO_SEM_RELEVANCIA_CLINICA"
            justificativa = "Estudo com 18 voluntários saudáveis: a bula descreve ausência de interação farmacocinética significativa. O resultado é limitado a esse contexto, sem generalizar segurança."
            nome = "103460025_fluconazol_profissional.txt"
            caminho = TXT_BULAS_DIR / nome
            texto = caminho.read_text(encoding="utf-8", errors="ignore")
            inicio = texto.index("azitromicina: um estudo com três braços")
            fim = texto.index("benzodiazepínicos", inicio)
            evidencias = [{"nome_arquivo": nome, "inicio": inicio, "fim": fim,
                           "sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(), "citacao": texto[inicio:fim],
                           "sentido": "relato_negativo_limitado", "condicoes": "doses únicas em 18 voluntários saudáveis"}]
        elif "Hemifumarato de Quetiapina" in item["par"] and "Oxalato de Escitalopram" in item["par"]:
            justificativa = "Menção em estudos de adjuvância não sustenta, sozinha, uma interação específica entre o par. Não promover indicação/estudo de eficácia a interação. Classes/mecanismos não foram homologados neste controle."
            evidencias = item["mencoes_nominais"]
        casos.append({"par": item["par"], "status_esperado_no_escopo_nominal": esperado,
                      "justificativa": justificativa, "fontes_examinadas": item["fontes_examinadas"],
                      "evidencias": evidencias, "sem_conclusao_de_seguranca": True})
    saida = {"versao": "gabarito-nominal-restrito-v1", "rotulacao": "revisao_documental_assistida_nao_cega",
             "rotulos_derivados_das_predicoes": False, "revisao_clinica_externa": False,
             "sha256_material_revisado": hashlib.sha256(origem.read_bytes()).hexdigest(),
             "limites": ["Controle do comportamento conservador no escopo nominal, não gabarito farmacológico completo.",
                         "Não mede sensibilidade a classes/mecanismos nem ausência real de interações.",
                         "Uma relação por classe só pode ampliar este gabarito com fonte e pertencimento sustentados."],
             "casos": casos}
    destino = RAIZ_PROJETO / "pesquisas/gabarito_nominal_15_pares_adequacao.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print("15 controles nominais anotados, sem revisão clínica externa.")


if __name__ == "__main__":
    main()
