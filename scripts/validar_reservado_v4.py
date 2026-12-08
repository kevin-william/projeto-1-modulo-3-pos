"""Avaliação reservada da classificação Jev; rótulos definidos antes das predições."""
from src.avaliacao.validacao_fluxo_v4 import PASTA, ler, salvar, hash_objeto, executar_casos, sha
from src.config import RAIZ_PROJETO

ROTULOS = [
 ("RELEVANTE", "Uso concomitante e efeitos/negações explícitos: sinvastatina, grapefruit, CYP3A4 e outros."),
 ("IRRELEVANTE", "Ensaios de insuficiência cardíaca e bibliografia, sem afirmação de interação específica neste trecho."),
 ("RELEVANTE", "Lista de interagentes do clonazepam e efeito do suco de toranja."),
 ("RELEVANTE", "Lista de associações e efeito do suco de toranja, com informações negativas preservadas."),
 ("IRRELEVANTE", "Advertências de direção, gestação e lactação; estudos de outros benzodiazepínicos não são coadministração."),
 ("RELEVANTE", "Associação de ácido valproico e clonazepam pode causar estado epiléptico de pequeno mal."),
 ("RELEVANTE", "Associações da prednisona e aumento de úlcera com AINEs/álcool."),
 ("RELEVANTE", "Interações de prednisona por metabolismo, potássio e outros mecanismos explícitos."),
 ("RELEVANTE", "Ausência de interações identificadas é informação pertinente à triagem."),
 ("RELEVANTE", "Afirmação negativa de interações conhecidas do aciclovir creme deve ser retida."),
 ("RELEVANTE", "Advertência explícita sobre quetiapina com outros fármacos e álcool."),
 ("INCERTO", "Advertências de QT com referência a interações, mas início truncado e sem interagente identificado neste trecho."),
 ("RELEVANTE", "Contraindicações envolvendo tratamento com IMAO e cisaprida."),
 ("RELEVANTE", "Administração concomitante com eletrochoque tem risco explicitamente descrito; associação terapêutica a reter para contexto."),
 ("RELEVANTE", "Ausência de relatos de interação da mupirocina é informação pertinente."),
 ("RELEVANTE", "Ausência de relatos de interações, sem inferir segurança universal."),
]


def preparar():
    casos = ler(PASTA / "reservado/casos_sem_predicoes.json")
    if len(casos) != 16:
        raise ValueError("O reservado deve conter exatamente 16 fontes.")
    revisados = [dict(c, gabarito_revisado=r, justificativa_revisao=j) for c,(r,j) in zip(casos,ROTULOS)]
    gold = {"casos":revisados, "revisao":"documental_do_assistente_antes_das_predicoes_reservadas",
        "revisao_clinica_externa":False, "limiar_acuracia":.90, "recall_retencao_minimo":1.0,
        "escopo":"Classificação e retenção de trechos; não mede isoladamente extração ou NLI nas fontes reservadas.",
        "sha256_codigo": {p:sha(RAIZ_PROJETO/p) for p in ["src/adaptadores/jev_adapter.py","src/analise/extrator_compartilhado.py","src/verificacao/verificador_nli.py"]}}
    destino = PASTA / "reservado/gabarito_congelado.json"
    if destino.exists() and ler(destino) != gold:
        raise ValueError("O reservado já foi congelado com outra configuração; não alterar após as predições.")
    salvar(destino,gold)
    return gold


def main():
    gold = preparar()
    r = executar_casos(gold["casos"], PASTA / "reservado/execucao", limite=16)
    relevantes = [c for c in r["casos"] if c.get("gabarito_revisado") == "RELEVANTE"]
    recall = sum(c.get("decisao") in ("RELEVANTE","INCERTO") for c in relevantes)/len(relevantes)
    aprovado = r["erros"] == 0 and r["acuracia_classificacao"] >= .90 and recall >= 1
    resumo = {"aprovado":aprovado, "acuracia":r["acuracia_classificacao"], "recall_retencao":recall,
        "total":16, "relevantes":len(relevantes), "sha256_gabarito":hash_objeto(gold),
        "divergencias":[{"id":c["id"],"esperado":c.get("gabarito_revisado"),"observado":c.get("decisao")} for c in r["casos"] if not c.get("acerto")],
        "escopo":gold["escopo"]}
    salvar(PASTA / "reservado/resultado.json",resumo)
    print(resumo)
    if not aprovado:
        raise SystemExit("Reservado não atingiu os critérios; não iniciar lote integral.")


if __name__ == "__main__": main()
