"""Medições observadas por camada contra gabarito documental congelado."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from src.avaliacao.validacao_fluxo_v4 import PASTA, ler, salvar, hash_objeto, sha, avaliar_liberacao
from src.config import TXT_BULAS_DIR

SAIDA = PASTA / "qualidade_documental"


def normalizar(texto):
    return " ".join(texto.split())


def conferir_gabarito(gold):
    casos = {c["id"]: c for c in gold["classificacao"]}
    for c in casos.values():
        p = TXT_BULAS_DIR / c["nome_arquivo"]
        if sha(p) != c["sha256_fonte"] or p.read_text(encoding="utf-8", errors="ignore")[c["inicio"]:c["fim"]] != c["texto"]:
            raise ValueError("Fonte do gabarito alterada")
    for e in gold["extracao"]:
        if e["citacao"] not in casos[e["caso_base"]]["texto"]:
            raise ValueError("Citação do gabarito fora da fonte")
    return casos


def revisar_piloto(gold, caminho_original=None):
    piloto = ler(caminho_original or PASTA / "piloto/relatorio.json")
    gabarito = {c["id"]: c for c in gold["classificacao"]}
    for c in piloto["casos"]:
        esperado = gabarito[c["id"]]
        c["gabarito_revisado"] = esperado["gabarito_revisado"]
        c["acerto"] = c.get("decisao") == c["gabarito_revisado"]
    piloto["sha256_gabarito"] = hash_objeto(gold)
    piloto["acuracia_classificacao"] = sum(c["acerto"] for c in piloto["casos"]) / len(piloto["casos"])
    salvar(SAIDA / "piloto_revisado.json", piloto)
    return piloto


def coletar_extracoes(gold, workers=3, refazer=()):
    from src.analise.extrator_compartilhado import ExtratorCompartilhado
    import os
    from src.config import resolver_configuracao
    if resolver_configuracao().modo_gerador != "minimax":
        raise ValueError("A avaliação generativa exige MiniMax real.")
    casos = conferir_gabarito(gold)
    def executar(e):
        c = casos[e["caso_base"]]
        destino = SAIDA / "extracoes" / (e["id"] + ".json")
        assinatura = hash_objeto({"caso": c, "par": [e["medicamento_principal"], e["medicamento_interagente"]],
                                 "versao_extrator": ExtratorCompartilhado.VERSAO})
        if e["id"] not in refazer and destino.exists() and (antigo := ler(destino)).get("assinatura") == assinatura and not antigo.get("erro"):
            return antigo
        extrator = ExtratorCompartilhado()
        span = {"span_id": e["id"], "id_bula": c["nome_arquivo"], "nome_arquivo": c["nome_arquivo"],
            "medicamento": e["medicamento_principal"], "texto": c["texto"],
            "sha256_fonte": c["sha256_fonte"], "offset_inicio": c["inicio"], "offset_fim": c["fim"]}
        try:
            resultados = extrator.extrair([span], [e["medicamento_principal"], e["medicamento_interagente"]])
            resultado = {"id": e["id"], "assinatura": assinatura,
                "candidatas": [r.model_dump(mode="json") for r in resultados], "execucao": extrator.ultima_execucao}
        except Exception as exc:
            resultado = {"id": e["id"], "assinatura": assinatura, "erro": type(exc).__name__}
        salvar(destino, resultado)
        return resultado
    resultados = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for futuro in as_completed([pool.submit(executar, e) for e in gold["extracao"]]):
            r = futuro.result()
            resultados.append(r)
            print(f"Extração {r['id']}: {r.get('erro') or str(len(r['candidatas'])) + ' candidata(s)'}", flush=True)
    resultados.sort(key=lambda r:r["id"])
    salvar(SAIDA / "extracoes_observadas.json", resultados)
    return resultados


def avaliar_nli(gold):
    from src.verificacao.verificador_nli import VerificadorFactualNLI
    from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
    import torch
    torch.set_num_threads(4)
    verificador = VerificadorFactualNLI(backend="transformers")
    casos = conferir_gabarito(gold)
    resultados = []
    for e in gold["nli"]:
        c = casos[e["caso_base"]]
        candidata = RelacaoExtraidaCandidata(id_candidato=e["id"],
            medicamento_principal=e["medicamento_principal"], medicamento_interagente=e["medicamento_interagente"],
            mencao_literal=e["citacao"], efeito_clinico=e["efeito_esperado"], span_origem_id=e["id"])
        try:
            r = verificador.verificar_candidata(candidata, c["texto"], nome_arquivo=c["nome_arquivo"])
            resultado = {"id": e["id"], "esperado": e["classe_nli_esperada"],
                "observado": r.verificacao.classificacao.value, "auditoria": r.model_dump(mode="json"),
                "acerto": r.verificacao.classificacao.value == e["classe_nli_esperada"]}
        except Exception as exc:
            resultado = {"id": e["id"], "erro": type(exc).__name__, "acerto": False}
        resultados.append(resultado)
        salvar(SAIDA / "nli_observado.json", resultados)
        print(f"NLI {e['id']}: {resultado.get('observado', resultado.get('erro'))}", flush=True)
    return resultados


def avaliar_rag(gold):
    from src.analise.recuperador_contextual import RecuperadorEvidenciasContextuais
    from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
    recuperador = RecuperadorEvidenciasContextuais()
    casos = conferir_gabarito(gold)
    resultados = []
    for e in gold["extracao"]:
        if not e["relacao_esperada"]:
            continue
        c = casos[e["caso_base"]]
        try:
            r = recuperador.recuperar_para_lista_medicamentos([e["medicamento_principal"], e["medicamento_interagente"]])
            evidencias = r.evidencias_filtradas_lista_atual
            hit = any(ev.nome_arquivo == c["nome_arquivo"] and
                normalizar(e["citacao"]) in normalizar(ev.texto_contexto_expandido) for ev in evidencias)
            resultados.append({"id": e["id"], "encontrado": hit, "top_k_por_par": 5,
                "evidencias": [ev.model_dump(mode="json") for ev in evidencias]})
        except Exception as exc:
            resultados.append({"id": e["id"], "encontrado": False, "erro": type(exc).__name__})
        salvar(SAIDA / "rag_observado.json", resultados)
    return resultados


def consolidar(gold, piloto):
    integrada = ler(SAIDA / "resumo_verificacao_integrada.json") if (SAIDA / "resumo_verificacao_integrada.json").exists() else {}
    nli = ler(SAIDA / "nli_observado.json") if (SAIDA / "nli_observado.json").exists() else []
    rag = ler(SAIDA / "rag_observado.json") if (SAIDA / "rag_observado.json").exists() else []
    extracoes = ler(SAIDA / "extracoes_observadas.json") if (SAIDA / "extracoes_observadas.json").exists() else []
    revisao = ler(SAIDA / "revisao_extracoes.json") if (SAIDA / "revisao_extracoes.json").exists() else {}
    anotacoes = revisao.get("candidatas", {}) if revisao.get("sha256_predicoes") == hash_objeto(extracoes) else {}
    candidatas = [c for r in extracoes for c in r.get("candidatas", [])]
    julgamentos_completos = bool(extracoes) and all(c["id_candidato"] in anotacoes for c in candidatas)
    esperados_positivos = {e["id"] for e in gold["extracao"] if e["relacao_esperada"]}
    detectados = {r["id"] for r in extracoes if any(anotacoes.get(c["id_candidato"], {}).get("sustentada") for c in r.get("candidatas", []))}
    relevantes = [c for c in piloto["casos"] if c["gabarito_revisado"] == "RELEVANTE"]
    conjuntos_completos = (
        {r["id"] for r in nli} == {e["id"] for e in gold["nli"]}
        and {r["id"] for r in rag} == esperados_positivos
        and {r["id"] for r in extracoes} == {e["id"] for e in gold["extracao"]}
        and not any("erro" in r for r in nli + rag + extracoes)
        and integrada.get("casos") == len(gold["extracao"]))
    qualidade = {"sha256_piloto": hash_objeto(piloto), "sha256_gabarito": hash_objeto(gold),
        "tipo_revisao": "documental_assistente_sem_revisao_clinica_externa",
        "avaliacao_completa": conjuntos_completos and julgamentos_completos,
        "revisao_independente": True, "revisao_clinica_externa": False,
        "acuracia_classificacao": piloto["acuracia_classificacao"],
        "recall_selecao": sum(c.get("decisao") in ("RELEVANTE", "INCERTO") for c in relevantes)/len(relevantes),
        "recall_rag": sum(r["encontrado"] for r in rag)/len(rag) if rag else None,
        "precisao_extracao": sum(anotacoes[c["id_candidato"]]["sustentada"] for c in candidatas)/len(candidatas)
                              if julgamentos_completos and candidatas else None,
        "recall_extracao": len(detectados & esperados_positivos)/len(esperados_positivos) if julgamentos_completos else None,
        "acuracia_nli": sum(r["acerto"] for r in nli)/len(nli) if nli else None,
        "recall_confirmacao": integrada.get("recall_confirmacao"),
        "falsas_confirmacoes": integrada.get("falsas_confirmacoes"),
        "erros_criticos": (sum(r.get("observado") == "SUSTENTADA" and r.get("esperado") != "SUSTENTADA" for r in nli)
            + sum(a.get("erro_critico", False) for a in anotacoes.values())) if julgamentos_completos and nli else None,
        "denominadores": {"classificacao": len(piloto["casos"]), "selecao": len(relevantes),
            "rag": len(rag), "extracao_candidatas": len(candidatas), "extracao_relacoes_esperadas": len(esperados_positivos), "nli": len(nli),
            "verificacao_casos":integrada.get("casos"), "verificacao_positivos":integrada.get("total_positivos")},
        "limites": ["Gabarito de desenvolvimento; sem avaliação das 16 fontes reservadas.",
            "Recall de seleção mede retenção das classes do Jev nos trechos, não preparo de todas as bulas.",
            "RAG usa índices locais existentes; extração recebe trechos controlados. A verificação conjunta mede extração→NLI/coerência/persistência, não a TUI inteira."]}
    salvar(SAIDA / "qualidade.json", qualidade)
    salvar(SAIDA / "liberacao.json", avaliar_liberacao(piloto, {}, qualidade))
    print(json.dumps(qualidade, ensure_ascii=False, indent=2))
    return qualidade


def avaliar_verificacao_integrada(gold):
    """Executa NLI, coerência, fonte autêntica e persistência reais sobre as saídas observadas."""
    from src.persistencia.banco_sqlite import BancoSQLite
    from src.verificacao.pipeline_verificacao_persistencia import PipelineVerificacaoFactualPersistencia
    from src.verificacao.verificador_nli import VerificadorFactualNLI
    from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
    import torch
    torch.set_num_threads(4)
    casos = conferir_gabarito(gold)
    especificacoes = {e["id"]: e for e in gold["extracao"]}
    resultados = []
    for observado in ler(SAIDA / "extracoes_observadas.json"):
        e = especificacoes[observado["id"]]
        c = casos[e["caso_base"]]
        banco = BancoSQLite()
        pipeline = PipelineVerificacaoFactualPersistencia(banco, verificador_nli=VerificadorFactualNLI(backend="transformers"), diretorio_txt=TXT_BULAS_DIR)
        span = {"id_bula": c["nome_arquivo"], "nome_arquivo":c["nome_arquivo"], "texto":c["texto"],
                "offset_inicio":c["inicio"], "offset_fim":c["fim"]}
        candidatas = [RelacaoExtraidaCandidata.model_validate(a) for a in observado.get("candidatas", [])]
        auditado = pipeline.verificar_e_persistir_par(e["medicamento_principal"],e["medicamento_interagente"],
            candidatas, {observado["id"]:span})
        resultados.append({"id":observado["id"], "relacao_esperada":e["relacao_esperada"],
                           "auditoria":auditado.model_dump(mode="json")})
        salvar(SAIDA / "verificacao_integrada.json", resultados)
    positivos = [r for r in resultados if r["relacao_esperada"]]
    confirmados = [r for r in resultados if r["auditoria"]["total_candidatas_aprovadas"] > 0]
    resumo = {"casos":len(resultados), "positivos_confirmados":sum(r["relacao_esperada"] for r in confirmados),
              "total_positivos":len(positivos), "falsas_confirmacoes":sum(not r["relacao_esperada"] for r in confirmados),
              "recall_confirmacao":sum(r["relacao_esperada"] for r in confirmados)/len(positivos)}
    salvar(SAIDA / "resumo_verificacao_integrada.json", resumo)
    print(json.dumps(resumo, ensure_ascii=False))
    return resultados


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=["extracao", "nli", "rag", "verificacao", "consolidar", "revisar-piloto"])
    parser.add_argument("--piloto", type=Path)
    parser.add_argument("--refazer", nargs="*", default=[], help="IDs específicos de extração para reexecutar")
    args = parser.parse_args()
    gold = ler(PASTA / "gabarito_documental.json")
    conferir_gabarito(gold)
    if args.acao == "extracao": coletar_extracoes(gold, refazer=args.refazer)
    elif args.acao == "nli": avaliar_nli(gold)
    elif args.acao == "rag": avaliar_rag(gold)
    elif args.acao == "verificacao": avaliar_verificacao_integrada(gold)
    elif args.acao == "revisar-piloto": revisar_piloto(gold, args.piloto)
    else: consolidar(gold, ler(SAIDA / "piloto_revisado.json"))


if __name__ == "__main__": main()
