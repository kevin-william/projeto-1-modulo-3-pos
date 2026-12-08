"""Reaplica controles determinísticos às respostas preservadas e registra a revisão documental."""
from shutil import copy2
from src.avaliacao.validacao_fluxo_v4 import PASTA, ler, salvar, hash_objeto
from src.avaliacao.qualidade_documental_v4 import SAIDA, conferir_gabarito
from src.analise.extrator_compartilhado import ExtratorCompartilhado
from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata

JUSTIFICATIVAS = {
 1: "Preserva a negação e o resultado descrito dos estudos com álcool.",
 2: "Mantém a possibilidade de hipotensão, hipercalemia e alteração renal com a associação citada.",
 4: "A anáfora 'o mesmo acontece' retoma a redução de absorção da frase anterior; intervalo posológico também consta da fonte.",
 5: "A associação citada está dentro de CONTRAINDICAÇÕES; não foi inventado um mecanismo.",
 6: "Reações psicóticas/surto/estado confusional constam da citação; o grau GRAVE não estava explícito e foi removido pelo backend.",
 7: "Aumento do efeito anticoagulante e sangramento estão explícitos, com varfarina nomeada.",
 8: "Toxicidade do lítio pode aumentar com captopril; direção preservada.",
 9: "Indometacina pode diminuir efeito de captopril, sem inverter direção.",
 10: "A versão ajustada limita o efeito à exposição do metabólito ativo, sem extrapolar eficácia clínica.",
 11: "Percentuais de redução da rilpivirina correspondem à fonte.",
 12: "Percentuais de redução do atazanavir correspondem à fonte.",
 13: "Neurotoxicidade com carbamazepina/lítio explicitamente documentada; preservada substring original com espaços OCR.",
 14: "Toxicidade do lítio com metronidazol explicitamente documentada; citação é substring original.",
 15: "Preserva as duas direções possíveis para concentração de lítio com fluoxetina.",
}


def main():
    atuais = ler(SAIDA / "extracoes_observadas.json")
    if hash_objeto(atuais) == "64fb4b7a60435567a2d9af416aa019753ac6139f0319b867445be823ea9656fb":
        terceira = next(r for r in atuais if r["id"] == "extracao-03")
        assert hash_objeto(terceira) == "88ac5a77f58288481f911ebe5a6cbcbeea48febcb2b0da88ebb76bea3a438b9b"
        revisao = ler(SAIDA / "revisao_extracoes.json")
        revisao["sha256_predicoes"] = hash_objeto(atuais)
        revisao["candidatas"]["extracao-03-c0"] = {"sustentada":True, "erro_critico":False,
            "justificativa":"A citação recuperada é literal; o parágrafo cardiovascular descreve os efeitos vagotônicos e a relevância do uso de digoxina, sem inferir gravidade."}
        revisao["omissoes"] = []
        revisao["adendo"] = "Uma nova execução de galantamina/digoxina foi lida e revisada após o reparo limitado da citação; os demais casos foram reutilizados."
        salvar(SAIDA / "revisao_extracoes.json", revisao)
        print("Adendo revisado: 15 candidatas sustentadas documentalmente.")
        return
    gold = ler(PASTA / "gabarito_documental.json")
    casos = conferir_gabarito(gold)
    especificacoes = {e["id"]: e for e in gold["extracao"]}
    anterior = SAIDA / "extracoes_antes_validacao_backend.json"
    if not anterior.exists():
        copy2(SAIDA / "extracoes_observadas.json", anterior)
    resultados = ler(anterior)
    # Este parecer vale somente para as respostas efetivamente lidas nesta revisão.
    if hash_objeto(resultados) != "5233f01bfb4afcde12ef5df46cd29692f5951ef0c4e7c19c368639585f87be89":
        raise ValueError("Predições diferentes das revisadas; nova revisão documental é necessária.")
    for r in resultados:
        e = especificacoes[r["id"]]
        c = casos[e["caso_base"]]
        finais = []
        for raw in r.get("candidatas", []):
            if not ExtratorCompartilhado.ha_contexto_associacao(c["texto"]):
                r.setdefault("execucao", {}).setdefault("rejeicoes", []).append(
                    {"span_id": r["id"], "motivo": "SEM_CONTEXTO_DE_ASSOCIACAO"})
                continue
            candidata = ExtratorCompartilhado.normalizar_severidade(RelacaoExtraidaCandidata.model_validate(raw))
            assert candidata.mencao_literal in c["texto"]
            finais.append(candidata.model_dump(mode="json"))
        r["candidatas"] = finais
        r["validacao_backend_reaplicada_sem_chamada_remota"] = True
        r["assinatura_anterior"] = r["assinatura"]
        r["assinatura"] = hash_objeto({"caso": c, "par": [e["medicamento_principal"],e["medicamento_interagente"]],
                                      "versao_extrator": ExtratorCompartilhado.VERSAO})
        salvar(SAIDA / "extracoes" / (r["id"] + ".json"), r)
    salvar(SAIDA / "extracoes_observadas.json", resultados)
    julgamentos = {}
    for r in resultados:
        for cand in r.get("candidatas", []):
            numero = int(r["id"].split("-")[-1])
            if numero not in JUSTIFICATIVAS:
                raise ValueError("Candidata sem revisão documental explícita")
            julgamentos[cand["id_candidato"]] = {"sustentada": True, "erro_critico": False,
                "justificativa": JUSTIFICATIVAS[numero]}
    salvar(SAIDA / "revisao_extracoes.json", {"sha256_predicoes": hash_objeto(resultados),
        "metodo": "revisao_documental_do_assistente_contra_os_trechos_originais",
        "revisao_cega": False, "revisao_clinica_externa": False, "candidatas": julgamentos,
        "omissoes": [{"id":r["id"],"motivo":"Citação gerada não literal rejeitada; relação não recuperada"}
                     for r in resultados if r["id"] == "extracao-03"],
        "negativos": {"extracao-17": "Menção ao efeito adverso do alprazolam não descreve interação com Maxidrate; removida pelo backend."}})
    print(f"{len(julgamentos)} candidatas revistas; dados anteriores preservados.")


if __name__ == "__main__": main()
