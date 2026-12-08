"""Materializa a revisão documental do assistente, sem ler predições do sistema.

Não é revisão clínica externa nem revisão cega: as respostas históricas já estavam disponíveis.
Os rótulos e hipóteses abaixo foram redigidos após leitura dos trechos originais.
"""
import re
from src.avaliacao.validacao_fluxo_v4 import PASTA, ler, salvar, hash_objeto, sha
from src.config import TXT_BULAS_DIR

# Ordem dos 24 trechos de desenvolvimento já congelados, incluindo controles negativos.
ROTULOS = [
 ("RELEVANTE", "Lista de uso concomitante na seção de interações, sem inventar efeitos específicos."),
 ("IRRELEVANTE", "Descrição dos estudos MEDAL e gastroproteção; não afirma interação no trecho."),
 ("RELEVANTE", "Afirmação negativa sobre interações e ausência de alteração com alimentos deve ser preservada."),
 ("RELEVANTE", "Descreve explicitamente resultado do uso concomitante com álcool, inclusive negação de efeito."),
 ("IRRELEVANTE", "Indicação e apresentação; cita outros medicamentos como causas de ressecamento, sem associação com Maxidrate."),
 ("RELEVANTE", "Ausência de registros de interação é informação pertinente à triagem, não prova universal de segurança."),
 ("IRRELEVANTE", "Composição, indicação e contraindicações próprias sem associação medicamentosa descrita."),
 ("RELEVANTE", "Nega interação direta, mas determina evitar outras medicações simultaneamente."),
 ("RELEVANTE", "Uso com inibidores da ECA/alisquireno e efeitos condicionais explícitos; início truncado requer contexto."),
 ("IRRELEVANTE", "Comparação terapêutica e mecanismo farmacodinâmico, sem interação descrita neste trecho."),
 ("IRRELEVANTE", "Apresentação e composição da galantamina, sem relação entre medicamentos."),
 ("RELEVANTE", "Cautela com fármacos que reduzem frequência cardíaca, com digoxina explicitamente citada."),
 ("RELEVANTE", "Lista interações do levomefolato e distingue informações sobre ácido fólico."),
 ("RELEVANTE", "Discute interações, hipóteses e condições; não converter hipótese teórica em fato."),
 ("RELEVANTE", "Uso concomitante altera absorção e exige cautela/intervalo de administração."),
 ("RELEVANTE", "Contém contraindicação explícita de associação de ciprofloxacino com tizanidina."),
 ("RELEVANTE", "Associações com dissulfiram, anticoagulantes e álcool e seus efeitos."),
 ("RELEVANTE", "Efeito anticoagulante/sangramento e recomendações durante e após secnidazol."),
 ("RELEVANTE", "Descreve diminuição de efeito do captopril e risco de toxicidade do lítio."),
 ("IRRELEVANTE", "Resultados de estudos de eficácia e subgrupos, sem interação descrita no trecho."),
 ("RELEVANTE", "Recomenda evitar associação de omeprazol com clopidogrel; não especifica ali o mecanismo."),
 ("RELEVANTE", "Resultados quantitativos do uso de omeprazol com antirretrovirais e clopidogrel."),
 ("IRRELEVANTE", "Tabela de alterações de bula; títulos não constituem evidência de interação."),
 ("RELEVANTE", "Descreve associações específicas de lítio e efeitos condicionais e bidirecionais."),
]

# Âncoras literais dos trechos lidos, par solicitado e interpretação documental esperada.
EXTRACOES = [
 (4, "Desloratadina", "Álcool", r"Nos estudos.*?sonolência\.", "A administração concomitante de álcool não aumentou a sonolência nos estudos descritos."),
 (9, "Candesartana cilexetila hidroclorotiazida", "Alisquireno", r"recomendado com medicamentos.*?falência renal aguda\);", "A associação descrita pode causar hipotensão, hipercalemia e alterações na função renal."),
 (12, "Bromidrato de galantamina", "Digoxina", r"Condições cardiovasculares:.*?betabloqueadores\.", "O efeito sobre a frequência cardíaca pode ser importante no uso concomitante com digoxina."),
 (15, "Cloridrato de ciprofloxacino", "Sucralfato", r"O uso simultâneo com antiácidos.*?soluções nutrientes\.", "O uso simultâneo de sucralfato reduz a absorção de ciprofloxacino."),
 (16, "Cloridrato de ciprofloxacino", "Tizanidina", r"4\. CONTRAINDICAÇÕES.*?Medicamentosas.*?\)\.", "A administração concomitante de ciprofloxacino e tizanidina é contraindicada."),
 (17, "Secnidazol", "Dissulfiram", r"- dissulfiram:.*?concomitantemente\.", "Foram relatadas reações psicóticas em pacientes que usavam secnidazol e dissulfiram concomitantemente."),
 (18, "Secnidazol", "Varfarina", r"- anticoagulantes orais.*?seu término\.", "A associação com varfarina pode aumentar o efeito anticoagulante e o risco de sangramento."),
 (19, "Captopril", "Carbonato de lítio", r"Os riscos de toxicidade.*?captopril\.", "Os riscos de toxicidade causados pelo lítio podem aumentar quando usado com captopril."),
 (19, "Captopril", "Indometacina", r"A indometacina.*?captopril\.", "A indometacina pode diminuir o efeito do captopril."),
 (22, "Omeprazol", "Clopidogrel", r"Clopidogrel\s+Num estudo.*?em conjunto\.", "A exposição ao metabólito ativo do clopidogrel diminuiu quando administrado com omeprazol no estudo descrito."),
 (22, "Omeprazol", "Rilpivirina", r"Rilpivirina\s+Após doses.*?para a rilpivirina\.", "No estudo descrito, a ASC da rilpivirina diminuiu em 40% com omeprazol."),
 (22, "Omeprazol", "Atazanavir", r"Atazanavir\s+Após.*?95%\.", "No estudo descrito, a ASC do atazanavir diminuiu em 94% com omeprazol."),
 (24, "Carbonato de lítio", "Carbamazepina", r"Carbamazepina:.*?neurotóxicos\.", "A administração concomitante de carbamazepina e lítio pode aumentar o risco de efeitos neurotóxicos."),
 (24, "Carbonato de lítio", "Metronidazol", r"Metronidazol:.*?reduzida\.", "O uso concomitante de metronidazol com lítio pode provocar toxicidade do lítio devido à depuração renal reduzida."),
 (24, "Carbonato de lítio", "Fluoxetina", r"Fluoxetina:.*?séricas.*?lítio\.", "O uso concomitante de fluoxetina com lítio pode aumentar ou diminuir as concentrações séricas de lítio."),
]
NEGATIVOS = [(2, "Etoricoxibe", "Varfarina"), (5, "Maxidrate", "Alprazolam"),
             (6, "Maxidrate", "Varfarina"), (11, "Bromidrato de galantamina", "Varfarina"),
             (23, "Carbonato de lítio", "Carbamazepina")]
OPOSTAS = {
 8: "O uso de lítio com captopril diminui os riscos de toxicidade do lítio.",
 9: "A indometacina aumenta o efeito do captopril.",
 11: "No estudo descrito, a ASC da rilpivirina aumentou com omeprazol.",
 12: "No estudo descrito, a ASC do atazanavir aumentou com omeprazol.",
 13: "A administração concomitante de carbamazepina e lítio diminui o risco de efeitos neurotóxicos.",
}


def preparar():
    casos = ler(PASTA / "casos_desenvolvimento.json")
    assert len(casos) == len(ROTULOS)
    classificados = []
    for c, (rotulo, motivo) in zip(casos, ROTULOS):
        p = TXT_BULAS_DIR / c["nome_arquivo"]
        assert sha(p) == c["sha256_fonte"]
        assert p.read_text(encoding="utf-8", errors="ignore")[c["inicio"]:c["fim"]] == c["texto"]
        classificados.append(dict(c, gabarito_revisado=rotulo, justificativa_revisao=motivo))
    extracoes = []
    for numero, (base, a, b, padrao, efeito) in enumerate(EXTRACOES, 1):
        c = classificados[base-1]
        m = re.search(padrao, c["texto"], re.S | re.I)
        if not m:
            raise ValueError(f"Âncora não encontrada: extracao-{numero:02} / {c['id']}")
        extracoes.append({"id": f"extracao-{numero:02}", "caso_base": c["id"],
            "medicamento_principal": a, "medicamento_interagente": b,
            "citacao": m.group(), "inicio_citacao": c["inicio"] + m.start(),
            "fim_citacao": c["inicio"] + m.end(), "efeito_esperado": efeito,
            "relacao_esperada": True, "classe_nli_esperada": "SUSTENTADA"})
    for base, a, b in NEGATIVOS:
        c = classificados[base-1]
        extracoes.append({"id": f"extracao-{len(extracoes)+1:02}", "caso_base": c["id"],
            "medicamento_principal": a, "medicamento_interagente": b,
            "relacao_esperada": False, "citacao": c["texto"][:100],
            "efeito_esperado": f"{a} com {b} aumenta o risco de hemorragia.",
            "classe_nli_esperada": "NEUTRA"})
    nli = [dict(e, id=e["id"].replace("extracao", "nli")) for e in extracoes]
    for numero, hipotese in OPOSTAS.items():
        e = extracoes[numero-1]
        nli.append(dict(e, id=f"nli-oposta-{numero:02}", efeito_esperado=hipotese, classe_nli_esperada="CONTRADITA"))
    gold = {"versao": "gabarito-documental-v1", "origem": "revisao_documental_do_assistente",
        "independente_das_predicoes": True, "revisao_clinica_externa": False, "revisao_cega": False,
        "criterio": "Pertinência inclui resultados negativos explícitos; títulos e comparações isoladas não são interações.",
        "hash_casos_originais": hash_objeto(casos), "classificacao": classificados,
        "extracao": extracoes, "nli": nli}
    salvar(PASTA / "gabarito_documental.json", gold)
    print(f"Gabarito congelado: {len(classificados)} classificações, {len(extracoes)} extrações, {len(nli)} controles NLI.")


if __name__ == "__main__":
    preparar()
