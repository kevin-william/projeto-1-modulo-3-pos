"""Consolida evidências explícitas; nunca inclui .env, bancos ou modelos baixados."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

RAIZ = Path(__file__).resolve().parents[1]


def gerar():
    arquivos = [p for pasta in ("src", "tests", "scripts") for p in (RAIZ / pasta).rglob("*.py")]
    nomes = [
        "README.md", "correcoes-auditoria-v3.md", "auditoria-pre-etapa-11.md",
        ".env.example", "pytest.ini", "requirements.txt", "requirements.lock.txt",
        "requirements-nli.txt", "requirements-nli.lock.txt", "data/demo/000000001_etoricoxibe_profissional.txt",
        "pesquisas/avaliacao_integrador_v3_langsmith.json", "pesquisas/prova_minimax_corrigido.json",
        "pesquisas/prova_pipeline_real_corrigida.json", "pesquisas/benchmark_nli_mdeberta_real.json",
        "pesquisas/modelo_nli_mdeberta_manifesto.json", "pesquisas/comparacao_corpora_v3.json",
        "pesquisas/demo_offline_reproduzida.json", "pesquisas/testes_correcoes_v3.xml", "pesquisas/testes_portateis_v3.xml",
    ]
    arquivos += [RAIZ / n for n in nomes]
    faltantes = [str(p.relative_to(RAIZ)) for p in arquivos if not p.exists()]
    if faltantes:
        raise FileNotFoundError(f"Evidências ausentes: {faltantes}")
    testes = []
    for nome in ("testes_correcoes_v3.xml", "testes_portateis_v3.xml"):
        raiz = ET.parse(RAIZ / "pesquisas" / nome).getroot()
        suites = [raiz] if raiz.tag == "testsuite" else list(raiz)
        testes.append({"arquivo": nome, **{k: sum(int(s.get(k, 0)) for s in suites)
                       for k in ("tests", "failures", "errors", "skipped")}})
    real = json.loads((RAIZ / "pesquisas/prova_pipeline_real_corrigida.json").read_text(encoding="utf-8"))
    manifesto = {
        "versao": "3", "escopo_real": "Somente Etoricoxibe/Lítio em banco isolado; lote integral não reprocessado.",
        "testes": testes, "langsmith_real": real.get("langsmith"),
        "artefatos": [{"arquivo": str(p.relative_to(RAIZ)).replace("\\", "/"),
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(set(arquivos))],
    }
    destino = RAIZ / "pesquisas/manifesto_correcoes_v3.json"
    destino.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifesto: {len(manifesto['artefatos'])} artefatos; resultados de testes preservados sem inferência de cobertura integral.")


if __name__ == "__main__":
    gerar()
