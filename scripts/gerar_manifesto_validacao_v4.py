"""Manifesto explícito da revisão v4; não inclui credenciais, bancos ou modelos."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

RAIZ = Path(__file__).resolve().parents[1]


def gerar():
    nomes = ["README.md", "validacao-fluxo-v4.md", "src/config.py",
        "src/contracts/pipeline2a_preparo.py", "src/adaptadores/jev_adapter.py",
        "src/persistencia/banco_sqlite.py", "src/persistencia/gerenciador_caches.py",
        "src/preparo/pipeline_preparo_jev.py", "src/agente/catalogo_ferramentas.py",
        "src/agente/roteador_fluxos.py", "src/agente/comprovacao_jev_function_calling.py",
        "src/avaliacao/lote_preparo_indice_t58.py", "src/avaliacao/validacao_fluxo_v4.py",
        "tests/test_validacao_fluxo_v4.py", "scripts/gerar_manifesto_validacao_v4.py", "scripts/validar_fluxo_real_v4.py",
        "pesquisas/prova_fluxo_real_v4.json", "pesquisas/testes_validacao_v4.xml"]
    arquivos = [RAIZ / n for n in nomes] + sorted((RAIZ / "data/validacao_v4").rglob("*.json"))
    suites = list(ET.parse(RAIZ / "pesquisas/testes_validacao_v4.xml").getroot())
    testes = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    manifesto = {"versao": 4, "testes": testes, "lote_integral_homologado": False,
        "artefatos": [{"arquivo": p.relative_to(RAIZ).as_posix(),
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in arquivos]}
    (RAIZ / "pesquisas/manifesto_validacao_v4.json").write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"artefatos": len(arquivos), "testes": testes}))


if __name__ == "__main__":
    gerar()
