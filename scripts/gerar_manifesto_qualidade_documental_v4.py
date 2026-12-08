"""Manifesto desta avaliação; arquivos explícitos, sem .env, bancos ou modelos."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

RAIZ = Path(__file__).resolve().parents[1]


def main():
    nomes = ["README.md", "validacao-fluxo-v4.md", "avaliacao-documental-v4.md",
        "src/config.py", "src/adaptadores/jev_adapter.py", "src/analise/extrator_compartilhado.py",
        "src/analise/recuperador_contextual.py", "src/verificacao/verificador_nli.py",
        "src/avaliacao/validacao_fluxo_v4.py", "src/avaliacao/qualidade_documental_v4.py",
        "scripts/preparar_gabarito_documental_v4.py", "scripts/revisar_extracoes_documentais_v4.py",
        "scripts/gerar_manifesto_qualidade_documental_v4.py", "tests/test_qualidade_documental_v4.py",
        "tests/test_validacao_fluxo_v4.py", "tests/test_correcoes_auditoria.py",
        "pesquisas/testes_qualidade_documental_v4.xml", "data/validacao_v4/gabarito_documental.json",
        "data/validacao_v4/casos_desenvolvimento.json", "data/validacao_v4/piloto/relatorio.json",
        "data/validacao_v4/liberacao.json"]
    arquivos = [RAIZ / n for n in nomes]
    for pasta in ("qualidade_documental", "piloto_ajustado"):
        arquivos += sorted((RAIZ / "data/validacao_v4" / pasta).rglob("*.json"))
    suites = list(ET.parse(RAIZ / "pesquisas/testes_qualidade_documental_v4.xml").getroot())
    testes = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    qualidade = json.loads((RAIZ / "data/validacao_v4/qualidade_documental/qualidade.json").read_text(encoding="utf-8"))
    manifesto = {"versao":"4.2", "testes":testes,
        "conciliacao_provedor":"DISPENSADA_POR_INSTRUCAO_DO_USUARIO_2026_11_02",
        "lote_800_reprocessado":False, "revisao_clinica_externa":False, "metricas":qualidade,
        "artefatos":[{"arquivo":p.relative_to(RAIZ).as_posix(), "sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in sorted(set(arquivos))]}
    (RAIZ / "pesquisas/manifesto_qualidade_documental_v4.json").write_text(
        json.dumps(manifesto,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"artefatos":len(arquivos),"testes":testes},ensure_ascii=False))


if __name__ == "__main__": main()
