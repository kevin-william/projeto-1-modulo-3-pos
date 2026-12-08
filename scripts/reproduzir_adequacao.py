"""Extrai o pacote e confere integridade, demo, notebook e suíte portátil offline.

Os benchmarks históricos do acervo completo/FAISS legado não são portáteis:
esses dados opcionais não fazem parte do pacote de 800 fontes.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5", action="store_true")
    args = parser.parse_args()
    pacote = ROOT / ("release/bulas_em_contexto_etapa11_v5_0.zip" if args.v5 else "release/bulas_em_contexto_etapa11_v44_adequacao.zip")
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env.update(IGNORAR_DOTENV="1", PYTHONNOUSERSITE="1", MODEL_ADAPTER_TYPE="dummy",
               JEV_ADAPTER_TYPE="dummy", NLI_BACKEND="dummy", LANGCHAIN_TRACING_V2="false",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Não herdar caminhos locais para o corpus ou para o Python do chamador.
    for chave in ("PYTHONPATH", "PYTHONHOME", "TXT_BULAS_DIR", "INDICE_DERIVADO_DIR", "FAISS_LEGADO_DIR", "SQLITE_DB_PATH"):
        env.pop(chave, None)
    resultados = []
    with tempfile.TemporaryDirectory(prefix="repro_adequacao_", dir=ROOT / "tmp") as pasta:
        raiz = Path(pasta)
        with zipfile.ZipFile(pacote) as arquivo:
            for nome in arquivo.namelist():
                if not (raiz / nome).resolve().is_relative_to(raiz.resolve()):
                    raise ValueError("Caminho fora do pacote")
            arquivo.extractall(raiz)
        (raiz / "tmp").mkdir(exist_ok=True)
        env["LANGSMITH_TRACING"] = "false"
        env.update(TEMP=str(raiz / "tmp"), TMP=str(raiz / "tmp"))
        comandos = [
            ["-m", "scripts.verificar_pacote_etapa11", "--v5" if args.v5 else "--adequacao"],
            ["-m", "src.demo"],
            ["-m", "scripts.reproduzir_notebook_etapa11"],
            ["-m", "pytest", "tests/test_contracts.py", "tests/test_correcoes_auditoria.py",
             "tests/test_etapa_01_adaptadores.py", "tests/test_etapa_02_chain.py", "tests/test_scenarios.py",
             "tests/test_experiencia_usuario_completa.py", "tests/test_adequacao_seguranca.py",
             "tests/test_progresso_tui.py", "tests/test_abas_tui.py", "tests/test_entrega_reproducao.py",
             "tests/test_legibilidade_e_sentido.py", "tests/test_migracao_v5.py", "-q", "--capture=sys", "--timeout=60", "--basetemp=tmp/pytest_portatil", "--junitxml=tmp/testes_portateis.xml"],
        ]
        for argumentos in comandos:
            proc = subprocess.run([sys.executable, *argumentos], cwd=raiz, env=env,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            resultados.append({"comando": argumentos, "codigo": proc.returncode,
                               "fim_stdout": proc.stdout[-4000:], "fim_stderr": proc.stderr[-1200:]})
            print(argumentos, "codigo", proc.returncode, flush=True)
            if proc.returncode:
                break
    relatorio = {"pacote_sha256": hashlib.sha256(pacote.read_bytes()).hexdigest(),
                 "metodo": "pacote extraído em pasta nova; dependências de ambiente isolado, instalação registrada em instalacao_v5.json",
                 "user_site": False, "credenciais_herdadas": False,
                 "limites": "Não instalou dependências do zero em outra máquina; não executou chamadas reais.",
                 "suite": "Seleção portátil explícita; benchmarks do acervo/FAISS legado exigem os dados históricos opcionais.",
                 "resultados": resultados, "aprovado": len(resultados) == 4 and all(r["codigo"] == 0 for r in resultados)}
    (ROOT / ("pesquisas/reproducao_v5.json" if args.v5 else "pesquisas/reproducao_adequacao.json")).write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    if not relatorio["aprovado"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
