"""Avaliação explícita da revisão vigente, com banco fictício por caso.

python -m scripts.avaliar_adequacao --publicar-langsmith
Não altera bancos de usuários nem repete o lote de preparo.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timedelta, timezone

from src.config import RAIZ_PROJETO, resolver_configuracao
from src.avaliacao.experimentos_integrador import avaliar_integrador

BRASILIA = timezone(timedelta(hours=-3), name="America/Sao_Paulo")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publicar-langsmith", action="store_true")
    parser.add_argument("--usar-corpus-autorizado", action="store_true", help="Usa Azitromicina/Fluconazol e trecho público do gabarito nominal")
    args = parser.parse_args()
    cfg = resolver_configuracao()
    if (cfg.modo_gerador, cfg.modo_jev, cfg.modo_nli) != ("minimax", "api", "transformers"):
        raise ValueError("Esta avaliação requer minimax/api/transformers; não aceita dummy.")
    fontes = {str(p.relative_to(RAIZ_PROJETO)): hashlib.sha256(p.read_bytes()).hexdigest()
              for pasta in ("src", "tests", "scripts")
              for p in sorted((RAIZ_PROJETO / pasta).rglob("*.py"))}
    resultado = {
        "revisao": "5.0", "inicio": datetime.now(BRASILIA).isoformat(),
        "python": platform.python_version(), "configuracao": cfg.sanitizada(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sha256_fontes": fontes,
        "limites": ["Oito cenários selecionados; não representam todos os pares do acervo.",
                    "Memória e guardrails são determinísticos; não envolvem inferência remota em cada turno."]}
    destino = RAIZ_PROJETO / "pesquisas/avaliacao_v5_real.json"
    contexto = None
    if args.usar_corpus_autorizado:
        gold = json.loads((RAIZ_PROJETO / "pesquisas/gabarito_nominal_15_pares_adequacao.json").read_text(encoding="utf-8"))
        caso = next(c for c in gold["casos"] if c["par"] == ["Azitromicina", "Fluconazol"])
        fonte = caso["evidencias"][0]
        contexto = {"medicamentos": caso["par"], "status_esperado": caso["status_esperado_no_escopo_nominal"],
                    "trecho_jev": fonte["citacao"], "id_bula_jev": fonte["nome_arquivo"].split("_")[0],
                    "medicamentos_memoria": caso["par"], "substituto_memoria": "Metotrexato",
                    "medicamentos_sem_evidencia": ["Medicamento Fictício A", "Medicamento Fictício B"]}
        resultado["escopo_corpus"] = "Azitromicina/Fluconazol, explicitamente autorizado pelo usuário"
    try:
        resultado["avaliacao"] = avaliar_integrador(publicar=args.publicar_langsmith, versao="v5", contexto_casos=contexto)
    except Exception as exc:
        # Não imprimir credenciais ou corpos HTTP em caso de falha.
        resultado["falha"] = {"tipo": type(exc).__name__}
        raise
    finally:
        resultado["fim"] = datetime.now(BRASILIA).isoformat()
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    avaliacao = resultado["avaliacao"]
    print(json.dumps({"casos": avaliacao["total_casos_executados"],
                      "qualidade": avaliacao["score_medio_qualidade"],
                      "trajetoria": avaliacao["score_medio_trajetoria"],
                      "langsmith": avaliacao["langsmith"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
