"""Prova real dos 15 pares fictícios; checkpoints por par e sem banco de produção."""
import json
import traceback
from itertools import combinations
from pathlib import Path
from datetime import datetime, timezone
from src.config import RAIZ_PROJETO, resolver_configuracao
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines
from src.persistencia.banco_sqlite import BancoSQLite
from scripts.auditar_fontes_15_pares import MEDICAMENTOS


def main():
    cfg = resolver_configuracao()
    if (cfg.modo_gerador, cfg.modo_jev, cfg.modo_nli) != ("minimax", "api", "transformers"):
        raise ValueError("Exige provedores reais e NLI transformers.")
    destino = RAIZ_PROJETO / "pesquisas/prova_15_pares_adequacao.json"
    # Banco dedicado à avaliação; não é o cadastro/histórico pessoal.
    banco = BancoSQLite(str(RAIZ_PROJETO / "tmp/adequacao-15-pares.db"))
    e = ServicoEndpointsPipelines(banco=banco)
    pares = list(combinations(MEDICAMENTOS, 2))
    resultado = {"versao": "4.4-adequacao", "configuracao": cfg.sanitizada(), "pares": [],
                 "limites": "Avalia saída real e autenticidade documental; não homologa segurança clínica nem cobertura por classes."}
    if destino.exists():
        resultado = json.loads(destino.read_text(encoding="utf-8"))
    concluidos = {tuple(p["par"]) for p in resultado["pares"] if not p.get("falha")
                 and p.get("resultado", {}).get("status") != "ERRO_TECNICO"}
    diagnosticos = []
    executar = e.orquestrador.executar_fluxo_par
    def executar_com_diagnostico(*args, **kwargs):
        try:
            return executar(*args, **kwargs)
        except Exception as exc:
            diagnostico = {"tipo": type(exc).__name__, "pilha": [
                {"arquivo": Path(f.filename).name, "linha": f.lineno, "funcao": f.name}
                for f in traceback.extract_tb(exc.__traceback__)]}
            if type(exc).__name__ == "RuntimeError" and str(exc) == "MiniMax: resposta truncada pelo limite de saída.":
                diagnostico["causa"] = "LIMITE_SAIDA_MINIMAX"
            if hasattr(exc, "errors"):
                diagnostico["campos_invalidos"] = [{"tipo": err["type"], "local": err["loc"]} for err in exc.errors()]
            diagnosticos.append(diagnostico)
            raise
    e.orquestrador.executar_fluxo_par = executar_com_diagnostico
    for a, b in pares:
        if (a, b) in concluidos:
            continue
        print(f"Analisando {a} + {b}", flush=True)
        e.put_usuarios_medicamentos("avaliacao_ficticia_15_pares", [a, b])
        inicio = len(e.servico_especialista.historico_invocacoes_ferramentas)
        inicio_diagnostico = len(diagnosticos)
        try:
            resposta = e.post_usuarios_consultas_interacoes("avaliacao_ficticia_15_pares")
            par = resposta.resultados_pares[0]
            item = {"par": [a, b], "resultado": par.model_dump(mode="json"),
                    "ferramentas": [i["ferramenta"] for i in e.servico_especialista.historico_invocacoes_ferramentas[inicio:]]}
            item["evidencias_literais"] = (all(ev.trecho_citado in (e.servico_especialista.diretorio_txt / ev.nome_arquivo).read_text(encoding="utf-8", errors="ignore") for ev in par.evidencias) if par.evidencias else None)
        except Exception as exc:
            item = {"par": [a, b], "falha": type(exc).__name__}
        item["diagnosticos"] = diagnosticos[inicio_diagnostico:]
        anteriores = [p for p in resultado["pares"] if p["par"] == [a, b]]
        if anteriores:
            resultado.setdefault("tentativas_anteriores", []).extend(anteriores)
        resultado["pares"] = [p for p in resultado["pares"] if p["par"] != [a, b]] + [item]
        resultado["atualizado"] = datetime.now(timezone.utc).isoformat()
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
        print(item.get("resultado", {}).get("status", item.get("falha")), flush=True)
    if len(resultado["pares"]) != len(pares) or any(
        p.get("falha") or p.get("resultado", {}).get("status") == "ERRO_TECNICO"
        or p.get("evidencias_literais") is False for p in resultado["pares"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
