"""Homologação autorizada: somente bulas públicas de Etoricoxibe/Lítio, banco isolado.

Execute com PYTHONPATH=. e MODEL_ADAPTER_TYPE=minimax, JEV_ADAPTER_TYPE=api,
NLI_BACKEND=transformers. Não executa lotes nem invalida caches de produção.
"""
import json
import os
import tempfile
from pathlib import Path
from src.config import RAIZ_PROJETO
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines
from src.persistencia.banco_sqlite import BancoSQLite


def validar(inputs=None):
    if (os.getenv("MODEL_ADAPTER_TYPE") != "minimax" or os.getenv("JEV_ADAPTER_TYPE") != "api"
            or os.getenv("NLI_BACKEND") != "transformers"):
        raise ValueError("A prova real exige minimax, api e transformers explicitamente configurados.")
    with tempfile.TemporaryDirectory() as tmp:
        e = ServicoEndpointsPipelines(banco=BancoSQLite(str(Path(tmp) / "real.db")))
        registrar = e.servico_especialista._registrar_invocacao
        def progresso(ferramenta, entrada, saida):
            print(f"Ferramenta concluída: {ferramenta}", flush=True)
            registrar(ferramenta, entrada, saida)
        e.servico_especialista._registrar_invocacao = progresso
        auditorias = []
        verificar = e.pipeline_verificacao.verificar_e_persistir_par
        def registrar_auditoria(*args, **kwargs):
            auditado = verificar(*args, **kwargs)
            auditorias.append(auditado.model_dump(mode="json"))
            return auditado
        e.pipeline_verificacao.verificar_e_persistir_par = registrar_auditoria
        e.put_usuarios_medicamentos("prova_real_ficticia", ["Etoricoxibe", "Carbonato de Lítio"])
        r = e.post_usuarios_consultas_interacoes("prova_real_ficticia")
        inicio_repeticao = len(e.servico_especialista.historico_invocacoes_ferramentas)
        r2 = e.post_usuarios_consultas_interacoes("prova_real_ficticia")
        fim_repeticao = len(e.servico_especialista.historico_invocacoes_ferramentas)
        srv = e.servico_especialista
        fontes = [ev for p in r.resultados_pares for ev in p.evidencias]
        if fontes:
            fonte_jev, texto_jev = fontes[0].id_bula, fontes[0].trecho_citado
        else:
            # Triagem não é validação: ainda é possível avaliar a ferramenta sobre
            # um trecho público recuperado, mantendo a qualidade do par reprovada.
            rag = srv.recuperador_rag.recuperar_para_lista_medicamentos(["Etoricoxibe", "Carbonato de Lítio"])
            fonte_jev = rag.evidencias_filtradas_lista_atual[0].id_bula
            texto_jev = rag.evidencias_filtradas_lista_atual[0].texto_contexto_expandido
        # Uma única chamada Jev sobre a evidência pública aprovada, sem alterar a produção.
        resposta_jev = e.orquestrador.agente.classificar_trecho_via_react_function_calling(
            id_bula=fonte_jev,
            span_id="auditoria_real_v3",
            texto_trecho=texto_jev,
            pergunta_id="auditoria_limitada_v3"
        )
        jev = resposta_jev.classificacao_jev_direta
        return {
            "modo": "REAL_LIMITADO_PUBLICO", "primeira": r.model_dump(mode="json"),
            "auditorias": auditorias,
            "nli": {"backend": e.pipeline_verificacao.verificador_nli.backend,
                    "modelo": e.pipeline_verificacao.verificador_nli.versao_modelo},
            "segunda": r2.model_dump(mode="json"), "jev": jev,
            "ferramentas": [i["ferramenta"] for i in srv.historico_invocacoes_ferramentas],
            "ferramentas_repeticao_antes_jev": [i["ferramenta"] for i in srv.historico_invocacoes_ferramentas[inicio_repeticao:fim_repeticao]],
            "extracao": [i["saida"] for i in srv.historico_invocacoes_ferramentas if i["ferramenta"] == "extrair_relacoes_modelo"]
        }


if __name__ == "__main__":
    import argparse
    import os
    import faulthandler
    parser = argparse.ArgumentParser()
    parser.add_argument("--publicar-langsmith", action="store_true")
    parser.add_argument("--saida", type=Path, default=None)
    parser.add_argument("--prefixo-experimento", default="real-limitado-v3")
    args = parser.parse_args()
    faulthandler.dump_traceback_later(45, repeat=True)
    if args.publicar_langsmith:
        from langsmith import Client
        from langsmith.evaluation import evaluate
        import uuid
        if not os.getenv("LANGSMITH_API_KEY"):
            raise ValueError("LANGSMITH_API_KEY ausente.")
        client = Client(api_key=os.environ["LANGSMITH_API_KEY"])
        nome = "bulas-" + args.prefixo_experimento + "-" + uuid.uuid4().hex[:8]
        dataset = client.create_dataset(dataset_name=nome, description="Somente Etoricoxibe/Lítio, fontes públicas e usuário fictício; sem lote integral.")
        client.create_example(dataset_id=dataset.id, inputs={"par": ["Etoricoxibe", "Carbonato de Lítio"]},
                              outputs={"status": "INTERACAO_CONFIRMADA", "cache": True, "jev_remoto": True})
        def qualidade(run, example):
            o = run.outputs or {}
            pares = o.get("primeira", {}).get("resultados_pares", [])
            return {"key": "qualidade", "score": float(bool(pares) and pares[0]["status"] == example.outputs["status"]
                        and bool(pares[0]["evidencias"]) and o.get("nli", {}).get("backend") == "transformers")}
        def trajetoria(run, example):
            o = run.outputs or {}
            tools = o.get("ferramentas", [])
            repetida = o.get("segunda", {}).get("resultados_pares", [])
            esperado = ["consultar_analises", "recuperar_evidencias", "extrair_relacoes_modelo", "classificar_trechos_interacao"]
            it = iter(tools)
            ordem = all(any(t == nome for t in it) for nome in esperado)
            ok = ordem and bool(repetida) and repetida[0]["reaproveitado_cache"] and not o.get("ferramentas_repeticao_antes_jev") and o.get("jev", {}).get("chamada_remota_realizada")
            return {"key": "trajetoria", "score": float(bool(ok))}
        exp = evaluate(validar, data=nome, client=client, evaluators=[qualidade, trajetoria],
                       experiment_prefix=args.prefixo_experimento, max_concurrency=1, blocking=True)
        linhas = list(exp)
        resultado = linhas[0]["run"].outputs or {"falha": linhas[0]["run"].error}
        projeto = client.read_project(project_name=exp.experiment_name)
        resultado["langsmith"] = {"dataset_id": str(dataset.id), "experimento_id": str(projeto.id), "url": projeto.url,
                                  "feedback": [{"key": f.key, "score": f.score} for f in linhas[0]["evaluation_results"]["results"]]}
    else:
        resultado = validar()
    destino = args.saida or RAIZ_PROJETO / "pesquisas/prova_pipeline_real_corrigida.json"
    destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print({"primeira": [(p["status"], len(p["evidencias"])) for p in resultado.get("primeira", {}).get("resultados_pares", [])],
           "cache": [p["reaproveitado_cache"] for p in resultado.get("segunda", {}).get("resultados_pares", [])],
           "jev_remoto": resultado.get("jev", {}).get("chamada_remota_realizada"),
           "avaliacao": resultado.get("langsmith", {}).get("feedback")})
