"""Amostra sintética autossuficiente para avaliação offline, sem corpus externo."""
import hashlib
from itertools import combinations
from src.config import RAIZ_PROJETO
from src.contracts.common import gerar_chave_par, normalizar_nome_medicamento
from src.analise.recuperador_contextual import ResultadoRecuperacaoContextualLista
from src.preparo.indice_derivado_piloto import GeradorEmbeddingsBula

DEMO_DIR = RAIZ_PROJETO / "data/demo"


class RecuperadorDemo:
    """Busca vetorial na amostra sintética; não representa cobertura do acervo real."""
    def recuperar_para_lista_medicamentos(self, lista_medicamentos, expandir_contexto_pai=True):
        fonte = DEMO_DIR / "000000001_etoricoxibe_profissional.txt"
        texto = fonte.read_text(encoding="utf-8")
        frase = texto.splitlines()[2]
        inicio = texto.index(frase)
        evidencias, pares = [], []
        for a, b in combinations(lista_medicamentos, 2):
            chave = gerar_chave_par(a, b)
            coberto = chave == gerar_chave_par("etoricoxibe", "carbonato de litio")
            ev = {
                "id_evidencia": "demo-e1", "modalidade_recuperacao": "BUSCA_VETORIAL_DERIVADA",
                "span_id": "demo-span-1", "id_bula": "000000001", "nome_arquivo": fonte.name,
                "medicamento_fonte": "etoricoxibe", "medicamento_fonte_norm": "etoricoxibe",
                "tipo_bula": "profissional", "offset_filho_inicio": inicio,
                "offset_filho_fim": inicio + len(frase), "texto_filho": frase,
                "offset_expandido_inicio": inicio, "offset_expandido_fim": inicio + len(frase),
                "texto_contexto_expandido": frase, "score_busca": float(
                    GeradorEmbeddingsBula.gerar_vetor(a + ' ' + b) @ GeradorEmbeddingsBula.gerar_vetor(frase)),
                "presente_no_faiss_legado": False, "sha256_fonte": hashlib.sha256(fonte.read_bytes()).hexdigest(),
                "versao_segmentacao": "demo-v1", "versao_politica_jev": "dummy-v1",
                "pares_lista_atual_relacionados": [chave]
            }
            if coberto:
                evidencias.append(ev)
            pares.append({"chave_par": chave, "medicamento_a_norm": normalizar_nome_medicamento(a),
                          "medicamento_b_norm": normalizar_nome_medicamento(b),
                          "status_preliminar_cobertura": "INTERACAO_CONFIRMADA" if coberto else "INCONCLUSIVO",
                          "fontes_consultadas": [fonte.name] if coberto else [],
                          "evidencias_recuperadas": [ev] if coberto else []})
        return ResultadoRecuperacaoContextualLista.model_validate({
            "lista_medicamentos_atuais": lista_medicamentos,
            "lista_medicamentos_normalizados": [normalizar_nome_medicamento(m) for m in lista_medicamentos],
            "pares_avaliados": pares, "evidencias_filtradas_lista_atual": evidencias
        })


def criar_endpoints_demo(banco):
    from src.agente.catalogo_ferramentas import ServicoEspecialistaCompartilhado
    from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines
    from src.adaptadores.jev_adapter import JevAdapter
    from src.verificacao.verificador_nli import VerificadorFactualNLI
    from src.adaptadores.llm_factory import DummyChatModel

    verificador_dummy = VerificadorFactualNLI(backend="dummy")
    llm_dummy = DummyChatModel(nome_modelo="dummy-demo")
    servico = ServicoEspecialistaCompartilhado(
        banco=banco,
        diretorio_txt=DEMO_DIR,
        recuperador_rag=RecuperadorDemo(),
        jev_adapter=JevAdapter(modo_dummy=True)
    )
    return ServicoEndpointsPipelines(
        banco=banco,
        servico_especialista=servico,
        verificador_nli=verificador_dummy,
        llm=llm_dummy,
        modo_execucao="dummy"
    )


def main():
    import argparse
    import json
    import os
    import tempfile
    from pathlib import Path
    from src.persistencia.banco_sqlite import BancoSQLite
    parser = argparse.ArgumentParser(description="Demonstração sintética offline, sem APIs ou corpus externo.")
    parser.add_argument("--saida", default="tmp/demo_resultado.json")
    args = parser.parse_args()
    old_env = {k: os.environ.get(k) for k in ("MODEL_ADAPTER_TYPE", "JEV_ADAPTER_TYPE", "NLI_BACKEND", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING")}
    try:
        os.environ["MODEL_ADAPTER_TYPE"] = "dummy"
        os.environ["JEV_ADAPTER_TYPE"] = "dummy"
        os.environ["NLI_BACKEND"] = "dummy"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
        with tempfile.TemporaryDirectory() as tmp:
            e = criar_endpoints_demo(BancoSQLite(str(Path(tmp) / "demo.db")))
            e.put_usuarios_medicamentos("demo", ["Etoricoxibe", "Carbonato de Lítio"])
            primeira = e.post_usuarios_consultas_interacoes("demo")
            segunda = e.post_usuarios_consultas_interacoes("demo")
            resultado = {"modo": "DUMMY_SINTETICO", "primeira": primeira.model_dump(mode="json"),
                         "segunda": segunda.model_dump(mode="json")}
            path = Path(args.saida)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
            assert segunda.resultados_pares[0].reaproveitado_cache
            print(f"Demo dummy concluída; segunda consulta em cache. Resultado: {path}")
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    main()
