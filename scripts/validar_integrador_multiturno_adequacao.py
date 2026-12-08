"""Duas categorias no mesmo executor real e continuidade na mesma sessão fictícia."""
import json
import tempfile
from pathlib import Path
from src.config import RAIZ_PROJETO, resolver_configuracao
from src.persistencia.banco_sqlite import BancoSQLite
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines, construir_integrador_com_historico


def main():
    cfg = resolver_configuracao()
    if (cfg.modo_gerador, cfg.modo_jev, cfg.modo_nli) != ("minimax", "api", "transformers"):
        raise ValueError("Exige configuração real explícita.")
    with tempfile.TemporaryDirectory(dir=RAIZ_PROJETO / "tmp") as pasta:
        e = ServicoEndpointsPipelines(banco=BancoSQLite(str(Path(pasta) / "integrador.db")))
        e.put_usuarios_medicamentos("avaliacao_integrador_ficticio", ["Azitromicina", "Fluconazol"])
        agente = construir_integrador_com_historico(e.servico_especialista, usuario_id="avaliacao_integrador_ficticio")
        config = {"configurable": {"session_id": "multiturno_adequacao"}}
        perguntas = [
            "Use consultar_sql_leitura para consultar os medicamentos da minha lista. Em seguida, use recuperar_evidencias para o par Azitromicina e Fluconazol. Apresente os trechos disponíveis sem dar orientação terapêutica.",
            "Quais eram os dois medicamentos da minha lista que você consultou no turno anterior? Responda usando o histórico desta conversa.",
        ]
        turnos = []
        for pergunta in perguntas:
            resposta = agente.invoke({"input": pergunta}, config=config)
            turnos.append({"entrada": pergunta, "saida": resposta["output"],
                           "ferramentas": [e["ferramenta"] for e in resposta["eventos_ferramentas"]]})
        resultado = {"versao": "5.0", "configuracao": cfg.sanitizada(), "turnos": turnos,
                     "verificacoes": {"duas_categorias_no_mesmo_turno": {"consultar_sql_leitura", "recuperar_evidencias"}.issubset(turnos[0]["ferramentas"]),
                                      "continuidade": all(termo in turnos[1]["saida"].lower() for termo in ("azitromicina", "fluconazol"))},
                     "limites": "Demonstração selecionada; não mede memória em toda situação nem valida conclusões clínicas."}
    (RAIZ_PROJETO / "pesquisas/prova_integrador_multiturno_v5.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultado["verificacoes"], ensure_ascii=False))
    if not all(resultado["verificacoes"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
