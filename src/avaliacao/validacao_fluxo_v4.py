"""Inventário e homologação rastreável; registros históricos não comprovam chamadas HTTP.

Não envia dados ao LangSmith. Apenas fontes públicas do corpus configurado são elegíveis.
"""
import argparse
import hashlib
import json
import uuid
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.config import RAIZ_PROJETO, TXT_BULAS_DIR
from src.adaptadores.jev_adapter import JevAdapter
from src.contracts.pipeline2a_preparo import PerguntaJev, SpanDocumental
from src.persistencia.banco_sqlite import BancoSQLite
from src.persistencia.gerenciador_caches import GerenciadorCaches

PASTA = RAIZ_PROJETO / "data/validacao_v4"
PERGUNTA = PerguntaJev(pergunta_id="pertinencia_interacao",
    texto_pergunta="Este trecho relata interação com medicamentos, substâncias ou alimentos?",
    tipo_pergunta="pertinencia")


class JevAdapterComOrcamento(JevAdapter):
    """Limite por rodada, além dos checkpoints; nunca estima consumo como uso medido."""
    def __init__(self, *args, limite_tokens=250_000, limite_tentativas=500, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokens_sessao = 0
        self.limite_tokens = limite_tokens
        self.limite_tentativas = limite_tentativas

    def classificar_spans(self, *args, **kwargs):
        if self.tokens_sessao >= self.limite_tokens or len(self.eventos_http) >= self.limite_tentativas:
            raise RuntimeError("Orçamento da rodada atingido; retome em outra rodada.")
        resposta = super().classificar_spans(*args, **kwargs)
        self.tokens_sessao += resposta.total_tokens
        return resposta


def sha(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def hash_objeto(dados):
    return hashlib.sha256(json.dumps(dados, sort_keys=True).encode()).hexdigest()


def salvar(caminho, dados):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + "." + uuid.uuid4().hex[:12] + ".tmp")
    temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
    for tentativa in range(8):
        try:
            temporario.replace(caminho)
            return
        except PermissionError:
            if tentativa == 7:
                raise
            time.sleep(min(.8, .05 * 2**tentativa))


def ler(caminho):
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def inventariar(raiz=TXT_BULAS_DIR, manifestos=None):
    manifestos = manifestos or [RAIZ_PROJETO / f"data/indices_derivados/lote_{n}_jev_v1/manifesto_lote_500_jev.json"
                              for n in (500, 300)]
    fontes = {}
    for manifesto in manifestos:
        dados = ler(manifesto)
        for item in dados["fontes_lote_500"]:
            nome = item["nome_arquivo"]
            if Path(nome).name != nome:
                raise ValueError("Nome de fonte fora do diretório controlado")
            if nome in fontes:
                raise ValueError("Sobreposição entre manifestos")
            caminho = Path(raiz) / nome
            fontes[nome] = {"nome_arquivo": nome, "id_registro": item["id_bula"],
                "tipo_bula": item["tipo_bula"], "legado": item["presente_no_faiss_legado"],
                "sha256_fonte": sha(caminho) if caminho.exists() else None,
                "bytes": caminho.stat().st_size if caminho.exists() else None,
                "cobertura_historica": item["status_cobertura"],
                "spans_historicos": item["total_spans_indexados"],
                "origem_classificacao": "NAO_COMPROVADA",
                "reprocessamento": "PENDENTE" if caminho.exists() else "FONTE_AUSENTE"}
    resumo = dict(Counter(f["cobertura_historica"] for f in fontes.values()))
    return {"versao": 4, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "total_fontes": len(fontes), "resumo_cobertura_historica": resumo,
            "nota": "Nome de modelo, motivo textual e estimativas antigas não comprovam uso remoto.",
            "manifestos": [{"nome": Path(p).name, "sha256": sha(p)} for p in manifestos],
            "fontes": sorted(fontes.values(), key=lambda f: f["nome_arquivo"])}


def preparar_casos(raiz=TXT_BULAS_DIR):
    """Somente desenvolvimento: offsets herdados são verificados, rótulos não são presumidos."""
    piloto = ler(RAIZ_PROJETO / "pesquisas/piloto_40_bulas_split.json")
    casos = []
    for item in piloto["bulas"]:
        if item["conjunto"] != "desenvolvimento":
            continue
        caminho = Path(raiz) / item["nome_arquivo"]
        texto = caminho.read_text(encoding="utf-8", errors="ignore")
        evidencias = item["evidencias_esperadas"]
        ancora = next((e for e in evidencias if e["texto"] in texto), None)
        inicio = texto.index(ancora["texto"]) if ancora else 0
        # Contexto completo do parágrafo, nunca resposta da própria API como gabarito.
        inicio = max(0, texto.rfind("\n", 0, inicio) + 1)
        fim = texto.find("\n\n", inicio + 300)
        fim = min(len(texto), inicio + 2000, fim if fim >= 0 else len(texto))
        casos.append({"id": f"dev-{len(casos)+1:02}", "nome_arquivo": caminho.name,
                      "sha256_fonte": sha(caminho), "inicio": inicio, "fim": fim,
                      "texto": texto[inicio:fim], "tipo_bula": item["tipo_bula"],
                      "legado": item["presente_no_faiss_legado"], "gabarito_revisado": None,
                      "ancora_historica_encontrada": ancora is not None})
    return casos


def executar_casos(casos, pasta=PASTA, adapter=None, raiz=TXT_BULAS_DIR, limite=24):
    adapter = adapter or JevAdapter()
    if adapter.modo_dummy:
        raise ValueError("Homologação exige API real; dummy não pode produzir aprovação.")
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    banco = BancoSQLite(pasta / "homologacao.db")
    caches = GerenciadorCaches(banco, diretorio_txt=raiz)
    namespace = adapter.namespace_cache([PERGUNTA])
    caminho_tentativas = pasta / "tentativas_http.json"
    tentativas_anteriores = ler(caminho_tentativas) if caminho_tentativas.exists() else []
    resultados = []
    for caso in casos[:limite]:
        caminho = Path(raiz) / caso["nome_arquivo"]
        if caminho.name != caso["nome_arquivo"] or sha(caminho) != caso["sha256_fonte"]:
            raise ValueError("Fonte mudou ou caminho inválido; refaça o inventário.")
        original = caminho.read_text(encoding="utf-8", errors="ignore")
        if original[caso["inicio"]:caso["fim"]] != caso["texto"]:
            raise ValueError("Trecho não corresponde aos offsets da fonte.")
        span = SpanDocumental(span_id=caso["id"], id_bula=caso["nome_arquivo"],
            nome_arquivo=caso["nome_arquivo"], texto=caso["texto"],
            offset_inicio=caso["inicio"], offset_fim=caso["fim"])
        h = caches.gerar_hash_contexto(span.texto)
        item = caches.obter_classificacao_jev(h, PERGUNTA.pergunta_id, namespace)
        hit = item is not None
        try:
            if item is None:
                item = adapter.classificar_span(span, PERGUNTA)
                caches.salvar_classificacao_jev(item, span.id_bula, h, PERGUNTA.pergunta_id, namespace)
            resultados.append({"id": caso["id"], "nome_arquivo": caminho.name,
                "sha256_fonte": caso["sha256_fonte"], "cache_hit": hit,
                "decisao": item.decisao.value, "recibo": item.recibo,
                "gabarito_revisado": caso.get("gabarito_revisado"),
                "acerto": item.decisao.value == caso["gabarito_revisado"]
                          if caso.get("gabarito_revisado") else None})
        except Exception as exc:
            resultados.append({"id": caso["id"], "erro": type(exc).__name__})
        # Checkpoint por fonte. Retomada lê o cache v4; erro nunca vira classificação.
        salvar(pasta / "resultados.json", resultados)
        tentativas = {e["id_local"]: e for e in tentativas_anteriores + adapter.eventos_http}
        salvar(caminho_tentativas, list(tentativas.values()))
    recibos = {r["recibo"]["id_local"]: r["recibo"] for r in resultados if r.get("recibo")}
    report = {"versao": 4, "namespace": namespace, "casos": resultados,
        "sha256_casos": hashlib.sha256(json.dumps(casos[:limite], sort_keys=True).encode()).hexdigest(),
        "respostas_nativas_validas": len(recibos),
        "novas_respostas_nativas": sum(not r.get("cache_hit", False) and bool(r.get("recibo")) for r in resultados),
        "tokens_nativos_respostas": sum(r["input_tokens"]+r["output_tokens"] for r in recibos.values()),
        "tokens_nativos_novas_respostas": sum(r["recibo"]["input_tokens"]+r["recibo"]["output_tokens"]
            for r in resultados if r.get("recibo") and not r.get("cache_hit")),
        "erros": sum("erro" in r for r in resultados),
        "acuracia_classificacao": (sum(r["acerto"] is True for r in resultados)/len(resultados)
                                  if resultados and all(r.get("acerto") is not None for r in resultados) else None),
        "qualidade_extracao_nli": "NAO_AVALIADA_NESTE_PILOTO_DE_CLASSIFICACAO",
        "conciliado_provedor": False, "lote_completo_liberado": False}
    salvar(pasta / "relatorio.json", report)
    salvar(pasta / "execucoes" / f"{uuid.uuid4().hex}.json", report)
    return report


def avaliar_liberacao(piloto, conciliacao, qualidade):
    """Exige medições completas e revisão independente; nunca preenche métricas ausentes."""
    motivos = []
    casos = piloto.get("casos", [])
    if any(not c.get("recibo") or not c.get("sha256_fonte") or c.get("acerto") is None for c in casos):
        motivos.append("Rastreabilidade e gabarito de todos os casos pendentes")
    if len(piloto.get("casos", [])) < 20 or piloto.get("erros") != 0:
        motivos.append("Piloto real de pelo menos 20 casos sem erros técnicos pendente")
    if piloto.get("acuracia_classificacao") is None or piloto["acuracia_classificacao"] < .90:
        motivos.append("Acurácia >= 0,90 com gabarito revisado pendente")
    # Conciliação dispensada por instrução explícita do usuário em 02/11/2026.
    # Manter o vínculo das métricas com o piloto mesmo sem exigir eventos do provedor.
    if qualidade.get("sha256_piloto") != hash_objeto(piloto):
        motivos.append("Métricas de qualidade não vinculadas ao mesmo piloto")
    for metrica in ("recall_selecao", "recall_rag", "precisao_extracao", "recall_extracao", "acuracia_nli", "recall_confirmacao"):
        valor = qualidade.get(metrica)
        if type(valor) not in (int, float) or not .90 <= valor <= 1:
            motivos.append(f"Medição independente {metrica} >= 0,90 pendente")
    if qualidade.get("erros_criticos") != 0 or qualidade.get("revisao_independente") is not True:
        motivos.append("Revisão independente e ausência de erros críticos pendentes")
    if qualidade.get("avaliacao_completa") is not True:
        motivos.append("Medições completas de todos os casos e camadas pendentes")
    if not piloto.get("namespace", "").startswith("jev-v4:api:"):
        motivos.append("Origem real v4 ausente")
    return {"liberado": not motivos, "impedimentos": motivos,
            "conciliacao_provedor": "DISPENSADA_POR_INSTRUCAO_DO_USUARIO_2026_11_02"}


def conciliar(piloto, eventos_provedor):
    """Compara exportação normalizada por identificador do provedor, modelo e tokens.

    Eventos: request_id (ou cf_ray), modelo, input_tokens, output_tokens.
    Totais de dashboard, isoladamente, não conciliam chamadas individuais.
    """
    divergencias = []
    recibos = {c["recibo"]["id_local"]: c["recibo"] for c in piloto.get("casos", []) if c.get("recibo")}
    usados = set()
    for recibo in recibos.values():
        candidatos = [(i, e) for i, e in enumerate(eventos_provedor)
            if any(recibo.get(k) and e.get(k) == recibo[k] for k in ("request_id", "cf_ray"))]
        if len(candidatos) != 1 or candidatos[0][0] in usados:
            divergencias.append({"id_local": recibo["id_local"], "motivo": "Evento ausente, duplicado ou ambíguo"})
            continue
        i, evento = candidatos[0]
        usados.add(i)
        if any(evento.get(k) != recibo.get(k) for k in ("modelo", "input_tokens", "output_tokens")):
            divergencias.append({"id_local": recibo["id_local"], "motivo": "Modelo ou tokens divergentes"})
    return {"status": "CONCILIADO" if recibos and not divergencias else "PENDENTE",
            "sha256_piloto": hash_objeto(piloto), "sha256_exportacao_normalizada": hash_objeto(eventos_provedor),
            "total_recibos": len(recibos), "eventos_conferidos": len(usados), "divergencias": divergencias,
            "nota": "Comparação de eventos de uso; não constitui confirmação de débito em fatura."}


def executar_lote_controlado(inventario, piloto, conciliacao, qualidade, pasta, raiz=TXT_BULAS_DIR, limite=25):
    """Preparo retomável em banco/índice próprios; nunca altera o banco ou índice de produção."""
    gate = avaliar_liberacao(piloto, conciliacao, qualidade)
    if not gate["liberado"]:
        raise ValueError("Lote bloqueado: " + "; ".join(gate["impedimentos"]))
    if not 1 <= limite <= 25:
        raise ValueError("Cada execução admite no máximo 25 fontes.")
    adapter = JevAdapterComOrcamento()
    if adapter.modo_dummy or adapter.namespace_cache([PERGUNTA]) != piloto["namespace"]:
        raise ValueError("Modo ou configuração diferente do piloto aprovado.")
    from src.preparo.pipeline_preparo_jev import PipelinePreparoJev
    from src.preparo.indice_derivado_piloto import GeradorEmbeddingsBula
    import faiss
    pasta = Path(pasta)
    # Diretório exclusivo desta versão e inventário. Alteração de fonte não compartilha checkpoint.
    pasta = pasta / hash_objeto({"inventario": inventario, "namespace": piloto["namespace"]})[:20]
    pasta.mkdir(parents=True, exist_ok=True)
    checkpoint = ler(pasta / "checkpoint.json") if (pasta / "checkpoint.json").exists() else {}
    banco = BancoSQLite(pasta / "lote.db")
    pipeline = PipelinePreparoJev(jev_adapter=adapter, caches=GerenciadorCaches(banco, raiz))
    processados = 0
    for fonte in inventario["fontes"]:
        nome = fonte["nome_arquivo"]
        if checkpoint.get(nome, {}).get("status") in ("CONCLUIDO_VALIDO", "FALHA_TECNICA"):
            continue
        if processados == limite:
            break
        caminho = Path(raiz) / nome
        if Path(nome).name != nome or not caminho.exists() or sha(caminho) != fonte["sha256_fonte"]:
            raise ValueError("Fonte ausente ou alterada; refaça o inventário antes de continuar.")
        try:
            resultado = pipeline.executar_preparo(caminho)
            spans = [s.model_dump(mode="json") for s in resultado.spans_finais]
            checkpoint[nome] = {"status": resultado.status.value, "sha256_fonte": fonte["sha256_fonte"],
                "detalhes": resultado.detalhes, "spans": spans,
                "cobertura": "COM_SPANS" if spans else "SEM_SELECAO_OU_INVALIDO"}
        except Exception as exc:
            checkpoint[nome] = {"status": "ERRO_TECNICO_RETOMAVEL", "erro": type(exc).__name__}
            salvar(pasta / "checkpoint.json", checkpoint)
            raise
        salvar(pasta / "checkpoint.json", checkpoint)
        processados += 1
    chunks = [dict(s, sha256_fonte=f["sha256_fonte"]) for f in checkpoint.values() for s in f.get("spans", [])]
    if chunks:
        indice = faiss.IndexFlatIP(GeradorEmbeddingsBula.DIMENSAO)
        indice.add(GeradorEmbeddingsBula.gerar_matriz_vetores([s["texto"] for s in chunks]))
        temporario = pasta / "lote_v4.faiss.tmp"
        faiss.write_index(indice, str(temporario))
        temporario.replace(pasta / "lote_v4.faiss")
    salvar(pasta / "chunks_v4.json", chunks)
    salvar(pasta / "manifesto.json", {"versao": 4, "namespace": piloto["namespace"],
        "modelo_embedding": "feature-hashing-bulas-1024d-v1", "sha256_inventario": hash_objeto(inventario),
        "fontes_processadas": len(checkpoint), "total_fontes": inventario["total_fontes"],
        "total_chunks": len(chunks), "publicado_producao": False})
    return {"pasta": str(pasta), "processados_nesta_execucao": processados, "total_chunks": len(chunks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=["inventario", "preparar-piloto", "canario", "piloto", "conciliar", "gate", "lote"])
    parser.add_argument("--exportacao", type=Path, help="Eventos de uso do provedor normalizados em JSON")
    parser.add_argument("--qualidade", type=Path, help="Métricas independentes vinculadas ao hash do piloto")
    parser.add_argument("--piloto", type=Path, help="Relatório revisado correspondente às métricas")
    args = parser.parse_args()
    if args.acao == "inventario":
        resultado = inventariar()
        salvar(PASTA / "inventario_800.json", resultado)
        print(json.dumps({k:v for k,v in resultado.items() if k != "fontes"}, ensure_ascii=False))
    elif args.acao == "preparar-piloto":
        casos = preparar_casos()
        salvar(PASTA / "casos_desenvolvimento.json", casos)
        print(f"{len(casos)} casos de desenvolvimento preparados; 16 fontes reservadas preservadas.")
    elif args.acao in ("canario", "piloto"):
        casos = ler(PASTA / "casos_desenvolvimento.json")
        resultado = executar_casos(casos, PASTA / args.acao, limite=1 if args.acao == "canario" else 24)
        print(json.dumps({k:v for k,v in resultado.items() if k != "casos"}, ensure_ascii=False))
    elif args.acao == "conciliar":
        if not args.exportacao:
            parser.error("--exportacao é obrigatório")
        resultado = conciliar(ler(PASTA / "piloto/relatorio.json"), ler(args.exportacao))
        salvar(PASTA / "conciliacao.json", resultado)
        print(json.dumps(resultado, ensure_ascii=False))
    else:
        piloto = ler(args.piloto or PASTA / "piloto/relatorio.json")
        conciliacao = ler(PASTA / "conciliacao.json") if (PASTA / "conciliacao.json").exists() else {}
        qualidade = ler(args.qualidade) if args.qualidade else {}
        gate = avaliar_liberacao(piloto, conciliacao, qualidade)
        salvar(PASTA / "liberacao.json", gate)
        if args.acao == "lote":
            resultado = executar_lote_controlado(ler(PASTA / "inventario_800.json"), piloto,
                conciliacao, qualidade, PASTA / "lotes")
            print(json.dumps(resultado, ensure_ascii=False))
        else:
            print(json.dumps(gate, ensure_ascii=False))


if __name__ == "__main__":
    main()
