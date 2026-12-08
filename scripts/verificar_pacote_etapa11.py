"""Conferência portátil, somente leitura, sem importação do app nem chamadas de rede."""
import hashlib
import json
import sqlite3
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def ler(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verificar(raiz=ROOT, nome_manifesto='pesquisas/manifesto_entrega_etapa11_v43.json'):
    manifesto = ler(raiz / nome_manifesto)
    for arquivo in manifesto['arquivos']:
        caminho = (raiz / arquivo['caminho']).resolve()
        if not caminho.is_relative_to(raiz.resolve()):
            raise ValueError('Caminho fora do pacote')
        if sha(caminho) != arquivo['sha256']:
            raise ValueError('Hash divergente: ' + arquivo['caminho'])
    pasta = raiz / manifesto['lote_relativo']
    inventario = ler(raiz / 'data/validacao_v4/inventario_800.json')
    textos = {}
    for fonte in inventario['fontes']:
        caminho = raiz / 'data/txt_processado' / fonte['nome_arquivo']
        if sha(caminho) != fonte['sha256_fonte']:
            raise ValueError('Fonte alterada: ' + caminho.name)
        textos[caminho.name] = caminho.read_text(encoding='utf-8', errors='replace')
    chunks = ler(pasta / 'indice/piloto_jev_chunks.json')['chunks']
    for chunk in chunks:
        texto = textos[chunk['nome_arquivo']]
        if texto[chunk['offset_inicio']:chunk['offset_fim']] != chunk['texto']:
            raise ValueError('Offset divergente: ' + chunk['span_id'])
    with closing(sqlite3.connect((pasta / 'lote.db').resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        recibos = 0
        for (valor,) in conn.execute('SELECT item_json FROM classificacoes_jev_v4'):
            item = json.loads(valor)
            if item.get('modo_execucao') != 'api' or not item.get('recibo'):
                raise ValueError('Classificação sem proveniência remota')
            recibos += 1
        tabelas = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for tabela in tabelas:
            if tabela in {'classificacoes_jev_v4', 'preparos_documentos_v4', 'sqlite_sequence'}:
                continue
            nome_sql = '"' + tabela.replace('"', '""') + '"'
            if conn.execute('SELECT COUNT(*) FROM ' + nome_sql).fetchone()[0]:
                raise ValueError('Banco de preparo contém registros fora dos caches documentais')
    if (len(textos), len(chunks), recibos) != (800, 4174, 7608):
        raise ValueError('Contagens divergentes da entrega')
    return {'aprovado': True, 'arquivos_conferidos': len(manifesto['arquivos']),
            'fontes': len(textos), 'spans_literais': len(chunks), 'recibos_api': recibos,
            'chamadas_remotas': 0, 'escopo': 'integridade e proveniência; não é revisão clínica'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--adequacao', action='store_true')
    parser.add_argument('--v5', action='store_true')
    args = parser.parse_args()
    nome = 'pesquisas/manifesto_entrega_etapa11_v5_0.json' if args.v5 else 'pesquisas/manifesto_entrega_etapa11_v44_adequacao.json' if args.adequacao else 'pesquisas/manifesto_entrega_etapa11_v43.json'
    print(json.dumps(verificar(nome_manifesto=nome), ensure_ascii=False, indent=2))
