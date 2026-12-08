"""Empacota lista explícita de artefatos públicos; nunca inclui .env ou banco de usuários."""
import hashlib
import json
import sqlite3
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import TXT_BULAS_DIR
from dotenv import dotenv_values


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--adequacao', action='store_true')
    parser.add_argument('--v5', action='store_true')
    args = parser.parse_args()
    versao = '5_0' if args.v5 else '44_adequacao' if args.adequacao else '43'
    nome_manifesto = f'pesquisas/manifesto_entrega_etapa11_v{versao}.json'
    lote = Path('data/validacao_v4/lote_integral_v43/754dbc7fbde6ad2c0407')
    arquivos = {}
    for p in ROOT.glob('*.md'):
        arquivos[p.name] = p.read_bytes()
    for nome in ['plano-projeto.html', 'projeto.txt', 'pytest.ini', '.gitignore']:
        arquivos[nome] = (ROOT / nome).read_bytes()
    for p in ROOT.glob('requirements*.txt'):
        arquivos[p.name] = p.read_bytes()
    grupos = {'src': {'.py'}, 'scripts': {'.py', '.ps1'}, 'tests': {'.py'},
              'notebooks': {'.py', '.ipynb'}, 'pesquisas': {'.json', '.xml'},
              'output/pdf': {'.pdf'}, 'output/notebooks': {'.ipynb'},
              'data/demo': {'.txt', '.json'}, 'data/validacao_v4': {'.json', '.jsonl'},
              str(lote / 'indice'): {'.faiss'},
              'data/indices_derivados/piloto_jev_v1': {'.json', '.faiss'}}
    if args.v5:
        grupos['output/docx'] = {'.docx'}
    for pasta, extensoes in grupos.items():
        for p in (ROOT / pasta).rglob('*'):
            if p.is_file() and p.suffix in extensoes and '__pycache__' not in p.parts:
                nome = p.relative_to(ROOT).as_posix()
                if nome not in {nome_manifesto, 'pesquisas/reproducao_adequacao.json', 'pesquisas/reproducao_v5.json'}:
                    arquivos[nome] = p.read_bytes()
    inventario = json.loads((ROOT / 'data/validacao_v4/inventario_800.json').read_text(encoding='utf-8'))
    for fonte in inventario['fontes']:
        nome = fonte['nome_arquivo']
        if Path(nome).name != nome:
            raise ValueError('Nome de fonte inválido')
        dados = (TXT_BULAS_DIR / nome).read_bytes()
        if hashlib.sha256(dados).hexdigest() != fonte['sha256_fonte']:
            raise ValueError('Fonte alterada: ' + nome)
        arquivos['data/txt_processado/' + nome] = dados
    # Snapshot consistente: somente dois caches documentais podem ter registros.
    (ROOT / 'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporario:
        destino = Path(temporario) / 'lote.db'
        with closing(sqlite3.connect((ROOT / lote / 'lote.db').as_uri() + '?mode=ro', uri=True)) as origem:
            with closing(sqlite3.connect(destino)) as copia:
                origem.backup(copia)
                for (tabela,) in copia.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                    if tabela in {'classificacoes_jev_v4', 'preparos_documentos_v4', 'sqlite_sequence'}:
                        continue
                    nome_sql = '"' + tabela.replace('"', '""') + '"'
                    if copia.execute('SELECT COUNT(*) FROM ' + nome_sql).fetchone()[0]:
                        raise ValueError('Banco não é exclusivo de preparo')
        arquivos[(lote / 'lote.db').as_posix()] = destino.read_bytes()
    exemplo = (ROOT / '.env.example').read_text(encoding='utf-8')
    arquivos['.env.example'] = exemplo.encode('utf-8')
    arquivos['data/validacao_v4/lote_integral_v43/ultimo_lote.json'] = json.dumps(
        {'pasta': lote.as_posix(), 'indice': (lote / 'indice').as_posix()}, indent=2).encode()
    # Comparação exata com segredos locais, sem imprimir seus valores.
    segredos = [v.encode() for k, v in dotenv_values(ROOT / '.env').items()
                if v and len(v) >= 12 and any(t in k.upper() for t in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))]
    for nome, dados in arquivos.items():
        if any(segredo in dados for segredo in segredos):
            raise ValueError('Credencial detectada em ' + nome)
    suite = ET.parse(ROOT / ('pesquisas/testes_v5.xml' if args.v5 else 'pesquisas/testes_adequacao_final.xml' if args.adequacao else 'pesquisas/testes_etapa11_lote_integral.xml')).getroot().find('testsuite')
    manifesto = {'autor': 'Kevin William Alves Rodrigues', 'versao': '5.0' if args.v5 else '4.4-adequacao' if args.adequacao else '4.3', 'data': '2026-11-05' if args.v5 else '2026-11-04' if args.adequacao else '2026-11-02',
        'lote_relativo': lote.as_posix(), 'fontes_incluidas': 800,
        'testes_ambiente_original': {k: int(suite.attrib[k]) for k in ('tests', 'failures', 'errors', 'skipped')},
        'status': {'t90': 'REPRODUZIDO_AMBIENTE_ORIGINAL', 't91': 'PDF_REVISADO',
                   't92': 'GRAVACAO_PESSOAL_PENDENTE', 't93': 'SUBMISSAO_PENDENTE'},
        'exclusoes': ['.env', 'banco de usuários e conversas', 'pesos NLI', 'acervo legado completo', 'ambientes virtuais'],
        'banco_incluido': 'snapshot apenas de caches documentais, demais tabelas vazias',
        'arquivos': [{'caminho': nome, 'bytes': len(dados), 'sha256': hashlib.sha256(dados).hexdigest()}
                     for nome, dados in sorted(arquivos.items())]}
    dados_manifesto = json.dumps(manifesto, ensure_ascii=False, indent=2).encode('utf-8')
    (ROOT / nome_manifesto).write_bytes(dados_manifesto)
    arquivos[nome_manifesto] = dados_manifesto
    pasta_saida = ROOT / 'release'; pasta_saida.mkdir(exist_ok=True)
    saida = pasta_saida / f'bulas_em_contexto_etapa11_v{versao}.zip'
    with zipfile.ZipFile(saida, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for nome, dados in sorted(arquivos.items()):
            z.writestr(nome, dados)
    digest = hashlib.sha256(saida.read_bytes()).hexdigest()
    saida.with_suffix('.zip.sha256').write_text(digest + '  ' + saida.name + '\n', encoding='ascii')
    print(json.dumps({'pacote': str(saida), 'arquivos': len(arquivos),
                      'mb': round(saida.stat().st_size / 1e6, 2), 'sha256': digest,
                      'segredos_locais_detectados': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
