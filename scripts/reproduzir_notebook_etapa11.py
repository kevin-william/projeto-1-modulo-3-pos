"""Executa as células Python do MVP sequencialmente, salva outputs e não usa rede."""
import contextlib
import copy
import hashlib
import io
import json
import os
import time
from pathlib import Path


def main():
    for k,v in {'MODEL_ADAPTER_TYPE':'dummy','JEV_ADAPTER_TYPE':'dummy','NLI_BACKEND':'dummy','LANGCHAIN_TRACING_V2':'false','LANGSMITH_TRACING':'false'}.items():os.environ[k]=v
    raiz=Path(__file__).resolve().parents[1]
    os.chdir(raiz)
    original=raiz/'notebooks/01_chain_academica_mvp.ipynb'
    notebook=copy.deepcopy(json.loads(original.read_text(encoding='utf-8')))
    contexto={'__name__':'__notebook__'};resultados=[];contador=0
    for i,celula in enumerate(notebook['cells']):
        celula['id']=hashlib.sha256((''.join(celula['source'])+str(i)).encode()).hexdigest()[:12]
        if celula['cell_type']!='code':continue
        contador+=1;saida=io.StringIO();inicio=time.perf_counter()
        with contextlib.redirect_stdout(saida):exec(compile(''.join(celula['source']),f'{original.name}:celula-{i}','exec'),contexto)
        celula['execution_count']=contador
        celula['outputs']=[{'output_type':'stream','name':'stdout','text':saida.getvalue().splitlines(keepends=True)}]
        resultados.append({'celula':i,'sucesso':True,'duracao_segundos':round(time.perf_counter()-inicio,4)})
    pasta=raiz/'output/notebooks';pasta.mkdir(parents=True,exist_ok=True)
    destino=pasta/'01_chain_academica_mvp.executado.ipynb'
    destino.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
    relatorio={'modo':'dummy_explicito_sem_rede','metodo':'células Python executadas sequencialmente com exec no mesmo namespace; não é uma sessão Jupyter',
        'celulas_executadas':contador,'resultados':resultados,'sha256_notebook_origem':hashlib.sha256(original.read_bytes()).hexdigest(),
        'notebook_executado':str(destino)}
    (raiz/'pesquisas/reproducao_notebook_v5.json').write_text(json.dumps(relatorio,ensure_ascii=False,indent=2),encoding='utf-8')
    print(relatorio)


if __name__=='__main__':main()
