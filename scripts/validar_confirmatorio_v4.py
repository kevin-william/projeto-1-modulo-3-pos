"""Confirmação da política após o reservado original falhar; não altera seus rótulos."""
from src.avaliacao.validacao_fluxo_v4 import *

ROTULOS = [
 ("IRRELEVANTE","Mecanismo vermífugo e posologia isolada, sem associação."),
 ("IRRELEVANTE","Apresentação e composição eletrolítica, sem interação."),
 ("IRRELEVANTE","Composição de associação fixa e eficácia contra placebo; não descreve interação."),
 ("IRRELEVANTE","Composição e mecanismo de contracepção, não interação com outro item."),
 ("RELEVANTE","Disponibilidade de dados declarada na seção de interações; preservar a incerteza documental."),
 ("RELEVANTE","Associações com probenecida, alopurinol, anticoncepcionais e anticoagulantes."),
 ("RELEVANTE","Interações, incompatibilidades e recomendações de associação da oxaliplatina."),
 ("IRRELEVANTE","Apresentação, indicação e comparação de formulações do próprio ibuprofeno."),
 ("RELEVANTE","Afirmações positivas e negativas de associações da donepezila."),
 ("IRRELEVANTE","Apresentação, composição e indicação de Varicoss sem interação externa."),
 ("RELEVANTE","Ausência de relatos de interações da permetrina deve ser retida."),
 ("IRRELEVANTE","Composição e indicação da solução de diálise, sem interação externa."),
 ("RELEVANTE","Associações com lítio e outros medicamentos e seus efeitos."),
 ("RELEVANTE","Interações negativas e recomendação sobre tamoxifeno/estrogênios."),
 ("RELEVANTE","Interações explícitas do tamoxifeno com anticoagulantes, citotóxicos e outras substâncias."),
 ("IRRELEVANTE","Apresentação, composição e indicação da solifenacina, sem interação externa."),
]


def main():
    base = ler(PASTA/'confirmatorio/casos_sem_predicoes.json')
    casos = [dict(c,gabarito_revisado=r,justificativa_revisao=j) for c,(r,j) in zip(base,ROTULOS)]
    gold = {"casos":casos,"origem":"revisao_documental_antes_das_predicoes","acuracia_minima":.9,
            "recall_minimo":1.,"codigo_jev_sha256":sha(RAIZ_PROJETO/'src/adaptadores/jev_adapter.py')}
    arquivo = PASTA/'confirmatorio/gabarito_congelado.json'
    if arquivo.exists() and ler(arquivo) != gold:
        raise ValueError('Amostra confirmatória já congelada; não alterar após observar predições.')
    salvar(arquivo,gold)
    r = executar_casos(casos,PASTA/'confirmatorio/execucao',limite=16)
    pertinentes=[c for c in r['casos'] if c.get('gabarito_revisado')=='RELEVANTE']
    recall=sum(c.get('decisao') in ('RELEVANTE','INCERTO') for c in pertinentes)/len(pertinentes)
    resumo={'aprovado':r['erros']==0 and r['acuracia_classificacao']>=.9 and recall==1,
            'acuracia':r['acuracia_classificacao'],'recall_retencao':recall,'total':16,
            'sha256_gabarito':hash_objeto(gold),'namespace':r['namespace'],
            'divergencias':[c for c in r['casos'] if not c.get('acerto')]}
    salvar(PASTA/'confirmatorio/resultado.json',resumo)
    print({k:v for k,v in resumo.items() if k!='divergencias'})
    print([(c['id'],c.get('gabarito_revisado'),c.get('decisao')) for c in resumo['divergencias']])
    if not resumo['aprovado']: raise SystemExit('Não iniciar lote: confirmação não aprovada.')


if __name__=='__main__':main()
