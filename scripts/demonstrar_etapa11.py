"""Abre a TUI para gravação pessoal, com banco próprio e trecho Jev vinculado pelo backend."""
import argparse
import json
import uuid
from pathlib import Path
from src.config import RAIZ_PROJETO, resolver_configuracao
from src.persistencia.banco_sqlite import BancoSQLite
from src.integracao.endpoints_pipelines import ServicoEndpointsPipelines, construir_integrador_com_historico
from src.tui.app import BulasApp


def criar_app(dummy=False):
    identificador=uuid.uuid4().hex[:10]
    pasta=RAIZ_PROJETO/'data/demonstracao_etapa11'/identificador
    banco=BancoSQLite(pasta/'demonstracao.db')
    usuario='apresentacao_'+identificador
    if dummy:
        from src.demo import criar_endpoints_demo
        endpoints=criar_endpoints_demo(banco)
        app=BulasApp(usuario,endpoints=endpoints,modo_exibicao='dummy sintético')
    else:
        cfg=resolver_configuracao()
        if (cfg.modo_gerador,cfg.modo_jev,cfg.modo_nli)!=('minimax','api','transformers'):
            raise ValueError('Demonstração real exige minimax, api e transformers; use --dummy para a simulação explícita.')
        endpoints=ServicoEndpointsPipelines(banco=banco)
        app=BulasApp(usuario,endpoints=endpoints,modo_exibicao='real: MiniMax / Jev / NLI local')
        prova=json.loads((RAIZ_PROJETO/'pesquisas/prova_fluxo_real_v43.json').read_text(encoding='utf-8'))
        evidencia=prova['primeira']['resultados_pares'][0]['evidencias'][0]
        fixos={'classificar_trechos_interacao':{'id_bula':evidencia['id_bula'],'span_id':'demo_publica_v43',
            'texto_trecho':evidencia['trecho_citado'],'pergunta_id':'apresentacao_v43',
            'texto_pergunta':'Este trecho relata interação com medicamentos, substâncias ou alimentos?'}}
        app.integrador=construir_integrador_com_historico(endpoints.servico_especialista,usuario_id=usuario,argumentos_fixos=fixos)
    print('Banco isolado da apresentação:',pasta/'demonstracao.db')
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dummy',action='store_true');args=parser.parse_args()
    criar_app(args.dummy).run()


if __name__=='__main__':main()
