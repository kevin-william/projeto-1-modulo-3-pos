"""Prova autorizada Etoricoxibe/Lítio no índice consolidado, em banco temporário."""
import json
from src.config import RAIZ_PROJETO
from scripts.validar_real_limitado import validar


def main():
    r=validar()
    destino=RAIZ_PROJETO/'pesquisas/prova_fluxo_real_v43.json'
    destino.write_text(json.dumps(r,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print({'status':[p['status'] for p in r['primeira']['resultados_pares']],
        'evidencias':[len(p['evidencias']) for p in r['primeira']['resultados_pares']],
        'cache':[p['reaproveitado_cache'] for p in r['segunda']['resultados_pares']],
        'jev_real':r['jev'].get('chamada_remota_realizada'),'recibo':bool(r['jev'].get('recibo'))})


if __name__=='__main__':main()
