"""Prova real autorizada de Etoricoxibe/Lítio, sem sobrescrever a evidência v3."""
import json
from src.config import RAIZ_PROJETO
from scripts.validar_real_limitado import validar


def main():
    resultado = validar()
    destino = RAIZ_PROJETO / "pesquisas/prova_fluxo_real_v4.json"
    destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    pares = resultado.get("primeira", {}).get("resultados_pares", [])
    print(json.dumps({"status": [p["status"] for p in pares],
        "evidencias": [len(p["evidencias"]) for p in pares],
        "nli_backend": resultado["nli"]["backend"],
        "cache_repeticao": [p["reaproveitado_cache"] for p in resultado["segunda"]["resultados_pares"]],
        "jev_remoto": resultado["jev"].get("chamada_remota_realizada"),
        "recibo_jev": bool(resultado["jev"].get("recibo"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
