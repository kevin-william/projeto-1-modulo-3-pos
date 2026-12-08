"""
Script de auditoria e inventário das 5.960 fontes de bulas e comparação com as 700 fontes do FAISS legado.
Atende aos requisitos da Tarefa t02 (Etapa 00).
"""

from src.config import RAIZ_PROJETO

import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List

from src.config import TXT_BULAS_DIR, FAISS_LEGADO_DIR
TXT_DIR = TXT_BULAS_DIR
FAISS_JSON_PEQUENO = FAISS_LEGADO_DIR / "pequeno.json"
OUTPUT_JSON = (RAIZ_PROJETO / 'pesquisas/inventario_consolidado_5960.json')

def extrair_metadados_nome(nome_arquivo: str) -> Dict[str, str]:
    """Extrai id_registro, nome_medicamento e tipo da bula a partir do nome do arquivo."""
    # Padrão típico: {id}_{nome}_{tipo}.txt
    padrao = re.compile(r"^(\d+)_(.+?)_(paciente|profissional)\.txt$", re.IGNORECASE)
    match = padrao.match(nome_arquivo)
    if match:
        return {
            "id_registro": match.group(1),
            "nome_inferido": match.group(2).replace("_", " ").strip(),
            "tipo_bula": match.group(3).lower(),
            "padrao_conforme": True
        }
    return {
        "id_registro": "",
        "nome_inferido": nome_arquivo.replace(".txt", "").replace("_", " ").strip(),
        "tipo_bula": "outros",
        "padrao_conforme": False
    }

def executar_inventario() -> Dict[str, Any]:
    print("Iniciando inventário das fontes...")
    
    # 1. Carregar lista de arquivos FAISS
    faiss_700_set = set()
    if FAISS_JSON_PEQUENO.exists():
        with open(FAISS_JSON_PEQUENO, "r", encoding="utf-8") as f:
            faiss_data = json.load(f)
            chunks = faiss_data.get("chunks", [])
            faiss_700_set = set(c["arquivo"] for c in chunks)
        print(f"Fontes FAISS carregadas: {len(faiss_700_set)}")
    else:
        print(f"AVISO: Arquivo FAISS não encontrado em {FAISS_JSON_PEQUENO}")

    # 2. Varrer diretório de TXTs
    arquivos_txt = [f for f in os.listdir(TXT_DIR) if f.endswith(".txt")]
    total_txt = len(arquivos_txt)
    print(f"Total de arquivos TXT encontrados: {total_txt}")

    contagem_tipo = {"paciente": 0, "profissional": 0, "outros": 0}
    tamanhos_caracteres: List[int] = []
    arquivos_com_interacoes = 0
    arquivos_com_problema_qualidade = []
    fontes_no_faiss = 0
    fontes_fora_faiss = 0
    
    amostra_catalogo = []

    for idx, nome in enumerate(arquivos_txt):
        caminho = TXT_DIR / nome
        tamanho_bytes = caminho.stat().st_size
        meta = extrair_metadados_nome(nome)
        contagem_tipo[meta["tipo_bula"]] += 1

        no_faiss = nome in faiss_700_set
        if no_faiss:
            fontes_no_faiss += 1
        else:
            fontes_fora_faiss += 1

        try:
            with open(caminho, "r", encoding="utf-8", errors="replace") as f:
                conteudo = f.read()
        except Exception as e:
            conteudo = ""
            arquivos_com_problema_qualidade.append({
                "arquivo": nome,
                "motivo": f"Erro de leitura: {str(e)}"
            })

        n_chars = len(conteudo)
        tamanhos_caracteres.append(n_chars)

        if n_chars < 150:
            arquivos_com_problema_qualidade.append({
                "arquivo": nome,
                "caracteres": n_chars,
                "motivo": "Conteúdo excessivamente curto (<150 caracteres)"
            })

        # Checar menção a interações
        if re.search(r"intera[cç][oõ]es\s+medicamentosas?", conteudo, re.IGNORECASE):
            arquivos_com_interacoes += 1

        if idx < 10:
            amostra_catalogo.append({
                "arquivo": nome,
                "id_registro": meta["id_registro"],
                "nome_inferido": meta["nome_inferido"],
                "tipo_bula": meta["tipo_bula"],
                "caracteres": n_chars,
                "no_faiss": no_faiss
            })

    tamanhos_caracteres.sort()
    mediana = tamanhos_caracteres[total_txt // 2] if total_txt > 0 else 0
    total_caracteres = sum(tamanhos_caracteres)

    resultado = {
        "data_auditoria": "2026-10-31",
        "diretorio_fontes": str(TXT_DIR),
        "total_fontes_txt": total_txt,
        "cobertura_faiss_existente": {
            "esperado": 700,
            "encontrado_no_faiss": len(faiss_700_set),
            "presente_no_diretorio": fontes_no_faiss,
            "fora_do_faiss": fontes_fora_faiss
        },
        "distribuicao_tipos": contagem_tipo,
        "metricas_tamanho": {
            "total_caracteres": total_caracteres,
            "mediana_caracteres": mediana,
            "min_caracteres": tamanhos_caracteres[0] if tamanhos_caracteres else 0,
            "max_caracteres": tamanhos_caracteres[-1] if tamanhos_caracteres else 0
        },
        "analise_secoes_interacoes": {
            "arquivos_com_mencao_interacao": arquivos_com_interacoes,
            "percentual_com_interacao": round((arquivos_com_interacoes / total_txt) * 100, 2) if total_txt else 0
        },
        "qualidade_fontes": {
            "total_problemas_detectados": len(arquivos_com_problema_qualidade),
            "detalhes_problemas": arquivos_com_problema_qualidade[:20]
        },
        "amostra_catalogo": amostra_catalogo
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    print(f"Inventário concluído com sucesso! Salvo em: {OUTPUT_JSON}")
    print(f"Fontes no FAISS: {fontes_no_faiss}/700. Fontes fora: {fontes_fora_faiss}. Total: {total_txt}")
    return resultado

if __name__ == "__main__":
    executar_inventario()
