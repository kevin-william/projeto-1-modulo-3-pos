"""
Script gerador do notebook acadêmico 01_chain_academica_mvp.ipynb.
Atende aos requisitos de entrega da Etapa 02 e do enunciado do projeto.
"""

import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parent / "01_chain_academica_mvp.ipynb"

def criar_celula_markdown(texto: str) -> dict:
    linhas = [l + "\n" for l in texto.strip().split("\n")]
    if linhas:
        linhas[-1] = linhas[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": linhas
    }

def criar_celula_codigo(codigo: str) -> dict:
    linhas = [l + "\n" for l in codigo.strip().split("\n")]
    if linhas:
        linhas[-1] = linhas[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": linhas
    }

def gerar_notebook():
    celulas = [
        criar_celula_markdown("""# PROJETO DA DISCIPLINA - MÓDULO 3: AGENTES COGNITIVOS
## MVP: Chain Executável com Entrada e Saída Estruturadas (Etapa 02)
**Domínio:** Verificação Documental e Extração de Interações Medicamentosas a partir de Bulas Oficiais (ANVISA / Consulta Remédios).

### Anatomia Cognitiva e Classificação Arquitetural
- **Padrão Arquitetural:** Híbrido (Coordenação determinística de dados/cache + Triagem tipada Jev + Extração agêntica MiniMax M3 + Auditoria NLI).
- **Maturidade Atual:** Nível 1 (MVP Reativo Estruturado). Evoluirá para ReAct com ferramentas reais, memória episódica multiusuário e integrador com verificação formal.
- **Divisão Lógica:**
  - *Pipeline 1:* Cadastro de medicamentos do usuário e busca instantânea em cache relacional (SQLite).
  - *Pipeline 2A:* Triagem tipada documental com a API Jev (`typesafe-ai/jev-1.14.0`) antes dos embeddings.
  - *Pipeline 2B:* Extração estruturada de hipóteses (MiniMax M3) e auditoria factual (NLI)."""),

        criar_celula_codigo("""import sys
import os
import json
from pathlib import Path

# Ajuste do path para importar os módulos do projeto
projeto_dir = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(projeto_dir) not in sys.path:
    sys.path.insert(0, str(projeto_dir))

print(f"Diretório raiz do projeto: {projeto_dir}")

from src.contracts.pipeline2b_analise import RelacaoExtraidaCandidata
from src.contracts.enums import SeveridadeInteracao
from src.adaptadores.llm_factory import LLMFactory
from src.analise.prompts import (
    CHAT_PROMPT_EXTRACAO,
    PROMPT_TEMPLATE_TEXTO_SIMPLES,
    PERGUNTAS_JEV_TRIAGEM,
    TRECHOS_CONTROLE_BULA
)
from src.analise.parsers import ExtracaoInteracoesParser
from src.analise.chains import (
    criar_chain_declarativa,
    criar_chain_imperativa,
    obter_justificativa_composicao
)
from src.analise.execucao_runnable import (
    executar_invoke,
    executar_batch,
    executar_stream_com_fronteira
)

print("Módulos e contratos importados com sucesso!")"""),

        criar_celula_markdown("""### 1. Separação de Contratos: Perguntas Tipadas Jev vs. Templates Generativos MiniMax
O **Jev** atua exclusivamente como classificador tipado de blocos documentais (não gera texto livre, eliminando alucinações).
Já o **MiniMax M3** atua na extração de relações a partir dos recortes preservados utilizando o framework **PTCF** (Persona, Task, Context, Format)."""),

        criar_celula_codigo("""print("=== PERGUNTAS TIPADAS JEV (TRIAGEM DOCUMENTAL) ===")
for p in PERGUNTAS_JEV_TRIAGEM:
    print(f"- [{p.pergunta_id}] ({p.tipo_pergunta}): {p.texto_pergunta}")

print("\\n=== CASOS DE CONTROLE DE DESAFIOS EM BULAS ===")
for chave, caso in TRECHOS_CONTROLE_BULA.items():
    print(f"\\n* Caso: {chave.upper()} ({caso['tipo_desafio']})")
    print(f"  Trecho: {caso['texto'][:90]!r}...")
    print(f"  Esperado Interação: {caso['esperado_interacao']} | Motivo: {caso.get('motivo', 'Fronteira/Lista')}")"""),

        criar_celula_markdown("""### 2. Output Parser Estruturado com Reparo Determinístico Limitado
O `ExtracaoInteracoesParser` garante a conversão estrita do JSON para o esquema Pydantic `RelacaoExtraidaCandidata`.
Se o modelo retornar blocos com markdown fences (ex: ```json ... ```), o parser repara deterministicamente sem corromper o conteúdo."""),

        criar_celula_codigo("""parser = ExtracaoInteracoesParser()

saida_com_markdown = \"\"\"```json
{
  "id_candidato": "cand_demo_01",
  "medicamento_principal": "Etoricoxibe",
  "medicamento_interagente": "Varfarina",
  "mencao_literal": "O uso de etoricoxibe com varfarina aumentou o tempo de protrombina em 13%.",
  "efeito_clinico": "Aumento do tempo de sangramento e risco hemorrágico.",
  "severidade_preliminar": "GRAVE",
  "span_origem_id": "span_bula_100290226_01"
}
```\"\"\"

relacao = parser.parse(saida_com_markdown)
print("Parsing com reparo bem-sucedido:")
print(f"Medicamentos: {relacao.medicamento_principal} + {relacao.medicamento_interagente}")
print(f"Efeito Clínico: {relacao.efeito_clinico}")
print(f"Severidade: {relacao.severidade_preliminar}")
print(f"JSON Validado Pydantic:\\n{relacao.model_dump_json(indent=2)}")"""),

        criar_celula_markdown("""### 3. Composição de Chains: Declarativa (LCEL) vs. Imperativa (@chain)
Abaixo demonstramos as duas implementações equivalentes da chain no LangChain, conforme exigido pelo enunciado do projeto."""),

        criar_celula_codigo("""llm_modelo = LLMFactory.criar_llm("dummy")

# 1. Estilo Declarativo (LCEL - Operador Pipe)
chain_lcel = criar_chain_declarativa(llm_modelo)

# 2. Estilo Imperativo (@chain)
chain_imperativa = criar_chain_imperativa(llm_modelo)

entrada_exemplo = {
    "medicamento_principal": "Etoricoxibe",
    "span_id": "span_exemplo_01",
    "texto_trecho": "O uso concomitante de etoricoxibe com ácido acetilsalicílico pode aumentar a incidência de úlceras gastrintestinais."
}

res_lcel = chain_lcel.invoke(entrada_exemplo)
res_imp = chain_imperativa.invoke(entrada_exemplo)

print(f"Resultado LCEL: {res_lcel.medicamento_principal} -> {res_lcel.medicamento_interagente} ({res_lcel.severidade_preliminar})")
print(f"Resultado @chain: {res_imp.medicamento_principal} -> {res_imp.medicamento_interagente} ({res_imp.severidade_preliminar})")

print("\\n" + obter_justificativa_composicao())"""),

        criar_celula_markdown("""### 4. Demonstração dos Modos Runnable: Invoke, Batch e Stream
A interface `Runnable` é exercitada em suas três operações fundamentais:
- **`invoke`:** Execução pontual síncrona.
- **`batch`:** Processamento em lote com concorrência estritamente limitada (`max_concurrency: 2`) para proteção de limites de taxa de API.
- **`stream`:** Streaming token a token, com fronteira estrita de segurança clínica (nenhum fragmento intermediário é considerado conclusão documental antes da validação final do JSON)."""),

        criar_celula_codigo("""print("=== 1. MODO INVOKE ===")
res_invoke = executar_invoke(chain_lcel, entrada_exemplo)
print(f"Modo: {res_invoke['modo']} | Latência: {res_invoke['latencia_ms']} ms")
print(f"Resultado: {res_invoke['resultado'].medicamento_principal} interage com {res_invoke['resultado'].medicamento_interagente}")

print("\\n=== 2. MODO BATCH (CONCORRÊNCIA CONTROLADA) ===")
lote_entradas = [
    {
        "medicamento_principal": "Etoricoxibe",
        "span_id": f"span_batch_{i}",
        "texto_trecho": f"Trecho de lote {i} descrevendo interação com substância {i}."
    }
    for i in range(1, 4)
]
res_batch = executar_batch(chain_lcel, lote_entradas, max_concorrencia=2)
print(f"Total de itens processados em lote: {res_batch['total_itens']}")
print(f"Concorrência máxima configurada: {res_batch['max_concorrencia']}")
print(f"Duração total: {res_batch['duracao_total_ms']} ms")

print("\\n=== 3. MODO STREAM TOKEN A TOKEN ===")
mensagens = CHAT_PROMPT_EXTRACAO.format_messages(**entrada_exemplo)
print("Fluxo de tokens recebido:")
for chunk in executar_stream_com_fronteira(llm_modelo, mensagens):
    print(chunk, end="", flush=True)
print("\\n\\n[Fronteira Clínica Ativa]: Streaming concluído; resultado só é persistido após validação Pydantic.")""")
    ]

    celulas.extend([
        criar_celula_markdown("""## Parte 2 - Agente moderno e ferramentas
`create_agent` executa o ciclo de chamadas e resultados tipados. O exemplo abaixo usa dummy explícito, os mesmos serviços e o mesmo protocolo do modelo real. PTCF/few-shot são enviados efetivamente ao modelo; o backend vincula a identidade do usuário."""),
        criar_celula_codigo('''from src.demo import criar_endpoints_demo
from src.persistencia.banco_sqlite import BancoSQLite
from src.integracao.endpoints_pipelines import construir_integrador_com_historico
endpoints_demo = criar_endpoints_demo(BancoSQLite())
endpoints_demo.put_usuarios_medicamentos("notebook", ["Varfarina", "Etoricoxibe"])
conversa = construir_integrador_com_historico(endpoints_demo.servico_especialista, usuario_id="notebook")
turno = conversa.processar_turno("notebook", "sessao_demo", "Consulte SQL da minha lista")
print("Ferramentas observadas:", [e["ferramenta"] for e in turno["eventos_ferramentas"]])
print("SQL devolveu:", [r["nome_informado"] for r in turno["eventos_ferramentas"][0]["saida"]["linhas"]])'''),
        criar_celula_markdown("""## Parte 3 - Histórico explícito e continuidade
O SQLite é a fonte do estado, sem checkpointer adicional. A janela é aplicada antes da inferência e preserva tool calls e resultados. `MemorySaver/thread_id` permanece como alternativa documentada, não uma segunda memória sobreposta."""),
        criar_celula_codigo('''from src.persistencia.historico_integrador import HistoricoIntegradorSQLite
retomada = construir_integrador_com_historico(endpoints_demo.servico_especialista, usuario_id="notebook")
segundo = retomada.processar_turno("notebook", "sessao_demo", "Quais eram os dados do turno anterior?")
print(segundo["output"])
print("Tipos persistidos:", [m.type for m in HistoricoIntegradorSQLite(endpoints_demo.banco, "notebook", "sessao_demo").messages])'''),
        criar_celula_markdown("""## Partes 4 e 5 - RAG, verificação e avaliação
Os scripts e serviços do repositório integram FAISS, SQL, API Jev e NLI. Os oito cenários abaixo são sintéticos. A nota de trajetória reprova chamadas extras/repetidas; não é homologação clínica."""),
        criar_celula_codigo('''from src.avaliacao.experimentos_integrador import avaliar_integrador
avaliacao = avaliar_integrador(publicar=False, versao="notebook-v5-dummy")
print("Cenários dummy:", avaliacao["total_casos_executados"])
print("Qualidade:", avaliacao["score_medio_qualidade"], "Trajetória:", avaliacao["score_medio_trajetoria"])
assert avaliacao["score_medio_qualidade"] == 1.0
assert avaliacao["score_medio_trajetoria"] == 1.0''')
    ])

    notebook_json = {
        "cells": celulas,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.12"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_json, f, indent=2, ensure_ascii=False)

    print(f"Notebook gerado com sucesso em: {NOTEBOOK_PATH}")

if __name__ == "__main__":
    gerar_notebook()
