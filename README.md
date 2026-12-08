# Bulas em Contexto

Assistente cognitivo para análise de interações medicamentosas em bulas, utilizando `create_agent`, ferramentas `@tool` e histórico explícito no SQLite, integrado com chains LCEL e `@chain`, interface Textual, MiniMax, Jev (TypeSafe System One), FAISS e verificação factual via NLI.

## Execução rápida

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m src.demo
.\scripts\executar-testes.ps1
```

A demo usa dados sintéticos e não exige credenciais. Para NLI real, instalar também `requirements-nli.lock.txt`; para gerar relatórios em PDF/Word, `requirements-entrega.txt`. A configuração real fica no `.env` local (ignorado pelo Git). O adaptador MiniMax usa Anthropic Messages, sem streaming incremental. O modo dummy é sempre explícito.

O acesso conversacional usa `processar_turno(usuario_id, session_id, mensagem)`. O backend carrega o histórico, reduz a janela antes da inferência e persiste o novo turno completo. Eventos de ferramentas vêm das mensagens nativas; falhas não são gravadas como respostas concluídas.

## Decisões da solução

| Componente | Papel definido |
|---|---|
| Windows / Python | Ambiente local de execução. |
| Textual | Formulário de medicamentos, resultados, evidências e acompanhamento. |
| Jev pela API direta da TypeSafe | Modelo inicial fixado em `jev-1.14.0`; decisões tipadas de pertinência e continuidade dos trechos no preparo documental. |
| `minimax-m3` pelo OpenCode Go | Extração de relações e geração estruturada a partir das evidências. |
| Alternativa local do gerador | Configuração explícita e capacidades verificadas, sem troca silenciosa. |
| FAISS / embeddings compatíveis | Referência existente e índice derivado separado, com modelos, normalização e metadados versionados. |
| SQLite | Cadastro, decisões/spans, caches, processamentos, análises, evidências e memórias com responsabilidades distintas. |
| LangChain / LCEL / Runnable | Orquestração do especialista, composição de chains e gestão explícita de estado. |
| NLI e coerência | Verificação antes de persistir uma relação como resultado reutilizável. |
| LangSmith | Tracing, avaliação de qualidade/trajetória e comparação com custos medidos por camada. |

## Integração direta com a TypeSafe

A rota implementada para Jev é a **API da própria TypeSafe**, usando o protocolo HTTP nativo com `httpx`. O adaptador `classificar_trechos_interacao` é chamado em worker pela TUI. Referências: [introdução](https://docs.typesafe.ai/introduction), [SDK Python](https://docs.typesafe.ai/sdk/python) e [uso do cliente](https://docs.typesafe.ai/sdk/python/usage/basic).

| Configuração | Definição |
|---|---|
| Serviço | `POST https://api.typesafe.ai/v1/systemone` |
| Modelo inicial | `jev-1.14.0`, fixado para reproduzir o piloto e as decisões em cache. |
| Credencial | `TYPESAFE_API_KEY`, lida pelo adaptador no ambiente do processo Python; autenticação Bearer na API. |
| Entrada e retorno | Texto/contexto em `state`, perguntas tipadas em `questions`; decisões por pergunta, modelo efetivo e uso de tokens na resposta. |

Copie [`.env.example`](.env.example) para `.env` e preencha as chaves localmente (o arquivo `.env` é protegido pelo `.gitignore`):

```dotenv
OPENCODE_GO_API_KEY=
OPENCODE_GO_MODEL=minimax-m3
TYPESAFE_API_KEY=
```

`OPENCODE_GO_API_KEY` e `OPENCODE_GO_MODEL` definem a chave e o modelo padrão do gerador. `TYPESAFE_API_KEY` é lida pelo adaptador `JevAdapter` quando presente no ambiente do processo, com carregamento automático via `python-dotenv` (`load_dotenv()`).

O adaptador traduz os contratos de domínio para o formato nativo, registra o modelo devolvido pela API e o uso por requisição, mapeia probabilidades para a política de manter/expandir/revisar e respeita limites da conta. Referências: [API System One](https://docs.typesafe.ai/api/system-one), [modelos e limites](https://docs.typesafe.ai/models).

## Pipeline 1 — Cadastro e consulta dos medicamentos

1. O usuário adiciona, corrige ou remove medicamentos no formulário e salva sua lista.
2. A API valida e resolve a identidade dos itens e mantém os vínculos por usuário, sem fundir nomes ambíguos por suposição.
3. Ao consultar, o serviço carrega a lista atual e forma seus pares distintos. Uma lista com menos de dois itens não exige análise de par.
4. O serviço busca verificações válidas no SQLite, considerando identidade, fontes, cobertura e versões.
5. Resultados prontos são retornados diretamente. Somente faltas, invalidações ou processamento em andamento chegam ao serviço da pipeline 2.
6. A resposta apresenta apenas pares da lista atual, fontes e estados. Listas, preferências e histórico pessoal permanecem isolados por usuário.

Salvar a lista e consultar interações são ações distintas. Remover um vínculo muda a lista e os pares exibidos; não apaga análises documentais globais ainda válidas.

## Pipeline 2A — Preparação documental com Jev

Entrada: referências de uma bula ou lote da base local controlada, acionadas antecipadamente ou pelo serviço de consulta.

1. **Conferir preparo válido/em andamento.** Reutilizar sua versão ou acompanhar o trabalho existente, evitando duplicação.
2. **Validar fonte, identidade e versão.** Preservar o original, diagnosticar ruído/qualidade e guardar mapeamento de offsets.
3. **Reconhecer estrutura e criar blocos.** Usar seções, parágrafos, listas, tabelas e orçamento de tokens.
4. **Classificar com Jev.** Perguntar por relevância e contexto necessário à interpretação de interações. Conservar positivos/incertos e registrar probabilidades.
5. **Refinar regiões selecionadas.** Dividir blocos longos, preservando identidade, título, posição e contexto pai.
6. **Expandir fronteiras bilateralmente.** Expandir até uma unidade completa ou recorrer à janela maior prevista.
7. **Persistir spans e decisões.** Guardar texto exato, offsets, origem, contexto, versão do modelo/pergunta/política e cache da classificação.
8. **Gerar embeddings e índice derivado.** Indexar os spans após o preparo homologado; ligar cada trecho menor à fonte e ao contexto maior.

## Pipeline 2B — Extração, verificação e persistência

1. Conferir análise válida. Se ela existir para o trabalho solicitado, reutilizar o resultado.
2. Garantir preparo/índice compatíveis. Se já estiverem válidos, **não repetir Jev nem embeddings**; se faltarem, chamar 2A.
3. Consultar o RAG, recuperar trechos e expandir contexto por fonte, offsets e bloco pai quando necessário.
4. Usar MiniMax e contratos estruturados para identificar relações documentadas. Separar candidatos de resultados verificados; não inventar identidades ou relações não sustentadas.
5. Verificar afirmações/evidências com NLI, coerência e validações determinísticas; permitir correção limitada quando houver suporte.
6. Persistir relações, evidências, cobertura, versões e estados no SQLite. Relações válidas podem ser globais, inclusive quando não pertencem à lista que originou a execução.
7. Devolver referências aos resultados; a pipeline 1 filtra a apresentação pela lista atual.

O lote integral processa documentos e suas relações mencionadas sem pré-calcular o produto cartesiano de todos os medicamentos do acervo.

```mermaid
flowchart TD
    F[Formulário Textual] --> P1[Pipeline 1: cadastro e consulta]
    P1 --> C{Análise válida no SQLite?}
    C -->|Sim| R[Resultado filtrado para a lista atual]
    C -->|Falta| P{Preparo válido?}
    L[Lote de bulas existentes] --> P
    P -->|Não| J[2A: estrutura → Jev → refinamento → fronteiras]
    J --> I[Spans e contexto → embeddings → índice derivado]
    I --> A[2B: RAG → MiniMax → NLI e coerência]
    P -->|Sim| A
    A --> D[(Relações, evidências e verificações SQLite)]
    D --> R
    R --> F
```

## Contratos de API

| Contrato | Responsabilidade |
|---|---|
| `PUT /usuarios/{usuario_id}/medicamentos` | Salvar/substituir a lista sem vínculos duplicados. |
| `GET /usuarios/{usuario_id}/medicamentos` | Recuperar a lista para o formulário. |
| `POST /usuarios/{usuario_id}/consultas-interacoes` | Consultar pares, retornar verificações válidas e solicitar somente faltas. |
| `GET /usuarios/{usuario_id}/consultas-interacoes/{consulta_id}` | Acompanhar consulta/resultado com isolamento do usuário. |
| `POST /processamentos/bulas/preparo` | Solicitar preparo Jev de referências locais, individualmente ou em lote. |
| `POST /processamentos/bulas/analise` | Acionar o especialista compartilhado, reutilizando preparo e análises compatíveis. |
| `GET /processamentos/{processamento_id}` | Consultar estados por lote, fonte e etapa. |

## Três caches e sua validade

| Cache | Identificação mínima | Reaproveitamento |
|---|---|---|
| Decisões Jev | Fonte/hash, offsets/texto/contexto, preparação/segmentação, pergunta/classes e modelo efetivo. | Evita reclassificar conteúdo/contexto compatível. |
| Preparo e índice | Fontes/versões, configuração homologada, spans/pais, embeddings e manifesto do índice. | Evita repetir preparação e embeddings quando só a análise está faltando. |
| Análises e pares | Identidade dos medicamentos, cobertura, documentos/evidências e versões do processamento/verificador. | Evita toda a cadeia de inferência quando o resultado solicitado já está válido. |

A/B e B/A localizam o mesmo par por chave canônica, preservando a direção das evidências. Cadastro e memórias pessoais ficam isolados de fatos documentais compartilháveis.

## Memória e interface

Memória de curto prazo sustenta intenção, entidades, confirmação, correção e retomada do fluxo guiado. Memória de longo prazo guarda preferências explícitas e episódios com fontes/versões, utilizando janela/resumo (`trim_messages`) e recuperação vetorial separada do índice das bulas, com isolamento por usuário/sessão.

## Estrutura do projeto

- `src/contracts/`: modelos Pydantic das duas pipelines, enums de status e normalização simétrica de pares.
- `src/adaptadores/`: adaptadores de LLM (MiniMax M3, fábrica de LLMs) e cliente HTTP para TypeSafe Jev.
- `src/preparo/`: segmentação documental, preparo Jev, expansão bilateral e índice vetorial derivado (FAISS).
- `src/analise/`: chains LCEL/`@chain`, parsers, prompts PTCF e recuperador contextual.
- `src/agente/`: catálogo de ferramentas `@tool`, orquestração `create_agent`, roteador de fluxos e Text-to-Query SQLite.
- `src/memoria/`: fluxo guiado com memória CoALA e índice vetorial isolado de memórias por usuário.
- `src/verificacao/`: verificação factual NLI e validador determinístico de coerência e direção.
- `src/integracao/` e `src/tui/`: endpoints das pipelines e interface de terminal Textual.
- `notebooks/01_chain_academica_mvp.ipynb`: demonstração executável dos padrões LCEL, `@chain`, agente e histórico explícito.
- `tests/`: suíte de testes automatizados.
