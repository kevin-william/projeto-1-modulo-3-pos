"""
Adaptador da API Externa Jev (typesafe-ai/jev).
Atende à Tarefa t14 da Etapa 01.
"""

import os
import re
import time
import hashlib
import json
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Union
import httpx
from pydantic import BaseModel, Field, ConfigDict

try:
    from typesafe_sdk import TypeSafeClient, AsyncTypeSafeClient
    TYPESAFE_SDK_DISPONIVEL = True
except ImportError:
    TypeSafeClient = None
    AsyncTypeSafeClient = None
    TYPESAFE_SDK_DISPONIVEL = False

from src.contracts.enums import DecisaoJevClasse
from src.contracts.pipeline2a_preparo import (
    PerguntaJev,
    ClassificacaoJevItem,
    ClassificacaoJevRequest,
    ClassificacaoJevResponse,
    SpanDocumental
)


class JevConfig(BaseModel):
    """Configurações da API Jev."""
    model_config = ConfigDict(protected_namespaces=())
    api_key: Optional[str] = None
    base_url: str = "https://api.typesafe.ai/v1/systemone"
    model_version: str = "jev-1.14.0"
    timeout_segundos: float = 15.0
    max_retries: int = Field(default=3, ge=1, le=8)
    threshold_relevante: float = 0.75
    threshold_incerto: float = 0.40

    @classmethod
    def carregar_do_ambiente(cls, env: Optional[Mapping[str, str]] = None) -> "JevConfig":
        ambiente = env if env is not None else os.environ
        api_key = (ambiente.get("TYPESAFE_API_KEY") or "").strip() or None
        base_url = (ambiente.get("JEV_BASE_URL") or "https://api.typesafe.ai/v1/systemone").strip()
        model_version = (ambiente.get("JEV_MODEL_VERSION") or "jev-1.14.0").strip()
        try:
            thresh_rel = float(ambiente.get("JEV_THRESHOLD_RELEVANTE") or 0.75)
        except (ValueError, TypeError):
            thresh_rel = 0.75
        try:
            thresh_inc = float(ambiente.get("JEV_THRESHOLD_INCERTO") or 0.40)
        except (ValueError, TypeError):
            thresh_inc = 0.40
        return cls(
            api_key=api_key,
            base_url=base_url,
            model_version=model_version,
            threshold_relevante=thresh_rel,
            threshold_incerto=thresh_inc
        )


class JevAdapterException(Exception):
    """Exceção base para falhas do adaptador Jev."""
    pass


class JevAuthenticationError(JevAdapterException):
    """Falha de autenticação (HTTP 401)."""
    pass


class JevRateLimitError(JevAdapterException):
    """Excesso de requisições ou cota excedida (HTTP 429)."""
    pass


class JevAdapter:
    """
    Adaptador para a API typesafe-ai/jev com suporte a modo real e modo dummy.
    O Jev atua estritamente como classificador tipado de blocos/perguntas, não gerando texto.
    """

    def __init__(
        self,
        config: Optional[JevConfig] = None,
        modo_dummy: Optional[Union[bool, str]] = None,
        tipo: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        cliente_http=None
    ):
        self.config = config or JevConfig.carregar_do_ambiente(env=env)
        self.eventos_http = []
        self.recibos_remotos = []
        self.cliente_http = cliente_http

        if tipo is not None:
            if not isinstance(tipo, str) or not tipo.strip():
                raise ValueError("Argumento explícito para tipo de Jev não pode ser vazio.")
            t_norm = tipo.strip().lower()
            if t_norm not in ("dummy", "api"):
                raise ValueError(f"Tipo de adaptador Jev desconhecido: '{tipo}'. Opções suportadas: 'api', 'dummy'.")
            self.modo_dummy = (t_norm == "dummy")
        elif modo_dummy is not None:
            if isinstance(modo_dummy, str):
                s = modo_dummy.strip().lower()
                if s in ("true", "1", "dummy"):
                    self.modo_dummy = True
                elif s in ("false", "0", "api"):
                    self.modo_dummy = False
                else:
                    raise ValueError(f"Valor inválido para modo_dummy Jev: '{modo_dummy}'.")
            elif isinstance(modo_dummy, bool):
                self.modo_dummy = modo_dummy
            else:
                raise ValueError(f"Tipo inválido para modo_dummy: {type(modo_dummy)}")
        else:
            from src.config import resolver_configuracao
            cfg = resolver_configuracao(env=env)
            self.modo_dummy = (cfg.modo_jev == "dummy")

    @property
    def tipo_adaptador(self) -> str:
        return "dummy" if self.modo_dummy else "api"

    def classificar_spans(
        self,
        id_bula: str,
        spans: List[SpanDocumental],
        perguntas: Optional[List[PerguntaJev]] = None
    ) -> ClassificacaoJevResponse:
        """
        Submete uma lista de spans documentais para classificação de pertinência e continuidade.
        """
        perguntas_efetivas = perguntas or [
            PerguntaJev(
                pergunta_id="pertinencia_interacao",
                texto_pergunta="Este trecho descreve interações medicamentosas, substâncias que interagem ou efeitos concomitantes?",
                tipo_pergunta="pertinencia"
            )
        ]

        if len(perguntas_efetivas) != 1:
            raise JevAdapterException("Envie uma pergunta por chamada para preservar a associação da decisão.")
        if not self.modo_dummy and not self.config.api_key:
            raise JevAuthenticationError("API real exige TYPESAFE_API_KEY.")

        if self.modo_dummy:
            return self._executar_dummy(id_bula, spans, perguntas_efetivas)
        else:
            return self._executar_api_real(id_bula, spans, perguntas_efetivas)

    def classificar_span(
        self,
        span: SpanDocumental,
        pergunta: PerguntaJev,
        versao_jev: str = "jev-1.14.0"
    ) -> ClassificacaoJevItem:
        """Classifica um único span documental usando uma pergunta específica."""
        resp = self.classificar_spans(span.id_bula, [span], [pergunta])
        if resp.classificacoes:
            return resp.classificacoes[0]
        raise JevAdapterException("Resposta Jev sem classificação.")

    def namespace_cache(self, perguntas: List[PerguntaJev]) -> str:
        """Invalida caches antigos e separa modo, endpoint, política e pergunta integral."""
        politica = {"protocolo": 6, "endpoint": self.config.base_url,
                    "modelo": self.config.model_version,
                    "limiares": [self.config.threshold_relevante, self.config.threshold_incerto],
                    "perguntas": [p.model_dump() for p in perguntas]}
        digest = hashlib.sha256(json.dumps(politica, sort_keys=True).encode()).hexdigest()
        return f"jev-v4:{'dummy' if self.modo_dummy else 'api'}:{digest}"

    def _executar_dummy(
        self,
        id_bula: str,
        spans: List[SpanDocumental],
        perguntas: List[PerguntaJev]
    ) -> ClassificacaoJevResponse:
        """Classificação determinística local sem chamada de rede para testes e CI."""
        classificacoes: List[ClassificacaoJevItem] = []
        tokens_total = 0

        padrao_interacao = re.compile(
            r"(intera[cç][aãoõ]+(\s+medicamentosas?)?|uso\s+concomitante|administra[cç][aãoõ]+\s+concomitante|n[aã]o\s+deve\s+ser\s+(usado|administrado)|inibidores?\s+d[aoe]|indutores?|potencializa|diminui\s+a\s+efic[aá]cia|aumenta\s+o\s+risco)",
            re.IGNORECASE
        )
        padrao_advertencia = re.compile(
            r"(advert[eê]ncias?|precau[cç][oõ]es?|rea[cç][oõ]es\s+adversas?|contraindica[cç][aãoõ]+|quando\s+n[aã]o\s+devo\s+usar|o\s+que\s+devo\s+saber)",
            re.IGNORECASE
        )
        padrao_secao_irrelevante = re.compile(
            r"(dizeres\s+legais|como\s+devo\s+guardar|como\s+armazenar|onde,\s+como|identifica[cç][aãoõ]+|posologia\s+e\s+modo|superdose|resultados\s+de\s+efic[aá]cia|caracter[ií]sticas\s+farmacol[oó]gicas)",
            re.IGNORECASE
        )
        padrao_continuidade = re.compile(
            r"(estes\s+f[aá]rmacos|nestes\s+casos|item\s+anterior|descritos?\s+acima|conforme\s+citado|mencionados?\s+anteriormente|esses\s+medicamentos)",
            re.IGNORECASE
        )

        somente_fronteira = all(
            "continuidade" in p.pergunta_id.lower() or "fronteira" in p.tipo_pergunta.lower()
            for p in perguntas
        )

        for span in spans:
            tokens_bloco = max(1, len(span.texto) // 4)
            tokens_total += tokens_bloco

            texto_analise = f"{span.titulo_secao or ''} {span.texto}"

            if somente_fronteira:
                if padrao_continuidade.search(span.texto):
                    prob = 0.92
                    decisao = DecisaoJevClasse.RELEVANTE
                    motivo = "Referência anafórica ou dependência de fronteira detectada no trecho."
                else:
                    prob = 0.12
                    decisao = DecisaoJevClasse.IRRELEVANTE
                    motivo = "Trecho sintaticamente autônomo sem marcador de continuidade externa."
            elif padrao_interacao.search(texto_analise):
                prob = 0.96
                decisao = DecisaoJevClasse.RELEVANTE
                motivo = "Menção explícita a termos de interação ou uso concomitante detectada."
            elif padrao_secao_irrelevante.search(span.titulo_secao or "") and not padrao_interacao.search(span.texto):
                prob = 0.05
                decisao = DecisaoJevClasse.IRRELEVANTE
                motivo = "Seção administrativa, posológica ou de conservação sem interações."
            elif padrao_advertencia.search(span.texto):
                prob = 0.58
                decisao = DecisaoJevClasse.INCERTO
                motivo = "Advertências ou precauções com potencial menção indireta de interação."
            elif "intera" in (span.titulo_secao or "").lower():
                prob = 0.65
                decisao = DecisaoJevClasse.INCERTO
                motivo = "Trecho sob seção de interações retido para triagem detalhada."
            else:
                prob = 0.08
                decisao = DecisaoJevClasse.IRRELEVANTE
                motivo = "Conteúdo genérico ou posologia sem termos de interação."

            classificacoes.append(
                ClassificacaoJevItem(
                    span_id=span.span_id,
                    decisao=decisao,
                    probabilidade=prob,
                    motivo=motivo,
                    tokens_consumidos=tokens_bloco, modo_execucao="dummy"
                )
            )

        return ClassificacaoJevResponse(
            id_bula=id_bula,
            classificacoes=classificacoes,
            versao_jev=f"{self.config.model_version}-dummy",
            total_tokens=tokens_total
        )

    def _executar_api_real(
        self,
        id_bula: str,
        spans: List[SpanDocumental],
        perguntas: List[PerguntaJev]
    ) -> ClassificacaoJevResponse:
        """Executa a chamada HTTP real com headers Bearer, retries e timeout."""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }

        classificacoes: List[ClassificacaoJevItem] = []
        tokens_total = 0
        modelo_efetivo = self.config.model_version

        # Montagem do payload conforme protocolo nativo TypeSafe System One (POST /v1/systemone)
        for span in spans:
            questions_dict: Dict[str, Any] = {}
            for p in perguntas:
                if "continuidade" in p.pergunta_id.lower() or "fronteira" in p.tipo_pergunta.lower():
                    questions_dict[p.pergunta_id] = {
                        "type": "choice",
                        "criteria": {
                            "RELEVANTE": f"{p.texto_pergunta} O trecho depende de contexto adjacente (ex: referencia anaforica, lista truncada).",
                            "INCERTO": "O trecho possui possivel dependencia parcial do bloco anterior ou seguinte.",
                            "IRRELEVANTE": "O trecho e autonomo e nao exige expansao de fronteira."
                        }
                    }
                else:
                    questions_dict[p.pergunta_id] = {
                        "type": "choice",
                        "criteria": {
                            "RELEVANTE": f"{p.texto_pergunta} O conteudo afirma ou nega uma interacao, ausencia de registros de interacao, efeito ATRIBUIDO ao uso concomitante ou recomendacao explicita sobre associacao. Preserve negacoes e efeitos condicionais. A simples mencao de outros medicamentos nao basta: o texto deve relacionar a associacao ao efeito ou recomendacao.",
                            "INCERTO": "Advertencia com referencia a interacoes que sugere possivel associacao, mas o trecho truncado nao identifica a associacao ou seu contexto. Por exemplo, aviso de prolongamento QT sem identificar interagente. Nao usar para informacoes gerais isoladas de gravidez ou lactacao.",
                            "IRRELEVANTE": "Identificacao, armazenamento, historico de alteracoes, indicacoes, gravidez/lactacao ou reacoes adversas de um medicamento isolado. Estudo de eficacia, mortalidade ou comparacao de tratamentos nao e interacao apenas por listar medicamentos de terapia padrao concomitante. Titulos e remissoes como 'vide Interacoes Medicamentosas' nao tornam relevante o restante de um trecho sem relacao de associacao. Mencionar efeitos adversos de outros medicamentos como causa de uma doenca tratada nao estabelece interacao com o medicamento da bula."
                        }
                    }

            payload = {
                "model": self.config.model_version,
                "state": span.texto,
                "questions": questions_dict
            }

            tentativas = 0
            ultimo_erro = None

            while tentativas < self.config.max_retries:
                from src.agente.execucao_moderna import conferir_prazo, PRAZO_EXECUCAO
                conferir_prazo()
                prazo = PRAZO_EXECUCAO.get()
                timeout = min(self.config.timeout_segundos, max(.01, prazo-time.monotonic())) if prazo else self.config.timeout_segundos
                tentativas += 1
                evento = {"id_local": uuid.uuid4().hex, "tentativa": tentativas,
                          "inicio_utc": datetime.now(timezone.utc).isoformat(),
                          "sha256_state": hashlib.sha256(span.texto.encode()).hexdigest(),
                          "http_status": None, "erro": None}
                try:
                    with (nullcontext(self.cliente_http) if self.cliente_http is not None else httpx.Client(timeout=timeout)) as client:
                        resp = client.post(self.config.base_url, headers=headers, json=payload)
                        evento["http_status"] = resp.status_code

                        if resp.status_code == 401:
                            raise JevAuthenticationError("Credenciais inválidas na API Jev (HTTP 401).")
                        elif resp.status_code == 429:
                            raise JevRateLimitError("Limite de requisições excedido no Jev (HTTP 429).")

                        resp.raise_for_status()
                        dados = resp.json()
                        modelo_efetivo = dados["model"]
                        if modelo_efetivo != self.config.model_version:
                            raise ValueError("Modelo retornado diferente do solicitado")
                        pergunta_id = perguntas[0].pergunta_id
                        ans = dados["answers"][pergunta_id]
                        classe = DecisaoJevClasse(ans["choice"])
                        prob = float(ans["probabilities"]["RELEVANTE"])
                        usage = dados["usage"]
                        entrada, saida = usage["input_tokens"], usage["output_tokens"]
                        if any(type(v) is not int or v < 0 for v in (entrada, saida)):
                            raise ValueError("Uso nativo inválido")
                        tokens_gastos = entrada + saida
                        recibo = {
                            "id_local": uuid.uuid4().hex,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "endpoint": self.config.base_url, "http_status": resp.status_code,
                            "modelo": modelo_efetivo, "tentativas": tentativas,
                            "request_id": resp.headers.get("x-request-id"),
                            "cf_ray": resp.headers.get("cf-ray"),
                            "data_servidor": resp.headers.get("date"),
                            "sha256_payload": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                            "sha256_resposta": hashlib.sha256(resp.content).hexdigest(),
                            "resposta_nativa": {k: dados[k] for k in ("model", "answers", "usage")},
                            "input_tokens": entrada, "output_tokens": saida,
                            "origem_usage": "resposta_nativa", "conciliado_faturamento": False,
                        }
                        tokens_total += tokens_gastos
                        classificacoes.append(ClassificacaoJevItem(
                            span_id=span.span_id, decisao=classe, probabilidade=prob,
                            motivo=f"Classificação real TypeSafe System One ({modelo_efetivo})",
                            tokens_consumidos=tokens_gastos, modo_execucao="api", recibo=recibo))
                        self.recibos_remotos.append(recibo)
                        ultimo_erro = None
                        break

                except (httpx.TimeoutException, httpx.NetworkError) as e:
                    evento["erro"] = type(e).__name__
                    ultimo_erro = e

                    if tentativas < self.config.max_retries:
                        atraso = 0.5 * (2 ** tentativas)
                        if prazo:
                            atraso = min(atraso, max(0, prazo-time.monotonic()))
                        time.sleep(atraso)
                except Exception as e:
                    evento["erro"] = type(e).__name__
                    if isinstance(e, JevAdapterException):
                        raise
                    raise JevAdapterException(f"Resposta Jev inválida ou falha HTTP ({type(e).__name__}).") from e
                finally:
                    evento["fim_utc"] = datetime.now(timezone.utc).isoformat()
                    self.eventos_http.append(evento)

            if tentativas >= self.config.max_retries and ultimo_erro:
                raise JevAdapterException(f"Timeout ou falha de rede após {self.config.max_retries} tentativas.")

        return ClassificacaoJevResponse(
            id_bula=id_bula,
            classificacoes=classificacoes,
            versao_jev=modelo_efetivo,
            total_tokens=tokens_total
        )


def classificar_trechos_interacao(
    id_bula: str,
    spans: List[SpanDocumental],
    perguntas: Optional[List[PerguntaJev]] = None,
    modo_dummy: Optional[bool] = None
) -> ClassificacaoJevResponse:
    """
    Função canônica da ferramenta externa Jev (TypeSafe System One) conforme contrato da Etapa 00/01.
    Permite invocação direta pelo serviço de preparo (Pipeline 2A) e como tool via function calling.
    """
    adapter = JevAdapter(modo_dummy=modo_dummy)
    return adapter.classificar_spans(id_bula=id_bula, spans=spans, perguntas=perguntas)
