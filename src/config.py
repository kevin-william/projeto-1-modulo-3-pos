"""Diretórios configuráveis e resolução central de configuração sem dummy implícito."""
import os
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from dotenv import load_dotenv

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if os.getenv("IGNORAR_DOTENV") != "1":
    load_dotenv(RAIZ_PROJETO / ".env", override=False)

MODO_GERADOR_PADRAO = "minimax"
MODOS_GERADOR_VALIDOS = {"minimax", "local", "dummy"}

MODO_JEV_PADRAO = "api"
MODOS_JEV_VALIDOS = {"api", "dummy"}

MODO_NLI_PADRAO = "transformers"
MODOS_NLI_VALIDOS = {"transformers", "dummy"}


def diretorio_configurado(nome: str, padrao: Path) -> Path:
    caminho = Path(os.getenv(nome) or padrao).expanduser()
    return (caminho if caminho.is_absolute() else RAIZ_PROJETO / caminho).resolve()


TXT_BULAS_DIR = diretorio_configurado("TXT_BULAS_DIR", RAIZ_PROJETO / "data/txt_processado")
FAISS_LEGADO_DIR = diretorio_configurado("FAISS_LEGADO_DIR", RAIZ_PROJETO / "data/faiss_legado")
INDICE_DERIVADO_DIR = diretorio_configurado(
    "INDICE_DERIVADO_DIR", RAIZ_PROJETO / "data/indices_derivados/piloto_jev_v1"
)


@dataclass(frozen=True)
class ConfiguracaoExecucao:
    """Configuração compartilhada, validada e sanitizada da execução."""
    modo_gerador: str
    modo_jev: str
    modo_nli: str
    origem_gerador: str  # 'argumento', 'ambiente', 'padrao'
    origem_jev: str
    origem_nli: str
    opencode_go_model: Optional[str]
    opencode_go_base_url: Optional[str]
    opencode_go_protocol: Optional[str]
    jev_model_version: Optional[str]
    jev_base_url: Optional[str]
    jev_threshold_relevante: float
    jev_threshold_incerto: float
    nli_model: Optional[str]
    nli_revision: Optional[str]
    nli_threshold: float

    def sanitizada(self) -> Dict[str, Any]:
        """Representação pública segura sem dados sensíveis ou credenciais."""
        return asdict(self)


def obter_modo_llm(llm: Any) -> Optional[str]:
    """Identifica o modo efetivo de um adaptador LLM fornecido."""
    if llm is None:
        return None
    if hasattr(llm, "tipo_adaptador") and getattr(llm, "tipo_adaptador"):
        return str(getattr(llm, "tipo_adaptador")).strip().lower()
    if hasattr(llm, "modo_dummy"):
        return "dummy" if getattr(llm, "modo_dummy") else "minimax"
    nome_classe = llm.__class__.__name__.lower()
    if "dummy" in nome_classe:
        return "dummy"
    return None


def obter_modo_jev(jev: Any) -> Optional[str]:
    """Identifica o modo efetivo de um adaptador Jev fornecido."""
    if jev is None:
        return None
    if hasattr(jev, "tipo_adaptador") and getattr(jev, "tipo_adaptador"):
        return str(getattr(jev, "tipo_adaptador")).strip().lower()
    if hasattr(jev, "modo_dummy"):
        return "dummy" if getattr(jev, "modo_dummy") else "api"
    nome_classe = jev.__class__.__name__.lower()
    if "dummy" in nome_classe:
        return "dummy"
    return None


def obter_modo_nli(nli: Any) -> Optional[str]:
    """Identifica o backend efetivo de um verificador NLI fornecido."""
    if nli is None:
        return None
    if hasattr(nli, "backend") and getattr(nli, "backend"):
        return str(getattr(nli, "backend")).strip().lower()
    if hasattr(nli, "tipo_adaptador") and getattr(nli, "tipo_adaptador"):
        return str(getattr(nli, "tipo_adaptador")).strip().lower()
    if hasattr(nli, "modo_dummy"):
        return "dummy" if getattr(nli, "modo_dummy") else "transformers"
    nome_classe = nli.__class__.__name__.lower()
    if "dummy" in nome_classe:
        return "dummy"
    return None


def _resolver_campo(
    valor_arg: Optional[str],
    nome_env: str,
    padrao_real: str,
    validos: set,
    ambiente: Mapping[str, str],
    rotulo: str
) -> tuple[str, str]:
    if valor_arg is not None:
        if not isinstance(valor_arg, str) or not valor_arg.strip():
            raise ValueError(f"Argumento explícito para {rotulo} não pode ser vazio.")
        normalizado = valor_arg.strip().lower()
        if normalizado not in validos:
            raise ValueError(
                f"Valor inválido para {rotulo}: '{valor_arg}'. Opções suportadas: {sorted(validos)}."
            )
        return normalizado, "argumento"

    valor_env = ambiente.get(nome_env)
    if valor_env is None or not str(valor_env).strip():
        return padrao_real, "padrao"

    normalizado = str(valor_env).strip().lower()
    if normalizado not in validos:
        raise ValueError(
            f"Valor inválido para {nome_env} no ambiente: '{valor_env}'. Opções suportadas: {sorted(validos)}."
        )
    return normalizado, "ambiente"


def resolver_configuracao(
    gerador: Optional[str] = None,
    jev: Optional[str] = None,
    nli: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None
) -> ConfiguracaoExecucao:
    """
    Resolve a configuração compartilhada segundo a precedência:
    1. Argumento explícito no código.
    2. Variável de ambiente (incluindo .env carregado sem sobrescrever).
    3. Padrão real do componente (nunca dummy por omissão).
    """
    ambiente = env if env is not None else os.environ

    modo_gerador, origem_gerador = _resolver_campo(
        gerador, "MODEL_ADAPTER_TYPE", MODO_GERADOR_PADRAO, MODOS_GERADOR_VALIDOS, ambiente, "gerador LLM"
    )
    modo_jev, origem_jev = _resolver_campo(
        jev, "JEV_ADAPTER_TYPE", MODO_JEV_PADRAO, MODOS_JEV_VALIDOS, ambiente, "adaptador Jev"
    )
    modo_nli, origem_nli = _resolver_campo(
        nli, "NLI_BACKEND", MODO_NLI_PADRAO, MODOS_NLI_VALIDOS, ambiente, "backend NLI"
    )

    try:
        j_thresh_rel = float(ambiente.get("JEV_THRESHOLD_RELEVANTE") or 0.75)
    except (ValueError, TypeError):
        j_thresh_rel = 0.75

    try:
        j_thresh_inc = float(ambiente.get("JEV_THRESHOLD_INCERTO") or 0.40)
    except (ValueError, TypeError):
        j_thresh_inc = 0.40

    try:
        nli_thresh = float(ambiente.get("NLI_THRESHOLD") or 0.75)
    except (ValueError, TypeError):
        nli_thresh = 0.75

    return ConfiguracaoExecucao(
        modo_gerador=modo_gerador,
        modo_jev=modo_jev,
        modo_nli=modo_nli,
        origem_gerador=origem_gerador,
        origem_jev=origem_jev,
        origem_nli=origem_nli,
        opencode_go_model=ambiente.get("OPENCODE_GO_MODEL"),
        opencode_go_base_url=ambiente.get("OPENCODE_GO_BASE_URL"),
        opencode_go_protocol=ambiente.get("OPENCODE_GO_PROTOCOL"),
        jev_model_version=ambiente.get("JEV_MODEL_VERSION"),
        jev_base_url=ambiente.get("JEV_BASE_URL"),
        jev_threshold_relevante=j_thresh_rel,
        jev_threshold_incerto=j_thresh_inc,
        nli_model=ambiente.get("NLI_MODEL"),
        nli_revision=ambiente.get("NLI_REVISION"),
        nli_threshold=nli_thresh
    )


def versao_analise(
    gerador: Optional[str] = None,
    nli: Optional[str] = None,
    jev_modo: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None
) -> str:
    """
    Assinatura da análise considerando os componentes efetivos resolvidos.
    Configurações semanticamente iguais produzem a mesma assinatura funcional.
    """
    cfg = resolver_configuracao(gerador=gerador, jev=jev_modo, nli=nli, env=env)
    ambiente = env if env is not None else os.environ

    parametros = {nome: ambiente.get(nome) for nome in (
        "OPENCODE_GO_MODEL", "OPENCODE_GO_BASE_URL", "OPENCODE_GO_PROTOCOL",
        "JEV_MODEL_VERSION", "JEV_BASE_URL", "JEV_THRESHOLD_RELEVANTE", "JEV_THRESHOLD_INCERTO",
        "NLI_MODEL", "NLI_REVISION", "NLI_THRESHOLD"
    )}
    parametros["jev_modo"] = cfg.modo_jev
    digest = hashlib.sha256(json.dumps(parametros, sort_keys=True).encode()).hexdigest()[:20]
    return f"5.0.0:{cfg.modo_gerador}:{cfg.modo_nli}:{digest}"
