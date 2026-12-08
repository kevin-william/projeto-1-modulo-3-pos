"""Eventos de acompanhamento locais à consulta, sem estado compartilhado entre usuários."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class ProgressoConsulta:
    etapa: str
    detalhe: str
    concluidos: int = 0
    total: int = 1
    estado: str = "em_andamento"


ObservadorProgresso = Callable[[ProgressoConsulta], None]
_observador_subetapas: ContextVar[Optional[Callable[[str], None]]] = ContextVar(
    "observador_subetapas_consulta", default=None
)


@contextmanager
def acompanhar_subetapas(observador):
    token = _observador_subetapas.set(observador)
    try:
        yield
    finally:
        _observador_subetapas.reset(token)


def informar_subetapa(detalhe: str):
    observador = _observador_subetapas.get()
    if observador is not None:
        observador(detalhe)
