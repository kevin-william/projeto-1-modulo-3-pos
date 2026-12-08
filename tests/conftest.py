"""A suíte automatizada nunca aciona provedores por causa de um .env pessoal."""
import os

os.environ["MODEL_ADAPTER_TYPE"] = "dummy"
os.environ["JEV_ADAPTER_TYPE"] = "dummy"
os.environ["NLI_BACKEND"] = "dummy"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
