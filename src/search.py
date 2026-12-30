from config import ConfigError, load_settings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector
from sqlalchemy.exc import DBAPIError

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def search_prompt():
    try:
        settings = load_settings(
            "OPENAI_API_KEY",
            "OPENAI_EMBEDDING_MODEL",
            "OPENAI_CHAT_MODEL",
            "DATABASE_URL",
            "PG_VECTOR_COLLECTION_NAME",
        )
        store = PGVector(
            embeddings=OpenAIEmbeddings(model=settings["OPENAI_EMBEDDING_MODEL"]),
            collection_name=settings["PG_VECTOR_COLLECTION_NAME"],
            connection=settings["DATABASE_URL"],
            # docker-compose creates the extension
            create_extension=False,
        )
    except ConfigError as error:
        print(f"Erro: {error}")
        return None
    except DBAPIError as error:
        print(f"Erro ao acessar o banco de dados: {error.orig}")
        return None

    def retrieve_context(question):
        results = store.similarity_search_with_score(question, k=10)
        return "\n\n".join(document.page_content for document, _ in results)

    return (
        {"contexto": retrieve_context, "pergunta": RunnablePassthrough()}
        | PromptTemplate.from_template(PROMPT_TEMPLATE)
        | ChatOpenAI(model=settings["OPENAI_CHAT_MODEL"])
        | StrOutputParser()
    )
