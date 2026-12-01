
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()


def get_llm(provider, model_name, temperature=0.7):

    if provider == "Groq":

        llm = ChatGroq(
            model=model_name,
            temperature=temperature
        )

    elif provider == "Ollama":

        llm = ChatOllama(
            model=model_name,
            temperature=temperature
        )

    else:
        raise ValueError("Invalid provider")

    return llm
