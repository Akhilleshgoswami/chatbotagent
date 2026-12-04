from langchain_openai import ChatOpenAI
from config.config import settings

llm = ChatOpenAI(api_key=settings.OPENAI_API_KEY, model=settings.OPENAI_MODEL)

def get_llm():
    return llm

