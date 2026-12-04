from tavily import TavilyClient
from langchain_core.tools import tool
from config.config import load_settings
from services.trace import trace_tool

_client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        settings = load_settings()
        _client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    return _client


@tool
def tavily_search_tool(query: str) -> str:
    """
    Search the web for recent news or current events.
    Use only for news / current-events questions — not for coding or technical tasks.
    """
    trace_tool(name="tavily_search_tool", args={"query": query})
    results = _get_client().search(query)
    return str(results)


def get_tavily_search():
    return [tavily_search_tool]
