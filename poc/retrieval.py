"""One entry point for fetching supporting context, whichever source the user picked."""
import arxiv_search
import wiki
from wiki import WikiError

SOURCES = {"wikipedia": wiki.retrieve, "arxiv": arxiv_search.retrieve}


def retrieve(question: str, source: str = "wikipedia", semantic: bool = False) -> dict:
    """Returns {"passage", "sources": [{"title", "url"}]}; raises WikiError with a user-facing message."""
    if source not in SOURCES:
        raise WikiError(f"Unknown context source: {source}")
    return SOURCES[source](question, semantic=semantic)
