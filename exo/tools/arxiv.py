import arxiv
from typing import List, Dict, Any, Optional

def arxiv_search(query: Optional[str] = None,
                 max_results: int = 10,
                 sort_by: str = "relevance",
                 sort_order: str = "descending",
                 id_list: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Search arXiv and return structured results without downloading PDFs.

    Args:
        query: A query string supporting arXiv field syntax (e.g., 'ti:transformer AND au:Vaswani').
        max_results: Maximum number of results (ignored if id_list is provided).
        sort_by: 'relevance' or 'submittedDate'.
        sort_order: 'descending' or 'ascending'.
        id_list: Optional list of arXiv IDs to fetch directly.

    Returns:
        List of dicts with keys: title, pdf_url, authors (List[str]), summary, published, updated,
        entry_id, primary_category, categories (List[str]).
    """
    # Map inputs to arxiv enums
    sort_map = {
        "relevance": arxiv.SortCriterion.Relevance,
        "submittedDate": arxiv.SortCriterion.SubmittedDate,
    }
    order_map = {
        "descending": arxiv.SortOrder.Descending,
        "ascending": arxiv.SortOrder.Ascending,
    }
    sort_crit = sort_map.get(sort_by, arxiv.SortCriterion.Relevance)
    sort_ord = order_map.get(sort_order, arxiv.SortOrder.Descending)

    if id_list:
        search = arxiv.Search(id_list=id_list)
    else:
        search = arxiv.Search(query=query or "", max_results=max_results, sort_by=sort_crit, sort_order=sort_ord)

    client = arxiv.Client()
    results = []
    for r in client.results(search):
        r.published
        try:
            result = {
                "title": r.title,
                "pdf_url": r.pdf_url,
                "authors": [a.name for a in r.authors],
                "summary": r.summary,
                "published": r.published.isoformat() if r.published else None,
                "updated": r.updated.isoformat() if r.updated else None,
                "entry_id": r.entry_id,
                "primary_category": r.primary_category,
                "categories": r.categories,
                "short_id": r.get_short_id(),
            }
            results.append(result)
        except Exception:
            # Skip malformed entries
            continue
    return results

arxiv_search.short_description = "Search arXiv and return structured results with pdf_url."
