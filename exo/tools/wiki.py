import datetime
import pywikibot
from typing import List, Optional, Any, Dict
from pydantic import BaseModel


def _ensure_naive_datetime(dt: datetime.datetime) -> datetime.datetime:
    """
    Ensure a datetime is timezone-naive. If it's timezone-aware, convert it to UTC and remove timezone info.
    This is needed because pywikibot timestamps are timezone-naive, but input datetimes might be timezone-aware.

    Args:
        dt: Input datetime (may be timezone-aware or naive)

    Returns:
        Timezone-naive datetime
    """
    if dt.tzinfo is not None:
        # Convert to UTC and make it naive
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def get_latest_revision_on_or_before(
    page_title: str, 
    target_datetime: datetime.datetime
) -> Optional[Dict[str, Any]]:
    """
    Fetches the single most recent revision of a page on or before a given datetime.

    This function simplifies fetching a page's state at a specific point in time
    by correctly handling pywikibot's `page.revisions()` parameters.

    Args:
        page_title: The title of the Wikipedia page.
        target_datetime: The specific datetime on or before which to find
                         the latest revision.

    Returns:
        A pywikibot.page.Revision object if a revision is found, otherwise None.
        The caller should always check the timestamp of the returned revision.
    """
    from pywikibot import Page
    from pywikibot.page import Revision

    # Ensure target_datetime is timezone-naive for comparison with pywikibot timestamps
    target_datetime = _ensure_naive_datetime(target_datetime)

    # For page.revisions with reverse=False (default, newest to oldest):
    # - `starttime` parameter sets the LATER/UPPER bound of the client-side filter.
    # - `endtime` parameter (if not None) sets the EARLIER/LOWER bound.
    # To get rev.timestamp <= target_datetime:
    # - Filter should be: Timestamp.min <= rev.timestamp <= target_datetime
    # - So, set `starttime` param to `target_datetime`.
    # - Set `endtime` param to `None` (so internal earlier bound t0 becomes Timestamp.min).
    # - Use `total=1` to get the first one encountered (newest in the filtered range).
    page = Page(pywikibot.Site("en", "wikipedia"), page_title)
    revisions_list: List[Revision] = list(
        page.revisions(
            starttime=target_datetime,
            total=1,
            # reverse=False is default
            # endtime=None is default
        )
    )

    if revisions_list:
        # The list() call materializes the generator.
        # The internal client-side filter `t0 <= rev.timestamp <= t1`
        # (where t0=Timestamp.min, t1=target_datetime) will have been applied.
        # However, the initial API call to site.loadrevisions might still fetch
        # revisions outside this if `total=1` interacts strangely at the API level
        # before client-side filtering. So, an explicit check is still wise.
        rev = revisions_list[0]
        if rev.timestamp <= target_datetime:
            return dict(rev)
        else:
            # This case means the newest revision overall is newer than target_datetime,
            # and the client-side filter should have caught this if page.revisions
            # did its job perfectly after site.loadrevisions.
            # However, to be absolutely safe or if no revisions strictly met criteria:
            # One might try a second pass with reverse=True if this happens often
            # and one suspects the API interaction with total=1 and starttime only.
            # For now, we trust the client-side filter of page.revisions.
            # If rev.timestamp > target_datetime here, it means NO revision was found
            # strictly <= target_datetime by the primary mechanism.
            # pywikibot's page.revisions when starttime is provided, and total=1,
            # should return the newest revision whose timestamp is <= starttime.
            # If it returns one with rev.timestamp > target_datetime,
            # it implies no revisions met the criteria.
            return None # No revision found on or before the target_datetime
    return None

get_latest_revision_on_or_before.short_description = "Fetches the single most recent revision of a page on or before a given datetime."


class RevisionQueryResult(BaseModel):
    """
    Result of a revision query with metadata about truncation.
    
    Attributes:
        revisions: List of revision dictionaries (sorted newest to oldest).
        total_count: Total number of revisions in the queried date range.
        returned_count: Number of revisions actually returned (may be less than total_count).
        truncated: True if results were limited by max_revisions.
        first_revision_date: Timestamp of the newest revision in returned results (None if empty).
        last_revision_date: Timestamp of the oldest revision in returned results (None if empty).
    """
    revisions: List[Dict[str, Any]]
    total_count: int
    returned_count: int
    truncated: bool
    first_revision_date: Optional[datetime.datetime]
    last_revision_date: Optional[datetime.datetime]


def get_revisions_in_chronological_range(
    page_title: str,
    chronological_start_datetime: datetime.datetime,
    chronological_end_datetime: datetime.datetime,
    max_revisions: int = 100
) -> RevisionQueryResult:
    """
    Fetches revisions of a page within an inclusive chronological date range.

    Args:
        page_title: The title of the Wikipedia page.
        chronological_start_datetime: The earlier datetime of the range (inclusive).
        chronological_end_datetime: The later datetime of the range (inclusive).
        max_revisions: Maximum number of revisions to return (default: 100, max: 500).
            Results are returned newest to oldest, so this limits to the N most recent.

    Returns:
        RevisionQueryResult containing:
            - revisions: List of revision dicts (sorted newest to oldest)
            - total_count: Total revisions in the date range
            - returned_count: Number of revisions returned
            - truncated: Whether results were limited
            - first_revision_date: Newest revision timestamp in results (or None)
            - last_revision_date: Oldest revision timestamp in results (or None)
        
    Raises:
        ValueError: If max_revisions is not positive or exceeds 500.
    """
    from pywikibot import Page
    from pywikibot.page import Revision

    # Validate max_revisions
    if max_revisions < 1:
        raise ValueError("max_revisions must be at least 1.")
    if max_revisions > 500:
        raise ValueError("max_revisions cannot exceed 500.")

    # Ensure both datetimes are timezone-naive for comparison with pywikibot timestamps
    chronological_start_datetime = _ensure_naive_datetime(chronological_start_datetime)
    chronological_end_datetime = _ensure_naive_datetime(chronological_end_datetime)

    if chronological_start_datetime > chronological_end_datetime:
        raise ValueError(
            "chronological_start_datetime cannot be after chronological_end_datetime."
        )

    # For page.revisions with reverse=False (default, newest to oldest):
    # - `starttime` parameter sets the LATER/UPPER bound of the client-side filter.
    # - `endtime` parameter sets the EARLIER/LOWER bound of the client-side filter.
    # To get revisions within [chronological_start_datetime, chronological_end_datetime]:
    # - Filter should be: chronological_start_datetime <= rev.timestamp <= chronological_end_datetime
    # - Set `starttime` param to `chronological_end_datetime` (the LATER date).
    # - Set `endtime` param to `chronological_start_datetime` (the EARLIER date).

    page = Page(pywikibot.Site("en", "wikipedia"), page_title)

    revisions_list: List[Revision] = list(
        page.revisions(
            starttime=chronological_end_datetime,
            endtime=chronological_start_datetime,
            # reverse=False is default
        )
    )
    # The internal client-side filter in page.revisions() ensures that
    # all returned revisions in revisions_list will satisfy:
    # chronological_start_datetime <= rev.timestamp <= chronological_end_datetime.
    # The list is sorted newest to oldest by default.
    
    # Calculate metadata
    total_count = len(revisions_list)
    
    # Apply the max_revisions limit (returns N most recent since list is newest-first)
    limited_revisions = revisions_list[:max_revisions]
    returned_count = len(limited_revisions)
    truncated = total_count > returned_count
    
    # Convert to dicts
    revisions_dicts = [dict(rev) for rev in limited_revisions]
    
    # Extract date range from returned results
    first_revision_date = limited_revisions[0].timestamp if limited_revisions else None
    last_revision_date = limited_revisions[-1].timestamp if limited_revisions else None
    
    return RevisionQueryResult(
        revisions=revisions_dicts,
        total_count=total_count,
        returned_count=returned_count,
        truncated=truncated,
        first_revision_date=first_revision_date,
        last_revision_date=last_revision_date
    )


get_revisions_in_chronological_range.short_description = "Get all revisions in a chronological range."


def wikipedia_search(query: str, total: int = 10) -> List[str]:
    """
    Search Wikipedia and return a list of page titles.

    Args:
        query: The search query string.
        total: Maximum number of results to return. Default 10.

    Returns:
        List[str]: List of Wikipedia page titles matching the query.
    """
    site = pywikibot.Site("en", "wikipedia")
    # pywikibot.Site.search yields dict-like items with 'title'
    results = []
    search_results: List[pywikibot.Page] = site.search(query, total=total)
    for item in search_results:
        try:
            title = item.title()
            if title:
                results.append(title)
        except Exception:
            continue
    return results

wikipedia_search.short_description = "Search Wikipedia and return page titles."


def _get_wikipedia_site() -> pywikibot._BaseSite:
    """
    Get a Wikipedia site object.
    """
    return pywikibot.Site('en', 'wikipedia')


def _get_wikipedia_page(title: str, revision_id: Optional[int] = None) -> pywikibot.Page:
    """
    Get a Wikipedia page object.
    """
    site = _get_wikipedia_site()
    page = pywikibot.Page(site, title)
    if revision_id:
        page.get_revision(oldid=revision_id, content=True)
    else:
        page.get()  # Load the page content
    return page


def get_wikipedia_page_content(title: str, revision_id: Optional[int] = None) -> str:
    """
    Get the full text content of a Wikipedia page.
    
    Args:
        title: The exact title of the Wikipedia page
        revision_id: The ID of the revision to get the content of
        
    Returns:
        The full text content of the page
    """
    page = _get_wikipedia_page(title=title, revision_id=revision_id)
    return page.text


def list_wikipedia_sections(title: str, revision_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    List all sections in a Wikipedia page with metadata.
    
    Args:
        title: The exact title of the Wikipedia page
        revision_id: The ID of the revision to get the content of
        
    Returns:
        List of section dictionaries with index, title, level, and content length
    """
    from pywikibot import textlib
    
    content = get_wikipedia_page_content(title=title, revision_id=revision_id)
    site = _get_wikipedia_site()
            
    header, sections, footer = textlib.extract_sections(content, site)
        
    section_list = []
    for index, section in enumerate(sections):
        section_list.append({
            "index": index,
            "title": section.title,
            "level": section.level,
            "content_chars": len(section.content)
        })
    
    return section_list


def get_wikipedia_section(title: str, section_index: int, revision_id: Optional[int] = None) -> dict:
    """
    Get the content of a specific section by index.
    
    Args:
        title: The exact title of the Wikipedia page
        section_index: The index of the section to retrieve
        revision_id: The ID of the revision to get the content of
        
    Returns:
        The content of the specified section
    """
    from pywikibot import textlib
    
    content = get_wikipedia_page_content(title=title, revision_id=revision_id)
    site = _get_wikipedia_site()
        
    header, sections, footer = textlib.extract_sections(content, site)
    
    if section_index < 0 or section_index >= len(sections):
        raise Exception(f"Section index {section_index} out of range. Page has {len(sections)} sections.")
        
    selected_section: textlib.Section = sections[section_index]
    return {
        "title": selected_section.title,
        "content": selected_section.content
    }


# Add short descriptions for tool documentation
get_wikipedia_page_content.short_description = "Get full text content of a Wikipedia page"
list_wikipedia_sections.short_description = "List all sections in a Wikipedia page with metadata"
get_wikipedia_section.short_description = "Get content of a specific Wikipedia section by index"