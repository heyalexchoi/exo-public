"""Utility functions and constants for web requests."""

from typing import Dict
from bs4 import BeautifulSoup, Tag, Comment

# Common headers to mimic a standard Chrome browser on macOS
# Does not include 'Accept' which should be specified per request type
DEFAULT_BROWSER_HEADERS: Dict[str, str] = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1', # Common for navigation/initial requests
    'Sec-Fetch-Dest': 'document', # Default, might be overridden for specific resource types
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-Site': 'none', # Or 'cross-site' if appropriate
    'Sec-Fetch-User': '?1',
}


def clean_html_for_llm(html: str) -> str:
    """
    Perform conservative HTML cleanup for LLM processing.
    
    Removes problematic elements (scripts, styles, etc.) while preserving 
    semantic content structure for downstream processing with markdownify 
    or direct LLM consumption. Designed as a minimal preprocessing step 
    before more aggressive tools like trafilatura.
    
    Args:
        html: Raw HTML string to clean
        
    Returns:
        Cleaned HTML string with preserved structure
    """
    soup = BeautifulSoup(html, 'html.parser')
    
    # First remove universally unwanted elements
    for element in soup(["script", "style", "iframe", "noscript", "svg"]):
        element.extract()
    
    # Remove HTML comments which add noise but no value
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    
    # Define whitelist for head elements
    head_whitelist = {
        'title': {},  # Keep all title tags
        'base': {},   # Base URL for relative links
        'meta': {     # Keep specific meta tags
            'name': ['description', 'keywords', 'author', 'viewport', 'date'],
            'property': ['og:title', 'og:description', 'og:url', 'og:type', 'og:image', 
                         'article:published_time', 'article:modified_time', 'article:author']
        },
        'link': {     # Keep specific link tags
            'rel': ['canonical', 'alternate', 'icon', 'shortcut icon', 'prev', 'next']
        }
    }
    
    # Clean head based on whitelist
    if soup.head:
        to_remove = []
        for element in soup.head.children:
            if not isinstance(element, Tag):
                continue
            if element.name and element.name not in head_whitelist:
                to_remove.append(element)
            elif element.name == 'meta':
                # Check if this meta tag should be kept based on its attributes
                keep = False
                for attr, values in head_whitelist['meta'].items():
                    if attr in element.attrs and element[attr] in values:
                        keep = True
                        break
                if not keep:
                    to_remove.append(element)
            elif element.name == 'link':
                # Check if this link tag should be kept
                keep = False
                for attr, values in head_whitelist['link'].items():
                    if attr in element.attrs and element[attr] in values:
                        keep = True
                        break
                if not keep:
                    to_remove.append(element)
        
        for element in to_remove:
            element.extract()
    
    # Return clean HTML
    return str(soup)