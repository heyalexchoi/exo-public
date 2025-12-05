"""Utilities for cookie format conversion between Chrome extension and CDP formats."""

import logging
from typing import List
from cdp_use.cdp.network import CookieParam, CookieSameSite

logger = logging.getLogger(__name__)


def convert_chrome_cookies_to_cdp(chrome_cookies: list[dict]) -> list[CookieParam]:
    """Convert Chrome extension cookie format to CDP CookieParam format.
    
    Chrome extension format has: domain, name, value, path, secure, httpOnly, 
    sameSite, expirationDate, etc.
    
    CDP CookieParam requires: name, value
    CDP CookieParam optional: domain, path, secure, httpOnly, sameSite, expires, etc.
    
    Args:
        chrome_cookies: List of cookies in Chrome extension format
        
    Returns:
        List of cookies in CDP CookieParam format for Storage.setCookies
    """
    cdp_cookies: list[CookieParam] = []
    
    for cookie in chrome_cookies:
        # Map sameSite values (CDP uses capitalized: Strict, Lax, None)
        same_site_raw = cookie.get('sameSite', 'lax')
        same_site: CookieSameSite
        if same_site_raw == 'strict':
            same_site = 'Strict'
        elif same_site_raw == 'no_restriction':
            same_site = 'None'
        else:
            same_site = 'Lax'  # Default to Lax for unspecified/lax
        
        # Build CookieParam with required and optional fields
        converted: CookieParam = {
            'name': cookie['name'],
            'value': cookie['value'],
            'domain': cookie.get('domain', ''),
            'path': cookie.get('path', '/'),
            'secure': cookie.get('secure', False),
            'httpOnly': cookie.get('httpOnly', False),
            'sameSite': same_site,
        }
        
        # Add expiration if present (CDP uses expires as unix timestamp)
        if 'expirationDate' in cookie:
            converted['expires'] = cookie['expirationDate']
        
        cdp_cookies.append(converted)
    
    return cdp_cookies

