"""Constants used by the tools package."""

# shown to LLM
PUBLIC_AUTHORIZED_IMPORTS = [
    "pandas",
    "numpy",
    "requests",
    "biopython", # bio
    "beautifulsoup4",
    "zipfile",
    "os",
    "sympy",
    "json",
    "pubchempy",
    "pptx",
    "mammoth",
    "openpyxl", # excel

    "xml",
    "csv",
    
    "yfinance", # apparently this is newer, better, and more popular
    "sklearn",
    "scipy",
    "datetime",
    "fractions",
    "urllib",
    "io",
    "chess",
    
    "PyPDF2",
    "PIL",

    # "playwright",

    # "pydub", # audio
    # "wikipedia",
    # "pywikibot",
    # "arxiv",

    
    
    # "torch",
    # "yahoo_finance",
]

# List of imports that are authorized for use in code execution
# apparently smol agents python executor has inconsistent checking for imports vs at runtime
# XML processing failed: Forbidden access to module: xml.etree.ElementTree
# import xml.etree.ElementTree as ET
AUTHORIZED_IMPORTS = [
    *PUBLIC_AUTHORIZED_IMPORTS,
    "xml.etree.ElementTree",
    "pywikibot.textlib",
    'exo',
    'exo.tools',
    'exo.tools.base',
    '*', # this *should* fix all the import and access issues
] 

