"""Module configuration for generalization guidelines in instruction optimization.

This module defines the types of agent components and their appropriate
generalization scopes for instruction updates.
"""

from typing import Literal
import logging

logger = logging.getLogger(__name__)

ModuleType = Literal["general", "browser_use", "wikipedia", "arxiv", "code"]


# Substring patterns for matching predictor names to module types
# Uses substring matching for robustness against structural changes in predictor naming
# Predictor names typically look like: "reflection_module.predict.module.predict.predict"
PREDICTOR_NAME_PATTERNS: list[tuple[str, ModuleType]] = [
    # General modules - must generalize across ALL domains
    ("reflection", "general"),
    ("domain_router", "general"),
    ("review_final_answer", "general"),
    ("format_final_answer", "general"),
    ("describe_image", "general"),
    ("describe_audio", "general"),
    ("describe_pdf", "general"),
    ("misc_action", "general"),  # Catch-all action module
    
    # Domain-specific action modules (order matters - more specific first)
    ("browser_use_action", "browser_use"),
    ("wikipedia_action", "wikipedia"),
    ("arxiv_action", "arxiv"),
    ("code_action", "code"),
]


# Module-specific generalization guidelines
MODULE_GENERALIZATION_GUIDELINES: dict[ModuleType, str] = {
    "general": """
# Generalization Requirements for General Modules (Reflection, Domain Router, Final Answer Reviewer/Formatter, Describe modules):

**Target Scope**: ALL domains and ALL task types

**Key Principles**:
- Avoid ANY domain-specific knowledge (web, Wikipedia, code, math, etc.)
- Focus exclusively on the component's core role
- Express guidance in terms of general cognitive/planning strategies

**Examples**:
- ✅ "When processing observations, systematically extract key facts before drawing conclusions"
- ❌ "When processing web search results, extract URLs and page titles" (web-specific)
- ✅ "Identify when assumptions made earlier need revision based on new information"
- ❌ "Check if Wikipedia disambiguation is needed" (domain-specific)

**Anti-Patterns**:
- References to specific tools, APIs, or platforms
- Domain-specific terminology (HTML, revisions, imports, etc.)
- Execution strategies that only apply to one domain
""",

    "browser_use": """
# Generalization Requirements for Browser Use Action:

**Target Scope**: ALL website types across ALL content domains (e-commerce, documentation, archives, social media, government, academic, news, databases, forums, etc.)

**Domain Definition**: Web browsing, searching, and navigation strategies

**Key Principles**:
- Keep web-specific tactics (DOM navigation, search patterns, forms, pagination, URL manipulation)
- Generalize across different website structures and content types
- Avoid site-specific instructions (specific URLs, site names, or unique site structures)

**Examples**:
- ✅ "When researching on content-rich archival/database sites, prioritize navigating through the site's own index/category structure before falling back to search"
- ❌ "Navigate to robertchristgau.com's Consumer Guide '90s index to find album reviews" (site-specific)
- ✅ "For sites with temporal data, check adjacent time periods when primary time period yields no results"
- ❌ "Check 1997 Consumer Guide pages for 1996 albums" (too specific to task)
- ✅ "Vary search query patterns when getting no results: drop quotes, try different term orders, switch search scope"
- ❌ "Try site:robertchristgau.com 'This Fire' Paula Cole" (site-specific example)
- ✅ "Use site-provided navigation aids (artist indices, category pages, sitemaps, archives) before relying solely on search"
- ❌ "Use the artist page at /get_artist.php?name=Artist+Name" (site-specific URL pattern)

**Appropriate Specificity**:
- Web browser actions and capabilities (click, scroll, extract, navigate)
- Search engine syntax (site:, quotes, boolean operators)
- Common web patterns (pagination, filters, breadcrumbs, internal search)
- HTML structure concepts (forms, tables, lists)

**Anti-Patterns**:
- Specific website URLs or domain names as primary guidance
- Site-specific navigation paths or URL patterns
- Task-domain-specific terminology that doesn't generalize (music reviews, product listings, etc.)
""",

    "wikipedia": """
# Generalization Requirements for Wikipedia Action:

**Target Scope**: ALL topic domains on Wikipedia (science, history, entertainment, geography, biography, etc.)

**Domain Definition**: Wikipedia's structure, API, and content organization

**Key Principles**:
- Keep Wikipedia-specific features (revision history, section structure, disambiguation pages, talk pages, categories)
- Generalize across all subject matter types on Wikipedia
- Avoid topic-specific navigation patterns

**Examples**:
- ✅ "When temporal accuracy is critical, use revision history to verify the state of the article at a specific date"
- ❌ "For musician biographies, check the discography section for album release dates" (topic-specific)
- ✅ "Navigate disambiguation pages by identifying key distinguishing terms from the task context"
- ❌ "For people with common names, check birth years to disambiguate" (too narrow)
- ✅ "Use section structure to efficiently navigate to relevant parts of long articles"
- ❌ "For band articles, go to the 'History' section first" (topic-specific)

**Appropriate Specificity**:
- Wikipedia API methods and parameters
- Article structure elements (sections, infoboxes, categories, references)
- Wikipedia-specific concepts (disambiguation, redirects, revisions, talk pages)
- Search and navigation within Wikipedia's ecosystem

**Anti-Patterns**:
- Topic-specific section names or patterns
- Subject-domain terminology that only applies to certain article types
- Navigation strategies specific to one category of articles
""",

    "arxiv": """
# Generalization Requirements for Arxiv Action:

**Target Scope**: ALL research fields on Arxiv (physics, computer science, mathematics, biology, finance, etc.)

**Domain Definition**: Arxiv search, paper metadata, and PDF access

**Key Principles**:
- Keep Arxiv-specific search syntax and metadata handling
- Generalize across all academic disciplines on the platform
- Avoid field-specific research patterns

**Examples**:
- ✅ "Use Arxiv's category codes to narrow searches when the field is known from context"
- ❌ "Use cs.LG for machine learning papers" (field-specific)
- ✅ "Search by author name and year range when specific papers are referenced"
- ❌ "For deep learning papers, check recent cs.LG submissions" (field-specific)
- ✅ "Extract metadata from search results before accessing full PDFs to verify relevance"
- ❌ "For AI papers, check the abstract for model architecture mentions" (field-specific)

**Appropriate Specificity**:
- Arxiv search operators and metadata fields
- Category system structure (without specifying particular categories for tasks)
- PDF handling and text extraction strategies
- Date range and version handling

**Anti-Patterns**:
- Specific arxiv categories or classification codes as guidance for task types
- Research-field-specific terminology or patterns
- Discipline-specific paper structure assumptions
""",

    "code": """
# Generalization Requirements for Code Action:

**Target Scope**: Computational task types (data processing, file manipulation, calculations, text processing, API calls, etc.)

**Domain Definition**: Python execution environment with standard libraries and common packages

**Key Principles**:
- Library-specific and file-format-specific knowledge is APPROPRIATE (pandas, openpyxl, PIL, requests, etc.)
- Generalize across instances of the same task type
- Provide actionable Python implementation patterns
- Avoid task-instance-specific details (specific filenames, values, data content)

**Examples**:
- ✅ "For Excel files (.xlsx, .xls), use pandas.read_excel() to load data into DataFrames for analysis"
- ✅ "For PowerPoint files, use python-pptx to extract text from slides and notes"
- ✅ "For image analysis, use PIL/Pillow to load images and extract metadata or pixel data"
- ❌ "Use pandas to read track_data.xlsx and find Paula Cole's album" (task-instance-specific)
- ✅ "When processing CSV files with inconsistent formatting, specify dtype and na_values explicitly"
- ❌ "Read sales_report.csv and filter rows where region == 'West'" (task-instance-specific)
- ✅ "For date calculations spanning specific points in time, use datetime objects with explicit timezone handling"
- ❌ "Calculate days between 1996-09-14 and 1997-02-01" (task-instance-specific)

**Appropriate Specificity**:
- Python library names and their typical use cases
- File format handling strategies (Excel, PowerPoint, PDF, images, audio, etc.)
- Data structure choices (DataFrames, lists, dicts, numpy arrays)
- Common patterns (error handling, parsing, filtering, aggregation)
- API interaction patterns (requests, authentication, rate limiting)

**Anti-Patterns**:
- Specific filenames, paths, or data values from tasks
- Task-specific variable names or data content
- Over-generic advice like "use pandas" without specifying when or how
- Hardcoded values or logic specific to one task instance
""",
}


def get_module_type_for_predictor(predictor_name: str) -> ModuleType:
    """Map a predictor name to its module type using substring matching.
    
    Args:
        predictor_name: The predictor name from named_predictors()
                       (e.g., "reflection_module.predict.module.predict.predict")
        
    Returns:
        The module type for this predictor
        
    Raises:
        ValueError: If no matching pattern is found for the predictor name
    """
    # Convert to lowercase for case-insensitive matching
    name_lower = predictor_name.lower()
    
    # Try each pattern in order (more specific patterns first)
    for pattern, module_type in PREDICTOR_NAME_PATTERNS:
        if pattern in name_lower:
            logger.debug(f"Matched predictor '{predictor_name}' to module type '{module_type}' via pattern '{pattern}'")
            return module_type
    
    # No match found - raise error instead of defaulting
    logger.error(
        f"No module type mapping found for predictor name: '{predictor_name}'. "
        f"Available patterns: {[p for p, _ in PREDICTOR_NAME_PATTERNS]}. "
        f"Please add a pattern to PREDICTOR_NAME_PATTERNS in module_config.py."
    )

    return "general"


def get_generalization_guidelines_for_predictor(predictor_name: str) -> str:
    """Get generalization guidelines for a single predictor.
    
    Args:
        predictor_name: Predictor/component name from named_predictors()
                       (e.g., "browser_use_action_module.predict.module.predict.predict")
        
    Returns:
        Generalization guidelines string for this predictor's module type
    """
    module_type = get_module_type_for_predictor(predictor_name)
    return MODULE_GENERALIZATION_GUIDELINES[module_type]

