"""Describe tools for processing multimodal inputs with agent context."""


def describe_image(url_or_path: str) -> str:
    """
    Describes an image from URL or local path using agent context and task understanding.
    
    Args:
        url_or_path: URL or local file path to the image to describe
        
    Returns:
        Description of the image incorporating agent context
    """
    # This is a stub - actual processing is intercepted by react_agent.py
    assert False, "describe_image should be intercepted by the ReAct agent tool executor"


def describe_audio(url_or_path: str) -> str:
    """
    Describes an audio file from URL or local path using agent context and task understanding.
    
    Args:
        url_or_path: URL or local file path to the audio file to describe
        
    Returns:
        Description of the audio file incorporating agent context
    """
    # This is a stub - actual processing is intercepted by react_agent.py
    assert False, "describe_audio should be intercepted by the ReAct agent tool executor"


def describe_pdf(url_or_path: str) -> str:
    """
    Describes a PDF file from URL or local path using agent context and task understanding.
    
    Args:
        url_or_path: URL or local file path to the PDF file to describe
        
    Returns:
        Description of the PDF file incorporating agent context
    """
    # This is a stub - actual processing is intercepted by react_agent.py
    assert False, "describe_pdf should be intercepted by the ReAct agent tool executor"


# Add short descriptions for tool discovery
describe_image.short_description = "Describe an image using agent context and task understanding."
describe_audio.short_description = "Describe an audio file using agent context and task understanding."
describe_pdf.short_description = "Describe a PDF file using agent context and task understanding."