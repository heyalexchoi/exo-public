"""Describe modules for processing multimodal inputs with agent context."""

from .describe_image import DescribeImageModule
from .describe_audio import DescribeAudioModule
from .describe_pdf import DescribePDFModule

__all__ = [
    'DescribeImageModule',
    'DescribeAudioModule', 
    'DescribePDFModule'
]