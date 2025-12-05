"""Code execution tool for running Python code asynchronously."""


def code_execute(code: str) -> str:
    """
    Execute Python code and return the outputs (stdout, stderr, and any errors).

    Args:
        code: Python code string to execute
        
    Returns:
        Output of the code execution
    """
    raise NotImplementedError("code_execute is intended to be intercepted by react loop and is not implemented")

