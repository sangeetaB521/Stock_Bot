def generate_prompt(context, question):
    """
    Generate a structured and contextually rich prompt for the LLM.

    Args:
        context (str): Relevant context retrieved from the document.
        question (str): User's question.

    Returns:
        str: Enhanced prompt string.
    """
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def validate_url(url):
    """
    Validate whether a URL is properly formatted and reachable.

    Args:
        url (str): URL to validate.

    Returns:
        bool: True if the URL is valid, False otherwise.
    """
    import requests
    try:
        response = requests.head(url, timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def log_user_interaction(question, answer, filename="user_interactions.log"):
    """
    Log the user's question and the chatbot's answer to a file.

    Args:
        question (str): The user's question.
        answer (str): The chatbot's answer.
        filename (str): Log file name (default is "user_interactions.log").

    Returns:
        None
    """
    with open(filename, "a") as log_file:
        log_file.write(f"Question: {question}\n")
        log_file.write(f"Answer: {answer}\n")
        log_file.write("-" * 50 + "\n")
