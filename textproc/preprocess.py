import re

def preprocess(text, stopwords=None, min_len=2, keep_apostrophe=True):
    """Texte -> tokens : casefold, nettoyage, split et stopwords optionnel"""

    if text is None:
        return []

    stopwords = set(stopwords) if stopwords is not None else set()

    text = str(text).casefold()
    # On garde uniquement les lettres (Unicode) + éventuellement l'apostrophe, le reste devient un espace
    text = "".join((ch if (ch.isalpha() or (keep_apostrophe and ch == "'")) else " ") for ch in text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:

        return []

    tokens = text.split(" ")
    clean = []

    for token in tokens:
        token = token.strip("'")

        if len(token) < min_len:
            continue

        if token in stopwords:
            continue

        clean.append(token)
        
    return clean
