import numpy as np

class BinaryBoWVectorizer:
    """Bag-of-Words binaire : X[i,j]=1 si le mot j apparaît dans le texte i """

    def __init__(self):
        self.vocab_ = None  # dict mot -> index

    def fit(self, tokens_list):

        vocab = {}

        for tokens in tokens_list:

            for w in tokens:

                if w not in vocab:
                    vocab[w] = len(vocab)
        self.vocab_ = vocab

        return self

    def transform(self, tokens_list):

        if self.vocab_ is None:
            raise ValueError("Vectorizer non entraîné faire fit() avant transform()")

        n = len(tokens_list)
        d = len(self.vocab_)
        X = np.zeros((n, d), dtype=np.int8)

        for i, tokens in enumerate(tokens_list):
            
            for w in set(tokens):
                j = self.vocab_.get(w)
                
                if j is not None:
                    X[i, j] = 1
        return X

    def fit_transform(self, tokens_list):

        self.fit(tokens_list)

        return self.transform(tokens_list)
