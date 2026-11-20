import numpy as np
from gensim.models import Word2Vec


def train_word2vec(docs, vector_size=100, window=5, min_count=2, epochs=10, seed=42):
    """
    Train a word2vec model on our own corpus

    Argument:
    docs -- DataFrame with the processed corpus of Part 1
    vector_size -- number of dimensions of the word vectors
    window -- number of words before and after a word that count as its context
    min_count -- words that appear fewer times than this are ignored
    epochs -- number of passes over the corpus
    seed -- random seed (with workers=1 the training gives the same vectors every time)

    Returns:
    model -- the trained gensim Word2Vec model
    """
    ## every text field is one "sentence", so the context of a word only comes from the same field
    ## (the end of the title and the start of the description are not neighbours)
    sentences = []
    for field in ["title_terms", "description_terms", "product_details_terms"]:
        for terms in docs[field]:
            if len(terms) > 0:
                sentences.append(terms)

    model = Word2Vec(sentences=sentences, vector_size=vector_size, window=window, min_count=min_count,
                     epochs=epochs, seed=seed, workers=1)
    return model


def text_vector(terms, model):
    """
    Represent a text as the average of the word2vec vectors of its terms

    Argument:
    terms -- list of terms (already preprocessed)
    model -- trained Word2Vec model

    Returns:
    vector -- numpy array with model.vector_size values (all zeros if no term has a vector)
    """
    vectors = []
    for term in terms:
        if term in model.wv:  # terms that are too rare have no vector
            vectors.append(model.wv[term])
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def compute_doc_vectors(docs, model):
    """
    Compute the vector of every document (average of the vectors of all its terms)

    Returns:
    doc_vectors -- dictionary: pid -> vector
    """
    doc_vectors = {}
    for pid, terms in zip(docs["pid"], docs["all_terms"]):
        doc_vectors[pid] = text_vector(terms, model)
    return doc_vectors


def cosine_similarity(vector_1, vector_2):
    """Cosine similarity of two vectors (0 if one of them is all zeros)"""
    norm_1 = np.linalg.norm(vector_1)
    norm_2 = np.linalg.norm(vector_2)
    if norm_1 == 0 or norm_2 == 0:
        return 0.0
    return float(np.dot(vector_1, vector_2) / (norm_1 * norm_2))


def rank_word2vec(query_terms, docs, doc_vectors, model):
    """
    Rank the documents with the cosine similarity between the word2vec vector of the query and of each document

    Argument:
    query_terms -- list of query terms
    docs -- set of documents (pids) to rank, matching the query (AND search)
    doc_vectors -- output of compute_doc_vectors
    model -- trained Word2Vec model

    Returns:
    doc_scores -- list of [score, pid], sorted from the highest score to the lowest
    """
    query_vector = text_vector(query_terms, model)
    doc_scores = []
    for doc in docs:
        doc_scores.append([cosine_similarity(query_vector, doc_vectors[doc]), doc])
    doc_scores.sort(reverse=True)
    return doc_scores
