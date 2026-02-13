import nltk
nltk.download('punkt_tab')  # Download the tokenizer models
from nltk.tokenize import word_tokenize

sentence = "I love this movie!"
tokens = word_tokenize(sentence)
print(tokens)
# Output: ['I', 'love', 'this', 'movie', '!']

from nltk.stem import PorterStemmer
stemmer = PorterStemmer()
print(stemmer.stem("running"))   # run
print(stemmer.stem("studies"))   # studi

"""
When to use which?

Stemming: search engines, when speed > perfect readability.

Lemmatization: chatbots, machine translation, any task where real words matter.
"""
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
print(lemmatizer.lemmatize("running", pos='v'))  # run
print(lemmatizer.lemmatize("better", pos='a'))   # good

# from sklearn.feature_extraction.text import CountVectorizer
"""
a) Bag‑of‑Words (BoW)
Creates a vocabulary of all unique words.

Each document becomes a vector of word counts (or binary presence).

Ignores order, focuses on frequency."""
from sklearn.feature_extraction.text import TfidfVectorizer
corpus = ["I love this movie", "I hate this movie"]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)
print(vectorizer.get_feature_names_out())
# ['hate', 'love', 'movie', 'this']
print(X.toarray())
# [[0 1 1 1]   # first sentence
#  [1 0 1 1]]  # second sentence

