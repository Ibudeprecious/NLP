import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import wikipedia

# Download necessary NLTK data
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('punkt')

# Get Wikipedia content about vegetables
text = wikipedia.page('Polymer').content

# Create a lemmatizer object
lemmatizer = WordNetLemmatizer()

# --- Helper Function for Lemmatization ---
def lemma_me(sentence):
    """
    Tokenizes the sentence, tags parts of speech,
    and lemmatizes words using POS tags for accuracy.
    """
    tokens = nltk.word_tokenize(sentence.lower())
    pos_tags = nltk.pos_tag(tokens)

    lemmas = []
    for token, (word, tag) in zip(tokens, pos_tags):
        pos = tag[0].lower()  # First letter of POS tag: n, v, a, r
        if pos in ['n', 'v', 'a', 'r']:  
            lemmas.append(lemmatizer.lemmatize(token, pos))
        else:
            lemmas.append(token)  # Keep as-is if not one of the main POS types
    return lemmas

# --- Main Processing Function ---
def process(text, question):
    """
    Finds the most similar sentence from the text to the question.
    """
    # Split the article into sentences
    sentence_tokens = nltk.sent_tokenize(text)

    # Add the question as if it's also a 'sentence' in the set
    sentence_tokens.append(question)

    # TF-IDF Vectorization with custom tokenizer (lemma_me)
    vectorizer = TfidfVectorizer(tokenizer=lemma_me)
    tfidf_matrix = vectorizer.fit_transform(sentence_tokens)

    # Compare the question (last vector) to all other sentences
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix)
    
    # Find the most similar sentence index (excluding itself)
    index = similarity_scores.argsort()[0][-2]
    flat_scores = similarity_scores.flatten()
    flat_scores.sort()
    best_score = flat_scores[-2]

    # Return the sentence if it's a good enough match
    if best_score > 0.3:
        return sentence_tokens[index]
    return None

# --- Chat Loop ---
while True:
    question = input("Hi, what do you want to know? (type 'quit' to exit)\n")
    if question.lower() == 'quit':
        break
    answer = process(text, question)
    if answer:
        print(answer)
    else:
        print("I don't know.")
