import nltk
from nltk.stem import WordNetLemmatizer

# nltk.download('punkt_tab')
# nltk.download('averaged_perceptron_tagger_eng')
# nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

def lem_it(sentence):
    tokens = nltk.word_tokenize(sentence)
    pos_tags = nltk.pos_tag(tokens)

    #print(pos_tags)

    lemmas = []

    for word, tag in pos_tags:
        if tag.startswith('NN'):
            n_tag = 'n'
        elif tag.startswith('VB'):
            n_tag = 'v'
        elif tag.startswith('JJ'):
            n_tag = 'a'
        elif tag.startswith('RB'):
            n_tag = 'r'
        else:
            n_tag = 'n'
        lemma = lemmatizer.lemmatize(word, n_tag)
        lemmas.append(lemma)
        print(f"Word: {word}, POS: {n_tag}, Lemma: {lemma}")
    print(lemmas)
    return lemmas
    
lem_it("The cats are running quickly and they are happy.")