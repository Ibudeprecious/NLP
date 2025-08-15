import nltk
from sklearn.feature_extraction.text import TfidfVectorizer as Tv
from sklearn.metrics.pairwise import cosine_similarity as cos
import wikipedia

# Make sure punkt is downloaded
#nltk.download('punkt')

data = data = wikipedia.page('polymer', auto_suggest=False).content

question = '''can you eat polymer?'''

tokens = nltk.sent_tokenize(data)
print(len(tokens))

vector = Tv().fit_transform(tokens + [question])

similarities = cos(vector[-1], vector[:-1])
similarities = similarities.flatten()
print(similarities)

index = similarities.argmax()

print(index)

result = tokens[index]
score = similarities[index]

print(result)
print(score * 100)


