import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# nltk.download('vader_lexicon')
# nltk.download('twitter_samples')

analyzer = SentimentIntensityAnalyzer()


# text = 'This is a sample text for sentiment analysis. It contains both positive and negative sentiments.'

# print(analyzer.polarity_scores(text))

text2 = nltk.corpus.twitter_samples.strings()[1200]

print(text2)
print(analyzer.polarity_scores(text2))

if analyzer.polarity_scores(text2)['compound'] > 0:
    print("Positive sentiment detected.")
elif analyzer.polarity_scores(text2)['compound'] == 0:
    print("Neutral sentiment detected.")
else:
    print("Negative sentiment detected.")