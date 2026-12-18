import nltk
import ssl
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

text = "The machine learning algorithm processed massive datasets efficiently. Researchers analyzed patterns to improve prediction accuracy across multiple test categories."

print("Original Text:\n", text, "\n" + "-"*50)

sentences = sent_tokenize(text)
print("1. Sentence Tokenization[cite: 1]:")
print(sentences)
print("-" * 50)

words = word_tokenize(text)
print("2. Word Tokenization[cite: 1]:")
print(words)
print("-" * 50)

stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in words]
print("3. Stemming[cite: 1]:")
print(stemmed_words)
print("-" * 50)

lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
print("4. Lemmatization[cite: 1]:")
print(lemmatized_words)
print("-" * 50)

stop_words = set(stopwords.words('english'))
filtered_words = [word for word in words if word.lower() not in stop_words]
print("5. Stop Words Removal[cite: 1]:")
print(filtered_words)
print("-" * 50)
