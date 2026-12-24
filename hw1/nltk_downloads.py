"""
Run this once to download the data that nltk needs for creating bag of words representation.

preprocess.py depends on four NLTK resources:
    punkt / punkt_tab
        Sentence and word tokenizers used by nltk.word_tokenize().
    averaged_perceptron_tagger / averaged_perceptron_tagger_eng
        POS tagger used by nltk.pos_tag() before WordNet lemmatization.
    wordnet
        Lemma dictionary used by WordNetLemmatizer.

These downloads are cached in the local NLTK data directory, so this script
only needs to be run once per environment. Re-running it is harmless.

Usage:
    python nltk_downloads.py
"""
print('downloading nltk data')
import nltk
# Tokenizer models. punkt_tab is required by newer NLTK versions.
nltk.download('punkt')
nltk.download('punkt_tab')
# POS tagger models. The *_eng package is the English-specific resource
# expected by recent NLTK releases.
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
# WordNet lemmas, used to map inflected words back to dictionary forms.
nltk.download('wordnet')
