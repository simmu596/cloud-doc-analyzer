"""AI-powered document analysis engine."""
import re
import string
from collections import Counter
from typing import Dict, List, Optional, Tuple

import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils import logger

# Download required NLTK data (only punkt, not punkt_tab, to avoid the error)
NLTK_RESOURCES = [
    "punkt",
    "stopwords",
    "averaged_perceptron_tagger",
]

# Track available resources
NLTK_AVAILABLE = {
    "punkt": False,
    "stopwords": False,
    "averaged_perceptron_tagger": False,
}

# Try to download and initialize NLTK resources
_punkt_tokenizer = None

for resource in NLTK_RESOURCES:
    try:
        if resource == "punkt":
            nltk.data.find(f"tokenizers/{resource}")
        elif resource == "stopwords":
            nltk.data.find(f"corpora/{resource}")
        elif "tagger" in resource:
            nltk.data.find(f"taggers/{resource}")
        else:
            nltk.data.find(resource)
        NLTK_AVAILABLE[resource] = True
        logger.info(f"NLTK resource '{resource}' is available")
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
            NLTK_AVAILABLE[resource] = True
            logger.info(f"Downloaded NLTK resource '{resource}'")
        except Exception as e:
            logger.warning(f"Could not download NLTK resource '{resource}': {e}")

# Initialize sentence tokenizer from punkt if available
if NLTK_AVAILABLE.get("punkt", False):
    try:
        _punkt_tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')
        logger.info("Loaded punkt sentence tokenizer")
    except Exception as e:
        logger.warning(f"Could not load punkt tokenizer: {e}")


def sent_tokenize(text: str):
    """Tokenize text into sentences - uses built-in PunktSentenceTokenizer if no data file."""
    global _punkt_tokenizer
    if _punkt_tokenizer is not None:
        return _punkt_tokenizer.tokenize(text)
    # Use built-in PunktSentenceTokenizer - NO external data required
    try:
        from nltk.tokenize import PunktSentenceTokenizer
        return PunktSentenceTokenizer().tokenize(text)
    except Exception as e:
        logger.warning(f"PunktSentenceTokenizer failed: {e}")
        # Simple fallback: split on sentence-ending punctuation
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]


def word_tokenize(text: str):
    """Tokenize text into words - uses built-in TreebankWordTokenizer if no data file."""
    # Use built-in TreebankWordTokenizer - NO external data required
    try:
        from nltk.tokenize import TreebankWordTokenizer
        return TreebankWordTokenizer().tokenize(text)
    except Exception as e:
        logger.warning(f"TreebankWordTokenizer failed: {e}")
        # Simple fallback: split on whitespace and punctuation
        import re
        return re.findall(r"\b\w+\b", text)

# Optional spaCy for NER
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not available. NER disabled.")

# Optional TextBlob for sentiment
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    logger.warning("TextBlob not available. Sentiment analysis disabled.")

# Optional transformers for advanced summarization
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not available. Advanced summarization disabled.")


class AIAnalyzer:
    """Intelligent document analysis using NLP and ML."""
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = None
        self.sentiment_pipeline = None
        self.summarizer = None
        
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(spacy_model)
                logger.info(f"Loaded spaCy model: {spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {spacy_model} not found. Run: python -m spacy download {spacy_model}")
        
        if TRANSFORMERS_AVAILABLE:
            try:
                self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
                logger.info("Loaded transformer summarization model")
            except Exception as e:
                logger.warning(f"Could not load transformer model: {e}")
    
    def analyze(self, text: str) -> Dict:
        """Run full analysis on extracted text."""
        if not text or not text.strip():
            return {"error": "No text provided for analysis"}
        
        logger.info("Starting document analysis")
        
        result = {
            "summary": self.summarize(text),
            "sentiment": self.analyze_sentiment(text),
            "entities": self.extract_entities(text),
            "keywords": self.extract_keywords(text),
            "topics": self.extract_topics(text),
            "readability": self.calculate_readability(text),
            "statistics": self.get_text_statistics(text),
        }
        
        logger.info("Document analysis complete")
        return result
    
    def summarize(self, text: str, max_length: int = 150) -> Dict:
        """Generate both extractive and abstractive summaries."""
        sentences = sent_tokenize(text)
        
        # Extractive summary
        extractive = self._extractive_summary(sentences, num_sentences=3)
        
        # Abstractive summary (if transformers available)
        abstractive = None
        if self.summarizer and len(text) > 200:
            try:
                chunks = [text[i:i+1024] for i in range(0, len(text), 1024)]
                abstractive_parts = []
                for chunk in chunks[:3]:  # Limit to first 3 chunks
                    summary = self.summarizer(chunk, max_length=max_length, min_length=30, do_sample=False)
                    abstractive_parts.append(summary[0]["summary_text"])
                abstractive = " ".join(abstractive_parts)
            except Exception as e:
                logger.error(f"Abstractive summarization failed: {e}")
        
        return {
            "extractive": extractive,
            "abstractive": abstractive,
            "original_sentences": len(sentences),
        }
    
    def _extractive_summary(self, sentences: List[str], num_sentences: int = 3) -> str:
        """Generate extractive summary using sentence scoring."""
        if len(sentences) <= num_sentences:
            return " ".join(sentences)
        
        # Simple frequency-based scoring
        word_freq = Counter()
        stopwords = set(nltk.corpus.stopwords.words("english"))
        
        for sent in sentences:
            words = word_tokenize(sent.lower())
            for word in words:
                if word not in stopwords and word not in string.punctuation:
                    word_freq[word] += 1
        
        scores = []
        for sent in sentences:
            words = word_tokenize(sent.lower())
            score = sum(word_freq[w] for w in words if w in word_freq)
            scores.append(score)
        
        # Get top sentences by score, preserving original order
        top_indices = np.argsort(scores)[-num_sentences:]
        top_indices.sort()
        
        return " ".join([sentences[i] for i in top_indices])
    
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment of the text."""
        if TEXTBLOB_AVAILABLE:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            if polarity > 0.1:
                label = "Positive"
            elif polarity < -0.1:
                label = "Negative"
            else:
                label = "Neutral"
            
            return {
                "label": label,
                "polarity": round(polarity, 3),
                "subjectivity": round(subjectivity, 3),
                "confidence": abs(polarity),
            }
        
        return {"label": "Unknown", "note": "TextBlob not available"}
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities using spaCy."""
        if not self.nlp:
            return []
        
        doc = self.nlp(text[:100000])  # Limit text length for performance
        entities = []
        
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })
        
        # Deduplicate
        seen = set()
        unique_entities = []
        for e in entities:
            key = (e["text"].lower(), e["label"])
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)
        
        return unique_entities
    
    def extract_keywords(self, text: str, top_n: int = 15) -> List[Dict]:
        """Extract keywords using TF-IDF."""
        sentences = sent_tokenize(text)
        if len(sentences) < 2:
            words = [w.lower() for w in word_tokenize(text) if w.isalnum()]
            freq = Counter(words)
            return [{"word": w, "score": float(c)} for w, c in freq.most_common(top_n)]
        
        try:
            vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words="english",
                ngram_range=(1, 2),
            )
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()
            scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
            
            top_indices = np.argsort(scores)[-top_n:][::-1]
            keywords = []
            for idx in top_indices:
                if scores[idx] > 0:
                    keywords.append({
                        "word": feature_names[idx],
                        "score": round(float(scores[idx]), 4),
                    })
            return keywords
        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")
            return []
    
    def extract_topics(self, text: str) -> List[str]:
        """Extract key topics/themes from text."""
        # Simple noun phrase extraction
        if self.nlp:
            doc = self.nlp(text[:50000])
            noun_chunks = [chunk.text.lower() for chunk in doc.noun_chunks]
            freq = Counter(noun_chunks)
            return [topic for topic, count in freq.most_common(10) if len(topic) > 3]
        
        # Fallback: extract capitalized phrases
        pattern = r"\b[A-Z][a-zA-Z\s]{2,20}\b"
        matches = re.findall(pattern, text)
        freq = Counter(m.lower() for m in matches)
        return list(dict(freq.most_common(10)).keys())
    
    def calculate_readability(self, text: str) -> Dict:
        """Calculate readability metrics."""
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        if not sentences or not words:
            return {}
        
        num_sentences = len(sentences)
        num_words = len(words)
        num_syllables = sum(self._count_syllables(w) for w in words)
        
        # Flesch Reading Ease
        if num_sentences > 0 and num_words > 0:
            flesch = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (num_syllables / num_words)
        else:
            flesch = 0
        
        # Flesch-Kincaid Grade Level
        if num_sentences > 0 and num_words > 0:
            fk_grade = 0.39 * (num_words / num_sentences) + 11.8 * (num_syllables / num_words) - 15.59
        else:
            fk_grade = 0
        
        return {
            "flesch_reading_ease": round(flesch, 2),
            "flesch_kincaid_grade": round(fk_grade, 2),
            "avg_words_per_sentence": round(num_words / num_sentences, 2) if num_sentences > 0 else 0,
            "avg_syllables_per_word": round(num_syllables / num_words, 2) if num_words > 0 else 0,
        }
    
    def _count_syllables(self, word: str) -> int:
        """Estimate syllable count of a word."""
        word = word.lower()
        vowels = "aeiouy"
        count = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                count += 1
            prev_was_vowel = is_vowel
        
        if word.endswith("e"):
            count -= 1
        
        return max(1, count)
    
    def get_text_statistics(self, text: str) -> Dict:
        """Get comprehensive text statistics."""
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        # Clean words
        clean_words = [w for w in words if w.isalnum()]
        unique_words = set(w.lower() for w in clean_words)
        
        return {
            "total_characters": len(text),
            "total_words": len(clean_words),
            "unique_words": len(unique_words),
            "total_sentences": len(sentences),
            "average_word_length": round(np.mean([len(w) for w in clean_words]), 2) if clean_words else 0,
            "lexical_diversity": round(len(unique_words) / len(clean_words), 4) if clean_words else 0,
        }
