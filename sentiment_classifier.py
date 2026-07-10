#!/usr/bin/env python3
"""
Simple Text Sentiment Classifier
Implements a basic Naive Bayes classifier from scratch using only standard Python libraries.
No external dependencies (no scikit-learn, numpy, pandas, etc.)
"""

import math
from collections import defaultdict

# =============================================================================
# Mock Dataset
# =============================================================================

TRAINING_DATA = [
    # Positive sentences
    ("I love this product, it is amazing!", "positive"),
    ("This is wonderful and fantastic experience", "positive"),
    ("Great quality, very happy with my purchase", "positive"),
    ("Excellent service, highly recommend it", "positive"),
    ("Best thing I ever bought, absolutely love it", "positive"),
    ("So good, makes me feel happy every day", "positive"),
    ("Perfect condition, fast delivery, great seller", "positive"),
    ("Outstanding performance, exceeded my expectations", "positive"),
    ("Brilliant design, very satisfied customer here", "positive"),
    ("Amazing value for money, will buy again", "positive"),
    
    # Negative sentences
    ("This product is terrible, complete waste of money", "negative"),
    ("Very disappointed, broke after one day", "negative"),
    ("Horrible quality, do not buy this", "negative"),
    ("Worst purchase ever, totally useless", "negative"),
    ("Bad experience, customer service was rude", "negative"),
    ("Broken on arrival, very frustrated", "negative"),
    ("Poor quality materials, falling apart", "negative"),
    ("Regret buying this, absolute garbage", "negative"),
    ("Disappointing product, does not work as advertised", "negative"),
    ("Awful experience, never shopping here again", "negative"),
]

TEST_SENTENCES = [
    "I absolutely love this, it makes me so happy!",
    "This is the worst product I have ever seen.",
    "Great quality and excellent service.",
    "Terrible experience, very disappointed.",
    "Not bad, but could be better.",
    "Amazing! Best purchase ever!",
    "Broken and useless, waste of money.",
    "Wonderful product, highly recommend to everyone.",
]

# =============================================================================
# Text Preprocessing
# =============================================================================

def tokenize(text):
    """
    Simple tokenizer: converts to lowercase and splits on non-alphanumeric characters.
    """
    text = text.lower()
    tokens = []
    current_word = []
    
    for char in text:
        if char.isalnum():
            current_word.append(char)
        else:
            if current_word:
                tokens.append(''.join(current_word))
                current_word = []
    
    if current_word:
        tokens.append(''.join(current_word))
    
    return tokens

# =============================================================================
# Naive Bayes Classifier Implementation
# =============================================================================

class NaiveBayesClassifier:
    def __init__(self):
        self.class_priors = {}  # P(class)
        self.word_counts = defaultdict(lambda: defaultdict(int))  # count(word|class)
        self.vocab = set()
        self.classes = []
        self.total_words_per_class = defaultdict(int)
        
    def train(self, training_data):
        """
        Train the classifier on labeled data.
        training_data: list of (text, label) tuples
        """
        # Count documents per class
        class_counts = defaultdict(int)
        total_docs = len(training_data)
        
        for text, label in training_data:
            class_counts[label] += 1
            if label not in self.classes:
                self.classes.append(label)
            
            # Tokenize and count words
            tokens = tokenize(text)
            for token in tokens:
                self.word_counts[label][token] += 1
                self.total_words_per_class[label] += 1
                self.vocab.add(token)
        
        # Calculate class priors P(class)
        for label in self.classes:
            self.class_priors[label] = class_counts[label] / total_docs
        
        print(f"Training complete!")
        print(f"  - Classes: {self.classes}")
        print(f"  - Vocabulary size: {len(self.vocab)}")
        print(f"  - Training documents: {total_docs}")
        print()
    
    def _calculate_log_probability(self, text, label):
        """
        Calculate log P(class|text) using Naive Bayes formula with Laplace smoothing.
        log P(class|text) ∝ log P(class) + Σ log P(word|class)
        """
        # Start with log prior
        log_prob = math.log(self.class_priors[label])
        
        # Get word counts for this class
        word_count_in_class = self.word_counts[label]
        total_words_in_class = self.total_words_per_class[label]
        vocab_size = len(self.vocab)
        
        # Tokenize input text
        tokens = tokenize(text)
        
        # Add log likelihood for each word
        for token in tokens:
            # Laplace smoothing: (count + 1) / (total + vocab_size)
            word_count = word_count_in_class.get(token, 0)
            smoothed_prob = (word_count + 1) / (total_words_in_class + vocab_size)
            log_prob += math.log(smoothed_prob)
        
        return log_prob
    
    def predict(self, text):
        """
        Predict the class for a given text.
        Returns: (predicted_label, confidence_scores)
        """
        scores = {}
        
        for label in self.classes:
            scores[label] = self._calculate_log_probability(text, label)
        
        # Find the class with highest score
        predicted_label = max(scores, key=scores.get)
        
        # Convert log probs to probabilities for confidence display
        max_score = max(scores.values())
        exp_scores = {label: math.exp(score - max_score) for label, score in scores.items()}
        total = sum(exp_scores.values())
        probabilities = {label: score / total for label, score in exp_scores.items()}
        
        return predicted_label, probabilities
    
    def predict_batch(self, texts):
        """
        Predict classes for multiple texts.
        """
        results = []
        for text in texts:
            label, probs = self.predict(text)
            results.append((text, label, probs))
        return results

# =============================================================================
# Main Execution
# =============================================================================

def main():
    print("=" * 60)
    print("SIMPLE TEXT SENTIMENT CLASSIFIER")
    print("Pure Python Implementation (No External Libraries)")
    print("=" * 60)
    print()
    
    # Initialize and train classifier
    classifier = NaiveBayesClassifier()
    classifier.train(TRAINING_DATA)
    
    # Test predictions
    print("-" * 60)
    print("TEST PREDICTIONS")
    print("-" * 60)
    print()
    
    results = classifier.predict_batch(TEST_SENTENCES)
    
    for i, (text, predicted_label, probabilities) in enumerate(results, 1):
        confidence = probabilities[predicted_label] * 100
        other_label = "negative" if predicted_label == "positive" else "positive"
        other_confidence = probabilities[other_label] * 100
        
        print(f"Test {i}:")
        print(f"  Input: \"{text}\"")
        print(f"  Prediction: {predicted_label.upper()}")
        print(f"  Confidence: {confidence:.1f}% ({other_label}: {other_confidence:.1f}%)")
        print()
    
    # Demonstrate vocabulary and word statistics
    print("-" * 60)
    print("MODEL STATISTICS")
    print("-" * 60)
    print()
    
    print("Top positive words (by frequency in training data):")
    pos_words = sorted(classifier.word_counts["positive"].items(), 
                       key=lambda x: x[1], reverse=True)[:10]
    for word, count in pos_words:
        print(f"  '{word}': {count}")
    
    print()
    print("Top negative words (by frequency in training data):")
    neg_words = sorted(classifier.word_counts["negative"].items(), 
                       key=lambda x: x[1], reverse=True)[:10]
    for word, count in neg_words:
        print(f"  '{word}': {count}")
    
    print()
    print("=" * 60)
    print("CLASSIFICATION COMPLETE - Environment working correctly!")
    print("=" * 60)

if __name__ == "__main__":
    main()
