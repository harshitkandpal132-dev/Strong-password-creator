"""
In-Memory Vector Database and Document Search Engine
======================================================

A production-grade, modular vector database implemented entirely in pure Python
without external dependencies. Features custom text processing, BM25/TF-IDF
vectorization, multiple similarity metrics, and efficient top-K retrieval.

Author: Enterprise ML Infrastructure Team
License: MIT
"""

import math
import re
import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Any, Callable
from abc import ABC, abstractmethod
import unittest


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class Document:
    """Represents a document with unique ID, content, and optional metadata."""
    
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self) -> int:
        return hash(self.doc_id)
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Document):
            return False
        return self.doc_id == other.doc_id


@dataclass
class SearchResult:
    """Represents a search result with document, score, and ranking info."""
    
    document: Document
    score: float
    rank: int
    similarity_metric: str
    
    def __repr__(self) -> str:
        return f"SearchResult(rank={self.rank}, score={self.score:.4f}, doc_id={self.document.doc_id})"


# =============================================================================
# TEXT PROCESSING MODULE
# =============================================================================

class TextProcessor:
    """
    Custom text processing pipeline for tokenization, normalization,
    and stopword removal. Designed for high-performance document indexing.
    """
    
    # Common English stopwords - comprehensive list for better filtering
    STOPWORDS: Set[str] = {
        'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'it', 'its', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
        'she', 'we', 'they', 'what', 'which', 'who', 'whom', 'whose',
        'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both',
        'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
        'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also'
    }
    
    def __init__(self, lowercase: bool = True, remove_stopwords: bool = True,
                 min_token_length: int = 2):
        """
        Initialize text processor with configurable options.
        
        Args:
            lowercase: Convert tokens to lowercase
            remove_stopwords: Filter out common stopwords
            min_token_length: Minimum length for valid tokens
        """
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into normalized tokens.
        
        Args:
            text: Raw input text
            
        Returns:
            List of processed tokens
        """
        if not text or not isinstance(text, str):
            return []
        
        # Extract alphanumeric tokens using regex
        tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text)
        
        # Process tokens
        processed_tokens = []
        for token in tokens:
            # Apply lowercase transformation
            if self.lowercase:
                token = token.lower()
            
            # Skip stopwords
            if self.remove_stopwords and token in self.STOPWORDS:
                continue
            
            # Skip short tokens
            if len(token) < self.min_token_length:
                continue
            
            processed_tokens.append(token)
        
        return processed_tokens
    
    def preprocess(self, text: str) -> str:
        """
        Preprocess text for display or storage.
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text string
        """
        if not text:
            return ""
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        if self.lowercase:
            text = text.lower()
        
        return text


# =============================================================================
# VECTORIZATION MODULE (BM25 & TF-IDF)
# =============================================================================

class Vectorizer(ABC):
    """Abstract base class for document vectorization strategies."""
    
    @abstractmethod
    def fit(self, documents: List[Document]) -> 'Vectorizer':
        """Fit the vectorizer on a corpus of documents."""
        pass
    
    @abstractmethod
    def transform(self, document: Document) -> Dict[str, float]:
        """Transform a document into a sparse vector representation."""
        pass
    
    @abstractmethod
    def transform_query(self, query: str) -> Dict[str, float]:
        """Transform a query string into a sparse vector."""
        pass


class BM25Vectorizer(Vectorizer):
    """
    BM25 (Best Matching 25) vectorizer implementation.
    
    BM25 is a bag-of-words retrieval function that ranks documents
    based on term frequency and inverse document frequency.
    
    Parameters:
        k1: Term frequency saturation parameter (typically 1.2-2.0)
        b: Length normalization parameter (typically 0.75)
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 vectorizer.
        
        Args:
            k1: Controls term frequency saturation
            b: Controls length normalization impact
        """
        self.k1 = k1
        self.b = b
        
        # Index statistics
        self.document_frequency: Dict[str, int] = defaultdict(int)
        self.term_frequencies: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.document_lengths: Dict[str, int] = {}
        self.average_document_length: float = 0.0
        self.total_documents: int = 0
        self.vocab: Set[str] = set()
        
        self.text_processor = TextProcessor()
        self._is_fitted = False
    
    def fit(self, documents: List[Document]) -> 'BM25Vectorizer':
        """
        Fit the BM25 vectorizer on a corpus of documents.
        
        Computes document frequencies, term frequencies, and average
        document length required for BM25 scoring.
        
        Args:
            documents: List of Document objects to index
            
        Returns:
            Self for method chaining
        """
        if not documents:
            raise ValueError("Cannot fit on empty document list")
        
        # Reset state
        self.document_frequency.clear()
        self.term_frequencies.clear()
        self.document_lengths.clear()
        self.vocab.clear()
        self.total_documents = len(documents)
        
        total_length = 0
        
        for doc in documents:
            tokens = self.text_processor.tokenize(doc.content)
            doc_id = doc.doc_id
            
            # Track document length
            doc_length = len(tokens)
            self.document_lengths[doc_id] = doc_length
            total_length += doc_length
            
            # Track term frequencies per document
            term_counts: Dict[str, int] = defaultdict(int)
            for token in tokens:
                term_counts[token] += 1
                self.vocab.add(token)
            
            # Update global document frequency and term frequencies
            for term, count in term_counts.items():
                self.document_frequency[term] += 1
                self.term_frequencies[term][doc_id] = count
        
        # Calculate average document length
        self.average_document_length = total_length / self.total_documents if self.total_documents > 0 else 0
        self._is_fitted = True
        
        return self
    
    def _calculate_idf(self, term: str) -> float:
        """
        Calculate Inverse Document Frequency for a term.
        
        Uses smoothed IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
        
        Args:
            term: The term to calculate IDF for
            
        Returns:
            IDF score for the term
        """
        df = self.document_frequency.get(term, 0)
        # Smoothed IDF to avoid division by zero and negative values
        idf = math.log((self.total_documents - df + 0.5) / (df + 0.5) + 1.0)
        return idf
    
    def _calculate_bm25_score(self, term: str, doc_id: str, term_freq: int) -> float:
        """
        Calculate BM25 score for a term in a document.
        
        Formula: IDF * (f * (k1 + 1)) / (f + k1 * (1 - b + b * |d|/avgdl))
        
        Args:
            term: The term
            doc_id: Document identifier
            term_freq: Term frequency in the document
            
        Returns:
            BM25 score for the term
        """
        doc_length = self.document_lengths.get(doc_id, 0)
        idf = self._calculate_idf(term)
        
        # BM25 term weight calculation
        numerator = term_freq * (self.k1 + 1)
        denominator = term_freq + self.k1 * (1 - self.b + self.b * doc_length / self.average_document_length)
        
        if denominator == 0:
            return 0.0
        
        return idf * (numerator / denominator)
    
    def transform(self, document: Document) -> Dict[str, float]:
        """
        Transform a document into BM25 sparse vector.
        
        Args:
            document: Document to transform
            
        Returns:
            Sparse vector as dictionary {term: bm25_score}
        """
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transformation")
        
        tokens = self.text_processor.tokenize(document.content)
        doc_id = document.doc_id
        
        # Count term frequencies
        term_counts: Dict[str, int] = defaultdict(int)
        for token in tokens:
            term_counts[token] += 1
        
        # Calculate BM25 scores
        vector: Dict[str, float] = {}
        for term, freq in term_counts.items():
            score = self._calculate_bm25_score(term, doc_id, freq)
            if score != 0:
                vector[term] = score
        
        return vector
    
    def transform_query(self, query: str) -> Dict[str, float]:
        """
        Transform a query string into BM25 sparse vector.
        
        For queries, we use raw term frequencies without document
        length normalization.
        
        Args:
            query: Query string
            
        Returns:
            Sparse vector as dictionary {term: bm25_score}
        """
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transformation")
        
        tokens = self.text_processor.tokenize(query)
        
        # Count term frequencies
        term_counts: Dict[str, int] = defaultdict(int)
        for token in tokens:
            term_counts[token] += 1
        
        # Calculate BM25 scores for query terms
        vector: Dict[str, float] = {}
        for term, freq in term_counts.items():
            idf = self._calculate_idf(term)
            # Query term weight: IDF * (k1 + 1) * tf / (k1 + tf)
            numerator = (self.k1 + 1) * freq
            denominator = self.k1 + freq
            score = idf * (numerator / denominator) if denominator != 0 else 0
            if score != 0:
                vector[term] = score
        
        return vector


class TFIDFVectorizer(Vectorizer):
    """
    TF-IDF (Term Frequency-Inverse Document Frequency) vectorizer.
    
    Classic vectorization scheme that weights terms by their frequency
    in a document relative to their frequency across all documents.
    """
    
    def __init__(self, use_log_tf: bool = True, smooth_idf: bool = True):
        """
        Initialize TF-IDF vectorizer.
        
        Args:
            use_log_tf: Use logarithmic term frequency scaling
            smooth_idf: Add smoothing to IDF calculation
        """
        self.use_log_tf = use_log_tf
        self.smooth_idf = smooth_idf
        
        self.document_frequency: Dict[str, int] = defaultdict(int)
        self.total_documents: int = 0
        self.vocab: Set[str] = set()
        
        self.text_processor = TextProcessor()
        self._is_fitted = False
    
    def fit(self, documents: List[Document]) -> 'TFIDFVectorizer':
        """Fit the TF-IDF vectorizer on a corpus."""
        if not documents:
            raise ValueError("Cannot fit on empty document list")
        
        self.document_frequency.clear()
        self.vocab.clear()
        self.total_documents = len(documents)
        
        for doc in documents:
            tokens = self.text_processor.tokenize(doc.content)
            unique_terms = set(tokens)
            
            for term in unique_terms:
                self.document_frequency[term] += 1
                self.vocab.add(term)
        
        self._is_fitted = True
        return self
    
    def _calculate_idf(self, term: str) -> float:
        """Calculate IDF with optional smoothing."""
        df = self.document_frequency.get(term, 0)
        
        if self.smooth_idf:
            # Smoothed IDF: log((N + 1) / (df + 1)) + 1
            idf = math.log((self.total_documents + 1) / (df + 1)) + 1
        else:
            # Standard IDF: log(N / df)
            idf = math.log(self.total_documents / df) if df > 0 else 0
        
        return idf
    
    def _calculate_tf(self, term_freq: int) -> float:
        """Calculate term frequency with optional log scaling."""
        if self.use_log_tf:
            return 1 + math.log(term_freq) if term_freq > 0 else 0
        return term_freq
    
    def transform(self, document: Document) -> Dict[str, float]:
        """Transform document into TF-IDF sparse vector."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transformation")
        
        tokens = self.text_processor.tokenize(document.content)
        
        term_counts: Dict[str, int] = defaultdict(int)
        for token in tokens:
            term_counts[token] += 1
        
        vector: Dict[str, float] = {}
        for term, freq in term_counts.items():
            tf = self._calculate_tf(freq)
            idf = self._calculate_idf(term)
            score = tf * idf
            if score != 0:
                vector[term] = score
        
        return vector
    
    def transform_query(self, query: str) -> Dict[str, float]:
        """Transform query into TF-IDF sparse vector."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transformation")
        
        tokens = self.text_processor.tokenize(query)
        
        term_counts: Dict[str, int] = defaultdict(int)
        for token in tokens:
            term_counts[token] += 1
        
        vector: Dict[str, float] = {}
        for term, freq in term_counts.items():
            tf = self._calculate_tf(freq)
            idf = self._calculate_idf(term)
            score = tf * idf
            if score != 0:
                vector[term] = score
        
        return vector


# =============================================================================
# SIMILARITY METRICS MODULE
# =============================================================================

class SimilarityMetrics:
    """
    Collection of similarity/distance metrics for vector comparison.
    
    All methods operate on sparse vector representations (dicts).
    """
    
    @staticmethod
    def cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        Calculate cosine similarity between two sparse vectors.
        
        Cosine similarity measures the cosine of the angle between
        two vectors, ranging from -1 (opposite) to 1 (identical).
        
        Args:
            vec1: First sparse vector
            vec2: Second sparse vector
            
        Returns:
            Cosine similarity score in [-1, 1]
        """
        if not vec1 or not vec2:
            return 0.0
        
        # Find common terms
        common_terms = set(vec1.keys()) & set(vec2.keys())
        
        if not common_terms:
            return 0.0
        
        # Calculate dot product
        dot_product = sum(vec1[term] * vec2[term] for term in common_terms)
        
        # Calculate magnitudes
        magnitude1 = math.sqrt(sum(v * v for v in vec1.values()))
        magnitude2 = math.sqrt(sum(v * v for v in vec2.values()))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    @staticmethod
    def euclidean_distance(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        Calculate Euclidean distance between two sparse vectors.
        
        Euclidean distance is the straight-line distance between
        two points in Euclidean space.
        
        Args:
            vec1: First sparse vector
            vec2: Second sparse vector
            
        Returns:
            Euclidean distance (non-negative)
        """
        if not vec1 and not vec2:
            return 0.0
        
        # Get all terms from both vectors
        all_terms = set(vec1.keys()) | set(vec2.keys())
        
        if not all_terms:
            return 0.0
        
        # Calculate squared differences
        sum_squared_diff = 0.0
        for term in all_terms:
            v1 = vec1.get(term, 0.0)
            v2 = vec2.get(term, 0.0)
            sum_squared_diff += (v1 - v2) ** 2
        
        return math.sqrt(sum_squared_diff)
    
    @staticmethod
    def manhattan_distance(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        Calculate Manhattan (L1) distance between two sparse vectors.
        
        Args:
            vec1: First sparse vector
            vec2: Second sparse vector
            
        Returns:
            Manhattan distance (non-negative)
        """
        all_terms = set(vec1.keys()) | set(vec2.keys())
        
        if not all_terms:
            return 0.0
        
        return sum(abs(vec1.get(term, 0.0) - vec2.get(term, 0.0)) for term in all_terms)
    
    @staticmethod
    def jaccard_similarity(set1: Set[str], set2: Set[str]) -> float:
        """
        Calculate Jaccard similarity between two sets of terms.
        
        Args:
            set1: First set of terms
            set2: Second set of terms
            
        Returns:
            Jaccard similarity in [0, 1]
        """
        if not set1 and not set2:
            return 1.0
        
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0


# =============================================================================
# PRIORITY QUEUE RETRIEVAL SYSTEM
# =============================================================================

class TopKRetriever:
    """
    Efficient top-K retrieval using a min-heap priority queue.
    
    Maintains the K highest-scoring items seen so far with O(log K)
    insertion time complexity.
    """
    
    def __init__(self, k: int):
        """
        Initialize top-K retriever.
        
        Args:
            k: Number of top results to maintain
        """
        if k <= 0:
            raise ValueError("K must be positive")
        
        self.k = k
        self._heap: List[Tuple[float, str, Any]] = []  # (score, doc_id, result)
        self._seen_ids: Set[str] = set()
    
    def add(self, score: float, doc_id: str, result: Any) -> None:
        """
        Add a candidate result to the priority queue.
        
        Args:
            score: Relevance score (higher is better)
            doc_id: Document identifier for deduplication
            result: The result object to store
        """
        # Skip if already seen
        if doc_id in self._seen_ids:
            return
        
        if len(self._heap) < self.k:
            # Heap not full, add item
            heapq.heappush(self._heap, (score, doc_id, result))
            self._seen_ids.add(doc_id)
        elif score > self._heap[0][0]:
            # Score better than worst in heap, replace
            _, old_id, _ = heapq.heapreplace(self._heap, (score, doc_id, result))
            self._seen_ids.discard(old_id)
            self._seen_ids.add(doc_id)
    
    def get_results(self, descending: bool = True) -> List[Tuple[float, str, Any]]:
        """
        Retrieve sorted results from the priority queue.
        
        Args:
            descending: Sort by score descending (True) or ascending (False)
            
        Returns:
            List of (score, doc_id, result) tuples sorted by score
        """
        results = list(self._heap)
        results.sort(key=lambda x: x[0], reverse=descending)
        return results
    
    def size(self) -> int:
        """Return current number of items in the queue."""
        return len(self._heap)
    
    def clear(self) -> None:
        """Clear the priority queue."""
        self._heap.clear()
        self._seen_ids.clear()


# =============================================================================
# VECTOR DATABASE ENGINE
# =============================================================================

class VectorDatabase:
    """
    Production-grade in-memory vector database for document storage and retrieval.
    
    Features:
    - Multiple vectorization strategies (BM25, TF-IDF)
    - Multiple similarity metrics (Cosine, Euclidean)
    - Efficient top-K retrieval with priority queues
    - Thread-safe operations (when used with appropriate locking)
    - Comprehensive document metadata support
    
    Example:
        >>> db = VectorDatabase(vectorizer_type="bm25")
        >>> docs = [Document("1", "Python programming"), Document("2", "Java coding")]
        >>> db.index_documents(docs)
        >>> results = db.search("python code", top_k=5)
    """
    
    def __init__(self, vectorizer_type: str = "bm25", **vectorizer_kwargs):
        """
        Initialize the vector database.
        
        Args:
            vectorizer_type: Type of vectorizer ("bm25" or "tfidf")
            **vectorizer_kwargs: Additional arguments for vectorizer initialization
        """
        # Initialize vectorizer
        if vectorizer_type.lower() == "bm25":
            self.vectorizer = BM25Vectorizer(**vectorizer_kwargs)
        elif vectorizer_type.lower() == "tfidf":
            self.vectorizer = TFIDFVectorizer(**vectorizer_kwargs)
        else:
            raise ValueError(f"Unknown vectorizer type: {vectorizer_type}")
        
        # Document storage
        self.documents: Dict[str, Document] = {}
        self.doc_vectors: Dict[str, Dict[str, float]] = {}
        
        # Index statistics
        self.total_indexed = 0
        self.is_indexed = False
    
    def index_documents(self, documents: List[Document], rebuild: bool = False) -> int:
        """
        Index a batch of documents into the database.
        
        Args:
            documents: List of Document objects to index
            rebuild: If True, clear existing index before adding
            
        Returns:
            Number of documents successfully indexed
        """
        if rebuild:
            self.clear()
        
        if not documents:
            return 0
        
        # Add documents to storage
        for doc in documents:
            self.documents[doc.doc_id] = doc
        
        # Refit vectorizer on entire corpus
        all_docs = list(self.documents.values())
        self.vectorizer.fit(all_docs)
        
        # Compute vectors for all documents
        for doc in all_docs:
            vector = self.vectorizer.transform(doc)
            self.doc_vectors[doc.doc_id] = vector
        
        self.total_indexed = len(self.documents)
        self.is_indexed = True
        
        return len(documents)
    
    def add_document(self, document: Document) -> bool:
        """
        Add a single document to the index.
        
        Note: This requires refitting the vectorizer, which can be expensive
        for large indices. For bulk additions, use index_documents.
        
        Args:
            document: Document to add
            
        Returns:
            True if successful, False if document already exists
        """
        if document.doc_id in self.documents:
            return False
        
        self.documents[document.doc_id] = document
        
        # Refit vectorizer
        all_docs = list(self.documents.values())
        self.vectorizer.fit(all_docs)
        
        # Recompute all vectors
        for doc in all_docs:
            self.doc_vectors[doc.doc_id] = self.vectorizer.transform(doc)
        
        self.total_indexed = len(self.documents)
        self.is_indexed = True
        
        return True
    
    def remove_document(self, doc_id: str) -> bool:
        """
        Remove a document from the index.
        
        Args:
            doc_id: ID of document to remove
            
        Returns:
            True if document was removed, False if not found
        """
        if doc_id not in self.documents:
            return False
        
        del self.documents[doc_id]
        del self.doc_vectors[doc_id]
        
        # Refit vectorizer on remaining documents
        if self.documents:
            all_docs = list(self.documents.values())
            self.vectorizer.fit(all_docs)
            for doc in all_docs:
                self.doc_vectors[doc.doc_id] = self.vectorizer.transform(doc)
            self.total_indexed = len(self.documents)
        else:
            self.is_indexed = False
            self.total_indexed = 0
        
        return True
    
    def search(self, query: str, top_k: int = 10,
               metric: str = "cosine") -> List[SearchResult]:
        """
        Search for documents matching the query.
        
        Args:
            query: Search query string
            top_k: Maximum number of results to return
            metric: Similarity metric ("cosine" or "euclidean")
            
        Returns:
            List of SearchResult objects ranked by relevance
        """
        if not self.is_indexed:
            raise RuntimeError("Database must be indexed before searching")
        
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        
        # Transform query to vector
        query_vector = self.vectorizer.transform_query(query)
        
        if not query_vector:
            return []
        
        # Initialize priority queue for top-K retrieval
        retriever = TopKRetriever(top_k)
        
        # Score all documents
        for doc_id, doc_vector in self.doc_vectors.items():
            if metric.lower() == "cosine":
                score = SimilarityMetrics.cosine_similarity(query_vector, doc_vector)
            elif metric.lower() == "euclidean":
                # Convert distance to similarity (inverse)
                distance = SimilarityMetrics.euclidean_distance(query_vector, doc_vector)
                score = 1.0 / (1.0 + distance)  # Convert to similarity score
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            if score > 0:
                retriever.add(score, doc_id, self.documents[doc_id])
        
        # Build results with ranking
        results = []
        ranked_items = retriever.get_results(descending=True)
        
        for rank, (score, doc_id, doc) in enumerate(ranked_items, start=1):
            result = SearchResult(
                document=doc,
                score=score,
                rank=rank,
                similarity_metric=metric
            )
            results.append(result)
        
        return results
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Retrieve a document by ID."""
        return self.documents.get(doc_id)
    
    def get_all_documents(self) -> List[Document]:
        """Get all indexed documents."""
        return list(self.documents.values())
    
    def clear(self) -> None:
        """Clear the entire database index."""
        self.documents.clear()
        self.doc_vectors.clear()
        self.total_indexed = 0
        self.is_indexed = False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        vocab_size = len(self.vectorizer.vocab) if self.is_indexed else 0
        return {
            "total_documents": self.total_indexed,
            "vocabulary_size": vocab_size,
            "is_indexed": self.is_indexed,
            "vectorizer_type": type(self.vectorizer).__name__
        }
    
    def __len__(self) -> int:
        """Return number of indexed documents."""
        return self.total_indexed
    
    def __repr__(self) -> str:
        stats = self.get_stats()
        return f"VectorDatabase(documents={stats['total_documents']}, vocab={stats['vocabulary_size']})"


# =============================================================================
# SIMULATION DATASET GENERATOR
# =============================================================================

class DatasetGenerator:
    """Generate realistic simulation datasets for testing and demonstration."""
    
    @staticmethod
    def generate_tech_corpus(num_docs: int = 100) -> List[Document]:
        """
        Generate a corpus of technology-related documents.
        
        Args:
            num_docs: Number of documents to generate
            
        Returns:
            List of Document objects
        """
        topics = [
            ("python", "programming language", "software development", "coding", "scripting"),
            ("machine learning", "artificial intelligence", "neural networks", "deep learning", "AI"),
            ("database", "SQL", "NoSQL", "data storage", "indexing", "queries"),
            ("cloud computing", "AWS", "Azure", "distributed systems", "scalability"),
            ("web development", "frontend", "backend", "API", "REST", "HTTP"),
            ("devops", "CI/CD", "docker", "kubernetes", "deployment", "automation"),
            ("security", "encryption", "authentication", "cybersecurity", "privacy"),
            ("data science", "analytics", "visualization", "statistics", "big data"),
            ("mobile development", "iOS", "Android", "apps", "responsive design"),
            ("blockchain", "cryptocurrency", "smart contracts", "decentralized")
        ]
        
        verbs = ["implements", "uses", "leverages", "builds", "creates", "develops",
                 "optimizes", "deploys", "manages", "integrates", "designs", "analyzes"]
        
        adjectives = ["efficient", "scalable", "robust", "modern", "innovative",
                      "powerful", "fast", "reliable", "secure", "flexible"]
        
        documents = []
        
        for i in range(num_docs):
            topic_group = topics[i % len(topics)]
            main_topic = topic_group[i % len(topic_group)]
            
            # Generate realistic-looking content
            verb = verbs[i % len(verbs)]
            adj1 = adjectives[i % len(adjectives)]
            adj2 = adjectives[(i + 3) % len(adjectives)]
            
            related_terms = [t for t in topic_group if t != main_topic]
            related_str = " ".join(related_terms[:2]) if related_terms else ""
            
            content = f"""
            This article discusses {main_topic} and its applications in modern technology.
            The system {verb} {adj1} solutions for {related_str}. 
            Engineers focus on building {adj2} architectures that handle complex requirements.
            {main_topic} continues to evolve with new methodologies and best practices.
            Implementation requires understanding of core principles and practical experience.
            """
            
            doc = Document(
                doc_id=f"tech_doc_{i:04d}",
                content=content.strip(),
                metadata={
                    "topic": main_topic,
                    "category": "technology",
                    "version": i % 5 + 1
                }
            )
            documents.append(doc)
        
        return documents
    
    @staticmethod
    def generate_news_corpus(num_docs: int = 50) -> List[Document]:
        """Generate news-style documents."""
        categories = ["business", "sports", "health", "science", "entertainment"]
        
        headlines = {
            "business": ["Market reaches new highs", "Startup secures funding", "Economy shows growth"],
            "sports": ["Team wins championship", "Record broken in finals", "Player signs contract"],
            "health": ["New treatment approved", "Study reveals benefits", "Hospital expands services"],
            "science": ["Discovery announced", "Research published", "Experiment succeeds"],
            "entertainment": ["Movie breaks records", "Artist releases album", "Show premieres tonight"]
        }
        
        documents = []
        
        for i in range(num_docs):
            category = categories[i % len(categories)]
            headline = headlines[category][i % len(headlines[category])]
            
            content = f"""
            BREAKING: {headline}. Sources confirm the development today.
            Experts say this {category} news will have significant impact.
            More details expected in coming hours as situation develops.
            Officials are monitoring the situation closely.
            """
            
            doc = Document(
                doc_id=f"news_doc_{i:04d}",
                content=content.strip(),
                metadata={"category": category, "priority": i % 3 + 1}
            )
            documents.append(doc)
        
        return documents


# =============================================================================
# UNIT TESTS
# =============================================================================

class TestTextProcessor(unittest.TestCase):
    """Unit tests for TextProcessor class."""
    
    def setUp(self):
        self.processor = TextProcessor()
    
    def test_tokenize_basic(self):
        """Test basic tokenization."""
        text = "Hello World! This is a test."
        tokens = self.processor.tokenize(text)
        self.assertEqual(tokens, ["hello", "world", "test"])
    
    def test_tokenize_empty(self):
        """Test tokenization of empty string."""
        self.assertEqual(self.processor.tokenize(""), [])
        self.assertEqual(self.processor.tokenize(None), [])
    
    def test_tokenize_preserve_case(self):
        """Test tokenization without lowercase conversion."""
        processor = TextProcessor(lowercase=False, remove_stopwords=False)
        tokens = processor.tokenize("Hello WORLD")
        self.assertEqual(tokens, ["Hello", "WORLD"])
    
    def test_tokenize_keep_stopwords(self):
        """Test tokenization keeping stopwords."""
        processor = TextProcessor(remove_stopwords=False)
        tokens = processor.tokenize("this is the test")
        self.assertIn("this", tokens)
        self.assertIn("is", tokens)
    
    def test_preprocess(self):
        """Test text preprocessing."""
        text = "  Multiple   spaces   here  "
        result = self.processor.preprocess(text)
        self.assertEqual(result, "multiple spaces here")


class TestBM25Vectorizer(unittest.TestCase):
    """Unit tests for BM25Vectorizer class."""
    
    def setUp(self):
        self.documents = [
            Document("1", "The quick brown fox jumps over the lazy dog"),
            Document("2", "Never jump over the lazy dog quickly"),
            Document("3", "A fast brown fox is very quick"),
        ]
        self.vectorizer = BM25Vectorizer(k1=1.5, b=0.75)
    
    def test_fit(self):
        """Test vectorizer fitting."""
        self.vectorizer.fit(self.documents)
        self.assertEqual(self.vectorizer.total_documents, 3)
        self.assertGreater(len(self.vectorizer.vocab), 0)
    
    def test_transform(self):
        """Test document transformation."""
        self.vectorizer.fit(self.documents)
        vector = self.vectorizer.transform(self.documents[0])
        self.assertIsInstance(vector, dict)
        self.assertGreater(len(vector), 0)
        # All scores should be positive
        self.assertTrue(all(score > 0 for score in vector.values()))
    
    def test_transform_query(self):
        """Test query transformation."""
        self.vectorizer.fit(self.documents)
        query_vector = self.vectorizer.transform_query("quick fox")
        self.assertIsInstance(query_vector, dict)
        self.assertIn("quick", query_vector)
        self.assertIn("fox", query_vector)
    
    def test_fit_empty_documents(self):
        """Test fitting on empty document list."""
        with self.assertRaises(ValueError):
            self.vectorizer.fit([])
    
    def test_transform_unfitted(self):
        """Test transformation before fitting."""
        with self.assertRaises(RuntimeError):
            self.vectorizer.transform(self.documents[0])


class TestTFIDFVectorizer(unittest.TestCase):
    """Unit tests for TFIDFVectorizer class."""
    
    def setUp(self):
        self.documents = [
            Document("1", "Python programming language"),
            Document("2", "Java programming language"),
            Document("3", "Python snake animal"),
        ]
        self.vectorizer = TFIDFVectorizer()
    
    def test_fit_and_transform(self):
        """Test TF-IDF fitting and transformation."""
        self.vectorizer.fit(self.documents)
        vector = self.vectorizer.transform(self.documents[0])
        self.assertGreater(len(vector), 0)
    
    def test_idf_discrimination(self):
        """Test that rare terms get higher IDF."""
        self.vectorizer.fit(self.documents)
        
        # "snake" appears only once, should have higher IDF than "programming"
        snake_idf = self.vectorizer._calculate_idf("snake")
        prog_idf = self.vectorizer._calculate_idf("programming")
        
        self.assertGreater(snake_idf, prog_idf)


class TestSimilarityMetrics(unittest.TestCase):
    """Unit tests for SimilarityMetrics class."""
    
    def test_cosine_similarity_identical(self):
        """Test cosine similarity of identical vectors."""
        vec = {"a": 1.0, "b": 2.0}
        sim = SimilarityMetrics.cosine_similarity(vec, vec)
        self.assertAlmostEqual(sim, 1.0, places=5)
    
    def test_cosine_similarity_orthogonal(self):
        """Test cosine similarity of orthogonal vectors."""
        vec1 = {"a": 1.0}
        vec2 = {"b": 1.0}
        sim = SimilarityMetrics.cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(sim, 0.0, places=5)
    
    def test_cosine_similarity_empty(self):
        """Test cosine similarity with empty vectors."""
        self.assertEqual(SimilarityMetrics.cosine_similarity({}, {}), 0.0)
        self.assertEqual(SimilarityMetrics.cosine_similarity({"a": 1}, {}), 0.0)
    
    def test_euclidean_distance_identical(self):
        """Test Euclidean distance of identical vectors."""
        vec = {"a": 1.0, "b": 2.0}
        dist = SimilarityMetrics.euclidean_distance(vec, vec)
        self.assertAlmostEqual(dist, 0.0, places=5)
    
    def test_euclidean_distance_simple(self):
        """Test simple Euclidean distance calculation."""
        vec1 = {"a": 0.0}
        vec2 = {"a": 3.0}
        dist = SimilarityMetrics.euclidean_distance(vec1, vec2)
        self.assertAlmostEqual(dist, 3.0, places=5)
    
    def test_jaccard_similarity(self):
        """Test Jaccard similarity calculation."""
        set1 = {"a", "b", "c"}
        set2 = {"b", "c", "d"}
        sim = SimilarityMetrics.jaccard_similarity(set1, set2)
        self.assertAlmostEqual(sim, 0.5, places=5)  # 2/4 overlap


class TestTopKRetriever(unittest.TestCase):
    """Unit tests for TopKRetriever class."""
    
    def test_basic_retrieval(self):
        """Test basic top-K retrieval."""
        retriever = TopKRetriever(k=3)
        
        retriever.add(0.5, "doc1", "content1")
        retriever.add(0.9, "doc2", "content2")
        retriever.add(0.7, "doc3", "content3")
        retriever.add(0.3, "doc4", "content4")
        
        results = retriever.get_results()
        self.assertEqual(len(results), 3)
        
        # Should be sorted descending
        scores = [r[0] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        
        # Top score should be 0.9
        self.assertAlmostEqual(results[0][0], 0.9, places=5)
    
    def test_deduplication(self):
        """Test that duplicate doc_ids are ignored."""
        retriever = TopKRetriever(k=3)
        
        retriever.add(0.5, "doc1", "content1")
        retriever.add(0.9, "doc1", "updated_content")  # Same ID, should be ignored
        
        self.assertEqual(retriever.size(), 1)
    
    def test_invalid_k(self):
        """Test initialization with invalid K."""
        with self.assertRaises(ValueError):
            TopKRetriever(k=0)
        with self.assertRaises(ValueError):
            TopKRetriever(k=-1)
    
    def test_clear(self):
        """Test clearing the retriever."""
        retriever = TopKRetriever(k=5)
        retriever.add(0.5, "doc1", "content1")
        retriever.add(0.6, "doc2", "content2")
        
        retriever.clear()
        self.assertEqual(retriever.size(), 0)


class TestVectorDatabase(unittest.TestCase):
    """Unit tests for VectorDatabase class."""
    
    def setUp(self):
        self.documents = [
            Document("1", "Machine learning algorithms are powerful"),
            Document("2", "Deep learning neural networks excel at patterns"),
            Document("3", "Traditional programming requires explicit rules"),
            Document("4", "Data science combines statistics and programming"),
        ]
    
    def test_index_documents(self):
        """Test document indexing."""
        db = VectorDatabase(vectorizer_type="bm25")
        count = db.index_documents(self.documents)
        
        self.assertEqual(count, 4)
        self.assertEqual(len(db), 4)
        self.assertTrue(db.is_indexed)
    
    def test_search_cosine(self):
        """Test search with cosine similarity."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        results = db.search("machine learning", top_k=2, metric="cosine")
        
        self.assertLessEqual(len(results), 2)
        self.assertGreater(len(results), 0)
        
        # Results should be ranked
        for i in range(len(results) - 1):
            self.assertGreaterEqual(results[i].score, results[i+1].score)
    
    def test_search_euclidean(self):
        """Test search with Euclidean distance."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        results = db.search("neural networks", top_k=3, metric="euclidean")
        
        self.assertLessEqual(len(results), 3)
    
    def test_search_no_results(self):
        """Test search with no matching terms."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        results = db.search("xyzabc123nonexistent", top_k=5)
        self.assertEqual(len(results), 0)
    
    def test_add_single_document(self):
        """Test adding a single document."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents[:2])
        
        new_doc = Document("new", "Brand new document content")
        success = db.add_document(new_doc)
        
        self.assertTrue(success)
        self.assertEqual(len(db), 3)
    
    def test_add_duplicate_document(self):
        """Test adding duplicate document."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        dup_doc = Document("1", "Duplicate content")
        success = db.add_document(dup_doc)
        
        self.assertFalse(success)
    
    def test_remove_document(self):
        """Test removing a document."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        success = db.remove_document("1")
        self.assertTrue(success)
        self.assertEqual(len(db), 3)
        self.assertIsNone(db.get_document("1"))
    
    def test_remove_nonexistent_document(self):
        """Test removing nonexistent document."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        success = db.remove_document("nonexistent")
        self.assertFalse(success)
    
    def test_get_stats(self):
        """Test database statistics."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        stats = db.get_stats()
        
        self.assertEqual(stats["total_documents"], 4)
        self.assertGreater(stats["vocabulary_size"], 0)
        self.assertTrue(stats["is_indexed"])
    
    def test_clear_database(self):
        """Test clearing the database."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        db.clear()
        
        self.assertEqual(len(db), 0)
        self.assertFalse(db.is_indexed)
    
    def test_tfidf_vectorizer(self):
        """Test with TF-IDF vectorizer."""
        db = VectorDatabase(vectorizer_type="tfidf")
        db.index_documents(self.documents)
        
        results = db.search("programming", top_k=2)
        
        self.assertGreater(len(results), 0)
    
    def test_invalid_vectorizer_type(self):
        """Test initialization with invalid vectorizer type."""
        with self.assertRaises(ValueError):
            VectorDatabase(vectorizer_type="invalid")
    
    def test_invalid_search_metric(self):
        """Test search with invalid metric."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        with self.assertRaises(ValueError):
            db.search("test", metric="invalid")
    
    def test_search_unindexed(self):
        """Test searching before indexing."""
        db = VectorDatabase(vectorizer_type="bm25")
        
        with self.assertRaises(RuntimeError):
            db.search("test")
    
    def test_top_k_validation(self):
        """Test top_k parameter validation."""
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(self.documents)
        
        with self.assertRaises(ValueError):
            db.search("test", top_k=0)
        with self.assertRaises(ValueError):
            db.search("test", top_k=-1)


class TestDatasetGenerator(unittest.TestCase):
    """Unit tests for DatasetGenerator class."""
    
    def test_generate_tech_corpus(self):
        """Test tech corpus generation."""
        docs = DatasetGenerator.generate_tech_corpus(num_docs=50)
        
        self.assertEqual(len(docs), 50)
        
        # Check document structure
        for doc in docs:
            self.assertIsInstance(doc, Document)
            self.assertTrue(doc.doc_id.startswith("tech_doc_"))
            self.assertGreater(len(doc.content), 0)
            self.assertIn("topic", doc.metadata)
    
    def test_generate_news_corpus(self):
        """Test news corpus generation."""
        docs = DatasetGenerator.generate_news_corpus(num_docs=30)
        
        self.assertEqual(len(docs), 30)
        
        for doc in docs:
            self.assertIsInstance(doc, Document)
            self.assertTrue(doc.doc_id.startswith("news_doc_"))
            self.assertIn("category", doc.metadata)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def test_end_to_end_bm25(self):
        """Test complete workflow with BM25."""
        # Generate dataset
        docs = DatasetGenerator.generate_tech_corpus(num_docs=100)
        
        # Create and index database
        db = VectorDatabase(vectorizer_type="bm25", k1=1.5, b=0.75)
        db.index_documents(docs)
        
        # Perform searches
        queries = ["python programming", "machine learning", "database indexing"]
        
        for query in queries:
            results = db.search(query, top_k=5, metric="cosine")
            
            # Verify results structure
            self.assertLessEqual(len(results), 5)
            
            if results:
                # Check ranking order
                for i in range(len(results) - 1):
                    self.assertGreaterEqual(results[i].score, results[i+1].score)
                
                # Check result attributes
                for result in results:
                    self.assertIsInstance(result, SearchResult)
                    self.assertIsNotNone(result.document)
                    self.assertGreater(result.score, 0)
                    self.assertEqual(result.similarity_metric, "cosine")
    
    def test_end_to_end_tfidf(self):
        """Test complete workflow with TF-IDF."""
        docs = DatasetGenerator.generate_news_corpus(num_docs=50)
        
        db = VectorDatabase(vectorizer_type="tfidf")
        db.index_documents(docs)
        
        results = db.search("market economy business", top_k=10, metric="euclidean")
        
        self.assertLessEqual(len(results), 10)
    
    def test_large_scale_indexing(self):
        """Test performance with larger dataset."""
        docs = DatasetGenerator.generate_tech_corpus(num_docs=500)
        
        db = VectorDatabase(vectorizer_type="bm25")
        db.index_documents(docs)
        
        self.assertEqual(len(db), 500)
        
        stats = db.get_stats()
        self.assertGreater(stats["vocabulary_size"], 50)  # Adjusted threshold for generated corpus
        
        # Search should still work efficiently
        results = db.search("cloud computing distributed", top_k=10)
        self.assertLessEqual(len(results), 10)


# =============================================================================
# DEMONSTRATION AND BENCHMARKING
# =============================================================================

def run_demonstration():
    """Run a comprehensive demonstration of the vector database capabilities."""
    
    print("=" * 80)
    print("IN-MEMORY VECTOR DATABASE DEMONSTRATION")
    print("=" * 80)
    print()
    
    # Generate simulation dataset
    print("[1] Generating simulation dataset...")
    tech_docs = DatasetGenerator.generate_tech_corpus(num_docs=150)
    news_docs = DatasetGenerator.generate_news_corpus(num_docs=50)
    all_docs = tech_docs + news_docs
    
    print(f"    Generated {len(tech_docs)} technology documents")
    print(f"    Generated {len(news_docs)} news documents")
    print(f"    Total documents: {len(all_docs)}")
    print()
    
    # Initialize database with BM25
    print("[2] Initializing Vector Database with BM25 vectorizer...")
    db_bm25 = VectorDatabase(vectorizer_type="bm25", k1=1.5, b=0.75)
    
    import time
    start_time = time.time()
    db_bm25.index_documents(all_docs)
    index_time = time.time() - start_time
    
    stats = db_bm25.get_stats()
    print(f"    Indexed {stats['total_documents']} documents in {index_time:.3f}s")
    print(f"    Vocabulary size: {stats['vocabulary_size']} terms")
    print()
    
    # Demonstrate search capabilities
    print("[3] Performing search queries with Cosine Similarity...")
    print("-" * 80)
    
    test_queries = [
        "python programming language development",
        "machine learning artificial intelligence neural networks",
        "database SQL indexing queries optimization",
        "cloud computing distributed systems scalability",
        "market business economy finance growth"
    ]
    
    for i, query in enumerate(test_queries, 1):
        results = db_bm25.search(query, top_k=3, metric="cosine")
        
        print(f"\nQuery {i}: \"{query}\"")
        print(f"Results: {len(results)} matches")
        
        for result in results:
            preview = result.document.content[:80].replace("\n", " ")
            print(f"  [{result.rank}] Score: {result.score:.4f} | ID: {result.document.doc_id}")
            print(f"      Preview: {preview}...")
    
    print()
    print("-" * 80)
    
    # Demonstrate Euclidean distance metric
    print("\n[4] Testing Euclidean Distance metric...")
    query = "deep learning neural networks"
    results_euclidean = db_bm25.search(query, top_k=3, metric="euclidean")
    
    print(f"Query: \"{query}\"")
    for result in results_euclidean:
        print(f"  Rank {result.rank}: {result.document.doc_id} (score: {result.score:.4f})")
    
    # Compare with TF-IDF
    print("\n[5] Comparing with TF-IDF vectorizer...")
    db_tfidf = VectorDatabase(vectorizer_type="tfidf")
    db_tfidf.index_documents(tech_docs[:50])
    
    query = "python software development"
    results_bm25 = db_bm25.search(query, top_k=3)
    results_tfidf = db_tfidf.search(query, top_k=3)
    
    print(f"Query: \"{query}\"")
    print(f"  BM25 results: {[r.document.doc_id for r in results_bm25]}")
    print(f"  TF-IDF results: {[r.document.doc_id for r in results_tfidf]}")
    
    # Performance benchmark
    print("\n[6] Performance Benchmark...")
    
    benchmark_queries = [
        "python machine learning",
        "database optimization",
        "cloud infrastructure"
    ]
    
    bm25_times = []
    for query in benchmark_queries:
        start = time.time()
        for _ in range(10):
            db_bm25.search(query, top_k=10)
        elapsed = (time.time() - start) / 10
        bm25_times.append(elapsed)
    
    avg_time = sum(bm25_times) / len(bm25_times)
    print(f"    Average search time (BM25): {avg_time*1000:.2f}ms per query")
    print(f"    Queries tested: {len(benchmark_queries)}")
    print(f"    Iterations per query: 10")
    
    # Document operations
    print("\n[7] Testing document operations...")
    
    new_doc = Document(
        doc_id="custom_doc_001",
        content="Quantum computing represents the next frontier in computational power",
        metadata={"topic": "quantum", "custom": True}
    )
    
    db_bm25.add_document(new_doc)
    print(f"    Added document: {new_doc.doc_id}")
    print(f"    New total: {len(db_bm25)} documents")
    
    retrieved = db_bm25.get_document("custom_doc_001")
    print(f"    Retrieved document: {retrieved.doc_id if retrieved else 'Not found'}")
    
    db_bm25.remove_document("custom_doc_001")
    print(f"    Removed document, new total: {len(db_bm25)}")
    
    # Final statistics
    print("\n[8] Final Statistics")
    print("-" * 80)
    final_stats = db_bm25.get_stats()
    for key, value in final_stats.items():
        print(f"    {key}: {value}")
    
    print()
    print("=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)


def run_unit_tests():
    """Run all unit tests and report results."""
    print("\n" + "=" * 80)
    print("RUNNING UNIT TESTS")
    print("=" * 80 + "\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestTextProcessor,
        TestBM25Vectorizer,
        TestTFIDFVectorizer,
        TestSimilarityMetrics,
        TestTopKRetriever,
        TestVectorDatabase,
        TestDatasetGenerator,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests with verbosity
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    print("=" * 80 + "\n")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    
    print("\n" + "=" * 80)
    print("VECTOR DATABASE SYSTEM - STARTUP")
    print("=" * 80)
    print(f"Python Version: {sys.version}")
    print(f"External Dependencies: None (Pure Python)")
    print("=" * 80 + "\n")
    
    # Run unit tests first
    tests_passed = run_unit_tests()
    
    if tests_passed:
        # Run demonstration
        run_demonstration()
    else:
        print("\n⚠️  Unit tests failed. Skipping demonstration.")
        sys.exit(1)
