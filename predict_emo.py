import threading
from typing import List

import pandas as pd
import torch
import numpy as np
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification
import os
from dotenv import load_dotenv
import nltk
from nltk.tokenize import sent_tokenize
from deep_translator import GoogleTranslator
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# - Torch Optimizations for GPU (Added for better performance and VRAM usage)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True  # Auto-optimizes for your GPU
    torch.backends.cudnn.enabled = True
    torch.backends.cuda.matmul.allow_tf32 = True  # Faster matmul on Ampere GPUs like RTX 4050

# Emotion labels with their optimal thresholds
OPTIMAL_THRESHOLDS = {
  "admiration": 0.35,
  "amusement": 0.35,
  "anger": 0.25,
  "annoyance": 0.15000000000000002,
  "approval": 0.30000000000000004,
  "caring": 0.25,
  "confusion": 0.2,
  "curiosity": 0.30000000000000004,
  "desire": 0.2,
  "disappointment": 0.25,
  "disapproval": 0.2,
  "disgust": 0.25,
  "embarrassment": 0.2,
  "excitement": 0.30000000000000004,
  "fear": 0.4,
  "gratitude": 0.45000000000000007,
  "grief": 0.15000000000000002,
  "joy": 0.25,
  "love": 0.35,
  "nervousness": 0.25,
  "optimism": 0.4,
  "pride": 0.15000000000000002,
  "realization": 0.15000000000000002,
  "relief": 0.55,
  "remorse": 0.35,
  "sadness": 0.25,
  "surprise": 0.25
}

emotion_labels = list(OPTIMAL_THRESHOLDS.keys())


class OptimizedEmotionPredictor:
    """Thread-safe emotion prediction with proper resource management"""

    def __init__(self, model_path=None, default_batch_size=8):
        if model_path is None:
            model_path = os.getenv("MODEL_PATH")
            if not model_path:
                model_path = os.path.abspath("D:\\Academics\\FYP\\WorkFlow\\SentimentScorerAPI")

        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.default_batch_size = default_batch_size

        # 🔒 CRITICAL: Single lock for ALL model operations
        self._model_lock = threading.RLock()  # Reentrant lock

        # Thread-local storage for batch processing optimization
        self._thread_local = threading.local()

        self.load_model()

    def load_model(self):
        """Load model with proper error handling"""
        logger.info(f"- Loading model from: {self.model_path}")

        try:
            # Load tokenizer first
            self.tokenizer = XLMRobertaTokenizer.from_pretrained(self.model_path)
            logger.info("- Tokenizer loaded successfully!")

            # Load model with multiple fallback strategies
            model_loaded = False
            strategies = [
                {"use_safetensors": True, "local_files_only": True, "trust_remote_code": False},
                {"local_files_only": True},
                {},  # No restrictions
                {"device_map": "auto" if torch.cuda.is_available() else None,
                 "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
            ]

            for i, kwargs in enumerate(strategies, 1):
                try:
                    self.model = XLMRobertaForSequenceClassification.from_pretrained(
                        self.model_path, **kwargs
                    )
                    logger.info(f"- Model loaded with strategy {i}!")
                    model_loaded = True
                    break
                except Exception as e:
                    logger.warning(f"- Strategy {i} failed: {str(e)}")

            if not model_loaded:
                raise Exception("All model loading strategies failed!")

            self.model.to(device)
            self.model.eval()

            # - CRITICAL: Disable gradient computation globally
            torch.set_grad_enabled(False)

            logger.info(f"- Model loaded on {device} and ready for inference!")

        except Exception as e:
            logger.error(f"- Model loading failed: {str(e)}")
            raise

    def predict_sentence_emotion_thread_safe(self, text):
        """
        🔒 COMPLETELY THREAD-SAFE MODEL INFERENCE

        This is the CORE function that was causing race conditions.
        Now it's 100% thread-safe with proper locking.
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return np.zeros(len(emotion_labels))

        try:
            # 🔒 LOCK EVERYTHING: Tokenization + Model Inference
            with self._model_lock:
                # Add thread info for debugging
                thread_id = threading.current_thread().ident
                logger.debug(f"- Thread {thread_id} processing: {text[:50]}...")

                start_time = time.time()

                # Tokenization (NOT thread-safe without lock)
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors="pt"
                )

                input_ids = encoding['input_ids'].to(device)
                attention_mask = encoding['attention_mask'].to(device)

                # Model inference (NOT thread-safe without lock)
                with torch.no_grad():  # Extra safety
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    probabilities = torch.sigmoid(logits).cpu().numpy()[0]

                # Clean up GPU memory
                del input_ids, attention_mask, outputs, logits
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                inference_time = time.time() - start_time
                logger.debug(f"- Thread {thread_id} completed in {inference_time:.3f}s")

                return probabilities

        except Exception as e:
            thread_id = threading.current_thread().ident
            logger.error(f"- Thread {thread_id} inference error: {str(e)}")
            return np.zeros(len(emotion_labels))

    # 🔒 NEW: Batch prediction method (thread-safe, uses more VRAM for speed)
    def predict_batch_emotion_thread_safe(self, texts: List[str]) -> List[np.ndarray]:
        """Batch prediction for multiple texts - uses more VRAM for speed"""
        if not texts:
            return []

        with self._model_lock:
            # Add thread info for debugging
            thread_id = threading.current_thread().ident
            logger.debug(f"- Thread {thread_id} batch processing {len(texts)} texts")

            start_time = time.time()

            # Tokenize batch
            encoding = self.tokenizer(
                texts,
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors="pt"
            )
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)

            # Model inference
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probabilities = torch.sigmoid(logits).cpu().numpy()  # [batch_size, 27]

            # Clean up
            del input_ids, attention_mask, outputs, logits
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            inference_time = time.time() - start_time
            logger.debug(f"- Thread {thread_id} batch completed in {inference_time:.3f}s")

            return [probs for probs in probabilities]  # List of arrays

    def predict_sentence_emotion(self, text):
        """Wrapper for backward compatibility"""
        return self.predict_sentence_emotion_thread_safe(text)

    def translate_tamil_to_english(self, text):
        """Thread-safe translation"""
        try:
            translated = GoogleTranslator(source='ta', target='en').translate(text)
            return translated
        except Exception as e:
            logger.warning(f"- Translation failed: {e}")
            return text

    def split_into_sentences(self, text, max_token_length=512):
        """Split text into sentences while respecting token limits"""
        sentences = sent_tokenize(text.strip())
        result = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_token_length:
                current_chunk += (" " + sentence) if current_chunk else sentence
            else:
                if current_chunk:
                    result.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            result.append(current_chunk.strip())

        return result

    def predict_single_text(self, text, return_probabilities=False, min_confidence=0.0):
        """Thread-safe single text prediction"""
        if not isinstance(text, str) or len(text.strip()) == 0:
            return {"error": "Invalid input text"}

        probabilities = self.predict_sentence_emotion_thread_safe(text)

        predicted_emotions = []
        emotion_scores = {}

        for i, emotion in enumerate(emotion_labels):
            prob = probabilities[i]
            threshold = OPTIMAL_THRESHOLDS[emotion]

            emotion_scores[emotion] = {
                'probability': float(prob),
                'threshold': threshold,
                'predicted': bool(prob > threshold and prob >= min_confidence)
            }

            if prob > threshold and prob >= min_confidence:
                predicted_emotions.append(emotion)

        result = {
            'text': text,
            'predicted_emotions': predicted_emotions,
            'emotion_count': len(predicted_emotions)
        }

        if return_probabilities:
            result['detailed_scores'] = emotion_scores
            result['top_5_emotions'] = self._get_top_emotions(emotion_scores, top_k=5)

        return result

    def predict_paragraph_emotions(self, paragraph, verbose=True, translation=False):
        """Thread-safe paragraph emotion prediction"""
        thread_id = threading.current_thread().ident

        if translation:
            paragraph = self.translate_tamil_to_english(paragraph)
            if verbose:
                logger.info(f"- Thread {thread_id} - Translated text: {paragraph}")

        sentences = self.split_into_sentences(paragraph)
        all_probs = []
        token_counts = []
        max_token_length = 512

        if verbose:
            logger.info(f"📘 Thread {thread_id} - Processing {len(sentences)} sentences")

        for i, sent in enumerate(sentences):
            # Use thread-safe tokenization
            with self._model_lock:
                tokens = self.tokenizer.tokenize(sent)

            token_count = min(len(tokens), max_token_length)
            token_counts.append(token_count)

            # Thread-safe prediction
            probs = self.predict_sentence_emotion_thread_safe(sent)
            all_probs.append(probs)

            if verbose:
                top_indices = probs.argsort()[-3:][::-1]
                logger.debug(f"🔹 Thread {thread_id} - Sentence {i + 1} ({token_count} tokens)")

        # Calculate weighted averages (thread-safe)
        total_tokens = sum(token_counts)
        weighted_probs = np.zeros(len(emotion_labels))

        for i in range(len(all_probs)):
            weighted_probs += all_probs[i] * token_counts[i]

        avg_probs = weighted_probs / total_tokens

        # Hybrid weighting
        hybrid_probs = np.zeros(len(emotion_labels))
        total_weight = 0

        for i in range(len(all_probs)):
            intensity_factor = 1 + np.max(all_probs[i])
            weight = token_counts[i] * intensity_factor
            hybrid_probs += all_probs[i] * weight
            total_weight += weight

        hybrid_probs /= total_weight

        # Apply thresholds
        filtered_emotions = {}
        predicted_emotions = []

        for idx in np.argsort(hybrid_probs)[::-1]:
            emotion = emotion_labels[idx]
            score = hybrid_probs[idx]
            threshold = OPTIMAL_THRESHOLDS.get(emotion, 0.5)

            if score >= threshold:
                filtered_emotions[emotion] = round(score, 4)
                predicted_emotions.append(emotion)

        sentiment_analysis = self._calculate_sentiment_analysis(filtered_emotions, hybrid_probs)

        return {
            'text': paragraph,
            'sentences': sentences,
            'sentence_count': len(sentences),
            'total_tokens': total_tokens,
            'predicted_emotions': predicted_emotions,
            'emotion_count': len(predicted_emotions),
            'filtered_emotions': filtered_emotions,
            'all_probabilities': {emotion_labels[i]: round(hybrid_probs[i], 4) for i in range(len(emotion_labels))},
            'sentiment_analysis': sentiment_analysis,
            'processing_method': 'paragraph_weighted',
            'thread_id': thread_id  # For debugging
        }

    def analyze_text_detailed(self, text, use_paragraph_mode=None):
        """Thread-safe detailed analysis"""
        thread_id = threading.current_thread().ident

        if use_paragraph_mode is None:
            word_count = len(text.split())
            sentence_count = len(sent_tokenize(text))
            use_paragraph_mode = word_count > 20 or sentence_count > 2

        logger.debug(f"- Thread {thread_id} - Analyzing text (paragraph_mode: {use_paragraph_mode})")

        if use_paragraph_mode:
            return self.predict_paragraph_emotions(text, verbose=False)
        else:
            result = self.predict_single_text(text, return_probabilities=True)

            if 'error' in result:
                return result

            # Add sentiment analysis
            detailed_scores = result['detailed_scores']
            all_probs = np.array([scores['probability'] for scores in detailed_scores.values()])
            filtered_emotions = {emotion: scores['probability']
                                 for emotion, scores in detailed_scores.items()
                                 if scores['predicted']}

            sentiment_analysis = self._calculate_sentiment_analysis(filtered_emotions, all_probs)
            result['sentiment_analysis'] = sentiment_analysis
            result['thread_id'] = thread_id

            return result

    def _get_top_emotions(self, emotion_scores, top_k=5):
        """Get top K emotions by probability"""
        sorted_emotions = sorted(
            emotion_scores.items(),
            key=lambda x: x[1]['probability'],
            reverse=True
        )

        return [
            {
                'emotion': emotion,
                'probability': scores['probability'],
                'threshold': scores['threshold'],
                'predicted': scores['predicted']
            }
            for emotion, scores in sorted_emotions[:top_k]
        ]

    def _calculate_sentiment_analysis(self, filtered_emotions, all_probabilities):
        """Calculate sentiment analysis"""
        positive_emotions = ['admiration', 'amusement', 'approval', 'caring', 'excitement',
                             'gratitude', 'joy', 'love', 'optimism', 'pride', 'relief']
        negative_emotions = ['anger', 'annoyance', 'disappointment', 'disapproval', 'disgust',
                             'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness']

        positive_score = sum(all_probabilities[i] for i, emotion in enumerate(emotion_labels)
                             if emotion in positive_emotions and emotion in filtered_emotions)
        negative_score = sum(all_probabilities[i] for i, emotion in enumerate(emotion_labels)
                             if emotion in negative_emotions and emotion in filtered_emotions)

        if positive_score > negative_score:
            sentiment = "Positive"
        elif negative_score > positive_score:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        max_prob = max(all_probabilities) if len(all_probabilities) > 0 else 0
        if max_prob > 0.8:
            intensity = "Very High"
        elif max_prob > 0.6:
            intensity = "High"
        elif max_prob > 0.4:
            intensity = "Medium"
        else:
            intensity = "Low"

        return {
            'overall_sentiment': sentiment,
            'positive_score': round(positive_score, 3),
            'negative_score': round(negative_score, 3),
            'emotion_intensity': intensity,
            'max_probability': round(max_prob, 3)
        }