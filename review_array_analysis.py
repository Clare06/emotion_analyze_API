import threading
import pandas as pd
import torch
import numpy as np
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification
import os
from dotenv import load_dotenv
import nltk
from nltk.tokenize import sent_tokenize
from deep_translator import GoogleTranslator
from scipy import stats
from collections import Counter
import re
import warnings
import logging

from predict_emo import OptimizedEmotionPredictor, OPTIMAL_THRESHOLDS, emotion_labels

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class AdvancedReviewAggregator(OptimizedEmotionPredictor):
    """Thread-safe review sentiment aggregator"""

    def __init__(self, model_path=None):
        super().__init__(model_path)

        #  Additional lock for aggregation operations
        self._aggregation_lock = threading.RLock()

        # Emotion intensity weights (your original weights preserved)
        self.EMOTION_WEIGHTS = {
            # Positive emotions
            'joy': 1.0, 'love': 0.95, 'excitement': 0.90, 'gratitude': 0.85,
            'admiration': 0.80, 'optimism': 0.75, 'amusement': 0.70, 'pride': 0.65,
            'caring': 0.60, 'approval': 0.55, 'relief': 0.50, 'desire': 0.45,

            # Negative emotions
            'anger': -1.0, 'disgust': -0.95, 'fear': -0.90, 'grief': -0.85,
            'sadness': -0.80, 'disappointment': -0.75, 'disapproval': -0.70,
            'annoyance': -0.65, 'embarrassment': -0.60, 'nervousness': -0.55,
            'remorse': -0.50,

            # Ambiguous emotions
            'surprise': 0.0, 'confusion': -0.15, 'curiosity': 0.10, 'realization': 0.05,
        }

        # Quality factors
        self.MIN_MEANINGFUL_LENGTH = 5
        self.PARAGRAPH_THRESHOLD = 20
        self.MAX_REVIEW_WEIGHT = 5.0
        self.MIN_REVIEW_WEIGHT = 0.1

    def calculate_review_quality_weight_improved(self, review_text, emotion_count, processing_method):
        """Thread-safe quality weight calculation"""
        with self._aggregation_lock:
            # Thread-safe tokenization
            tokens = self.tokenizer.tokenize(review_text)
            meaningful_tokens = [t for t in tokens if
                                 not t.startswith('##') and t not in ['[CLS]', '[SEP]', '<pad>', '<s>', '</s>']]
            token_count = len(meaningful_tokens)

        sentences = sent_tokenize(review_text)
        sentence_count = len(sentences)

        # Base weight calculation (your original logic preserved)
        if token_count <= 2:
            quality_weight = 0.15
            quality_reason = "Very short review (1-2 tokens)"
        elif token_count <= 5:
            quality_weight = 0.4
            quality_reason = "Short review (3-5 tokens)"
        elif token_count <= 10:
            quality_weight = 0.7
            quality_reason = "Brief review (6-10 tokens)"
        elif token_count <= self.PARAGRAPH_THRESHOLD:
            quality_weight = 1.0
            quality_reason = "Standard review"
        else:
            quality_weight = min(1.5 + np.log10(token_count / self.PARAGRAPH_THRESHOLD), self.MAX_REVIEW_WEIGHT)
            quality_reason = f"Detailed review ({token_count} tokens)"

        bonuses = []
        penalties = []

        # Emotion diversity bonus
        if emotion_count >= 3:
            emotion_bonus = min(0.3, emotion_count * 0.08)
            quality_weight += emotion_bonus
            bonuses.append(f"Emotion diversity (+{emotion_bonus:.2f})")

        # Multi-sentence structure bonus
        if sentence_count >= 2:
            structure_bonus = min(0.25, sentence_count * 0.08)
            quality_weight += structure_bonus
            bonuses.append(f"Multi-sentence (+{structure_bonus:.2f})")

        # Processing method bonus
        if processing_method == 'paragraph_weighted':
            paragraph_bonus = 0.4
            quality_weight += paragraph_bonus
            bonuses.append(f"Paragraph analysis (+{paragraph_bonus:.2f})")

        # Repetition penalty
        words = review_text.lower().split()
        if len(words) > 3:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:
                repetition_penalty = -0.4
                quality_weight += repetition_penalty
                penalties.append(f"Extreme repetition (-{abs(repetition_penalty):.2f})")

        # Apply bounds
        quality_weight = max(self.MIN_REVIEW_WEIGHT, min(quality_weight, self.MAX_REVIEW_WEIGHT))

        return {
            'weight': round(quality_weight, 3),
            'base_reason': quality_reason,
            'bonuses': bonuses,
            'penalties': penalties,
            'token_count': token_count,
            'meaningful_tokens': meaningful_tokens[:10],
            'sentence_count': sentence_count
        }

    def calculate_weighted_sentiment_score(self, emotions_dict, emotion_confidence):
        """Thread-safe sentiment score calculation"""
        with self._aggregation_lock:
            total_weighted_score = 0.0
            total_confidence = 0.0
            emotion_breakdown = {}

            for emotion, probability in emotions_dict.items():
                if emotion in self.EMOTION_WEIGHTS:
                    emotion_weight = self.EMOTION_WEIGHTS[emotion]
                    confidence = emotion_confidence.get(emotion, probability)

                    contribution = emotion_weight * probability * confidence
                    total_weighted_score += contribution
                    total_confidence += confidence

                    emotion_breakdown[emotion] = {
                        'probability': round(probability, 4),
                        'intensity_weight': emotion_weight,
                        'confidence': round(confidence, 4),
                        'contribution': round(contribution, 4)
                    }

            if total_confidence > 0:
                normalized_sentiment = total_weighted_score / total_confidence
            else:
                normalized_sentiment = 0.0

            normalized_sentiment = max(-1.0, min(1.0, normalized_sentiment))

            # Calculate statistics
            positive_emotions = [e for e, w in self.EMOTION_WEIGHTS.items() if w > 0]
            negative_emotions = [e for e, w in self.EMOTION_WEIGHTS.items() if w < 0]
            ambiguous_emotions = [e for e, w in self.EMOTION_WEIGHTS.items() if w == 0]

            positive_count = sum(1 for e in emotions_dict.keys() if e in positive_emotions)
            negative_count = sum(1 for e in emotions_dict.keys() if e in negative_emotions)
            ambiguous_count = sum(1 for e in emotions_dict.keys() if e in ambiguous_emotions)

            return {
                'weighted_sentiment_score': round(normalized_sentiment, 4),
                'emotion_breakdown': emotion_breakdown,
                'sentiment_stats': {
                    'positive_emotions': positive_count,
                    'negative_emotions': negative_count,
                    'ambiguous_emotions': ambiguous_count,
                    'total_confidence': round(total_confidence, 4),
                    'raw_weighted_score': round(total_weighted_score, 4)
                }
            }

    def improved_outlier_detection(self, reviews_data, method='confidence_based'):
        """Thread-safe outlier detection"""
        if len(reviews_data) < 4:
            return {
                'outlier_indices': [],
                'method': 'insufficient_data',
                'total_reviews': len(reviews_data),
                'outliers_detected': 0
            }

        outlier_indices = []

        if method == 'confidence_based':
            confidences = []
            for i, review_data in enumerate(reviews_data):
                emotions = review_data.get('sentiment_analysis', {}).get('emotion_breakdown', {})
                if emotions:
                    avg_confidence = np.mean([data['confidence'] for data in emotions.values()])
                    confidences.append((i, avg_confidence))
                else:
                    confidences.append((i, 0.0))

            confidence_scores = [conf for _, conf in confidences]
            if len(confidence_scores) > 1:
                threshold = np.percentile(confidence_scores, 10)
                outlier_indices = [i for i, conf in confidences if conf < threshold and conf < 0.3]

        elif method == 'quality_based':
            quality_weights = [review.get('quality_weight_info', {}).get('weight', 1.0)
                               for review in reviews_data]
            threshold = np.percentile(quality_weights, 5)
            outlier_indices = [i for i, weight in enumerate(quality_weights)
                               if weight < threshold and weight < 0.2]

        return {
            'outlier_indices': outlier_indices,
            'method': method,
            'total_reviews': len(reviews_data),
            'outliers_detected': len(outlier_indices),
            'outlier_percentage': round(len(outlier_indices) / len(reviews_data) * 100, 2) if reviews_data else 0
        }

    def aggregate_reviews_sentiment(self, reviews,
                                    return_detailed=True,
                                    outlier_detection=True,
                                    min_confidence=0.0,
                                    translation=False):
        """
         MAIN THREAD-SAFE AGGREGATION FUNCTION

        This function is now completely thread-safe and includes detailed logging.
        """
        thread_id = threading.current_thread().ident

        if not reviews or len(reviews) == 0:
            return {'error': 'No reviews provided'}

        logger.info(f"- Thread {thread_id} - Processing {len(reviews)} reviews")

        individual_results = []
        all_sentiment_scores = []
        all_quality_weights = []
        all_emotions_aggregated = Counter()
        processing_stats = {'paragraph_mode': 0, 'single_text_mode': 0, 'errors': 0}

        # UPDATED: Batch processing for efficiency
        batch_size = self.default_batch_size  # Use configurable batch size from init
        for batch_start in range(0, len(reviews), batch_size):
            batch_reviews = reviews[batch_start:batch_start + batch_size]
            # Batch predict (new call to batch method)
            batch_probs = self.predict_batch_emotion_thread_safe(batch_reviews)

            for j, (review, probs) in enumerate(zip(batch_reviews, batch_probs)):
                i = batch_start + j  # Global index
                logger.debug(f"- Thread {thread_id} - Processing review {i + 1}/{len(reviews)}")

                try:
                    # Note: For batch, we use probs directly (from batch prediction)
                    # Extract emotions safely (adapted from predict_single_text logic)
                    predicted_emotions = []
                    emotion_scores = {}
                    for k, emotion in enumerate(emotion_labels):
                        prob = probs[k]
                        threshold = OPTIMAL_THRESHOLDS[emotion]
                        emotion_scores[emotion] = {
                            'probability': float(prob),
                            'threshold': threshold,
                            'predicted': bool(prob > threshold and prob >= min_confidence)
                        }
                        if prob > threshold and prob >= min_confidence:
                            predicted_emotions.append(emotion)

                    result = {
                        'predicted_emotions': predicted_emotions,
                        'emotion_count': len(predicted_emotions),
                        'detailed_scores': emotion_scores,
                        'processing_method': 'single_text'  # Default for batch; override if needed
                    }

                    # Track processing method (simplified for batch)
                    processing_stats['single_text_mode'] += 1

                    emotions = {emotion: scores['probability']
                                for emotion, scores in emotion_scores.items()
                                if scores['predicted']}
                    emotion_confidence = {emotion: scores['probability']
                                          for emotion, scores in emotion_scores.items()}

                    # Thread-safe quality calculation
                    quality_info = self.calculate_review_quality_weight_improved(
                        review,
                        result['emotion_count'],
                        result.get('processing_method', 'single_text')
                    )

                    # Thread-safe sentiment calculation
                    sentiment_analysis = self.calculate_weighted_sentiment_score(emotions, emotion_confidence)

                    individual_result = {
                        'review_index': i,
                        'review_text': review,
                        'review_preview': review[:100] + '...' if len(review) > 100 else review,
                        'processing_method': result.get('processing_method', 'single_text'),
                        'emotions_detected': result['predicted_emotions'],
                        'emotion_count': result['emotion_count'],
                        'quality_weight_info': quality_info,
                        'sentiment_analysis': sentiment_analysis,
                        'original_sentiment': result.get('sentiment_analysis', {}),
                        'thread_id': thread_id  # For debugging
                    }

                    individual_results.append(individual_result)
                    all_sentiment_scores.append(sentiment_analysis['weighted_sentiment_score'])
                    all_quality_weights.append(quality_info['weight'])

                    # Aggregate emotions (thread-safe)
                    with self._aggregation_lock:
                        for emotion in result['predicted_emotions']:
                            all_emotions_aggregated[emotion] += quality_info['weight']

                except Exception as e:
                    logger.error(f" Thread {thread_id} - Error processing review {i + 1}: {str(e)}")
                    processing_stats['errors'] += 1
                    continue

        if len(individual_results) == 0:
            return {'error': 'No reviews could be processed successfully'}

        logger.info(f" Thread {thread_id} - Successfully processed {len(individual_results)} reviews")

        # Thread-safe outlier detection
        outlier_info = {}
        final_sentiment_scores = all_sentiment_scores.copy()
        final_quality_weights = all_quality_weights.copy()

        if outlier_detection and len(all_sentiment_scores) >= 4:
            outlier_info = self.improved_outlier_detection(individual_results, method='confidence_based')

            if outlier_info['outliers_detected'] > 0:
                logger.info(f" Thread {thread_id} - Detected {outlier_info['outliers_detected']} outliers")

                for outlier_idx in outlier_info['outlier_indices']:
                    if outlier_idx < len(final_quality_weights):
                        original_weight = final_quality_weights[outlier_idx]
                        final_quality_weights[outlier_idx] *= 0.3
                        individual_results[outlier_idx]['outlier_status'] = {
                            'is_outlier': True,
                            'original_weight': original_weight,
                            'reduced_weight': final_quality_weights[outlier_idx],
                            'outlier_method': outlier_info['method']
                        }

        # Calculate final aggregated sentiment (thread-safe)
        with self._aggregation_lock:
            if len(final_sentiment_scores) > 0:
                weighted_sum = sum(
                    score * weight for score, weight in zip(final_sentiment_scores, final_quality_weights))
                total_weight = sum(final_quality_weights)
                final_aggregated_sentiment = weighted_sum / total_weight if total_weight > 0 else 0.0
                final_aggregated_sentiment = max(-1.0, min(1.0, final_aggregated_sentiment))
            else:
                final_aggregated_sentiment = 0.0

        # Calculate confidence and categorization
        score_std = np.std(all_sentiment_scores) if len(all_sentiment_scores) > 1 else 0.0
        confidence_score = max(0.0, 1.0 - (score_std * 2))

        top_6_emotions = [emotion for emotion, count in all_emotions_aggregated.most_common(6)]

        if final_aggregated_sentiment > 0.1:
            sentiment_category = 'Positive'
        elif final_aggregated_sentiment < -0.1:
            sentiment_category = 'Negative'
        else:
            sentiment_category = 'Neutral'

        abs_sentiment = abs(final_aggregated_sentiment)
        if abs_sentiment > 0.7:
            intensity = 'Very Strong'
        elif abs_sentiment > 0.5:
            intensity = 'Strong'
        elif abs_sentiment > 0.3:
            intensity = 'Moderate'
        else:
            intensity = 'Mild'

        # Build final result
        aggregated_result = {
            'final_sentiment_score': round(final_aggregated_sentiment, 4),
            'sentiment_category': sentiment_category,
            'intensity': intensity,
            'confidence_score': round(confidence_score, 4),
            'top_6_emotions': top_6_emotions,
            'total_reviews_processed': len(individual_results),
            'emotion_distribution': dict(all_emotions_aggregated.most_common(10)),
            'sentiment_statistics': {
                'mean_sentiment': round(np.mean(all_sentiment_scores), 4),
                'median_sentiment': round(np.median(all_sentiment_scores), 4),
                'std_sentiment': round(score_std, 4),
                'min_sentiment': round(np.min(all_sentiment_scores), 4),
                'max_sentiment': round(np.max(all_sentiment_scores), 4),
                'quality_weight_stats': {
                    'mean_weight': round(np.mean(all_quality_weights), 4),
                    'total_weight': round(sum(all_quality_weights), 4)
                }
            },
            'processing_stats': processing_stats,
            'outlier_analysis': outlier_info,
            'individual_reviews': individual_results if return_detailed else f"{len(individual_results)} reviews processed",
            'thread_id': thread_id  # For debugging
        }

        logger.info(f" Thread {thread_id} - Final sentiment: {final_aggregated_sentiment:.4f} ({sentiment_category})")

        return aggregated_result


def analyze_array_reviews(reviews_list):
    """Thread-safe convenience function"""
    aggregator = AdvancedReviewAggregator()
    return aggregator.aggregate_reviews_sentiment(
        reviews=reviews_list,
        return_detailed=True,
        outlier_detection=True,
        min_confidence=0.0
    )