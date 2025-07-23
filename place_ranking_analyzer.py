import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import math
import numpy as np
from scipy import stats
import time
import logging
from review_array_analysis import AdvancedReviewAggregator

logger = logging.getLogger(__name__)


@dataclass
class PlaceReviewData:
    """Data structure for place reviews"""
    place_id: str
    reviews: List[str]
    review_count: int


class PlaceRankingAnalyzer:
    """
    🚀 FIXED CONCURRENT PLACE ANALYZER

    Now properly manages shared resources and prevents race conditions.
    """

    def __init__(self, aggregator_instance=None, max_workers=3):
        """
        Initialize with proper resource management

        Args:
            aggregator_instance: SHARED instance (thread-safe now!)
            max_workers: Reduced for RTX 4050 6GB safety
        """
        # 🔥 CRITICAL: Use SHARED aggregator instance (now thread-safe)
        self.aggregator = aggregator_instance or AdvancedReviewAggregator()
        self.max_workers = min(max_workers, 4)  # Conservative for GPU memory

        # Statistical parameters
        self.MIN_REVIEWS_FOR_CONFIDENCE = 5
        self.CONFIDENCE_LEVEL = 0.95
        self.BAYESIAN_PRIOR_REVIEWS = 10
        self.BAYESIAN_PRIOR_SCORE = 0.0

        logger.info(f"🔧 PlaceRankingAnalyzer initialized with {self.max_workers} workers")

    def analyze_place_reviews_concurrent(self, places_data: List[Dict[str, Any]],
                                         ranking_method='wilson_score',
                                         return_detailed=True) -> Dict[str, Any]:
        """
        🚀 MAIN CONCURRENT ANALYSIS - NOW THREAD-SAFE!
        """
        if not places_data:
            return {'error': 'No places data provided'}

        logger.info(f"🏢 Analyzing {len(places_data)} places concurrently with {self.max_workers} workers")
        logger.info(f"📊 Ranking method: {ranking_method}")

        # Prepare data
        place_review_objects = []
        for place_data in places_data:
            place_obj = PlaceReviewData(
                place_id=place_data['place_id'],
                reviews=place_data['reviews'],
                review_count=len(place_data['reviews'])
            )
            place_review_objects.append(place_obj)

        # Log review distribution
        review_counts = [p.review_count for p in place_review_objects]
        logger.info(f"📈 Review distribution - Min: {min(review_counts)}, Max: {max(review_counts)}, "
                    f"Mean: {np.mean(review_counts):.1f}")

        # 🔥 FIXED CONCURRENT ANALYSIS
        start_time = time.time()
        analyzed_places = self._concurrent_analyze_places_fixed(place_review_objects)
        analysis_time = time.time() - start_time

        if not analyzed_places:
            return {'error': 'No places could be analyzed successfully'}

        logger.info(f"⚡ Analysis completed in {analysis_time:.2f} seconds")

        # Apply statistical ranking
        ranked_places = self._apply_statistical_ranking(analyzed_places, ranking_method)
        overall_stats = self._calculate_overall_statistics(analyzed_places)

        result = {
            'ranked_places': ranked_places,
            'total_places_analyzed': len(analyzed_places),
            'ranking_method': ranking_method,
            'analysis_time_seconds': round(analysis_time, 2),
            'overall_statistics': overall_stats,
            'review_distribution_stats': {
                'total_reviews': sum(review_counts),
                'min_reviews_per_place': min(review_counts),
                'max_reviews_per_place': max(review_counts),
                'mean_reviews_per_place': round(np.mean(review_counts), 1),
                'median_reviews_per_place': round(np.median(review_counts), 1),
                'places_with_low_reviews': sum(1 for c in review_counts if c < self.MIN_REVIEWS_FOR_CONFIDENCE)
            },
            'detailed_analysis': analyzed_places if return_detailed else f"{len(analyzed_places)} places analyzed",
            'concurrent_workers_used': self.max_workers
        }

        # Log top results
        logger.info(f"\n🏆 TOP 5 PLACES ({ranking_method}):")
        for i, place in enumerate(ranked_places[:5], 1):
            conf_display = f" (±{place.get('confidence_margin', 0):.3f})" if 'confidence_margin' in place else ""
            logger.info(f"   {i}. {place['place_id']}: {place['final_score']:.4f}{conf_display} "
                        f"({place['review_count']} reviews)")

        return result

    def _concurrent_analyze_places_fixed(self, place_objects: List[PlaceReviewData]) -> List[Dict[str, Any]]:
        """
        🔧 FIXED CONCURRENT ANALYSIS

        Now properly handles shared resources and prevents race conditions.
        """
        analyzed_places = []

        # 🔥 KEY FIX: Use ThreadPoolExecutor properly with shared aggregator
        with ThreadPoolExecutor(max_workers=self.max_workers,
                                thread_name_prefix="PlaceAnalyzer") as executor:

            # Submit all tasks with better error handling
            future_to_place = {}
            for place_obj in place_objects:
                future = executor.submit(self._analyze_single_place_safe, place_obj)
                future_to_place[future] = place_obj

            logger.info(f"📤 Submitted {len(future_to_place)} analysis tasks")

            # Collect results with proper error handling
            completed_count = 0
            for future in as_completed(future_to_place):
                place_obj = future_to_place[future]
                completed_count += 1

                logger.debug(f"📍 Completed {completed_count}/{len(place_objects)}: {place_obj.place_id}")

                try:
                    result = future.result(timeout=120)  # 2-minute timeout per place
                    if result and 'error' not in result:
                        analyzed_places.append(result)
                        logger.debug(f"✅ Successfully analyzed {place_obj.place_id}")
                    else:
                        logger.warning(
                            f"⚠️ Failed to analyze {place_obj.place_id}: {result.get('error', 'Unknown error')}")

                except Exception as e:
                    logger.error(f"❌ Exception analyzing {place_obj.place_id}: {str(e)}")

        logger.info(f"✅ Successfully analyzed {len(analyzed_places)}/{len(place_objects)} places")
        return analyzed_places

    def _analyze_single_place_safe(self, place_obj: PlaceReviewData) -> Dict[str, Any]:
        """
        🔒 THREAD-SAFE SINGLE PLACE ANALYSIS

        Now properly uses the shared thread-safe aggregator.
        """
        thread_id = threading.current_thread().ident

        try:
            logger.debug(f"🧵 Thread {thread_id} - Starting analysis of {place_obj.place_id}")
            start_time = time.time()

            # 🔥 FIXED: Use thread-safe aggregator method
            analysis_result = self.aggregator.aggregate_reviews_sentiment(
                reviews=place_obj.reviews,
                return_detailed=False,  # Memory optimization
                outlier_detection=True,
                min_confidence=0.0
            )

            if 'error' in analysis_result:
                logger.error(
                    f"❌ Thread {thread_id} - Analysis failed for {place_obj.place_id}: {analysis_result['error']}")
                return {'error': f"Analysis failed for {place_obj.place_id}"}

            base_score = analysis_result['final_sentiment_score']
            confidence_score = analysis_result['confidence_score']

            # Calculate additional metrics
            additional_metrics = self._calculate_additional_metrics(
                place_obj, base_score, confidence_score, analysis_result
            )

            analysis_time = time.time() - start_time
            logger.debug(f"✅ Thread {thread_id} - Completed {place_obj.place_id} in {analysis_time:.2f}s")

            return {
                'place_id': place_obj.place_id,
                'review_count': place_obj.review_count,
                'base_sentiment_score': base_score,
                'confidence_score': confidence_score,
                'sentiment_category': analysis_result['sentiment_category'],
                'intensity': analysis_result['intensity'],
                'top_emotions': analysis_result['top_6_emotions'],
                'processing_stats': analysis_result['processing_stats'],
                'thread_id': thread_id,  # For debugging
                'analysis_time': round(analysis_time, 3),
                **additional_metrics,
                'full_analysis': analysis_result
            }

        except Exception as e:
            logger.error(f"❌ Thread {thread_id} - Exception analyzing {place_obj.place_id}: {str(e)}")
            return {'error': f"Exception analyzing {place_obj.place_id}: {str(e)}"}

    def _calculate_additional_metrics(self, place_obj: PlaceReviewData,
                                      base_score: float, confidence_score: float,
                                      analysis_result: Dict) -> Dict[str, Any]:
        """Calculate statistical metrics for ranking"""
        review_count = place_obj.review_count

        sample_size_factor = min(1.0, review_count / 50)
        standard_error = 0.3 / math.sqrt(max(review_count, 1))
        z_score = 1.96
        margin_of_error = z_score * standard_error

        positive_threshold = 0.1
        successes = 1 if base_score > positive_threshold else 0
        wilson_score = self._calculate_wilson_score(successes, 1, 0.95)

        return {
            'sample_size_factor': round(sample_size_factor, 3),
            'standard_error': round(standard_error, 4),
            'confidence_margin': round(margin_of_error, 4),
            'confidence_lower': round(base_score - margin_of_error, 4),
            'confidence_upper': round(base_score + margin_of_error, 4),
            'wilson_score': round(wilson_score, 4),
            'statistical_confidence': 'high' if review_count >= self.MIN_REVIEWS_FOR_CONFIDENCE else 'low'
        }

    def _apply_statistical_ranking(self, analyzed_places: List[Dict], method: str) -> List[Dict]:
        """Apply statistical ranking methods"""
        logger.info(f"📊 Applying {method} ranking to {len(analyzed_places)} places")

        if method == 'wilson_score':
            return self._wilson_score_ranking(analyzed_places)
        elif method == 'bayesian':
            return self._bayesian_ranking(analyzed_places)
        elif method == 'confidence_weighted':
            return self._confidence_weighted_ranking(analyzed_places)
        elif method == 'hybrid':
            return self._hybrid_ranking(analyzed_places)
        else:
            logger.warning("⚠️ Unknown ranking method, using simple sort")
            return sorted(analyzed_places, key=lambda x: x['base_sentiment_score'], reverse=True)

    def _wilson_score_ranking(self, places: List[Dict]) -> List[Dict]:
        """
        FIXED: Convert sentiment scores to proportions properly

        Instead of binary (1/0), we convert sentiment [-1, +1] to proportion [0, 1]
        Then treat each review as contributing to the overall "positive proportion"
        """
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']  # -1 to +1
            review_count = place['review_count']

            # Convert sentiment to proportion [0, 1]
            # -1 → 0.0 (0% positive)
            #  0 → 0.5 (50% positive)
            # +1 → 1.0 (100% positive)
            positive_proportion = (base_score + 1.0) / 2.0

            # Calculate "successes" as proportion × review_count
            successes = positive_proportion * review_count
            trials = review_count

            wilson_score = self._calculate_wilson_score(successes, trials, self.CONFIDENCE_LEVEL)

            place['final_score'] = wilson_score
            place['ranking_method_details'] = {
                'method': 'wilson_score_proportion',
                'sentiment_score': base_score,
                'positive_proportion': round(positive_proportion, 4),
                'effective_successes': round(successes, 2),
                'trials': trials
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _bayesian_ranking(self, places: List[Dict]) -> List[Dict]:
        """Bayesian average ranking"""
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            review_count = place['review_count']

            bayesian_score = (
                    (self.BAYESIAN_PRIOR_REVIEWS * self.BAYESIAN_PRIOR_SCORE +
                     review_count * base_score) /
                    (self.BAYESIAN_PRIOR_REVIEWS + review_count)
            )

            place['final_score'] = bayesian_score
            place['ranking_method_details'] = {
                'method': 'bayesian',
                'prior_reviews': self.BAYESIAN_PRIOR_REVIEWS,
                'prior_score': self.BAYESIAN_PRIOR_SCORE
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _confidence_weighted_ranking(self, places: List[Dict]) -> List[Dict]:
        """Confidence-weighted ranking"""
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            confidence_score = place['confidence_score']
            sample_size_factor = place['sample_size_factor']

            weighted_score = base_score * confidence_score * sample_size_factor

            place['final_score'] = weighted_score
            place['ranking_method_details'] = {
                'method': 'confidence_weighted',
                'confidence_multiplier': confidence_score,
                'sample_size_multiplier': sample_size_factor
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _hybrid_ranking(self, places: List[Dict]) -> List[Dict]:
        """Hybrid ranking combining multiple methods"""
        wilson_places = self._wilson_score_ranking([p.copy() for p in places])
        bayesian_places = self._bayesian_ranking([p.copy() for p in places])
        confidence_places = self._confidence_weighted_ranking([p.copy() for p in places])

        def get_rank_mapping(ranked_places):
            return {place['place_id']: i for i, place in enumerate(ranked_places)}

        wilson_ranks = get_rank_mapping(wilson_places)
        bayesian_ranks = get_rank_mapping(bayesian_places)
        confidence_ranks = get_rank_mapping(confidence_places)

        scored_places = []
        for place in places:
            place_id = place['place_id']

            avg_rank = (
                               wilson_ranks.get(place_id, len(places)) +
                               bayesian_ranks.get(place_id, len(places)) +
                               confidence_ranks.get(place_id, len(places))
                       ) / 3

            hybrid_score = 1.0 - (avg_rank / len(places))

            place['final_score'] = hybrid_score
            place['ranking_method_details'] = {
                'method': 'hybrid',
                'wilson_rank': wilson_ranks.get(place_id),
                'bayesian_rank': bayesian_ranks.get(place_id),
                'confidence_rank': confidence_ranks.get(place_id),
                'average_rank': avg_rank
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _calculate_wilson_score(self, successes: int, trials: int, confidence: float) -> float:
        """Calculate Wilson Score"""
        if trials == 0:
            return 0.0

        z = stats.norm.ppf(1 - (1 - confidence) / 2)
        p = successes / trials

        numerator = p + z * z / (2 * trials) - z * math.sqrt((p * (1 - p) + z * z / (4 * trials)) / trials)
        denominator = 1 + z * z / trials

        return max(0.0, numerator / denominator)

    def _calculate_overall_statistics(self, places: List[Dict]) -> Dict[str, Any]:
        """Calculate overall statistics"""
        base_scores = [p['base_sentiment_score'] for p in places]
        review_counts = [p['review_count'] for p in places]
        confidence_scores = [p['confidence_score'] for p in places]

        return {
            'sentiment_distribution': {
                'mean': round(np.mean(base_scores), 4),
                'median': round(np.median(base_scores), 4),
                'std': round(np.std(base_scores), 4),
                'min': round(min(base_scores), 4),
                'max': round(max(base_scores), 4)
            },
            'confidence_distribution': {
                'mean': round(np.mean(confidence_scores), 4),
                'median': round(np.median(confidence_scores), 4),
                'low_confidence_places': sum(1 for c in confidence_scores if c < 0.5)
            },
            'review_count_analysis': {
                'total_reviews': sum(review_counts),
                'places_with_sufficient_reviews': sum(1 for c in review_counts if c >= self.MIN_REVIEWS_FOR_CONFIDENCE),
                'potential_bias_places': sum(1 for c in review_counts if c < 3)
            }
        }


def analyze_multiple_places(places_data: List[Dict[str, Any]],
                            ranking_method='wilson_score',
                            max_workers=3) -> Dict[str, Any]:
    """Convenience function with proper resource sharing"""
    # 🔥 CRITICAL: Create ONE shared aggregator instance
    shared_aggregator = AdvancedReviewAggregator()

    analyzer = PlaceRankingAnalyzer(
        aggregator_instance=shared_aggregator,  # Share the instance!
        max_workers=max_workers
    )

    return analyzer.analyze_place_reviews_concurrent(
        places_data=places_data,
        ranking_method=ranking_method,
        return_detailed=True
    )