import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import math
import numpy as np
import torch
from scipy import stats
import time
import logging
from review_array_analysis import AdvancedReviewAggregator

logger = logging.getLogger(__name__)


# - Torch Optimizations for GPU (Added for better performance and VRAM usage)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True  # Auto-optimizes for your GPU
    torch.backends.cudnn.enabled = True
    torch.backends.cuda.matmul.allow_tf32 = True  # Faster matmul on Ampere GPUs like RTX 4050


@dataclass
class PlaceReviewData:
    """Data structure for place reviews"""
    place_id: str
    reviews: List[str]
    review_count: int


class PlaceRankingAnalyzer:
    """
    - COMPLETELY FIXED CONCURRENT PLACE ANALYZER

    Now with PROPER Wilson Score implementations that actually work!
    """

    def __init__(self, aggregator_instance=None, max_workers=3):
        """Initialize with proper resource management"""
        self.aggregator = aggregator_instance or AdvancedReviewAggregator()
        self.max_workers = min(max_workers, 4)

        # Statistical parameters
        self.MIN_REVIEWS_FOR_CONFIDENCE = 5
        self.CONFIDENCE_LEVEL = 0.95
        self.BAYESIAN_PRIOR_REVIEWS = 10
        self.BAYESIAN_PRIOR_SCORE = 0.0

        # Wilson Score thresholds
        self.POSITIVE_THRESHOLD = 0.1  # Reviews above this are "positive"
        self.NEGATIVE_THRESHOLD = -0.1  # Reviews below this are "negative"

        logger.info(f"- PlaceRankingAnalyzer initialized with {self.max_workers} workers")

    def analyze_place_reviews_concurrent(self, places_data: List[Dict[str, Any]],
                                         ranking_method='wilson_individual',
                                         return_detailed=True) -> Dict[str, Any]:
        """- MAIN CONCURRENT ANALYSIS - NOW WITH FIXED WILSON SCORE!"""
        if not places_data:
            return {'error': 'No places data provided'}

        logger.info(f"- Analyzing {len(places_data)} places concurrently with {self.max_workers} workers")
        logger.info(f"- Ranking method: {ranking_method}")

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
        logger.info(f"- Review distribution - Min: {min(review_counts)}, Max: {max(review_counts)}, "
                    f"Mean: {np.mean(review_counts):.1f}")

        # Concurrent analysis
        start_time = time.time()
        analyzed_places = self._concurrent_analyze_places_fixed(place_review_objects)
        analysis_time = time.time() - start_time

        if not analyzed_places:
            return {'error': 'No places could be analyzed successfully'}

        logger.info(f"- Analysis completed in {analysis_time:.2f} seconds")

        # - APPLY FIXED STATISTICAL RANKING
        ranked_places = self._apply_statistical_ranking_fixed(analyzed_places, ranking_method)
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
            'concurrent_workers_used': self.max_workers,
            'ranking_explanation': self._get_ranking_explanation(ranking_method)
        }

        # - DETAILED LOGGING OF RESULTS
        logger.info(f"\n- TOP 5 PLACES ({ranking_method}):")
        for i, place in enumerate(ranked_places[:5], 1):
            details = place.get('ranking_method_details', {})

            if ranking_method in ['wilson_score', 'wilson_individual', 'wilson_weighted']:
                # Special logging for Wilson Score methods
                positive_rate = details.get('positive_rate', details.get('positive_proportion', 0))
                explanation = f"({positive_rate:.1%} positive rate)"
            else:
                explanation = f"(base: {place.get('base_sentiment_score', 0):.3f})"

            logger.info(f"   {i}. {place['place_id']}: {place['final_score']:.4f} {explanation}")

        return result

    def _concurrent_analyze_places_fixed(self, place_objects: List[PlaceReviewData]) -> List[Dict[str, Any]]:
        """Fixed concurrent analysis with proper error handling"""
        analyzed_places = []

        with ThreadPoolExecutor(max_workers=self.max_workers,
                                thread_name_prefix="PlaceAnalyzer") as executor:

            future_to_place = {}
            for place_obj in place_objects:
                future = executor.submit(self._analyze_single_place_safe, place_obj)
                future_to_place[future] = place_obj

            logger.info(f"- Submitted {len(future_to_place)} analysis tasks")

            completed_count = 0
            for future in as_completed(future_to_place):
                place_obj = future_to_place[future]
                completed_count += 1

                logger.debug(f"- Completed {completed_count}/{len(place_objects)}: {place_obj.place_id}")

                try:
                    result = future.result(timeout=120)
                    if result and 'error' not in result:
                        analyzed_places.append(result)
                        logger.debug(f"- Successfully analyzed {place_obj.place_id}")
                    else:
                        logger.warning(
                            f"- Failed to analyze {place_obj.place_id}: {result.get('error', 'Unknown error')}")

                except Exception as e:
                    logger.error(f"- Exception analyzing {place_obj.place_id}: {str(e)}")

        logger.info(f"- Successfully analyzed {len(analyzed_places)}/{len(place_objects)} places")
        return analyzed_places

    def _analyze_single_place_safe(self, place_obj: PlaceReviewData) -> Dict[str, Any]:
        """Thread-safe single place analysis"""
        thread_id = threading.current_thread().ident

        try:
            logger.debug(f"- Thread {thread_id} - Starting analysis of {place_obj.place_id}")
            start_time = time.time()

            # Use thread-safe aggregator method with DETAILED results (needed for Wilson Score)
            analysis_result = self.aggregator.aggregate_reviews_sentiment(
                reviews=place_obj.reviews,
                return_detailed=True,  
                outlier_detection=True,
                min_confidence=0.0
            )

            if 'error' in analysis_result:
                logger.error(
                    f"- Thread {thread_id} - Analysis failed for {place_obj.place_id}: {analysis_result['error']}")
                return {'error': f"Analysis failed for {place_obj.place_id}"}

            base_score = analysis_result['final_sentiment_score']
            confidence_score = analysis_result['confidence_score']

            # Calculate additional metrics
            additional_metrics = self._calculate_additional_metrics(
                place_obj, base_score, confidence_score, analysis_result
            )

            analysis_time = time.time() - start_time
            logger.debug(f"- Thread {thread_id} - Completed {place_obj.place_id} in {analysis_time:.2f}s")

            return {
                'place_id': place_obj.place_id,
                'review_count': place_obj.review_count,
                'base_sentiment_score': base_score,
                'confidence_score': confidence_score,
                'sentiment_category': analysis_result['sentiment_category'],
                'intensity': analysis_result['intensity'],
                'top_emotions': analysis_result['top_6_emotions'],
                'processing_stats': analysis_result['processing_stats'],
                'thread_id': thread_id,
                'analysis_time': round(analysis_time, 3),
                **additional_metrics,
                'full_analysis': analysis_result
            }

        except Exception as e:
            logger.error(f" Thread {thread_id} - Exception analyzing {place_obj.place_id}: {str(e)}")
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

        return {
            'sample_size_factor': round(sample_size_factor, 3),
            'standard_error': round(standard_error, 4),
            'confidence_margin': round(margin_of_error, 4),
            'confidence_lower': round(base_score - margin_of_error, 4),
            'confidence_upper': round(base_score + margin_of_error, 4),
            'statistical_confidence': 'high' if review_count >= self.MIN_REVIEWS_FOR_CONFIDENCE else 'low'
        }

    def _apply_statistical_ranking_fixed(self, analyzed_places: List[Dict], method: str) -> List[Dict]:
        """FIXED STATISTICAL RANKING WITH ALL WILSON SCORE VARIANTS"""
        logger.info(f"- Applying {method} ranking to {len(analyzed_places)} places...")

        if method == 'wilson_score':
            return self._wilson_score_ranking_fixed(analyzed_places)
        elif method == 'wilson_individual':
            return self._wilson_score_ranking_individual(analyzed_places)
        elif method == 'wilson_weighted':
            return self._wilson_score_ranking_weighted(analyzed_places)
        elif method == 'bayesian':
            return self._bayesian_ranking(analyzed_places)
        elif method == 'confidence_weighted':
            return self._confidence_weighted_ranking(analyzed_places)
        elif method == 'hybrid':
            return self._hybrid_ranking_fixed(analyzed_places)
        else:
            logger.warning("⚠ Unknown ranking method, using simple sort")
            return sorted(analyzed_places, key=lambda x: x['base_sentiment_score'], reverse=True)

    def _wilson_score_ranking_fixed(self, places: List[Dict]) -> List[Dict]:
        """
         FIXED WILSON SCORE - Proportion-Based Method

        Converts sentiment scores [-1, +1] to proportions [0, 1] and applies Wilson Score.
        This fixes the binary conversion bug!
        """
        logger.info("- Applying FIXED Wilson Score (Proportion Method)...")
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']  # -1 to +1
            review_count = place['review_count']

            #  FIX: Convert sentiment to meaningful proportion
            # -1.0 → 0.0 (0% positive)
            #  0.0 → 0.5 (50% positive)
            # +1.0 → 1.0 (100% positive)
            positive_proportion = (base_score + 1.0) / 2.0

            # Calculate effective successes (fractional successes allowed in Wilson Score)
            effective_successes = positive_proportion * review_count

            # Calculate Wilson Score with proper data
            wilson_score = self._calculate_wilson_score(effective_successes, review_count, self.CONFIDENCE_LEVEL)

            place['final_score'] = wilson_score
            place['ranking_method_details'] = {
                'method': 'wilson_score_fixed',
                'original_sentiment': base_score,
                'positive_proportion': round(positive_proportion, 4),
                'effective_successes': round(effective_successes, 2),
                'trials': review_count,
                'confidence_level': self.CONFIDENCE_LEVEL,
                'explanation': f"Sentiment {base_score:.3f} → {positive_proportion:.1%} positive → Wilson {wilson_score:.4f}"
            }
            scored_places.append(place)

            logger.debug(f"   {place['place_id']}: {base_score:.3f} → {positive_proportion:.3f} → {wilson_score:.4f}")

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _wilson_score_ranking_individual(self, places: List[Dict]) -> List[Dict]:
        """
         WILSON SCORE - Individual Review Method (MOST ACCURATE!)

        Uses actual individual review classifications instead of aggregated scores.
        This is the gold standard for review-based Wilson Score!
        """
        logger.info("- Applying Wilson Score (Individual Review Method - MOST ACCURATE)...")
        scored_places = []

        for place in places:
            individual_reviews = place.get('full_analysis', {}).get('individual_reviews', [])

            if not individual_reviews:
                logger.warning(f"⚠ No individual reviews found for {place['place_id']}")
                place['final_score'] = 0.0
                place['ranking_method_details'] = {
                    'method': 'wilson_individual',
                    'error': 'no_individual_data'
                }
                scored_places.append(place)
                continue

            # Count actual positive/negative reviews
            positive_count = 0
            negative_count = 0
            neutral_count = 0
            total_reviews = len(individual_reviews)

            review_breakdown = []

            for review in individual_reviews:
                review_sentiment = review['sentiment_analysis']['weighted_sentiment_score']

                if review_sentiment > self.POSITIVE_THRESHOLD:
                    positive_count += 1
                    category = 'positive'
                elif review_sentiment < self.NEGATIVE_THRESHOLD:
                    negative_count += 1
                    category = 'negative'
                else:
                    neutral_count += 1
                    category = 'neutral'

                review_breakdown.append({
                    'sentiment': round(review_sentiment, 3),
                    'category': category
                })

            # Calculate Wilson Score using positive reviews as "successes"
            wilson_score = self._calculate_wilson_score(positive_count, total_reviews, self.CONFIDENCE_LEVEL)

            place['final_score'] = wilson_score
            place['ranking_method_details'] = {
                'method': 'wilson_score_individual',
                'positive_reviews': positive_count,
                'negative_reviews': negative_count,
                'neutral_reviews': neutral_count,
                'total_reviews': total_reviews,
                'positive_rate': round(positive_count / total_reviews, 4) if total_reviews > 0 else 0,
                'thresholds': {
                    'positive': self.POSITIVE_THRESHOLD,
                    'negative': self.NEGATIVE_THRESHOLD
                },
                'confidence_level': self.CONFIDENCE_LEVEL,
                'review_breakdown': review_breakdown[:3]  # Show first 3 for debugging
            }
            scored_places.append(place)

            logger.debug(f"   {place['place_id']}: {positive_count}/{total_reviews} positive → {wilson_score:.4f}")

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _wilson_score_ranking_weighted(self, places: List[Dict]) -> List[Dict]:
        """
         WILSON SCORE - Quality Weighted Method (ADVANCED!)

        Weights reviews by their quality scores before applying Wilson Score.
        High-quality positive reviews count more than low-quality ones.
        """
        logger.info(" Applying Wilson Score (Quality Weighted Method - ADVANCED)...")
        scored_places = []

        for place in places:
            individual_reviews = place.get('full_analysis', {}).get('individual_reviews', [])

            if not individual_reviews:
                logger.warning(f"- No individual reviews found for {place['place_id']}")
                place['final_score'] = 0.0
                place['ranking_method_details'] = {
                    'method': 'wilson_weighted',
                    'error': 'no_individual_data'
                }
                scored_places.append(place)
                continue

            # Calculate weighted successes and trials
            weighted_positive = 0.0
            weighted_negative = 0.0
            weighted_neutral = 0.0
            total_weight = 0.0

            quality_breakdown = []

            for review in individual_reviews:
                review_sentiment = review['sentiment_analysis']['weighted_sentiment_score']
                quality_weight = review['quality_weight_info']['weight']

                total_weight += quality_weight

                if review_sentiment > self.POSITIVE_THRESHOLD:
                    weighted_positive += quality_weight
                    category = 'positive'
                elif review_sentiment < self.NEGATIVE_THRESHOLD:
                    weighted_negative += quality_weight
                    category = 'negative'
                else:
                    weighted_neutral += quality_weight
                    category = 'neutral'

                quality_breakdown.append({
                    'sentiment': round(review_sentiment, 3),
                    'quality_weight': round(quality_weight, 3),
                    'category': category
                })

            # Wilson Score with weighted data
            if total_weight > 0:
                wilson_score = self._calculate_wilson_score(weighted_positive, total_weight, self.CONFIDENCE_LEVEL)
            else:
                wilson_score = 0.0

            place['final_score'] = wilson_score
            place['ranking_method_details'] = {
                'method': 'wilson_score_weighted',
                'weighted_positive': round(weighted_positive, 3),
                'weighted_negative': round(weighted_negative, 3),
                'weighted_neutral': round(weighted_neutral, 3),
                'total_weight': round(total_weight, 3),
                'weighted_positive_rate': round(weighted_positive / total_weight, 4) if total_weight > 0 else 0,
                'review_count': len(individual_reviews),
                'confidence_level': self.CONFIDENCE_LEVEL,
                'quality_breakdown': quality_breakdown[:3]  # Show first 3 for debugging
            }
            scored_places.append(place)

            logger.debug(
                f"   {place['place_id']}: {weighted_positive:.2f}/{total_weight:.2f} weighted → {wilson_score:.4f}")

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _bayesian_ranking(self, places: List[Dict]) -> List[Dict]:
        """Bayesian average ranking (unchanged but improved logging)"""
        logger.info("- Applying Bayesian Average ranking...")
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
                'prior_score': self.BAYESIAN_PRIOR_SCORE,
                'actual_reviews': review_count,
                'actual_score': base_score,
                'explanation': f"({self.BAYESIAN_PRIOR_REVIEWS} virtual + {review_count} real reviews)"
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _confidence_weighted_ranking(self, places: List[Dict]) -> List[Dict]:
        """Confidence-weighted ranking (unchanged but improved logging)"""
        logger.info("- Applying Confidence Weighted ranking...")
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            confidence_score = place['confidence_score']
            sample_size_factor = place['sample_size_factor']

            weighted_score = base_score * confidence_score * sample_size_factor

            place['final_score'] = weighted_score
            place['ranking_method_details'] = {
                'method': 'confidence_weighted',
                'base_score': base_score,
                'confidence_multiplier': confidence_score,
                'sample_size_multiplier': sample_size_factor,
                'explanation': f"{base_score:.3f} × {confidence_score:.3f} × {sample_size_factor:.3f}"
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _hybrid_ranking_fixed(self, places: List[Dict]) -> List[Dict]:
        """
        - FIXED HYBRID RANKING - Now includes all Wilson Score variants
        """
        logger.info("- Applying FIXED Hybrid ranking (includes all Wilson variants)...")

        # Calculate all ranking methods
        wilson_fixed_places = self._wilson_score_ranking_fixed([p.copy() for p in places])
        wilson_individual_places = self._wilson_score_ranking_individual([p.copy() for p in places])
        bayesian_places = self._bayesian_ranking([p.copy() for p in places])
        confidence_places = self._confidence_weighted_ranking([p.copy() for p in places])

        def get_rank_mapping(ranked_places):
            return {place['place_id']: i for i, place in enumerate(ranked_places)}

        # Get rank mappings
        wilson_fixed_ranks = get_rank_mapping(wilson_fixed_places)
        wilson_individual_ranks = get_rank_mapping(wilson_individual_places)
        bayesian_ranks = get_rank_mapping(bayesian_places)
        confidence_ranks = get_rank_mapping(confidence_places)

        # Calculate hybrid scores
        scored_places = []
        for place in places:
            place_id = place['place_id']

            # Average rank across all methods (lower rank = better)
            ranks = [
                wilson_fixed_ranks.get(place_id, len(places)),
                wilson_individual_ranks.get(place_id, len(places)),
                bayesian_ranks.get(place_id, len(places)),
                confidence_ranks.get(place_id, len(places))
            ]

            avg_rank = sum(ranks) / len(ranks)

            # Convert back to score (higher is better)
            hybrid_score = 1.0 - (avg_rank / len(places))

            place['final_score'] = hybrid_score
            place['ranking_method_details'] = {
                'method': 'hybrid_fixed',
                'wilson_fixed_rank': wilson_fixed_ranks.get(place_id),
                'wilson_individual_rank': wilson_individual_ranks.get(place_id),
                'bayesian_rank': bayesian_ranks.get(place_id),
                'confidence_rank': confidence_ranks.get(place_id),
                'average_rank': round(avg_rank, 2),
                'methods_combined': 4
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _calculate_wilson_score(self, successes: float, trials: float, confidence: float) -> float:
        """
        - ENHANCED WILSON SCORE CALCULATION

        Now supports fractional successes (for proportion-based calculations)
        and includes better error handling.
        """
        if trials <= 0:
            return 0.0

        # Handle edge cases
        if successes < 0:
            successes = 0
        if successes > trials:
            successes = trials

        z = stats.norm.ppf(1 - (1 - confidence) / 2)  # Z-score for confidence level
        p = successes / trials  # Sample proportion

        # Wilson Score formula (lower bound of confidence interval)
        try:
            numerator = (
                    p + z * z / (2 * trials) -
                    z * math.sqrt((p * (1 - p) + z * z / (4 * trials)) / trials)
            )
            denominator = 1 + z * z / trials

            wilson_score = numerator / denominator

            # Ensure within [0, 1] bounds
            return max(0.0, min(1.0, wilson_score))

        except (ValueError, ZeroDivisionError) as e:
            logger.warning(f"⚠ Wilson Score calculation error: {e}, returning 0.0")
            return 0.0

    def _get_ranking_explanation(self, method: str) -> str:
        """Get detailed explanation of ranking method"""
        explanations = {
            'wilson_score': "Fixed Wilson Score using sentiment-to-proportion conversion. Handles small samples conservatively.",
            'wilson_individual': "Wilson Score calculated from individual review classifications. Most accurate for review data.",
            'wilson_weighted': "Quality-weighted Wilson Score. High-quality reviews have more influence on ranking.",
            'bayesian': f"Bayesian average with {self.BAYESIAN_PRIOR_REVIEWS} virtual neutral reviews to handle small samples.",
            'confidence_weighted': "Sentiment weighted by model confidence and sample size factors.",
            'hybrid': "Combines multiple ranking methods for robust results."
        }
        return explanations.get(method, "Unknown ranking method")

    def _calculate_overall_statistics(self, places: List[Dict]) -> Dict[str, Any]:
        """Calculate comprehensive statistics"""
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


#  UPDATED CONVENIENCE FUNCTION
def analyze_multiple_places(places_data: List[Dict[str, Any]],
                            ranking_method='wilson_individual',  # Changed default!
                            max_workers=3) -> Dict[str, Any]:
    """
    - UPDATED CONVENIENCE FUNCTION with better default

    Now defaults to 'wilson_individual' which is the most accurate method!
    """
    shared_aggregator = AdvancedReviewAggregator()

    analyzer = PlaceRankingAnalyzer(
        aggregator_instance=shared_aggregator,
        max_workers=max_workers
    )

    return analyzer.analyze_place_reviews_concurrent(
        places_data=places_data,
        ranking_method=ranking_method,
        return_detailed=True
    )


# # - COMPREHENSIVE TESTING SECTION
# if __name__ == "__main__":
#     # Test data with DIFFERENT sentiment scores to verify Wilson Score fixes
#     test_places_data = [
#         {
#             'place_id': 'excellent_restaurant',
#             'reviews': [
#                 'Amazing food and service, really enjoyed our time here. The staff was friendly and the ambiance was perfect.',
#                 'Outstanding experience! The seafood was fresh and delicious. Highly recommend for special occasions.',
#                 'Great place for family dining. Everything was perfect from start to finish.',
#                 'Excellent quality food and reasonable prices. Will definitely come back again.',
#                 'Perfect restaurant! Great atmosphere, delicious food, and wonderful service.'
#             ]
#         },
#         {
#             'place_id': 'average_restaurant',
#             'reviews': [
#                 'The food was okay, nothing special but decent enough.',
#                 'Average experience. Service was slow but food quality was acceptable.',
#                 'Not bad, not great. Just average in every way.',
#                 'Decent place for a quick meal. Nothing to write home about.',
#                 'It was fine. Met expectations but nothing more.'
#             ]
#         },
#         {
#             'place_id': 'poor_restaurant',
#             'reviews': [
#                 'Terrible experience. Food was cold, service was slow, and the place was dirty.',
#                 'Worst restaurant ever! The staff was rude and didn\'t care about complaints.',
#                 'Awful food quality and overpriced. Would never recommend this place.',
#                 'Very disappointing. Nothing was good about this experience.',
#                 'Poor service, bad food, and unclean environment. Stay away!'
#             ]
#         }
#     ]
#
#     print("- TESTING FIXED WILSON SCORE IMPLEMENTATIONS")
#     print("=" * 80)
#
#     # Test all Wilson Score methods
#     wilson_methods = ['wilson_score', 'wilson_individual', 'wilson_weighted']
#
#     for method in wilson_methods:
#         print(f"\n- Testing {method.upper().replace('_', ' ')}:")
#         print("-" * 50)
#
#         results = analyze_multiple_places(
#             places_data=test_places_data,
#             ranking_method=method,
#             max_workers=2
#         )
#
#         if 'error' not in results:
#             print(f"- Results for {method}:")
#             for i, place in enumerate(results['ranked_places'], 1):
#                 details = place['ranking_method_details']
#
#                 if 'positive_rate' in details:
#                     extra_info = f"({details['positive_rate']:.1%} positive)"
#                 elif 'positive_proportion' in details:
#                     extra_info = f"({details['positive_proportion']:.1%} positive)"
#                 else:
#                     extra_info = ""
#
#                 print(f"   {i}. {place['place_id']}: {place['final_score']:.4f} {extra_info}")
#                 print(f"      Base sentiment: {place['base_sentiment_score']:.3f}")
#
#                 if i == 1:  # Show details for top place
#                     print(f"      Method details: {details.get('explanation', 'N/A')}")
#         else:
#             print(f"- Error with {method}: {results['error']}")
#
#     # Test other methods for comparison
#     print(f"\n- COMPARISON WITH OTHER METHODS:")
#     print("-" * 50)
#
#     other_methods = ['bayesian', 'confidence_weighted', 'hybrid']
#
#     for method in other_methods:
#         results = analyze_multiple_places(
#             places_data=test_places_data,
#             ranking_method=method,
#             max_workers=2
#         )
#
#         if 'error' not in results:
#             print(f"\n{method.upper()}:")
#             for i, place in enumerate(results['ranked_places'], 1):
#                 print(f"   {i}. {place['place_id']}: {place['final_score']:.4f}")