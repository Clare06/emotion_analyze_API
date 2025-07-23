import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import math

import numpy as np
from scipy import stats
import time
from review_array_analysis import AdvancedReviewAggregator

@dataclass
class PlaceReviewData:
    """Data structure for place reviews"""
    place_id: str
    reviews: List[str]
    review_count: int


class PlaceRankingAnalyzer:
    """
    Concurrent Place Review Analyzer with Statistical Bias Correction

    Features:
    - Concurrent analysis of multiple places
    - Statistical significance weighting
    - Review count bias correction
    - Multiple ranking algorithms
    - Confidence interval calculations
    """

    def __init__(self, aggregator_instance=None, max_workers=4):
        """
        Initialize the analyzer

        Args:
            aggregator_instance: Pre-initialized AdvancedReviewAggregator 
            max_workers: Maximum concurrent threads (adjust based on your GPU memory)
        """
        self.aggregator = aggregator_instance or AdvancedReviewAggregator()
        self.max_workers = min(max_workers, 6)  # Limit for RTX 4050 6GB

        # Statistical parameters
        self.MIN_REVIEWS_FOR_CONFIDENCE = 5  # Minimum reviews for high confidence
        self.CONFIDENCE_LEVEL = 0.95  # 95% confidence interval
        self.BAYESIAN_PRIOR_REVIEWS = 10  # Virtual "average" reviews for Bayesian
        self.BAYESIAN_PRIOR_SCORE = 0.0  # Neutral prior (can be market average)

    def analyze_place_reviews_concurrent(self, places_data: List[Dict[str, Any]],
                                         ranking_method='wilson_score',
                                         return_detailed=True) -> Dict[str, Any]:
        """
        🚀 MAIN CONCURRENT ANALYSIS FUNCTION

        Args:
            places_data: List of {'place_id': str, 'reviews': List[str]}
            ranking_method: 'wilson_score', 'bayesian', 'confidence_weighted', 'hybrid'
            return_detailed: Return detailed analysis for each place

        Returns:
            Dict with ranked places and comprehensive analysis
        """

        if not places_data:
            return {'error': 'No places data provided'}

        print(f"🏢 Analyzing {len(places_data)} places concurrently...")
        print(f"🔧 Using {self.max_workers} concurrent workers")
        print(f"📊 Ranking method: {ranking_method}")

        # Prepare data structures
        place_review_objects = []
        for place_data in places_data:
            place_obj = PlaceReviewData(
                place_id=place_data['place_id'],
                reviews=place_data['reviews'],
                review_count=len(place_data['reviews'])
            )
            place_review_objects.append(place_obj)

        # Print review distribution
        review_counts = [p.review_count for p in place_review_objects]
        print(f"📈 Review count distribution:")
        print(f"   Min: {min(review_counts)}, Max: {max(review_counts)}")
        print(f"   Mean: {np.mean(review_counts):.1f}, Median: {np.median(review_counts):.1f}")

        # Concurrent analysis
        start_time = time.time()
        analyzed_places = self._concurrent_analyze_places(place_review_objects)
        analysis_time = time.time() - start_time

        if not analyzed_places:
            return {'error': 'No places could be analyzed successfully'}

        print(f"⚡ Analysis completed in {analysis_time:.2f} seconds")

        # Apply statistical ranking
        ranked_places = self._apply_statistical_ranking(analyzed_places, ranking_method)

        # Calculate overall statistics
        overall_stats = self._calculate_overall_statistics(analyzed_places)

        # Build comprehensive result
        result = {
            # 🏆 MAIN RESULTS
            'ranked_places': ranked_places,
            'total_places_analyzed': len(analyzed_places),
            'ranking_method': ranking_method,
            'analysis_time_seconds': round(analysis_time, 2),

            # 📊 STATISTICS
            'overall_statistics': overall_stats,
            'review_distribution_stats': {
                'total_reviews': sum(review_counts),
                'min_reviews_per_place': min(review_counts),
                'max_reviews_per_place': max(review_counts),
                'mean_reviews_per_place': round(np.mean(review_counts), 1),
                'median_reviews_per_place': round(np.median(review_counts), 1),
                'places_with_low_reviews': sum(1 for c in review_counts if c < self.MIN_REVIEWS_FOR_CONFIDENCE)
            },

            # 🔍 DETAILED RESULTS
            'detailed_analysis': analyzed_places if return_detailed else f"{len(analyzed_places)} places analyzed"
        }

        # Print top results
        print(f"\n🏆 TOP 5 PLACES ({ranking_method}):")
        for i, place in enumerate(ranked_places[:5], 1):
            conf_display = f" (±{place['confidence_margin']:.3f})" if 'confidence_margin' in place else ""
            print(f"   {i}. {place['place_id']}: {place['final_score']:.4f}{conf_display} "
                  f"({place['review_count']} reviews)")

        return result

    def _concurrent_analyze_places(self, place_objects: List[PlaceReviewData]) -> List[Dict[str, Any]]:
        """
        Analyze places concurrently using ThreadPoolExecutor
        """
        analyzed_places = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_place = {
                executor.submit(self._analyze_single_place, place_obj): place_obj
                for place_obj in place_objects
            }

            # Collect results as they complete
            for i, future in enumerate(as_completed(future_to_place), 1):
                place_obj = future_to_place[future]
                print(f"   📍 Completed {i}/{len(place_objects)}: {place_obj.place_id}")

                try:
                    result = future.result()
                    if result and 'error' not in result:
                        analyzed_places.append(result)
                    else:
                        print(f"   ❌ Failed to analyze {place_obj.place_id}")
                except Exception as e:
                    print(f"   ❌ Error analyzing {place_obj.place_id}: {str(e)}")

        return analyzed_places

    def _analyze_single_place(self, place_obj: PlaceReviewData) -> Dict[str, Any]:
        """
        Analyze a single place's reviews
        """
        try:
            # Use existing analyze_array_reviews function
            analysis_result = self.aggregator.aggregate_reviews_sentiment(
                reviews=place_obj.reviews,
                return_detailed=False,  # Save memory in concurrent mode
                outlier_detection=True,
                min_confidence=0.0
            )

            if 'error' in analysis_result:
                return {'error': f"Analysis failed for {place_obj.place_id}"}

            # Extract key metrics
            base_score = analysis_result['final_sentiment_score']
            confidence_score = analysis_result['confidence_score']

            # Calculate additional metrics
            additional_metrics = self._calculate_additional_metrics(
                place_obj, base_score, confidence_score, analysis_result
            )

            return {
                'place_id': place_obj.place_id,
                'review_count': place_obj.review_count,
                'base_sentiment_score': base_score,
                'confidence_score': confidence_score,
                'sentiment_category': analysis_result['sentiment_category'],
                'intensity': analysis_result['intensity'],
                'top_emotions': analysis_result['top_6_emotions'],
                'processing_stats': analysis_result['processing_stats'],
                **additional_metrics,
                'full_analysis': analysis_result  # Keep for detailed mode
            }

        except Exception as e:
            return {'error': f"Exception analyzing {place_obj.place_id}: {str(e)}"}

    def _calculate_additional_metrics(self, place_obj: PlaceReviewData,
                                      base_score: float, confidence_score: float,
                                      analysis_result: Dict) -> Dict[str, Any]:
        """
        Calculate additional statistical metrics for ranking
        """
        review_count = place_obj.review_count

        # Sample size factor (larger samples get higher confidence)
        sample_size_factor = min(1.0, review_count / 50)  # Max confidence at 50+ reviews

        # Standard error approximation
        # Assuming sentiment scores have std ~0.3 (rough estimate)
        standard_error = 0.3 / math.sqrt(max(review_count, 1))

        # Confidence interval (95%)
        z_score = 1.96  # 95% confidence
        margin_of_error = z_score * standard_error

        # Wilson Score components (for binary-like confidence)
        # Treat positive (>0.1) as "success", rest as "failure"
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
        """
        Apply statistical ranking method to correct for bias
        """
        print(f"📊 Applying {method} ranking...")

        if method == 'wilson_score':
            return self._wilson_score_ranking(analyzed_places)
        elif method == 'bayesian':
            return self._bayesian_ranking(analyzed_places)
        elif method == 'confidence_weighted':
            return self._confidence_weighted_ranking(analyzed_places)
        elif method == 'hybrid':
            return self._hybrid_ranking(analyzed_places)
        else:
            # Default: simple sorting with warning
            print("⚠️ Unknown ranking method, using simple sort")
            return sorted(analyzed_places, key=lambda x: x['base_sentiment_score'], reverse=True)

    def _wilson_score_ranking(self, places: List[Dict]) -> List[Dict]:
        """
        Wilson Score Interval - Used by Reddit, robust for small samples

        Treats sentiment as binary: positive (>0.1) vs non-positive (≤0.1)
        """
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            review_count = place['review_count']

            # Convert to binary success/failure
            successes = 1 if base_score > 0.1 else 0
            trials = max(review_count, 1)

            # Wilson score (lower bound of confidence interval)
            wilson_score = self._calculate_wilson_score(successes, trials, self.CONFIDENCE_LEVEL)

            place['final_score'] = wilson_score
            place['ranking_method_details'] = {
                'method': 'wilson_score',
                'successes': successes,
                'trials': trials,
                'binary_threshold': 0.1
            }
            scored_places.append(place)

        return sorted(scored_places, key=lambda x: x['final_score'], reverse=True)

    def _bayesian_ranking(self, places: List[Dict]) -> List[Dict]:
        """
        Bayesian Average - Adds virtual "prior" reviews to smooth estimates
        """
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            review_count = place['review_count']

            # Bayesian average formula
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
        """
        Confidence-weighted ranking - Penalizes uncertain estimates
        """
        scored_places = []

        for place in places:
            base_score = place['base_sentiment_score']
            confidence_score = place['confidence_score']
            sample_size_factor = place['sample_size_factor']

            # Weighted score = base_score × confidence × sample_size_factor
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
        """
        Hybrid approach combining multiple methods
        """
        # First, calculate all ranking methods
        wilson_places = self._wilson_score_ranking([p.copy() for p in places])
        bayesian_places = self._bayesian_ranking([p.copy() for p in places])
        confidence_places = self._confidence_weighted_ranking([p.copy() for p in places])

        # Create rank mappings
        def get_rank_mapping(ranked_places):
            return {place['place_id']: i for i, place in enumerate(ranked_places)}

        wilson_ranks = get_rank_mapping(wilson_places)
        bayesian_ranks = get_rank_mapping(bayesian_places)
        confidence_ranks = get_rank_mapping(confidence_places)

        # Calculate hybrid scores (lower rank number = better)
        scored_places = []
        for place in places:
            place_id = place['place_id']

            # Average rank across methods (lower is better)
            avg_rank = (
                               wilson_ranks.get(place_id, len(places)) +
                               bayesian_ranks.get(place_id, len(places)) +
                               confidence_ranks.get(place_id, len(places))
                       ) / 3

            # Convert back to score (higher is better)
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
        """
        Calculate Wilson Score (lower bound of confidence interval)
        """
        if trials == 0:
            return 0.0

        z = stats.norm.ppf(1 - (1 - confidence) / 2)  # Z-score for confidence level
        p = successes / trials

        numerator = p + z * z / (2 * trials) - z * math.sqrt((p * (1 - p) + z * z / (4 * trials)) / trials)
        denominator = 1 + z * z / trials

        return max(0.0, numerator / denominator)

    def _calculate_overall_statistics(self, places: List[Dict]) -> Dict[str, Any]:
        """
        Calculate overall statistics across all places
        """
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


# 🎯 CONVENIENCE FUNCTIONS

def analyze_multiple_places(places_data: List[Dict[str, Any]],
                            ranking_method='wilson_score',
                            max_workers=4) -> Dict[str, Any]:
    """
    Convenience function for analyzing multiple places

    Args:
        places_data: [{'place_id': str, 'reviews': [str, ...]}, ...]
        ranking_method: 'wilson_score', 'bayesian', 'confidence_weighted', 'hybrid'
        max_workers: Number of concurrent workers

    Returns:
        Comprehensive analysis results with ranked places
    """
    analyzer = PlaceRankingAnalyzer(max_workers=max_workers)
    return analyzer.analyze_place_reviews_concurrent(
        places_data=places_data,
        ranking_method=ranking_method,
        return_detailed=True
    )


# 🧪 TESTING SECTION
if __name__ == "__main__":
    # Test data with different review counts (simulating the bias scenario)
    test_places_data = [
        {
            'place_id': 'restaurant_A',
            'reviews': ['Great place!']  # Only 1 positive review - should NOT rank highest
        },
        {
            'place_id': 'restaurant_B',
            'reviews': [
                'Amazing food and service, really enjoyed our time here.',
                'Terrible experience. Food was cold, service was slow.',
                'Good place for family dining. Staff was friendly.',
                'Average food, nothing special but decent.',
                'Excellent ambiance and great seafood selection.',
                'Service was slow but food quality was good.',
                'Overpriced for the portion size.',
                'Beautiful location with great sunset views.',
                'Food was okay, service could be better.',
                'Highly recommend for special occasions.'
            ]  # 10 mixed reviews - should rank appropriately based on content
        },
        {
            'place_id': 'restaurant_C',
            'reviews': [
                'ok',
                'good good good good good',  # Repetitive
                'ABSOLUTELY AMAZING BEST PLACE EVER!!!'
            ]  # 3 low-quality reviews
        }
    ]

    print("🚀 TESTING PLACE RANKING ANALYZER")
    print("=" * 80)

    # Test different ranking methods
    for method in ['wilson_score', 'bayesian', 'confidence_weighted', 'hybrid']:
        print(f"\n🔍 Testing {method.upper()} ranking:")

        results = analyze_multiple_places(
            places_data=test_places_data,
            ranking_method=method,
            max_workers=2
        )

        if 'error' not in results:
            print(f"✅ Results for {method}:")
            for i, place in enumerate(results['ranked_places'], 1):
                print(f"   {i}. {place['place_id']}: {place['final_score']:.4f} "
                      f"({place['review_count']} reviews)")
        else:
            print(f"❌ Error with {method}: {results['error']}")

        print("-" * 50)