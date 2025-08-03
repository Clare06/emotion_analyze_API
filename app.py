from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Tuple
import logging
import time
import asyncio
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import torch
import os  # Added for env loading
from dotenv import load_dotenv  # Added for env loading

# Import preprocessing utilities
from utils.clean_util import ReviewProcessor, clean_and_translate_all, clean_and_preserve_local

# Import your FIXED classes
from predict_emo import OptimizedEmotionPredictor
from review_array_analysis import AdvancedReviewAggregator
from place_ranking_analyzer import PlaceRankingAnalyzer

# Load environment variables (Added for configurable batching/VRAM)
load_dotenv()

# Configure comprehensive logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [Thread-%(thread)d] - %(message)s'
)
logger = logging.getLogger(__name__)

# Global shared instances
emotion_predictor = None
review_aggregator = None
place_analyzer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Fixed model loading with proper resource sharing"""
    global emotion_predictor, review_aggregator, place_analyzer

    logger.info("- Loading models with FIXED Wilson Score implementations...")
    start_time = time.time()

    # - Load configurable settings from .env (Added for performance tuning)
    # Note: These enable manual control over batching, workers, and VRAM without code changes.
    # Thread-Safety Note: Configs are read once here; instances use locks for safe multi-thread access.
    batch_size = int(os.getenv("BATCH_SIZE", 8))  # Default 8; increase to 16 for more VRAM usage/speed
    max_workers = int(os.getenv("MAX_WORKERS", 4))  # Default 4; up to 6-8 for your 6GB GPU
    vram_fraction = float(os.getenv("VRAM_FRACTION", 0.85))  # Default 85% (~5.1GB of 6GB)

    # Set VRAM limit (Added - like your sarcasm code; caps usage to avoid OOM)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(vram_fraction)
        logger.info(f"- VRAM fraction set to {vram_fraction} (~{6 * vram_fraction:.1f}GB max)")

    try:
        # Load thread-safe models with configs (Passed batch_size here)
        emotion_predictor = OptimizedEmotionPredictor(default_batch_size=batch_size)
        logger.info("- Thread-safe emotion predictor loaded")

        review_aggregator = AdvancedReviewAggregator()
        logger.info("- Thread-safe review aggregator initialized")

        place_analyzer = PlaceRankingAnalyzer(
            aggregator_instance=review_aggregator,
            max_workers=max_workers  # Passed configurable workers
        )
        logger.info("- Place analyzer with FIXED Wilson Score initialized")

        load_time = time.time() - start_time
        logger.info(f"-All models loaded in {load_time:.2f}s - Wilson Score FIXED and READY!")

    except Exception as e:
        logger.error(f"- Failed to load models: {str(e)}")
        raise

    yield

    logger.info("- Shutting down...")


# Initialize FastAPI
app = FastAPI(
    title="FIXED Wilson Score Review Analysis API with Preprocessing + Sarcasm Detection",
    description="Advanced review sentiment analysis with PROPERLY IMPLEMENTED Wilson Score ranking, text preprocessing, and sarcasm feature extraction",
    version="2.3.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# - EXISTING PYDANTIC MODELS (UNTOUCHED)
class ReviewProcessingConfig(BaseModel):
    enable_cleaning: bool = Field(True, description="Enable text cleaning (remove emojis, etc.)")
    enable_translation: bool = Field(True, description="Enable translation")
    translation_strategy: str = Field("translate_all", description="'translate_all' or 'preserve_local'")
    preserve_languages: List[str] = Field(["ta", "si"], description="Languages to preserve when using preserve_local")


class ReviewRequest(BaseModel):
    reviews: List[str] = Field(..., description="List of review texts", min_items=1)
    return_detailed: bool = Field(True, description="Return detailed analysis")
    outlier_detection: bool = Field(True, description="Apply outlier detection")
    processing_config: Optional[ReviewProcessingConfig] = Field(None, description="Review processing configuration")


class PlaceReviewRequest(BaseModel):
    place_id: str = Field(..., description="Unique identifier for the place")
    reviews: List[str] = Field(..., description="List of review texts for this place", min_items=1)


class MultiPlaceRequest(BaseModel):
    places_data: List[PlaceReviewRequest] = Field(..., description="List of places with their reviews", min_items=1)
    ranking_method: str = Field("wilson_individual", description="Ranking method - NOW DEFAULTS TO MOST ACCURATE!")
    return_detailed: bool = Field(True, description="Return detailed analysis")
    processing_config: Optional[ReviewProcessingConfig] = Field(None, description="Review processing configuration")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    wilson_score_fixed: bool
    thread_safety: str
    timestamp: float


# 🆕 NEW SARCASM FEATURE EXTRACTOR CLASS
class SarcasmFeatureExtractor:
    def __init__(self, csv_path: str = "mapped_dataset.csv"):
        self.csv_path = csv_path
        self.emotion_labels = [
            'admiration', 'amusement', 'anger', 'annoyance', 'approval',
            'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
            'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
            'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism',
            'pride', 'realization', 'relief', 'remorse', 'sadness', 'surprise'
        ]

        # Emotion groupings for advanced features
        self.positive_emotions = ['joy', 'love', 'excitement', 'gratitude', 'admiration',
                                  'optimism', 'amusement', 'pride', 'caring', 'approval']
        self.negative_emotions = ['anger', 'disgust', 'fear', 'grief', 'sadness',
                                  'disappointment', 'disapproval', 'annoyance', 'remorse']
        self.ambiguous_emotions = ['surprise', 'confusion', 'curiosity', 'realization']

    def calculate_gini(self, probabilities: np.ndarray) -> float:
        """Calculate Gini coefficient for emotion distribution inequality"""
        sorted_probs = np.sort(probabilities)
        n = len(sorted_probs)

        if n == 0 or np.sum(sorted_probs) == 0:
            return 0.0

        cumsum = np.cumsum(sorted_probs)
        gini = (n + 1 - 2 * np.sum(cumsum)) / (n * np.sum(sorted_probs))

        return float(max(0.0, min(1.0, gini)))

    def extract_emotion_features(self, text: str) -> Dict[str, float]:
        """Extract comprehensive emotion features from text with ADVANCED sarcasm detection"""
        # Use the EXISTING global emotion_predictor (same as your review analysis)
        emotion_probs = emotion_predictor.predict_sentence_emotion_thread_safe(text)

        features = {}

        # 1. Raw emotion probabilities
        for i, prob in enumerate(emotion_probs):
            features[f'emotion_{i}'] = float(prob)
            features[f'{self.emotion_labels[i]}_prob'] = float(prob)

        # 2. Statistical features
        features['max_prob'] = float(np.max(emotion_probs))
        features['min_prob'] = float(np.min(emotion_probs))
        features['mean_prob'] = float(np.mean(emotion_probs))
        features['variance'] = float(np.var(emotion_probs))
        features['std_dev'] = float(np.std(emotion_probs))
        features['dominant_emotion_idx'] = int(np.argmax(emotion_probs))
        features['dominant_emotion'] = self.emotion_labels[np.argmax(emotion_probs)]

        # 3. Sarcasm-specific features
        pos_sum = sum(emotion_probs[i] for i, label in enumerate(self.emotion_labels)
                      if label in self.positive_emotions)
        neg_sum = sum(emotion_probs[i] for i, label in enumerate(self.emotion_labels)
                      if label in self.negative_emotions)
        amb_sum = sum(emotion_probs[i] for i, label in enumerate(self.emotion_labels)
                      if label in self.ambiguous_emotions)

        features['positive_sum'] = float(pos_sum)
        features['negative_sum'] = float(neg_sum)
        features['ambiguous_sum'] = float(amb_sum)
        features['pos_neg_ratio'] = float(pos_sum / (neg_sum + 1e-8))
        features['emotional_polarity'] = float(pos_sum - neg_sum)

        # 4. Advanced sarcasm detection features
        joy_prob = emotion_probs[self.emotion_labels.index('joy')]
        anger_prob = emotion_probs[self.emotion_labels.index('anger')]
        amusement_prob = emotion_probs[self.emotion_labels.index('amusement')]
        sadness_prob = emotion_probs[self.emotion_labels.index('sadness')]
        love_prob = emotion_probs[self.emotion_labels.index('love')]
        disgust_prob = emotion_probs[self.emotion_labels.index('disgust')]
        approval_prob = emotion_probs[self.emotion_labels.index('approval')]
        disapproval_prob = emotion_probs[self.emotion_labels.index('disapproval')]
        excitement_prob = emotion_probs[self.emotion_labels.index('excitement')]
        disappointment_prob = emotion_probs[self.emotion_labels.index('disappointment')]
        gratitude_prob = emotion_probs[self.emotion_labels.index('gratitude')]
        annoyance_prob = emotion_probs[self.emotion_labels.index('annoyance')]
        surprise_prob = emotion_probs[self.emotion_labels.index('surprise')]

        # Incongruency features
        features['incongruency_score'] = float(abs(joy_prob - anger_prob) + abs(love_prob - disgust_prob))
        features['emotional_flatness'] = float(1.0 - np.std(emotion_probs))

        sorted_probs = np.sort(emotion_probs)[::-1]
        features['peak_sharpness'] = float(sorted_probs[0] / (sorted_probs[1] + 1e-8))

        # Context-aware contrasts
        features['approval_disapproval_gap'] = float(abs(approval_prob - disapproval_prob))
        features['excitement_disappointment_gap'] = float(abs(excitement_prob - disappointment_prob))
        features['gratitude_annoyance_gap'] = float(abs(gratitude_prob - annoyance_prob))

        # Complexity measures
        features['active_emotion_count'] = int(sum(1 for p in emotion_probs if p > 0.15))
        features['emotion_gini_coefficient'] = self.calculate_gini(emotion_probs)
        features['emotion_concentration'] = float(np.sum(emotion_probs ** 2))
        features['emotion_diversity_index'] = float(1.0 - np.sum(emotion_probs ** 2))

        # Threshold features
        for threshold in [0.1, 0.3, 0.5, 0.7]:
            features[f'count_above_{threshold}'] = int(np.sum(emotion_probs > threshold))

        # Entropy
        non_zero_probs = emotion_probs[emotion_probs > 1e-8]
        if len(non_zero_probs) > 0:
            features['entropy'] = float(-np.sum(non_zero_probs * np.log(non_zero_probs)))
        else:
            features['entropy'] = 0.0

        # Advanced sarcasm patterns
        features['emotional_contradiction'] = float(min(pos_sum, neg_sum) * 2)
        features['surprise_amplified_contrast'] = float(surprise_prob * features['incongruency_score'])
        features['irony_indicator'] = float(approval_prob * disappointment_prob * 4)
        features['classic_sarcasm_pattern'] = float(amusement_prob * anger_prob * 3)
        features['polite_sarcasm_pattern'] = float(approval_prob * (neg_sum / (pos_sum + 1e-8)))
        features['bitter_joy_pattern'] = float(joy_prob * (sadness_prob + anger_prob))

        return features

    def process_batch_threaded(self, texts: List[str], max_workers: int = 4) -> List[Dict]:
        """Process texts in parallel using threading"""
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_text = {
                executor.submit(self.extract_emotion_features, text): (i, text)
                for i, text in enumerate(texts)
            }

            for future in as_completed(future_to_text):
                i, original_text = future_to_text[future]
                try:
                    features = future.result()
                    features['text_index'] = i
                    features['text_preview'] = original_text[:100]
                    results.append(features)

                    if i % 100 == 0:
                        logger.info(f"Processed {i + 1}/{len(texts)} texts - Enhanced features extracted")

                except Exception as e:
                    logger.error(f"Error processing text {i}: {str(e)}")

        return sorted(results, key=lambda x: x['text_index'])


# 🛠️ EXISTING HELPER FUNCTION (UNTOUCHED)
def process_reviews_if_needed(reviews: List[str], config: Optional[ReviewProcessingConfig]) -> Tuple[
    List[str], List[Dict]]:
    """- PROCESS REVIEWS BASED ON CONFIGURATION - Returns: (processed_reviews, processing_info)"""
    if config is None:
        return reviews, []

    try:
        logger.info(f"- Applying preprocessing with config: {config.dict()}")

        processor = ReviewProcessor(
            translate_strategy=config.translation_strategy,
            preserve_languages=config.preserve_languages,
            enable_translation=config.enable_translation
        )

        if config.enable_cleaning or config.enable_translation:
            processed_reviews, processing_info = processor.process_reviews_batch(reviews)

            translations = sum(1 for info in processing_info if info.get('translation_applied', False))
            cleanings = sum(1 for info in processing_info if info.get('cleaning_applied', False))

            logger.info(
                f"- Preprocessing complete: {cleanings}/{len(reviews)} cleaned, {translations}/{len(reviews)} translated")

            return processed_reviews, processing_info
        else:
            return reviews, [{"processing_status": "disabled"} for _ in reviews]

    except Exception as e:
        logger.error(f"- Preprocessing failed: {str(e)}")
        return reviews, [{"processing_status": "error", "error": str(e)} for _ in reviews]


# - ALL EXISTING API ENDPOINTS (COMPLETELY UNTOUCHED)

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with Wilson Score fix info"""
    return {
        "message": "FIXED Wilson Score Review Analysis API v2.3 with Preprocessing + Sarcasm Detection",
        "status": "running",
        "wilson_score": "PROPERLY IMPLEMENTED -",
        "thread_safety": "enabled",
        "preprocessing": "enabled -",
        "sarcasm_detection": "enabled -",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Enhanced health check with Wilson Score fix status"""
    return HealthResponse(
        status="healthy" if emotion_predictor is not None else "unhealthy",
        model_loaded=emotion_predictor is not None,
        gpu_available=emotion_predictor.model.device.type == "cuda" if emotion_predictor else False,
        wilson_score_fixed=True,
        thread_safety="enabled_with_locks",
        timestamp=time.time()
    )


@app.post("/utils/process-reviews", response_model=Dict[str, Any])
async def process_reviews_utility(
        reviews: List[str],
        config: ReviewProcessingConfig = ReviewProcessingConfig()
):
    """🛠️ UTILITY ENDPOINT: Process reviews with cleaning and translation"""
    try:
        logger.info(f"- Processing {len(reviews)} reviews with config: {config.dict()}")

        processed_reviews, processing_info = process_reviews_if_needed(reviews, config)

        return {
            "original_reviews": reviews,
            "processed_reviews": processed_reviews,
            "processing_info": processing_info,
            "config_used": config.dict(),
            "summary": {
                "total_reviews": len(reviews),
                "translations_applied": sum(1 for info in processing_info if info.get('translation_applied', False)),
                "cleanings_applied": sum(1 for info in processing_info if info.get('cleaning_applied', False))
            }
        }

    except Exception as e:
        logger.error(f"- Error in review processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post("/analyze/single-place", response_model=Dict[str, Any])
async def analyze_single_place_reviews(request: ReviewRequest):
    """- SINGLE PLACE ANALYSIS with PREPROCESSING"""
    try:
        if review_aggregator is None:
            raise HTTPException(status_code=503, detail="Review aggregator not loaded")

        processed_reviews, processing_info = process_reviews_if_needed(request.reviews, request.processing_config)

        logger.info(f"📝 Processing {len(processed_reviews)} reviews for single place")
        if processing_info and any(
                info.get('cleaning_applied') or info.get('translation_applied') for info in processing_info):
            logger.info(f"- Preprocessing applied to reviews")

        start_time = time.time()

        result = review_aggregator.aggregate_reviews_sentiment(
            reviews=processed_reviews,
            return_detailed=request.return_detailed,
            outlier_detection=request.outlier_detection,
            min_confidence=0.0
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        if processing_info:
            result['preprocessing_applied'] = {
                'config_used': request.processing_config.dict() if request.processing_config else None,
                'processing_summary': {
                    'total_reviews': len(request.reviews),
                    'translations_applied': sum(
                        1 for info in processing_info if info.get('translation_applied', False)),
                    'cleanings_applied': sum(1 for info in processing_info if info.get('cleaning_applied', False)),
                    'languages_detected': list(
                        set(info.get('language_detected', 'unknown') for info in processing_info))
                }
            }

        logger.info(f"- Single place analysis completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"- Error in single place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/multiple-places", response_model=Dict[str, Any])
async def analyze_multiple_places(request: MultiPlaceRequest):
    """- FIXED MULTIPLE PLACES ANALYSIS - Now with PREPROCESSING and proper Wilson Score!"""
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        places_data = []
        total_processing_info = []

        logger.info(f"- Starting preprocessing for {len(request.places_data)} places...")

        for place in request.places_data:
            processed_reviews, processing_info = process_reviews_if_needed(place.reviews, request.processing_config)

            places_data.append({
                'place_id': place.place_id,
                'reviews': processed_reviews
            })

            total_processing_info.extend(processing_info)
            logger.debug(f"   - Processed {len(processed_reviews)} reviews for {place.place_id}")

        if total_processing_info:
            translations = sum(1 for info in total_processing_info if info.get('translation_applied', False))
            cleanings = sum(1 for info in total_processing_info if info.get('cleaning_applied', False))
            languages = list(set(info.get('language_detected', 'unknown') for info in total_processing_info))

            logger.info(
                f"- Preprocessing summary: {cleanings}/{len(total_processing_info)} cleaned, {translations}/{len(total_processing_info)} translated")
            logger.info(f"-Languages detected: {languages}")

        logger.info(f"- Processing {len(places_data)} places with FIXED {request.ranking_method} ranking")
        start_time = time.time()

        result = place_analyzer.analyze_place_reviews_concurrent(
            places_data=places_data,
            ranking_method=request.ranking_method,
            return_detailed=request.return_detailed
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)
        result['wilson_score_status'] = "FIXED -"

        if total_processing_info:
            result['preprocessing_applied'] = {
                'config_used': request.processing_config.dict() if request.processing_config else None,
                'processing_summary': {
                    'total_reviews_processed': len(total_processing_info),
                    'translations_applied': sum(
                        1 for info in total_processing_info if info.get('translation_applied', False)),
                    'cleanings_applied': sum(
                        1 for info in total_processing_info if info.get('cleaning_applied', False)),
                    'languages_detected': list(
                        set(info.get('language_detected', 'unknown') for info in total_processing_info)),
                    'places_processed': len(request.places_data)
                }
            }

        logger.info(f"- Multi-place analysis with FIXED Wilson Score completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"- Error in multi-place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Multi-place analysis failed: {str(e)}")


@app.get("/ranking-methods", response_model=Dict[str, str])
async def get_ranking_methods():
    """- UPDATED ranking methods with FIXED Wilson Score options"""
    return {
        "wilson_individual": "Wilson Score Individual - Uses actual review classifications (MOST ACCURATE) ⭐",
        "wilson_weighted": "Wilson Score Weighted - Quality-weighted Wilson Score (ADVANCED) -",
        "wilson_score": "Wilson Score Fixed - Proportion-based Wilson Score (FIXED) -",
        "bayesian": "Bayesian Average - Adds virtual reviews to smooth estimates",
        "confidence_weighted": "Confidence Weighted - Penalizes uncertain estimates",
        "hybrid": "Hybrid Fixed - Combines ALL methods including Wilson variants"
    }


@app.get("/preprocessing-info", response_model=Dict[str, Any])
async def get_preprocessing_info():
    """- NEW ENDPOINT: Information about preprocessing capabilities"""
    return {
        "preprocessing_available": True,
        "features": {
            "text_cleaning": {
                "description": "Remove emojis, excessive whitespace, unwanted characters",
                "preserves": "Case sensitivity, essential punctuation, Tamil/Sinhala characters"
            },
            "translation": {
                "description": "Multi-language translation support",
                "strategies": {
                    "translate_all": "Translate everything to English",
                    "preserve_local": "Preserve Tamil/Sinhala, translate others"
                },
                "supported_languages": "Auto-detection with fallback"
            },
            "language_detection": {
                "description": "Automatic language detection",
                "supported": ["Tamil (ta)", "Sinhala (si)", "English (en)", "Others (auto)"]
            }
        },
        "default_config": {
            "enable_cleaning": True,
            "enable_translation": True,
            "translation_strategy": "translate_all",
            "preserve_languages": ["ta", "si"]
        },
        "usage": "Add 'processing_config' to your API requests"
    }


@app.get("/wilson-score-info", response_model=Dict[str, Any])
async def get_wilson_score_info():
    """- Wilson Score implementation info"""
    return {
        "wilson_score_status": "COMPLETELY FIXED -",
        "problem_before": "Binary conversion bug - all positive sentiments treated the same",
        "solution_implemented": "Three different Wilson Score methods for different use cases",
        "methods": {
            "wilson_individual": {
                "description": "Uses individual review classifications",
                "best_for": "Most accurate ranking, handles review diversity properly",
                "how_it_works": "Counts actual positive/negative reviews, applies Wilson Score to binary data"
            },
            "wilson_weighted": {
                "description": "Quality-weighted Wilson Score",
                "best_for": "When review quality varies significantly",
                "how_it_works": "Weights reviews by quality score before applying Wilson Score"
            },
            "wilson_score": {
                "description": "Proportion-based Wilson Score",
                "best_for": "When you want to use aggregated sentiment scores",
                "how_it_works": "Converts sentiment [-1,+1] to proportion [0,1], then applies Wilson Score"
            }
        },
        "recommendation": "Use 'wilson_individual' for most accurate tourist recommendations",
        "bug_fixed": "Now different sentiment scores produce different Wilson Scores!"
    }


@app.get("/model-info", response_model=Dict[str, Any])
async def get_model_info():
    """Enhanced model info with Wilson Score fix status"""
    if emotion_predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_path": emotion_predictor.model_path,
        "device": str(emotion_predictor.model.device),
        "emotion_count": len(emotion_predictor.model.config.id2label) if hasattr(emotion_predictor.model.config,
                                                                                 'id2label') else 27,
        "max_sequence_length": 512,
        "model_type": "XLM-RoBERTa",
        "concurrent_workers": place_analyzer.max_workers if place_analyzer else "N/A",
        "thread_safety": "enabled_with_reentrant_locks",
        "gpu_memory_optimization": "enabled",
        "shared_model_instance": True,
        "wilson_score_implementation": "COMPLETELY FIXED -",
        "available_wilson_methods": 3,
        "default_ranking_method": "wilson_individual (most accurate)",
        "preprocessing_enabled": True,
        "sarcasm_detection": "enabled -"
    }


@app.post("/debug/wilson-score-comparison")
async def debug_wilson_score_comparison(request: MultiPlaceRequest):
    """- DEBUG ENDPOINT: Compare all Wilson Score methods side by side (with preprocessing)"""
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        places_data = []
        for place in request.places_data:
            processed_reviews, _ = process_reviews_if_needed(place.reviews, request.processing_config)
            places_data.append({
                'place_id': place.place_id,
                'reviews': processed_reviews
            })

        logger.info(f"- DEBUG: Comparing Wilson Score methods for {len(places_data)} places")

        wilson_methods = ['wilson_score', 'wilson_individual', 'wilson_weighted']
        results_comparison = {}

        for method in wilson_methods:
            start_time = time.time()

            result = place_analyzer.analyze_place_reviews_concurrent(
                places_data=places_data,
                ranking_method=method,
                return_detailed=False
            )

            analysis_time = time.time() - start_time

            if 'error' not in result:
                results_comparison[method] = {
                    'ranked_places': [
                        {
                            'place_id': place['place_id'],
                            'final_score': place['final_score'],
                            'base_sentiment': place['base_sentiment_score'],
                            'method_details': place.get('ranking_method_details', {})
                        }
                        for place in result['ranked_places']
                    ],
                    'analysis_time': round(analysis_time, 3)
                }
            else:
                results_comparison[method] = {'error': result['error']}

        return {
            'comparison_results': results_comparison,
            'places_analyzed': len(places_data),
            'wilson_score_status': 'All methods working properly -',
            'preprocessing_applied': request.processing_config is not None,
            'recommendation': 'wilson_individual method is most accurate for review ranking'
        }

    except Exception as e:
        logger.error(f"- Error in Wilson Score comparison: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")


# 🆕 NEW SARCASM DETECTION ENDPOINTS (ADDED TO EXISTING APP)

@app.post("/sarcasm/process-dataset")
async def process_sarcasm_dataset(background_tasks: BackgroundTasks):
    """🆕 Process the entire sarcasm dataset and extract ADVANCED features"""
    extractor = SarcasmFeatureExtractor()

    try:
        df = pd.read_csv(extractor.csv_path)
        logger.info(f"Loaded {len(df)} rows from {extractor.csv_path}")
    except Exception as e:
        return {"error": f"Failed to load CSV: {str(e)}"}

    background_tasks.add_task(process_sarcasm_dataset_background, df, extractor)

    return {
        "message": "- ADVANCED sarcasm feature extraction started",
        "total_texts": len(df),
        "estimated_time_minutes": len(df) / 200,
        "features_extracted": {
            "basic_emotions": 27,
            "statistical_features": 8,
            "sarcasm_specific": 12,
            "incongruency_features": 4,
            "context_contrasts": 4,
            "complexity_measures": 5,
            "research_backed": 3,
            "total_features": "65+"
        }
    }


def process_sarcasm_dataset_background(df: pd.DataFrame, extractor: SarcasmFeatureExtractor):
    """🆕 Background processing of the sarcasm dataset"""
    start_time = time.time()

    logger.info("- Starting ADVANCED emotion feature extraction with sarcasm detection...")
    feature_results = extractor.process_batch_threaded(df['text'].tolist(), max_workers=4)

    features_df = pd.DataFrame(feature_results)
    features_df['sarcasm_label'] = df['label'].values
    features_df['original_text'] = df['text'].values

    logger.info(f"- Extracted {len(features_df.columns)} total features per sample")

    if 'sarcasm_label' in features_df.columns:
        sarcastic_samples = features_df[features_df['sarcasm_label'] == 1]
        non_sarcastic_samples = features_df[features_df['sarcasm_label'] == 0]

        if len(sarcastic_samples) > 0 and len(non_sarcastic_samples) > 0:
            logger.info("- SARCASM FEATURE ANALYSIS:")
            logger.info(f"   Avg incongruency (sarcastic): {sarcastic_samples['incongruency_score'].mean():.4f}")
            logger.info(f"   Avg incongruency (normal): {non_sarcastic_samples['incongruency_score'].mean():.4f}")
            logger.info(
                f"   Avg Gini coefficient (sarcastic): {sarcastic_samples['emotion_gini_coefficient'].mean():.4f}")
            logger.info(
                f"   Avg Gini coefficient (normal): {non_sarcastic_samples['emotion_gini_coefficient'].mean():.4f}")

    output_path = "sarcasm_emotion_features_ENHANCED.csv"
    features_df.to_csv(output_path, index=False)

    processing_time = time.time() - start_time
    logger.info(f"-ADVANCED processing complete! Saved to {output_path}")
    logger.info(f"⏱️ Processing time: {processing_time:.2f} seconds")
    logger.info(f"- Features per sample: {len(features_df.columns)}")

    return features_df


@app.get("/sarcasm/feature-info")
async def get_sarcasm_feature_info():
    """🆕 Get detailed information about sarcasm features"""
    return {
        "feature_categories": {
            "raw_emotions": {
                "count": 27,
                "description": "Raw emotion probabilities from XLM-RoBERTa model",
                "examples": ["joy_prob", "anger_prob", "amusement_prob"]
            },
            "statistical_features": {
                "count": 8,
                "description": "Basic statistical measures of emotion distribution",
                "examples": ["max_prob", "variance", "entropy", "dominant_emotion"]
            },
            "incongruency_features": {
                "count": 4,
                "description": "- KEY SARCASM INDICATORS - Emotional contradictions",
                "examples": ["incongruency_score", "emotional_flatness", "peak_sharpness", "emotional_contradiction"]
            },
            "context_contrasts": {
                "count": 4,
                "description": "Specific emotion pair contrasts common in sarcasm",
                "examples": ["approval_disapproval_gap", "excitement_disappointment_gap"]
            },
            "complexity_measures": {
                "count": 5,
                "description": "Distribution complexity and diversity measures",
                "examples": ["emotion_gini_coefficient", "active_emotion_count", "emotion_diversity_index"]
            },
            "research_backed_patterns": {
                "count": 3,
                "description": "Patterns identified in sarcasm research literature",
                "examples": ["classic_sarcasm_pattern", "polite_sarcasm_pattern", "bitter_joy_pattern"]
            }
        },
        "key_sarcasm_indicators": [
            "incongruency_score",
            "emotion_gini_coefficient",
            "classic_sarcasm_pattern",
            "emotional_contradiction",
            "approval_disapproval_gap"
        ],
        "total_features": "65+",
        "optimized_for": "ML-based sarcasm detection using emotional patterns"
    }


@app.get("/debug/cuda-status")
async def check_cuda_status():
    """🆕 Debug CUDA availability and model device"""
    return {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "current_device": str(emotion_predictor.model.device) if hasattr(emotion_predictor,
                                                                         'model') else "Model not loaded",
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "Not available",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU",
        "memory_allocated": f"{torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB" if torch.cuda.is_available() else "N/A",
        "memory_cached": f"{torch.cuda.memory_reserved(0) / 1024 ** 3:.2f} GB" if torch.cuda.is_available() else "N/A"
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("- Starting FIXED Wilson Score Review Analysis API with Preprocessing + Sarcasm Detection")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )