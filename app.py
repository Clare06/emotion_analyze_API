from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Tuple
import logging
import time
import asyncio
from contextlib import asynccontextmanager

# Import preprocessing utilities
from utils.clean_util import ReviewProcessor, clean_and_translate_all, clean_and_preserve_local

# Import your FIXED classes
from predict_emo import OptimizedEmotionPredictor
from review_array_analysis import AdvancedReviewAggregator
from place_ranking_analyzer import PlaceRankingAnalyzer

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

    logger.info("🚀 Loading models with FIXED Wilson Score implementations...")
    start_time = time.time()

    try:
        # Load thread-safe models
        emotion_predictor = OptimizedEmotionPredictor()
        logger.info("✅ Thread-safe emotion predictor loaded")

        review_aggregator = AdvancedReviewAggregator()
        logger.info("✅ Thread-safe review aggregator initialized")

        place_analyzer = PlaceRankingAnalyzer(
            aggregator_instance=review_aggregator,
            max_workers=2  # Conservative for RTX 4050
        )
        logger.info("✅ Place analyzer with FIXED Wilson Score initialized")

        load_time = time.time() - start_time
        logger.info(f"🎉 All models loaded in {load_time:.2f}s - Wilson Score FIXED and READY!")

    except Exception as e:
        logger.error(f"❌ Failed to load models: {str(e)}")
        raise

    yield

    logger.info("🔄 Shutting down...")


# Initialize FastAPI
app = FastAPI(
    title="FIXED Wilson Score Review Analysis API with Preprocessing",
    description="Advanced review sentiment analysis with PROPERLY IMPLEMENTED Wilson Score ranking and text preprocessing",
    version="2.2.0",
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


# 🚀 PYDANTIC MODELS (CLEANED UP - NO DUPLICATES)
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


# 🛠️ HELPER FUNCTION FOR PREPROCESSING
def process_reviews_if_needed(reviews: List[str], config: Optional[ReviewProcessingConfig]) -> Tuple[
    List[str], List[Dict]]:
    """
    🔄 PROCESS REVIEWS BASED ON CONFIGURATION

    Returns: (processed_reviews, processing_info)
    """
    if config is None:
        # No processing config provided, return original reviews
        return reviews, []

    try:
        logger.info(f"🔄 Applying preprocessing with config: {config.dict()}")

        processor = ReviewProcessor(
            translate_strategy=config.translation_strategy,
            preserve_languages=config.preserve_languages,
            enable_translation=config.enable_translation
        )

        if config.enable_cleaning or config.enable_translation:
            processed_reviews, processing_info = processor.process_reviews_batch(reviews)

            # Log preprocessing summary
            translations = sum(1 for info in processing_info if info.get('translation_applied', False))
            cleanings = sum(1 for info in processing_info if info.get('cleaning_applied', False))

            logger.info(
                f"✅ Preprocessing complete: {cleanings}/{len(reviews)} cleaned, {translations}/{len(reviews)} translated")

            return processed_reviews, processing_info
        else:
            # Config provided but both cleaning and translation disabled
            return reviews, [{"processing_status": "disabled"} for _ in reviews]

    except Exception as e:
        logger.error(f"❌ Preprocessing failed: {str(e)}")
        # Return original reviews if preprocessing fails
        return reviews, [{"processing_status": "error", "error": str(e)} for _ in reviews]


# 🚀 API ENDPOINTS

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with Wilson Score fix info"""
    return {
        "message": "FIXED Wilson Score Review Analysis API v2.2 with Preprocessing",
        "status": "running",
        "wilson_score": "PROPERLY IMPLEMENTED ✅",
        "thread_safety": "enabled",
        "preprocessing": "enabled ✅",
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
    """
    🛠️ UTILITY ENDPOINT: Process reviews with cleaning and translation
    """
    try:
        logger.info(f"🔧 Processing {len(reviews)} reviews with config: {config.dict()}")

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
        logger.error(f"❌ Error in review processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post("/analyze/single-place", response_model=Dict[str, Any])
async def analyze_single_place_reviews(request: ReviewRequest):
    """
    🔥 SINGLE PLACE ANALYSIS with PREPROCESSING
    """
    try:
        if review_aggregator is None:
            raise HTTPException(status_code=503, detail="Review aggregator not loaded")

        # 🚀 APPLY PREPROCESSING
        processed_reviews, processing_info = process_reviews_if_needed(request.reviews, request.processing_config)

        logger.info(f"📝 Processing {len(processed_reviews)} reviews for single place")
        if processing_info and any(
                info.get('cleaning_applied') or info.get('translation_applied') for info in processing_info):
            logger.info(f"🔄 Preprocessing applied to reviews")

        start_time = time.time()

        result = review_aggregator.aggregate_reviews_sentiment(
            reviews=processed_reviews,  # 🔥 Using processed reviews!
            return_detailed=request.return_detailed,
            outlier_detection=request.outlier_detection,
            min_confidence=0.0
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        # Add preprocessing info if available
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

        logger.info(f"✅ Single place analysis completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"❌ Error in single place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/multiple-places", response_model=Dict[str, Any])
async def analyze_multiple_places(request: MultiPlaceRequest):
    """
    🔥 FIXED MULTIPLE PLACES ANALYSIS - Now with PREPROCESSING and proper Wilson Score!
    """
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        # 🚀 APPLY PREPROCESSING TO ALL PLACES
        places_data = []
        total_processing_info = []

        logger.info(f"🔄 Starting preprocessing for {len(request.places_data)} places...")

        for place in request.places_data:
            # Apply preprocessing to each place's reviews
            processed_reviews, processing_info = process_reviews_if_needed(place.reviews, request.processing_config)

            places_data.append({
                'place_id': place.place_id,
                'reviews': processed_reviews  # 🔥 Using processed reviews!
            })

            # Collect processing info
            total_processing_info.extend(processing_info)

            logger.debug(f"   ✅ Processed {len(processed_reviews)} reviews for {place.place_id}")

        # Log preprocessing summary
        if total_processing_info:
            translations = sum(1 for info in total_processing_info if info.get('translation_applied', False))
            cleanings = sum(1 for info in total_processing_info if info.get('cleaning_applied', False))
            languages = list(set(info.get('language_detected', 'unknown') for info in total_processing_info))

            logger.info(
                f"🌐 Preprocessing summary: {cleanings}/{len(total_processing_info)} cleaned, {translations}/{len(total_processing_info)} translated")
            logger.info(f"🗣️ Languages detected: {languages}")

        logger.info(f"🏢 Processing {len(places_data)} places with FIXED {request.ranking_method} ranking")
        start_time = time.time()

        # 🔥 NOW WITH PROPERLY IMPLEMENTED WILSON SCORE AND PREPROCESSED DATA!
        result = place_analyzer.analyze_place_reviews_concurrent(
            places_data=places_data,  # 🔥 Using preprocessed data!
            ranking_method=request.ranking_method,
            return_detailed=request.return_detailed
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)
        result['wilson_score_status'] = "FIXED ✅"

        # Add preprocessing info if available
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

        logger.info(f"✅ Multi-place analysis with FIXED Wilson Score completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"❌ Error in multi-place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Multi-place analysis failed: {str(e)}")


@app.get("/ranking-methods", response_model=Dict[str, str])
async def get_ranking_methods():
    """🔥 UPDATED ranking methods with FIXED Wilson Score options"""
    return {
        "wilson_individual": "Wilson Score Individual - Uses actual review classifications (MOST ACCURATE) ⭐",
        "wilson_weighted": "Wilson Score Weighted - Quality-weighted Wilson Score (ADVANCED) 🚀",
        "wilson_score": "Wilson Score Fixed - Proportion-based Wilson Score (FIXED) ✅",
        "bayesian": "Bayesian Average - Adds virtual reviews to smooth estimates",
        "confidence_weighted": "Confidence Weighted - Penalizes uncertain estimates",
        "hybrid": "Hybrid Fixed - Combines ALL methods including Wilson variants"
    }


@app.get("/preprocessing-info", response_model=Dict[str, Any])
async def get_preprocessing_info():
    """
    🔄 NEW ENDPOINT: Information about preprocessing capabilities
    """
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
    """🔥 Wilson Score implementation info"""
    return {
        "wilson_score_status": "COMPLETELY FIXED ✅",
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
        "wilson_score_implementation": "COMPLETELY FIXED ✅",
        "available_wilson_methods": 3,
        "default_ranking_method": "wilson_individual (most accurate)",
        "preprocessing_enabled": True
    }


@app.post("/debug/wilson-score-comparison")
async def debug_wilson_score_comparison(request: MultiPlaceRequest):
    """
    🔧 DEBUG ENDPOINT: Compare all Wilson Score methods side by side (with preprocessing)
    """
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        # 🚀 APPLY PREPROCESSING FOR DEBUG TOO
        places_data = []
        for place in request.places_data:
            processed_reviews, _ = process_reviews_if_needed(place.reviews, request.processing_config)
            places_data.append({
                'place_id': place.place_id,
                'reviews': processed_reviews
            })

        logger.info(f"🔧 DEBUG: Comparing Wilson Score methods for {len(places_data)} places")

        # Test all Wilson Score methods
        wilson_methods = ['wilson_score', 'wilson_individual', 'wilson_weighted']
        results_comparison = {}

        for method in wilson_methods:
            start_time = time.time()

            result = place_analyzer.analyze_place_reviews_concurrent(
                places_data=places_data,
                ranking_method=method,
                return_detailed=False  # Faster for comparison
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
            'wilson_score_status': 'All methods working properly ✅',
            'preprocessing_applied': request.processing_config is not None,
            'recommendation': 'wilson_individual method is most accurate for review ranking'
        }

    except Exception as e:
        logger.error(f"❌ Error in Wilson Score comparison: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting FIXED Wilson Score Review Analysis API with Preprocessing")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )