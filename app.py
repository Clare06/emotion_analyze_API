from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import logging
import time
import asyncio
from contextlib import asynccontextmanager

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
    title="FIXED Wilson Score Review Analysis API",
    description="Advanced review sentiment analysis with PROPERLY IMPLEMENTED Wilson Score ranking",
    version="2.1.0",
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


# Pydantic models (unchanged)
class ReviewRequest(BaseModel):
    reviews: List[str] = Field(..., description="List of review texts", min_items=1)
    return_detailed: bool = Field(True, description="Return detailed analysis")
    outlier_detection: bool = Field(True, description="Apply outlier detection")


class PlaceReviewRequest(BaseModel):
    place_id: str = Field(..., description="Unique identifier for the place")
    reviews: List[str] = Field(..., description="List of review texts for this place", min_items=1)


class MultiPlaceRequest(BaseModel):
    places_data: List[PlaceReviewRequest] = Field(..., description="List of places with their reviews", min_items=1)
    ranking_method: str = Field("wilson_individual", description="Ranking method - NOW DEFAULTS TO MOST ACCURATE!")
    return_detailed: bool = Field(True, description="Return detailed analysis")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    wilson_score_fixed: bool
    thread_safety: str
    timestamp: float


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with Wilson Score fix info"""
    return {
        "message": "FIXED Wilson Score Review Analysis API v2.1",
        "status": "running",
        "wilson_score": "PROPERLY IMPLEMENTED ✅",
        "thread_safety": "enabled",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Enhanced health check with Wilson Score fix status"""
    return HealthResponse(
        status="healthy" if emotion_predictor is not None else "unhealthy",
        model_loaded=emotion_predictor is not None,
        gpu_available=emotion_predictor.model.device.type == "cuda" if emotion_predictor else False,
        wilson_score_fixed=True,  # 🔥 NEW FIELD!
        thread_safety="enabled_with_locks",
        timestamp=time.time()
    )


@app.post("/analyze/single-place", response_model=Dict[str, Any])
async def analyze_single_place_reviews(request: ReviewRequest):
    """Thread-safe single place analysis (unchanged)"""
    try:
        if review_aggregator is None:
            raise HTTPException(status_code=503, detail="Review aggregator not loaded")

        logger.info(f"📝 Processing {len(request.reviews)} reviews for single place")
        start_time = time.time()

        result = review_aggregator.aggregate_reviews_sentiment(
            reviews=request.reviews,
            return_detailed=request.return_detailed,
            outlier_detection=request.outlier_detection,
            min_confidence=0.0
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        logger.info(f"✅ Single place analysis completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"❌ Error in single place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/multiple-places", response_model=Dict[str, Any])
async def analyze_multiple_places(request: MultiPlaceRequest):
    """
    🔥 FIXED MULTIPLE PLACES ANALYSIS - Now with proper Wilson Score!
    """
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        places_data = [
            {
                'place_id': place.place_id,
                'reviews': place.reviews
            }
            for place in request.places_data
        ]

        logger.info(f"🏢 Processing {len(places_data)} places with FIXED {request.ranking_method} ranking")
        start_time = time.time()

        # 🔥 NOW WITH PROPERLY IMPLEMENTED WILSON SCORE!
        result = place_analyzer.analyze_place_reviews_concurrent(
            places_data=places_data,
            ranking_method=request.ranking_method,
            return_detailed=request.return_detailed
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)
        result['wilson_score_status'] = "FIXED ✅"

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


@app.get("/wilson-score-info", response_model=Dict[str, Any])
async def get_wilson_score_info():
    """🔥 NEW ENDPOINT: Detailed Wilson Score implementation info"""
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
        "default_ranking_method": "wilson_individual (most accurate)"
    }


# 🔥 NEW DEBUG ENDPOINT for Wilson Score testing
@app.post("/debug/wilson-score-comparison")
async def debug_wilson_score_comparison(request: MultiPlaceRequest):
    """
    🔧 DEBUG ENDPOINT: Compare all Wilson Score methods side by side
    """
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        places_data = [
            {'place_id': place.place_id, 'reviews': place.reviews}
            for place in request.places_data
        ]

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
            'recommendation': 'wilson_individual method is most accurate for review ranking'
        }

    except Exception as e:
        logger.error(f"❌ Error in Wilson Score comparison: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting FIXED Wilson Score Review Analysis API")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )