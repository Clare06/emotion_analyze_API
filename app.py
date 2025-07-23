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

# 🔥 GLOBAL SHARED INSTANCES (Thread-safe now!)
emotion_predictor = None
review_aggregator = None
place_analyzer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    🚀 FIXED MODEL LOADING WITH PROPER RESOURCE SHARING
    """
    global emotion_predictor, review_aggregator, place_analyzer

    logger.info("🚀 Loading models on startup...")
    start_time = time.time()

    try:
        # 🔥 STEP 1: Load emotion predictor (thread-safe now)
        emotion_predictor = OptimizedEmotionPredictor()
        logger.info("✅ Thread-safe emotion predictor loaded")

        # 🔥 STEP 2: Create review aggregator (shares the same model instance)
        review_aggregator = AdvancedReviewAggregator()
        logger.info("✅ Thread-safe review aggregator initialized")

        # 🔥 STEP 3: Create place analyzer (shares the aggregator instance)
        place_analyzer = PlaceRankingAnalyzer(
            aggregator_instance=review_aggregator,  # SHARED instance!
            max_workers=2  # Conservative for RTX 4050 6GB
        )
        logger.info("✅ Thread-safe place analyzer initialized")

        load_time = time.time() - start_time
        logger.info(f"🎉 All models loaded in {load_time:.2f}s - READY FOR CONCURRENT REQUESTS!")

    except Exception as e:
        logger.error(f"❌ Failed to load models: {str(e)}")
        raise

    yield  # App runs here

    logger.info("🔄 Shutting down...")


# Initialize FastAPI with lifespan
app = FastAPI(
    title="Thread-Safe Review Sentiment Analysis API",
    description="Advanced review sentiment analysis with concurrent place ranking",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware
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
    ranking_method: str = Field("wilson_score", description="Ranking method")
    return_detailed: bool = Field(True, description="Return detailed analysis")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    thread_safety: str
    timestamp: float


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Thread-Safe Review Sentiment Analysis API v2.0",
        "status": "running",
        "thread_safety": "enabled",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Enhanced health check with thread safety info"""
    return HealthResponse(
        status="healthy" if emotion_predictor is not None else "unhealthy",
        model_loaded=emotion_predictor is not None,
        gpu_available=emotion_predictor.model.device.type == "cuda" if emotion_predictor else False,
        thread_safety="enabled_with_locks",
        timestamp=time.time()
    )


@app.post("/analyze/single-place", response_model=Dict[str, Any])
async def analyze_single_place_reviews(request: ReviewRequest):
    """
    🔒 THREAD-SAFE SINGLE PLACE ANALYSIS
    """
    try:
        if review_aggregator is None:
            raise HTTPException(status_code=503, detail="Review aggregator not loaded")

        logger.info(f"📝 Processing {len(request.reviews)} reviews for single place")
        start_time = time.time()

        # 🔥 NOW THREAD-SAFE!
        result = review_aggregator.aggregate_reviews_sentiment(
            reviews=request.reviews,
            return_detailed=request.return_detailed,
            outlier_detection=request.outlier_detection,
            min_confidence=0.0
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        logger.info(f"✅ Single place analysis completed in {analysis_time:.2f}s - "
                    f"Score: {result.get('final_sentiment_score', 'N/A')}")

        return result

    except Exception as e:
        logger.error(f"❌ Error in single place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/multiple-places", response_model=Dict[str, Any])
async def analyze_multiple_places(request: MultiPlaceRequest):
    """
    🔒 THREAD-SAFE MULTIPLE PLACES ANALYSIS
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

        logger.info(f"🏢 Processing {len(places_data)} places with {request.ranking_method} ranking")
        start_time = time.time()

        # 🔥 NOW COMPLETELY THREAD-SAFE!
        result = place_analyzer.analyze_place_reviews_concurrent(
            places_data=places_data,
            ranking_method=request.ranking_method,
            return_detailed=request.return_detailed
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        logger.info(f"✅ Multi-place analysis completed in {analysis_time:.2f}s")

        return result

    except Exception as e:
        logger.error(f"❌ Error in multi-place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Multi-place analysis failed: {str(e)}")


@app.get("/ranking-methods", response_model=Dict[str, str])
async def get_ranking_methods():
    """Get available ranking methods"""
    return {
        "wilson_score": "Wilson Score Interval - Robust for small samples (Recommended)",
        "bayesian": "Bayesian Average - Adds virtual reviews to smooth estimates",
        "confidence_weighted": "Confidence Weighted - Penalizes uncertain estimates",
        "hybrid": "Hybrid - Combines all methods for balanced results"
    }


@app.get("/model-info", response_model=Dict[str, Any])
async def get_model_info():
    """Get comprehensive model information"""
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
        "shared_model_instance": True
    }


# 🔍 NEW DEBUG ENDPOINT
@app.get("/debug/thread-info")
async def debug_thread_info():
    """Debug endpoint to check thread safety"""
    import threading

    return {
        "current_thread": threading.current_thread().ident,
        "active_threads": threading.active_count(),
        "model_lock_type": type(emotion_predictor._model_lock).__name__ if emotion_predictor else "N/A",
        "aggregation_lock_type": type(review_aggregator._aggregation_lock).__name__ if review_aggregator else "N/A"
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting Thread-Safe Review Analysis API")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # 🔥 CRITICAL: Disable reload for model persistence
        workers=1,  # 🔥 CRITICAL: Single worker to share model in memory
        log_level="info"
    )