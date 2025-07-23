from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import logging
import time
import asyncio
from contextlib import asynccontextmanager

# Import your classes
from predict_emo import OptimizedEmotionPredictor
from review_array_analysis import AdvancedReviewAggregator
from place_ranking_analyzer import PlaceRankingAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables to store loaded models (Singleton Pattern)
emotion_predictor = None
review_aggregator = None
place_analyzer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models on startup and keep them in memory
    This ensures models are loaded once and reused for all requests
    """
    global emotion_predictor, review_aggregator, place_analyzer

    logger.info("🚀 Loading models on startup...")
    start_time = time.time()

    try:
        # Load emotion predictor (this loads the XLM-RoBERTa model)
        emotion_predictor = OptimizedEmotionPredictor()
        logger.info("✅ Emotion predictor loaded successfully")

        # Initialize review aggregator (uses the same predictor instance)
        review_aggregator = AdvancedReviewAggregator()
        logger.info("✅ Review aggregator initialized")

        # Initialize place analyzer (uses the same aggregator instance)
        place_analyzer = PlaceRankingAnalyzer(
            aggregator_instance=review_aggregator,
            max_workers=3  # Adjust based on your RTX 4050 6GB
        )
        logger.info("✅ Place analyzer initialized")

        load_time = time.time() - start_time
        logger.info(f"🎉 All models loaded in {load_time:.2f} seconds")

    except Exception as e:
        logger.error(f"❌ Failed to load models: {str(e)}")
        raise

    yield  # App runs here

    # Cleanup (if needed)
    logger.info("🔄 Shutting down...")


# Initialize FastAPI with lifespan
app = FastAPI(
    title="Review Sentiment Analysis API",
    description="Advanced review sentiment analysis with place ranking",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class ReviewRequest(BaseModel):
    reviews: List[str] = Field(..., description="List of review texts", min_items=1)
    return_detailed: bool = Field(True, description="Return detailed analysis")
    outlier_detection: bool = Field(True, description="Apply outlier detection")


class PlaceReviewRequest(BaseModel):
    place_id: str = Field(..., description="Unique identifier for the place")
    reviews: List[str] = Field(..., description="List of review texts for this place", min_items=1)


class MultiPlaceRequest(BaseModel):
    places_data: List[PlaceReviewRequest] = Field(..., description="List of places with their reviews", min_items=1)
    ranking_method: str = Field("wilson_score",
                                description="Ranking method: wilson_score, bayesian, confidence_weighted, hybrid")
    return_detailed: bool = Field(True, description="Return detailed analysis")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    timestamp: float


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Review Sentiment Analysis API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if emotion_predictor is not None else "unhealthy",
        model_loaded=emotion_predictor is not None,
        gpu_available=emotion_predictor.model.device.type == "cuda" if emotion_predictor else False,
        timestamp=time.time()
    )


@app.post("/analyze/single-place", response_model=Dict[str, Any])
async def analyze_single_place_reviews(request: ReviewRequest):
    """
    Analyze reviews for a single place
    Returns aggregated sentiment score (-1 to +1)
    """
    try:
        if review_aggregator is None:
            raise HTTPException(status_code=503, detail="Review aggregator not loaded")

        logger.info(f"📝 Analyzing {len(request.reviews)} reviews for single place")
        start_time = time.time()

        # Use your existing function
        result = review_aggregator.aggregate_reviews_sentiment(
            reviews=request.reviews,
            return_detailed=request.return_detailed,
            outlier_detection=request.outlier_detection,
            min_confidence=0.0
        )

        analysis_time = time.time() - start_time
        result['api_analysis_time'] = round(analysis_time, 3)

        logger.info(
            f"✅ Analysis completed in {analysis_time:.2f}s - Score: {result.get('final_sentiment_score', 'N/A')}")

        return result

    except Exception as e:
        logger.error(f"❌ Error in single place analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/multiple-places", response_model=Dict[str, Any])
async def analyze_multiple_places(request: MultiPlaceRequest):
    """
    Analyze and rank multiple places based on their reviews
    Uses concurrent processing and statistical ranking methods
    """
    try:
        if place_analyzer is None:
            raise HTTPException(status_code=503, detail="Place analyzer not loaded")

        # Convert Pydantic models to dict format
        places_data = [
            {
                'place_id': place.place_id,
                'reviews': place.reviews
            }
            for place in request.places_data
        ]

        logger.info(f"🏢 Analyzing {len(places_data)} places with {request.ranking_method} ranking")
        start_time = time.time()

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
    """Get available ranking methods and their descriptions"""
    return {
        "wilson_score": "Wilson Score Interval - Robust for small samples (Recommended for tourism)",
        "bayesian": "Bayesian Average - Adds virtual reviews to smooth estimates",
        "confidence_weighted": "Confidence Weighted - Penalizes uncertain estimates",
        "hybrid": "Hybrid - Combines all methods for balanced results"
    }


@app.get("/model-info", response_model=Dict[str, Any])
async def get_model_info():
    """Get information about the loaded model"""
    if emotion_predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_path": emotion_predictor.model_path,
        "device": str(emotion_predictor.model.device),
        "emotion_count": len(emotion_predictor.model.config.id2label) if hasattr(emotion_predictor.model.config,
                                                                                 'id2label') else 27,
        "max_sequence_length": 512,
        "model_type": "XLM-RoBERTa",
        "concurrent_workers": place_analyzer.max_workers if place_analyzer else "N/A"
    }


# Optional: Async endpoint for very large datasets
@app.post("/analyze/multiple-places-async")
async def analyze_multiple_places_async(request: MultiPlaceRequest, background_tasks: BackgroundTasks):
    """
    Async version for very large datasets
    Returns immediately with a task ID (you'd need to implement task tracking)
    """
    # This is a simplified version - you'd need Redis or similar for real async processing
    task_id = f"task_{int(time.time())}"

    # In production, you'd use Celery, RQ, or similar
    background_tasks.add_task(
        analyze_multiple_places_background,
        request,
        task_id
    )

    return {"task_id": task_id, "status": "processing", "message": "Analysis started in background"}


def analyze_multiple_places_background(request: MultiPlaceRequest, task_id: str):
    """Background task for async processing"""
    # Implementation would store results in database/cache
    logger.info(f"🔄 Background task {task_id} started")
    # ... analysis logic here ...
    logger.info(f"✅ Background task {task_id} completed")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Remove in production
        workers=1  # Important: Use 1 worker to keep model in memory
    )