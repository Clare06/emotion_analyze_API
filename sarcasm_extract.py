from fastapi import FastAPI, BackgroundTasks
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from typing import List, Dict, Any
from predict_emo import OptimizedEmotionPredictor
import logging
import os
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

app = FastAPI(title="Sarcasm Feature Extractor")
logger = logging.getLogger(__name__)

# Global predictor (thread-safe as per your code)
emotion_predictor = OptimizedEmotionPredictor()


class SarcasmFeatureExtractor:
    def __init__(self, csv_path: str = "sarcasm_data.csv"):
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

    def extract_emotion_features(self, text: str) -> Dict[str, float]:
        """Extract comprehensive emotion features from text"""
        # Get 27 emotion probabilities (thread-safe)
        emotion_probs = emotion_predictor.predict_sentence_emotion_thread_safe(text)

        features = {}

        # 1. Raw emotion probabilities (emotion_0 to emotion_26)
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

        # 4. Contrast scores (sarcasm indicators)
        features['joy_anger_contrast'] = float(
            emotion_probs[self.emotion_labels.index('joy')] -
            emotion_probs[self.emotion_labels.index('anger')]
        )
        features['amusement_sadness_contrast'] = float(
            emotion_probs[self.emotion_labels.index('amusement')] -
            emotion_probs[self.emotion_labels.index('sadness')]
        )

        # 5. Threshold-based features
        for threshold in [0.1, 0.3, 0.5, 0.7]:
            features[f'count_above_{threshold}'] = int(np.sum(emotion_probs > threshold))

        # 6. Entropy (emotional uncertainty - high in sarcasm)
        non_zero_probs = emotion_probs[emotion_probs > 1e-8]
        if len(non_zero_probs) > 0:
            features['entropy'] = float(-np.sum(non_zero_probs * np.log(non_zero_probs)))
        else:
            features['entropy'] = 0.0

        # 7. Mixed emotion indicators
        features['emotion_count_significant'] = int(np.sum(emotion_probs > 0.2))
        features['max_second_max_diff'] = float(
            np.max(emotion_probs) - np.partition(emotion_probs, -2)[-2]
        )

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
                        logger.info(f"Processed {i + 1}/{len(texts)} texts")

                except Exception as e:
                    logger.error(f"Error processing text {i}: {str(e)}")

        return sorted(results, key=lambda x: x['text_index'])


@app.post("/process-sarcasm-dataset")
async def process_sarcasm_dataset(background_tasks: BackgroundTasks):
    """Process the entire sarcasm dataset and extract features"""

    extractor = SarcasmFeatureExtractor()

    # Load dataset
    try:
        df = pd.read_csv(extractor.csv_path)
        logger.info(f"Loaded {len(df)} rows from {extractor.csv_path}")
    except Exception as e:
        return {"error": f"Failed to load CSV: {str(e)}"}

    # Process in background
    background_tasks.add_task(process_dataset_background, df, extractor)

    return {
        "message": "Processing started",
        "total_texts": len(df),
        "estimated_time_minutes": len(df) / 200  # Rough estimate
    }


def process_dataset_background(df: pd.DataFrame, extractor: SarcasmFeatureExtractor):
    """Background processing of the dataset"""
    start_time = time.time()

    # Extract features for all texts
    logger.info("Starting emotion feature extraction...")
    feature_results = extractor.process_batch_threaded(df['text'].tolist(), max_workers=4)

    # Combine with labels
    features_df = pd.DataFrame(feature_results)
    features_df['sarcasm_label'] = df['label'].values
    features_df['original_text'] = df['text'].values

    # Save results
    output_path = "sarcasm_emotion_features.csv"
    features_df.to_csv(output_path, index=False)

    processing_time = time.time() - start_time
    logger.info(f"Processing complete! Saved to {output_path}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")

    return features_df


@app.get("/")
async def root():
    return {"message": "Sarcasm Feature Extractor API", "status": "ready"}