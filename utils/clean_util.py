import re
import unicodedata
from typing import List, Dict, Any, Tuple
from deep_translator import GoogleTranslator
import logging
from collections import Counter
logger = logging.getLogger(__name__)


class ReviewProcessor:
    """
    🚀 REVIEW PROCESSING UTILITIES

    Handles text cleaning and multi-language support with configurable strategies
    """

    def __init__(self,
                 translate_strategy: str = "translate_all",  # "translate_all" or "preserve_local"
                 preserve_languages: List[str] = ["ta", "si"],  # Tamil and Sinhala
                 enable_translation: bool = True):
        """
        Initialize Review Processor

        Args:
            translate_strategy: "translate_all" or "preserve_local"
            preserve_languages: Languages to preserve when using "preserve_local"
            enable_translation: Master switch for translation
        """
        self.translate_strategy = translate_strategy
        self.preserve_languages = preserve_languages
        self.enable_translation = enable_translation

        # Initialize translator
        self.translator = GoogleTranslator(source='auto', target='en') if enable_translation else None

        logger.info(f"🌐 ReviewProcessor initialized:")
        logger.info(f"   Strategy: {translate_strategy}")
        logger.info(f"   Preserve: {preserve_languages}")
        logger.info(f"   Translation: {enable_translation}")

    def clean_review_text(self, text: str, preserve_case: bool = True) -> str:
        """
        🧹 CLEAN REVIEW TEXT

        Removes emojis, unwanted characters, but preserves case and essential punctuation
        """
        if not isinstance(text, str):
            return ""

        # Remove emojis using unicode categories
        # This removes all emoji symbols, pictographs, and other symbols
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "\U00002702-\U000027B0"  # dingbats
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"  # supplemental symbols
            "\U0001FA70-\U0001FAFF"  # symbols and pictographs extended-a
            "]+",
            flags=re.UNICODE
        )

        # Step 1: Remove emojis
        cleaned = emoji_pattern.sub(' ', text)

        # Step 2: Remove excessive whitespace and newlines, but keep some structure
        cleaned = re.sub(r'\n+', ' ', cleaned)  # Replace multiple newlines with space
        cleaned = re.sub(r'\s+', ' ', cleaned)  # Replace multiple spaces with single space

        # Step 3: Remove unwanted special characters but keep essential punctuation
        # Keep: letters, numbers, basic punctuation (.!?,:;-'"()/)
        cleaned = re.sub(r'[^\w\s.!?,:;\-\'"()\/\u0B80-\u0BFF\u0D80-\u0DFF]', ' ', cleaned)

        # Step 4: Handle Unicode normalization for Tamil/Sinhala characters
        cleaned = unicodedata.normalize('NFC', cleaned)

        # Step 5: Final cleanup
        cleaned = cleaned.strip()

        return cleaned if preserve_case else cleaned.lower()

    def detect_language(self, text: str) -> str:
        """
        🔍 DETECT LANGUAGE OF TEXT

        Returns language code (en, ta, si, etc.)
        """
        try:
            if not self.enable_translation or not self.translator:
                return "unknown"

            # Simple heuristics for common languages
            tamil_chars = len(re.findall(r'[\u0B80-\u0BFF]', text))
            sinhala_chars = len(re.findall(r'[\u0D80-\u0DFF]', text))

            total_chars = len(re.findall(r'[^\s\d\W]', text))

            if total_chars > 0:
                tamil_ratio = tamil_chars / total_chars
                sinhala_ratio = sinhala_chars / total_chars

                if tamil_ratio > 0.3:
                    return "ta"
                elif sinhala_ratio > 0.3:
                    return "si"
                else:
                    return "en"  # Assume English for other cases

            return "en"

        except Exception as e:
            logger.warning(f"⚠️ Language detection failed: {e}")
            return "unknown"

    def process_single_review(self, review_text: str) -> Dict[str, Any]:
        """
        🔄 PROCESS SINGLE REVIEW

        Applies cleaning + translation strategy
        """
        # Step 1: Clean the text
        cleaned_text = self.clean_review_text(review_text)

        if not cleaned_text.strip():
            return {
                'original_text': review_text,
                'processed_text': "",
                'language_detected': "unknown",
                'translation_applied': False,
                'processing_status': 'empty_after_cleaning'
            }

        # Step 2: Detect language
        detected_lang = self.detect_language(cleaned_text)

        # Step 3: Apply translation strategy
        final_text = cleaned_text
        translation_applied = False

        if self.enable_translation and detected_lang != "en":
            try:
                if self.translate_strategy == "translate_all":
                    # Translate everything to English
                    if detected_lang != "unknown":
                        translated = GoogleTranslator(source=detected_lang, target='en').translate(cleaned_text)
                        final_text = translated
                        translation_applied = True

                elif self.translate_strategy == "preserve_local":
                    # Only translate if NOT in preserve_languages
                    if detected_lang not in self.preserve_languages:
                        if detected_lang != "unknown":
                            translated = GoogleTranslator(source=detected_lang, target='en').translate(cleaned_text)
                            final_text = translated
                            translation_applied = True
                    # Tamil/Sinhala go directly to model

            except Exception as e:
                logger.warning(f"⚠️ Translation failed for text: {cleaned_text[:50]}... Error: {e}")
                # Keep original cleaned text if translation fails

        return {
            'original_text': review_text,
            'processed_text': final_text,
            'language_detected': detected_lang,
            'translation_applied': translation_applied,
            'cleaning_applied': cleaned_text != review_text,
            'processing_status': 'success'
        }

    def process_reviews_batch(self, reviews: List[str]) -> Tuple[List[str], List[Dict]]:
        """
        📦 PROCESS BATCH OF REVIEWS

        Returns: (processed_texts, processing_info)
        """
        processed_texts = []
        processing_info = []

        logger.info(f"🔄 Processing batch of {len(reviews)} reviews")

        for i, review in enumerate(reviews):
            result = self.process_single_review(review)
            processed_texts.append(result['processed_text'])
            processing_info.append({
                'review_index': i,
                **result
            })

            if i % 10 == 0:  # Log progress every 10 reviews
                logger.debug(f"   Processed {i + 1}/{len(reviews)} reviews")

        # Summary statistics
        languages = [info['language_detected'] for info in processing_info]
        translations = sum(1 for info in processing_info if info['translation_applied'])
        cleanings = sum(1 for info in processing_info if info['cleaning_applied'])

        logger.info(f"✅ Batch processing complete:")
        logger.info(f"   Languages detected: {dict(Counter(languages))}")
        logger.info(f"   Translations applied: {translations}/{len(reviews)}")
        logger.info(f"   Cleanings applied: {cleanings}/{len(reviews)}")

        return processed_texts, processing_info


# 🚀 CONVENIENCE FUNCTIONS

def clean_reviews_simple(reviews: List[str]) -> List[str]:
    """Simple cleaning without translation"""
    processor = ReviewProcessor(enable_translation=False)
    processed_texts, _ = processor.process_reviews_batch(reviews)
    return processed_texts


def clean_and_translate_all(reviews: List[str]) -> Tuple[List[str], List[Dict]]:
    """Clean and translate everything to English"""
    processor = ReviewProcessor(
        translate_strategy="translate_all",
        enable_translation=True
    )
    return processor.process_reviews_batch(reviews)


def clean_and_preserve_local(reviews: List[str],
                             preserve_langs: List[str] = ["ta", "si"]) -> Tuple[List[str], List[Dict]]:
    """Clean and translate, but preserve Tamil/Sinhala"""
    processor = ReviewProcessor(
        translate_strategy="preserve_local",
        preserve_languages=preserve_langs,
        enable_translation=True
    )
    return processor.process_reviews_batch(reviews)


# 🧪 TESTING SECTION
if __name__ == "__main__":
    from collections import Counter

    # Test data with different languages and emojis
    test_reviews = [
        "Amazing food! 😍🍕 Really loved it ❤️",
        "சுவையான உணவு! மிகவும் நல்லது 👍",
        "ගොඩක් රසයි! හරිම ලස්සනයි 🎉",
        "Terrible service 😠💔 Never coming back!",
        "Average experience, nothing special... 🤷‍♂️",
    ]

    print("🧪 TESTING REVIEW PROCESSOR")
    print("=" * 50)

    # Test 1: Clean only
    print("\n1️⃣ CLEAN ONLY:")
    clean_processor = ReviewProcessor(enable_translation=False)
    for review in test_reviews[:2]:
        result = clean_processor.process_single_review(review)
        print(f"Original: {review}")
        print(f"Cleaned:  {result['processed_text']}")
        print(f"Language: {result['language_detected']}")
        print("-" * 30)

    # Test 2: Translate all
    print("\n2️⃣ TRANSLATE ALL TO ENGLISH:")
    translate_all_processor = ReviewProcessor(
        translate_strategy="translate_all",
        enable_translation=True
    )
    processed_all, info_all = translate_all_processor.process_reviews_batch(test_reviews)
    for i, (original, processed, info) in enumerate(zip(test_reviews, processed_all, info_all)):
        print(f"Review {i + 1}:")
        print(f"  Original: {original}")
        print(f"  Processed: {processed}")
        print(f"  Language: {info['language_detected']}, Translated: {info['translation_applied']}")

    # Test 3: Preserve Tamil/Sinhala
    print("\n3️⃣ PRESERVE TAMIL/SINHALA:")
    preserve_processor = ReviewProcessor(
        translate_strategy="preserve_local",
        preserve_languages=["ta", "si"],
        enable_translation=True
    )
    processed_preserve, info_preserve = preserve_processor.process_reviews_batch(test_reviews)
    for i, (original, processed, info) in enumerate(zip(test_reviews, processed_preserve, info_preserve)):
        print(f"Review {i + 1}:")
        print(f"  Original: {original}")
        print(f"  Processed: {processed}")
        print(f"  Language: {info['language_detected']}, Translated: {info['translation_applied']}")