#!/usr/bin/env python3
"""
Simplified Text Analysis Solution
Minimal dependencies - works with NumPy 2.x
"""

import torch
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

class SimpleTextAnalyzer:
    def __init__(self):
        print("🔍 Loading text analysis model...")
        
        # Use a simple sentiment model that doesn't require sklearn
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if torch.cuda.is_available() else -1
        )
        
        print("✅ Text Analyzer ready!")
    
    def analyze_sentiment(self, text):
        """Analyze sentiment with confidence scores"""
        result = self.sentiment_analyzer(text)[0]
        
        return {
            'text': text,
            'sentiment': result['label'],
            'confidence': result['score'],
            'word_count': len(text.split())
        }
    
    def batch_analyze(self, texts):
        """Analyze multiple texts at once"""
        results = self.sentiment_analyzer(texts)
        
        return [
            {
                'text': text,
                'sentiment': result['label'],
                'confidence': result['score'],
                'word_count': len(text.split())
            }
            for text, result in zip(texts, results)
        ]

def demo_simple_analysis():
    print("=" * 50)
    print("🔍 SIMPLE TEXT ANALYSIS DEMO")
    print("=" * 50)
    
    analyzer = SimpleTextAnalyzer()
    
    # Demo texts
    texts = [
        "I love this new AI technology!",
        "This product is terrible and disappointing.",
        "The weather is okay today, nothing special.",
        "Amazing work! This is exactly what I needed.",
        "I'm not sure how I feel about this change."
    ]
    
    print("\n📊 Individual Analysis:")
    print("-" * 30)
    
    for i, text in enumerate(texts, 1):
        result = analyzer.analyze_sentiment(text)
        print(f"{i}. Text: {result['text']}")
        print(f"   Sentiment: {result['sentiment']} ({result['confidence']:.3f})")
        print(f"   Words: {result['word_count']}\n")
    
    print("📈 Batch Analysis:")
    print("-" * 20)
    
    batch_results = analyzer.batch_analyze(texts)
    positive_count = sum(1 for r in batch_results if r['sentiment'] == 'POSITIVE')
    negative_count = sum(1 for r in batch_results if r['sentiment'] == 'NEGATIVE')
    
    print(f"✅ Positive: {positive_count}")
    print(f"❌ Negative: {negative_count}")
    print(f"📊 Total analyzed: {len(batch_results)}")

if __name__ == "__main__":
    demo_simple_analysis()
    print("\n✅ Simple Text Analysis Complete!")
