# This is the file that implements a flask server to do inferences.

from __future__ import print_function

import io
import json
import os
import pickle
import signal
import sys
import traceback
import re
from collections import Counter
from difflib import SequenceMatcher

# RUNTIME ENVIRONMENT DEBUGGING
print("=" * 80)
print("🔍 PREDICTOR.PY STARTUP DIAGNOSTICS")
print("=" * 80)
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
print(f"Current working directory: {os.getcwd()}")
print(f"PATH environment: {os.environ.get('PATH', 'Not set')}")
print(f"PYTHONPATH environment: {os.environ.get('PYTHONPATH', 'Not set')}")
print("Python sys.path:")
for i, p in enumerate(sys.path):
    print(f"  {i}: {p}")
print("=" * 80)

import flask
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity

prefix = "/opt/ml/"
model_path = os.path.join(prefix, "models")

# Try to import SageMaker modules
try:
    from sagemaker_inference import decoder, encoder
    SAGEMAKER_MODE = True
except ImportError:
    SAGEMAKER_MODE = False
    print("[INFO] Running in LOCAL mode (SageMaker modules not available)")


# ================================================================================
# FEATURE ENGINEER CLASS
# ================================================================================

class FeatureEngineer:
    """
    Feature engineer that uses domain keywords for consistency with training.
    """
    
    def __init__(self, field_name, domain_keywords=None):
        """
        Initialize feature engineer with domain keywords.
        
        Args:
            field_name: Target field name (for field-specific keywords)
            domain_keywords: Dictionary of domain keywords from training
        """
        self.field_name = field_name
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.sentence_model = None
        self.feature_selector = None
        
        # Load domain keywords if provided
        if domain_keywords:
            self.field_keywords = domain_keywords.get(field_name, [])
            self.general_keywords = domain_keywords.get('GENERAL', [])
            print(f"[FEATURE_ENG] Loaded domain keywords for {field_name}")
            print(f"[FEATURE_ENG]   Field keywords: {len(self.field_keywords)}")
            print(f"[FEATURE_ENG]   General keywords: {len(self.general_keywords)}")
        else:
            print(f"[FEATURE_ENG] WARNING: No domain keywords provided")
            self.field_keywords = []
            self.general_keywords = []
        
        # Hardcoded fallback keywords (for compatibility)
        self.control_keywords = ['verify', 'reconcile', 'approve', 'authorize', 'review']
        self.risk_keywords = ['risk', 'threat', 'vulnerability', 'exposure', 'loss']
        self.frequency_keywords = ['daily', 'weekly', 'monthly', 'quarterly', 'annually']
        self.compliance_keywords = ['sox', 'sarbanes', 'coso', 'cobit', 'iso']
    
    def create_all_features(self, texts, texts_series, fit=False):
        """
        Create all features exactly as done in training.
        
        Args:
            texts: List of text strings
            texts_series: pandas Series of texts (for metadata features)
            fit: Whether to fit transformers (should be False in inference)
            
        Returns:
            tuple: (feature_matrix, empty_dict for compatibility)
        """
        feature_matrices = []
        
        # Word-level TF-IDF
        if self.word_vectorizer:
            feature_matrices.append(self.word_vectorizer.transform(texts))
        
        # Character-level TF-IDF
        if self.char_vectorizer:
            feature_matrices.append(self.char_vectorizer.transform(texts))
        
        # Domain features
        feature_matrices.append(self._create_domain_features(texts))
        
        # Combine all features
        combined = hstack(feature_matrices, format='csr')
        
        # Apply feature selection if available
        if self.feature_selector:
            combined = self.feature_selector.transform(combined)
        
        return combined, {}
    
    def _create_domain_features(self, texts):
        """
        Create domain-specific features.
        Uses domain keywords + all original features!
        """
        features = []
        
        for text in texts:
            text_lower = text.lower()
            
            # Domain keyword features (from training)
            field_keyword_count = sum(1 for kw in self.field_keywords if kw in text_lower)
            general_keyword_count = sum(1 for kw in self.general_keywords if kw in text_lower)
            
            # Individual field keyword presence (top 10)
            field_keyword_binary = [1 if kw in text_lower else 0 for kw in self.field_keywords[:10]]
            
            # Individual general keyword presence (top 5)
            general_keyword_binary = [1 if kw in text_lower else 0 for kw in self.general_keywords[:5]]
            
            # Control keywords
            control_count = sum(1 for kw in self.control_keywords if kw in text_lower)
            has_verify = 1 if 'verify' in text_lower else 0
            has_reconcile = 1 if 'reconcile' in text_lower else 0
            has_approve = 1 if 'approve' in text_lower else 0
            has_review = 1 if 'review' in text_lower else 0
            
            # Risk keywords
            risk_count = sum(1 for kw in self.risk_keywords if kw in text_lower)
            has_risk = 1 if 'risk' in text_lower else 0
            has_fraud = 1 if 'fraud' in text_lower else 0
            has_error = 1 if 'error' in text_lower else 0
            
            # Frequency keywords
            frequency_count = sum(1 for kw in self.frequency_keywords if kw in text_lower)
            has_daily = 1 if 'daily' in text_lower else 0
            has_monthly = 1 if 'monthly' in text_lower else 0
            has_quarterly = 1 if 'quarterly' in text_lower else 0
            
            # Compliance keywords
            compliance_count = sum(1 for kw in self.compliance_keywords if kw in text_lower)
            has_sox = 1 if 'sox' in text_lower or 'sarbanes' in text_lower else 0
            has_coso = 1 if 'coso' in text_lower else 0
            
            # Control type keywords
            has_manual = 1 if 'manual' in text_lower else 0
            has_automated = 1 if 'automated' in text_lower or 'automatic' in text_lower else 0
            has_preventive = 1 if 'preventive' in text_lower or 'prevent' in text_lower else 0
            has_detective = 1 if 'detective' in text_lower or 'detect' in text_lower else 0
            
            # Risk level keywords
            has_high = 1 if 'high' in text_lower else 0
            has_medium = 1 if 'medium' in text_lower else 0
            has_low = 1 if 'low' in text_lower else 0
            has_critical = 1 if 'critical' in text_lower else 0
            
            # Financial keywords
            has_financial = 1 if 'financial' in text_lower else 0
            has_accounting = 1 if 'accounting' in text_lower else 0
            has_revenue = 1 if 'revenue' in text_lower else 0
            has_expense = 1 if 'expense' in text_lower else 0
            
            # Additional keywords
            has_test = 1 if 'test' in text_lower else 0
            has_audit = 1 if 'audit' in text_lower else 0
            has_control = 1 if 'control' in text_lower else 0
            has_compliance = 1 if 'compliance' in text_lower or 'comply' in text_lower else 0
            
            # Combine ALL features in EXACT order as training
            feat = [
                # Basic length (from training)
                len(text),  # char_count
                len(text.split()),  # word_count
                len(text) / max(len(text.split()), 1),  # avg_word_length
                # Domain keyword features (NEW from training)
                field_keyword_count,
                general_keyword_count,
                # Legacy keyword counts
                control_count,
                risk_count,
                frequency_count,
                compliance_count,
                # Basic keyword presence
                has_risk,
                has_control,
                has_test,
                has_audit,
                has_compliance,
                has_financial,
                # Detailed keyword presence (from original inference)
                has_verify,
                has_reconcile,
                has_approve,
                has_review,
                has_fraud,
                has_error,
                has_daily,
                has_monthly,
                has_quarterly,
                has_sox,
                has_coso,
                has_manual,
                has_automated,
                has_preventive,
                has_detective,
                has_high,
                has_medium,
                has_low,
                has_critical,
                has_accounting,
                has_revenue,
                has_expense,
                # Punctuation (from training)
                text.count('?'),
                text.count('!')
            ] + field_keyword_binary + general_keyword_binary
            
            features.append(feat)
        
        return csr_matrix(np.array(features))


# ================================================================================
# LOADED MODEL CLASS
# ================================================================================

class LoadedModel:
    """Wrapper for loaded model with prediction capabilities"""
    
    def __init__(self, data, domain_keywords=None):
        """
        Initialize loaded model with domain keywords.
        
        Args:
            data: Pickled model data
            domain_keywords: Dictionary of domain keywords (optional, will use model's if available)
        """
        self.model = data['model']
        self.label_encoder = data['label_encoder']
        
        # Use domain keywords from model if available, or passed-in keywords
        if 'domain_keywords' in data and data['domain_keywords']:
            self.feature_engineer = data['feature_engineer']
            print(f"[MODEL] Using domain keywords from saved model")
        elif domain_keywords:
            # Inject domain keywords into feature engineer
            self.feature_engineer = data['feature_engineer']
            self.feature_engineer.field_keywords = domain_keywords.get(
                self.feature_engineer.field_name, []
            )
            self.feature_engineer.general_keywords = domain_keywords.get('GENERAL', [])
            print(f"[MODEL] Injected domain keywords into feature engineer")
        else:
            self.feature_engineer = data['feature_engineer']
            print(f"[MODEL] WARNING: No domain keywords available")
    
    def predict_with_confidence(self, texts):
        """Make predictions with confidence scores"""
        X, _ = self.feature_engineer.create_all_features(texts, pd.Series(texts), fit=False)
        predictions = self.model.predict(X)
        confidences = np.max(self.model.predict_proba(X), axis=1)
        return self.label_encoder.inverse_transform(predictions), confidences


# ================================================================================
# SAGEMAKER HANDLER FUNCTIONS
# ================================================================================

def model_fn(model_dir):
    """
    Load all 3 models and cluster data.
    
    Returns:
        tuple: (models_dict, cluster_data_dict)
    """
    print("=" * 80)
    print("YODI AI INFERENCE V6.0 FINAL")
    print("With Triple-Weighted Similarity Scoring!")
    print("=" * 80)
    
    try:
        contents = os.listdir(model_dir)
        
        print(f"Contents of {model_dir}:")
        for item in contents:
            full_path = os.path.join(model_dir, item)
            if os.path.isdir(full_path):
                print(f"  [DIR]  {item}")
            else:
                print(f"  [FILE] {item}")
                
    except FileNotFoundError:
        print(f"Error: Directory '{model_dir}' not found")
    except PermissionError:
        print(f"Error: Permission denied to access '{model_dir}'")

    # Load domain keywords first
    print("\n[LOADING] Loading domain keywords...")
    domain_keywords_path = os.path.join(model_dir, 'domain_keywords.pkl')
    domain_keywords = None
    
    if os.path.exists(domain_keywords_path):
        with open(domain_keywords_path, 'rb') as f:
            domain_keywords = pickle.load(f)
        print("Domain keywords loaded successfully!")
        print(f"[LOADING] Domains available: {list(domain_keywords.keys())}")
        for domain, keywords in domain_keywords.items():
            print(f"[LOADING]   {domain}: {len(keywords)} keywords - {keywords[:5]}...")
    else:
        print(f"[WARNING] Domain keywords file not found: {domain_keywords_path}")
        print(f"[WARNING] Will use hardcoded keywords as fallback")
    
    # Initialize dictionaries
    print("\n[LOADING] Loading trained models...")
    models = {}
    cluster_data = {}
    
    # Load all 3 models
    model_subdir = model_dir
    target_fields = ['ia_risk_description', 'ia_test_testing_strategy', 'ia_controls_title']
    
    for field in target_fields:
        model_file = os.path.join(model_subdir, f'model_{field}.pkl')
        
        if not os.path.exists(model_file):
            print(f"[WARNING] Model file not found: {model_file}")
            continue
        
        print(f"\n[LOADING] Loading model for: {field}")
        
        # Load model
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create loaded model with domain keywords
        models[field] = LoadedModel(model_data, domain_keywords)
        
        # Load cluster mapping
        mapping_file = os.path.join(model_dir, f'cluster_mapping_{field}.json')
        if os.path.exists(mapping_file):
            with open(mapping_file, 'r') as f:
                mapping = json.load(f)
            
            # Handle both formats
            if isinstance(mapping, dict) and 'cluster_labels' in mapping:
                text_to_cluster = mapping['cluster_labels']
                clusters = {}
                for text, cluster_id in text_to_cluster.items():
                    if cluster_id not in clusters:
                        clusters[cluster_id] = []
                    clusters[cluster_id].append(text)
                cluster_data[field] = clusters
            elif isinstance(mapping, list):
                clusters = {}
                for item in mapping:
                    cluster_id = item['cluster']
                    if cluster_id not in clusters:
                        clusters[cluster_id] = []
                    clusters[cluster_id].append(item['text'])
                cluster_data[field] = clusters
            else:
                print(f"[WARNING] Unknown mapping format for {field}")
        else:
            print(f"[WARNING] Cluster mapping not found: {mapping_file}")
    
    print(f"\n[LOADING] Loaded {len(models)} models successfully!")
    
    return (models, cluster_data)


def predict_fn(input_data, model_data):
    """
    Make predictions with TRIPLE-WEIGHTED SIMILARITY + FILTERING:
    - Option 1: Normalized feature vectors (40%)
    - Option 2: Word overlap / Jaccard (40%)
    - Option 3: Levenshtein string similarity (20%)
    
    NEW FEATURES:
    - Filters out generic/boilerplate phrases
    - Returns FULL text (no truncation for top strategies)
    - Conditional all_clusters (only when NO context provided)
    """
    # Unpack model_data tuple
    models, cluster_data = model_data
    
    # Extract parameters
    field = input_data.get('field')
    text = input_data.get('text') or input_data.get('context')
    confidence_threshold = input_data.get('confidence_threshold', 0.7)

    print(f"🔍 PROCESSING REQUEST:")
    print(f"   Field: {field}")
    print(f"   Text: {text}")
    print(f"   Confidence Threshold: {confidence_threshold}")
    print(f"   Input Keys: {list(input_data.keys())}")
    print(f"   Full Input: {input_data}")

    # Validate field
    if not field:
        return {
            'error': 'Field is required',
            'available_fields': list(models.keys())
        }
    
    if field not in models:
        return {
            'error': f"Model not found for field: {field}",
            'available_fields': list(models.keys())
        }
    
    model = models[field]
    
    # ========================================================================
    # ✅ CHANGE 1: GENERIC PHRASE BLACKLIST - Easy to maintain!
    # ========================================================================
    GENERIC_PHRASES = [
        # DEA variations
        "perform a detailed work through and answer the 3 dea questions",
        "perform a detailed walkthrough and answer the 3 dea questions",
        "perform a walkthrough and answer the 3 dea questions",
        "answer the 3 dea questions",
        "perform dea",
        "dea testing",
        
        # OET variations
        "n/a - oet will not be performed",
        "n/a oet will not be performed",
        "oet will not be performed",
        "no oet testing to be performed",
        "n/a- no oet testing to be performed",
        "oet will not be performed because this is an annual control",
        
        # Not applicable variations
        "not applicable",
        "n/a",
        "not applicable. this control is automated",
        "this control is automated one hence oet will not be performed",
        "not applicable. this control is an automated one hence oet will not be performed",
        
        # Control failed variations
        "control failed at dea",
        "control failed at dea, no further testing was done",
        "control failed",
        
        # Annual control variations
        "annual control which was tested through the dea",
        "tested at dea",
        "tested under dea",
        "the control is an annual instance therefore tested at dea",
        
        # Generic guidance
        "document the final approved test strategy",
        "testing strategy should be documented",
        
        # Add more as needed - just append to this list!
    ]
    
    def is_generic_phrase(text_to_check):
        """Check if text matches any generic phrase"""
        text_lower = text_to_check.lower().strip()
        # Remove extra whitespace and newlines
        text_lower = ' '.join(text_lower.split())
        
        # Skip very short texts (less than 10 chars)
        if len(text_lower) < 10:
            return False
        
        for generic in GENERIC_PHRASES:
            # Check if generic phrase is in the text
            if generic in text_lower:
                # If generic phrase is >60% of the text, filter it out
                if len(generic) / len(text_lower) > 0.6:
                    print(f"[FILTER] Matched generic phrase (>60%): {text_to_check[:80]}...")
                    return True
            # Also check exact match for short texts
            if text_lower == generic:
                print(f"[FILTER] Exact match to generic phrase: {text_to_check[:80]}...")
                return True
        return False
    
    # Define stop words
    STOP_WORDS = {
        'the', 'and', 'of', 'to', 'a', 'in', 'for', 'is', 'on', 'with', 'as', 
        'by', 'at', 'from', 'or', 'an', 'be', 'this', 'that', 'are', 'was',
        'review', 'control', 'test', 'testing', 'process', 'procedure'
    }
    
    # ========================================================================
    # MODE 1: WITH CONTEXT - Predict cluster + find closest matches
    # ========================================================================
    if text:
        print(f"[PREDICT] WITH CONTEXT: Using triple-weighted similarity + filtering")
        
        # Make prediction
        predictions, confidences = model.predict_with_confidence([text])
        predicted_cluster = predictions[0]
        cluster_confidence = confidences[0]
        
        print(f"[PREDICT] Predicted cluster: {predicted_cluster} with confidence: {cluster_confidence:.2%}")
        
        # Get all individuals in the predicted cluster
        top_strategies = []
        if field in cluster_data and predicted_cluster in cluster_data[field]:
            cluster_texts = cluster_data[field][predicted_cluster]
            
            print(f"[PREDICT] Found {len(cluster_texts)} texts in cluster {predicted_cluster}")
            
            # Calculate REAL usage statistics
            text_counts = Counter(cluster_texts)
            total_count = len(cluster_texts)
            
            # Transform input context to features
            input_features, _ = model.feature_engineer.create_all_features(
                [text], pd.Series([text]), fit=False
            )
            
            # ✅ OPTION 1: NORMALIZE feature vectors (manual L2)
            input_norm = np.sqrt(input_features.multiply(input_features).sum())
            if input_norm > 0:
                input_features = input_features / input_norm
            
            # Prepare input text for word matching
            input_lower = text.lower()
            input_words = set(input_lower.split()) - STOP_WORDS
            
            print(f"[PREDICT] Input words (after stop word removal): {input_words}")
            
            # Calculate similarity for each UNIQUE strategy
            similarity_scores = []
            unique_texts = list(set(cluster_texts))
            
            print(f"[PREDICT] Processing {len(unique_texts)} unique texts...")
            
            filtered_count = 0
            for strategy_text in unique_texts:
                # ✅ FILTER OUT GENERIC PHRASES
                if is_generic_phrase(strategy_text):
                    filtered_count += 1
                    continue
                
                # Transform to features
                strategy_features, _ = model.feature_engineer.create_all_features(
                    [strategy_text], pd.Series([strategy_text]), fit=False
                )
                
                # ✅ OPTION 1: NORMALIZE
                strategy_norm = np.sqrt(strategy_features.multiply(strategy_features).sum())
                if strategy_norm > 0:
                    strategy_features = strategy_features / strategy_norm
                
                # Calculate feature-based cosine similarity
                feature_similarity = cosine_similarity(input_features, strategy_features)[0][0]
                
                # ✅ OPTION 2: WORD OVERLAP (Jaccard similarity without stop words)
                strategy_lower = strategy_text.lower()
                strategy_words = set(strategy_lower.split()) - STOP_WORDS
                
                if len(input_words | strategy_words) > 0:
                    word_overlap = len(input_words & strategy_words) / len(input_words | strategy_words)
                else:
                    word_overlap = 0.0
                
                # Bonus for exact key word matches
                exact_matches = len(input_words & strategy_words)
                word_overlap_adjusted = min(1.0, word_overlap * (1 + 0.10 * exact_matches))
                
                # ✅ OPTION 3: STRING SIMILARITY (Levenshtein)
                string_similarity = SequenceMatcher(None, input_lower, strategy_lower).ratio()
                
                # ========================================================================
                # COMBINE ALL THREE: 25% features + 60% words + 15% string
                # ========================================================================
                combined_similarity = (
                    0.25 * feature_similarity +
                    0.60 * word_overlap_adjusted +
                    0.15 * string_similarity
                )
                
                # Get REAL usage count
                usage_count = text_counts[strategy_text]
                
                similarity_scores.append({
                    'text': strategy_text,
                    'confidence': float(combined_similarity),
                    'usage': usage_count
                })
            
            print(f"[FILTER] Filtered out {filtered_count} generic phrases")
            print(f"[PREDICT] Calculated similarity for {len(similarity_scores)} texts")
            
            # SORT BY COMBINED CONFIDENCE
            similarity_scores.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Take top 5 and format
            date_patterns = [
                r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
                r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
                r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
                r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b',
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2},? \d{4}\b',
                r'\b\d{1,2}/\d{4}\b',
                r'\([A-Za-z]+ \d{4} to [A-Za-z]+ \d{4}\)',
                r'\b[A-Za-z]+ \d{4} to [A-Za-z]+ \d{4}\b',
            ]
            
            for rank, item in enumerate(similarity_scores[:5], 1):
                original_text = item['text']
                
                # CLEAN: Replace dates
                cleaned_text = original_text
                for pattern in date_patterns:
                    cleaned_text = re.sub(pattern, 'DATE_PLACEHOLDER', cleaned_text, flags=re.IGNORECASE)
                
                # FORMAT: Test strategy keywords
                if field == 'ia_test_testing_strategy':
                    if 'DEA:' in cleaned_text:
                        cleaned_text = cleaned_text.replace('DEA:', '\n\nDEA\n===\n')
                    if 'Data Analytics:' in cleaned_text:
                        cleaned_text = cleaned_text.replace('Data Analytics:', '\n\nData Analytics\n===============\n')
                    if 'OET:' in cleaned_text:
                        cleaned_text = cleaned_text.replace('OET:', '\n\nOET\n===\n')
                
                # FORMAT: GUIDANCE for all fields
                if 'GUIDANCE:' in cleaned_text:
                    cleaned_text = cleaned_text.replace('GUIDANCE:', '\n\nGuidance\n========\n')
                
                # ✅ CHANGE 2: NO TRUNCATION - Return FULL text for top strategies!
                description = cleaned_text
                
                confidence_pct = item['confidence'] * 100
                
                print(f"[RESULT] Rank {rank}: {confidence_pct:.1f}% - {description[:80]}...")
                
                top_strategies.append({
                    "rank": rank,
                    "description": description,  # ✅ FULL TEXT!
                    "confidence_percentage": f"{confidence_pct:.1f}%",
                    "usage": item['usage'],
                    "metadata": {
                        "effectiveness_score": round(7.0 + (confidence_pct / 15), 1),
                        "estimated_effort": "Medium",
                        "skills_required": ["Data Analysis", "Sampling Techniques"],
                        "historical_success_rate": "High" if confidence_pct > 70 else "Medium"
                    }
                })
        
        # ✅ CHANGE 3: WITH CONTEXT - Return ONLY predicted_cluster (NO all_clusters!)
        print(f"[RETURN] Returning predicted_cluster with {len(top_strategies)} strategies")
        print(f"[RETURN] NOT including all_clusters (context was provided)")
        
        return {
            "predicted_cluster": {
                "cluster_id": int(predicted_cluster),
                "confidence": round(cluster_confidence * 100, 2),
                "confidence_percentage": f"{round(cluster_confidence * 100, 2)}%",
                "top_testing_strategies": top_strategies
            },
            # ✅ NO all_clusters when context provided!
            "total_clusters": len(model.label_encoder.classes_),
            "test_type": f"Context-based prediction for {field.replace('ia_', '').replace('_', ' ')}"
        }
    
    # ========================================================================
    # MODE 2: WITHOUT CONTEXT - List all clusters ONLY
    # ========================================================================
    else:
        print(f"[PREDICT] WITHOUT CONTEXT: Listing all clusters")
        
        if field not in cluster_data:
            return {'error': f'No cluster data available for field: {field}'}
        
        n_clusters = len(model.label_encoder.classes_)
        all_clusters = []
        
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b',
        ]
        
        for cluster_id in model.label_encoder.classes_:
            cluster_info = {
                "cluster_id": int(cluster_id),
                "control_count": 0,
                "controls": []
            }
            
            if cluster_id in cluster_data[field]:
                texts = cluster_data[field][cluster_id]
                cluster_info["control_count"] = len(texts)
                
                text_counts = Counter(texts)
                sorted_texts = sorted(text_counts.items(), key=lambda x: x[1], reverse=True)
                
                for i, (text, count) in enumerate(sorted_texts[:10], 1):
                    # Clean dates
                    cleaned_text = text
                    for pattern in date_patterns:
                        cleaned_text = re.sub(pattern, 'DATE_PLACEHOLDER', cleaned_text, flags=re.IGNORECASE)
                    
                    # Format
                    if field == 'ia_test_testing_strategy':
                        if 'DEA:' in cleaned_text:
                            cleaned_text = cleaned_text.replace('DEA:', '\n\nDEA\n===\n')
                        if 'Data Analytics:' in cleaned_text:
                            cleaned_text = cleaned_text.replace('Data Analytics:', '\n\nData Analytics\n===============\n')
                        if 'OET:' in cleaned_text:
                            cleaned_text = cleaned_text.replace('OET:', '\n\nOET\n===\n')
                    
                    if 'GUIDANCE:' in cleaned_text:
                        cleaned_text = cleaned_text.replace('GUIDANCE:', '\n\nGuidance\n========\n')
                    
                    # For browse mode, keep reasonable limits
                    description = cleaned_text[:1000] + "..." if len(cleaned_text) > 1000 else cleaned_text
                    title = cleaned_text[:100] + "..." if len(cleaned_text) > 100 else cleaned_text
                    
                    control_info = {
                        "id": f"CTRL_{str(cluster_id).zfill(3)}_{str(i).zfill(3)}",
                        "title": title,
                        "description": description,
                        "control_type": "Manual",
                        "effectiveness_rating": round(7.0 + (i / 2), 1),
                        "usage": count
                    }
                    cluster_info["controls"].append(control_info)
            
            all_clusters.append(cluster_info)
        
        print(f"[RETURN] Returning all_clusters ({n_clusters} clusters)")
        print(f"[RETURN] NOT including predicted_cluster (no context provided)")
        
        # ✅ CHANGE 3: WITHOUT CONTEXT - Return ONLY all_clusters (NO predicted_cluster!)
        return {
            "all_clusters": all_clusters,
            # ✅ NO predicted_cluster when no context!
            "total_clusters": n_clusters,
            "test_type": f"Full cluster listing for {field.replace('ia_', '').replace('_', ' ')}"
        }

# ================================================================================
# SCORING SERVICE
# ================================================================================

class ScoringService(object):
    model = None

    @classmethod
    def get_model(cls):
        if cls.model == None:
            cls.model = model_fn(model_path)
        return cls.model

    @classmethod
    def predict(cls, input):
        clf = cls.get_model()
        return predict_fn(input, cls.model)


# ================================================================================
# FLASK APP
# ================================================================================

app = flask.Flask(__name__)


@app.route("/ping", methods=["GET"])
def ping():
    health = ScoringService.get_model() is not None
    status = 200 if health else 404
    return flask.Response(response="\n", status=status, mimetype="application/json")


@app.route("/invocations", methods=["POST"])
def transformation():
    data = None

    if flask.request.content_type == "application/json":
        data = flask.request.get_json()
    else:
        return flask.Response(
            response="This predictor only supports json data", 
            status=415, 
            mimetype="text/plain"
        )

    print("Invoked with request data")
    predictions = ScoringService.predict(data)
    return flask.Response(
        response=json.dumps(predictions),
        status=200,
        mimetype="application/json"
    )