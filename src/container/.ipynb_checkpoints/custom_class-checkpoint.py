import os
import json
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack


# ================================================================================
# FEATURE ENGINEER CLASS (from original MK Inference)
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
        
        # Domain features (NOW USES DOMAIN KEYWORDS!)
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
# LOADED MODEL CLASS (from original MK Inference)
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
# SAGEMAKER HANDLER FUNCTIONS (also work locally!)
# ================================================================================

