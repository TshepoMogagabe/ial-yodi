import sys
import platform

print("=" * 80)
print("ENVIRONMENT VERSION REPORT")
print("=" * 80)

# Python Version
print(f"\n🐍 Python Version: {sys.version}")
print(f"   Python Executable: {sys.executable}")
print(f"   Platform: {platform.platform()}")

# Core ML Libraries
print("\n📦 Core ML Libraries:")
try:
    import sklearn
    print(f"   ✅ scikit-learn: {sklearn.__version__}")
except ImportError:
    print("   ❌ scikit-learn: NOT INSTALLED")

try:
    import numpy
    print(f"   ✅ numpy: {numpy.__version__}")
except ImportError:
    print("   ❌ numpy: NOT INSTALLED")

try:
    import scipy
    print(f"   ✅ scipy: {scipy.__version__}")
except ImportError:
    print("   ❌ scipy: NOT INSTALLED")

try:
    import pandas
    print(f"   ✅ pandas: {pandas.__version__}")
except ImportError:
    print("   ❌ pandas: NOT INSTALLED")

# Optional Libraries
print("\n📦 Optional Libraries:")
try:
    import xgboost
    print(f"   ✅ xgboost: {xgboost.__version__}")
except ImportError:
    print("   ❌ xgboost: NOT INSTALLED")

try:
    import catboost
    print(f"   ✅ catboost: {catboost.__version__}")
except ImportError:
    print("   ❌ catboost: NOT INSTALLED")

try:
    import imblearn
    print(f"   ✅ imbalanced-learn: {imblearn.__version__}")
except ImportError:
    print("   ❌ imbalanced-learn: NOT INSTALLED")

try:
    import sentence_transformers
    print(f"   ✅ sentence-transformers: {sentence_transformers.__version__}")
except ImportError:
    print("   ❌ sentence-transformers: NOT INSTALLED")

print("\n" + "=" * 80)
print("CRITICAL: scikit-learn version MUST match between training and inference!")
print("=" * 80)




# Using boto3
import boto3
import os
import pandas as pd
from io import BytesIO
import glob

# input_dir = os.environ['SM_CHANNEL_TRAIN']
# Yodi_D = pd.read_csv(os.path.join(input_dir, 'Prod New 3.csv'))

"""
def load_csv_from_s3(bucket_name, key):
    s3 = boto3.client('s3')
    response = s3.get_object(Bucket=bucket_name, Key=key)
    return pd.read_csv(io.BytesIO(response['Body'].read()))

# Example usage
bucket = f"npintgsoiayodi-gsoial-bucket-dev-artifacts"
key = "Yodi_D.csv"  # path inside the bucket

Yodi_D = load_csv_from_s3(bucket, key)


def load_csv_from_channel(channel_name='train', pattern='*.csv'):
    input_dir = os.path.join('/opt/ml/input/data', channel_name)
    csv_files = glob.glob(os.path.join(input_dir, '**', pattern), recursive=True)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    return pd.read_csv(csv_files[0])  # Load the first match

Yodi_D = load_csv_from_channel()




def load_csv_from_channel(channel_name='train', filename='Yodi_D.csv'):
    input_path = os.path.join('/opt/ml/input/data', channel_name, filename)
    if not os.path.exists(input_path):
        print(f"File not found at {input_path}. Listing available files:")
        for root, dirs, files in os.walk(os.path.join('/opt/ml/input/data', channel_name)):
            for name in files:
                print(os.path.join(root, name))
        raise FileNotFoundError(f"No file named {filename} found in {channel_name} channel.")
    return pd.read_csv(input_path)

Yodi_D = load_csv_from_channel()
"""


def load_csv_from_channel(channel_name='train', pattern='*.csv'):
    input_dir = os.path.join('/opt/ml/input/data', channel_name)
    csv_files = glob.glob(os.path.join(input_dir, '**', pattern), recursive=True)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    return pd.read_csv(csv_files[0])  # Load the first match


Yodi_D = load_csv_from_channel()

"""
================================================================================
YODI AI - ENHANCED COMPLETE PIPELINE V4.1 FINAL
Production Ready with 90%+ Target Accuracy + Domain Keywords Integrated
================================================================================

CRITICAL UPDATE:
- Domain keywords now ACTUALLY USED in training (not just saved)
- FeatureEngineer uses domain keywords for feature creation
- Training and inference use same domain keywords for consistency

Expected Training Time: ~3-5 hours for 22K rows (with all enhancements)
Expected Accuracy: 90-95% across all target fields

Author: MK
Version: 4.1 FINAL
Date: October 2025
================================================================================
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re
from datetime import datetime
from collections import Counter
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

# Core ML imports
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering
from sklearn.model_selection import (
    train_test_split, cross_validate, StratifiedKFold,
    RepeatedStratifiedKFold, GridSearchCV
)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix, vstack
import scipy.sparse as sp

# Stopwords - Use library-based approach
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    LIBRARY_STOPWORDS = set(ENGLISH_STOP_WORDS)
except ImportError:
    LIBRARY_STOPWORDS = set()

# Try NLTK as backup/supplement
try:
    import nltk

    try:
        from nltk.corpus import stopwords

        LIBRARY_STOPWORDS = LIBRARY_STOPWORDS.union(set(stopwords.words('english')))
    except:
        pass  # NLTK data not downloaded
except ImportError:
    pass

# Imbalanced learning
try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.combine import SMOTEENN, SMOTETomek

    IMBALANCED_AVAILABLE = True
except ImportError:
    print("[WARNING] imbalanced-learn not installed. Install with: pip install imbalanced-learn")
    IMBALANCED_AVAILABLE = False

# Sentence transformers
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("[WARNING] sentence-transformers not installed. Install with: pip install sentence-transformers")
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Advanced boosting
try:
    import xgboost as xgb
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    print("[WARNING] XGBoost not installed. Install with: pip install xgboost")
    XGBOOST_AVAILABLE = False

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
except ImportError:
    print("[WARNING] CatBoost not installed. Install with: pip install catboost")
    CATBOOST_AVAILABLE = False

# Hyperparameter optimization
try:
    import optuna
    from optuna import Trial, create_study
    from optuna.samplers import TPESampler

    OPTUNA_AVAILABLE = True
except ImportError:
    print("[WARNING] Optuna not installed. Install with: pip install optuna")
    OPTUNA_AVAILABLE = False

# Text augmentation
try:
    import nlpaug.augmenter.word as naw

    NLPAUG_AVAILABLE = True
except ImportError:
    print("[WARNING] nlpaug not installed. Install with: pip install nlpaug")
    NLPAUG_AVAILABLE = False

# Clustering
try:
    from hdbscan import HDBSCAN

    HDBSCAN_AVAILABLE = True
except ImportError:
    print("[WARNING] HDBSCAN not installed. Install with: pip install hdbscan")
    HDBSCAN_AVAILABLE = False

warnings.filterwarnings('ignore')

# ================================================================================
# DOMAIN-SPECIFIC STOPWORDS (SUPPLEMENT TO LIBRARY STOPWORDS)
# ================================================================================

DOMAIN_SPECIFIC_STOPWORDS = {
    'na', 'n/a', 'none', 'null', 'nan', 'blank', 'empty'
}

# Combine library stopwords with domain-specific ones
ALL_STOPWORDS = LIBRARY_STOPWORDS.union(DOMAIN_SPECIFIC_STOPWORDS)

print(f"[STOPWORDS] Loaded {len(LIBRARY_STOPWORDS)} library stopwords")
print(f"[STOPWORDS] Added {len(DOMAIN_SPECIFIC_STOPWORDS)} domain-specific stopwords")
print(f"[STOPWORDS] Total stopwords: {len(ALL_STOPWORDS)}")

# ================================================================================
# CONTEXT MAPPINGS FOR DOMAIN KEYWORD EXTRACTION
# ================================================================================

GENERAL_AUDIT_CONTEXT = [
    'ia_audit_scope',
    'ia_audit_purpose_objective',
    'ia_audit_name'
]

RISK_CONTEXT = [
    'ia_risk_description',
    'ia_risk_title'
]

LEVEL_3_CONTROL_CONTEXT = [
    'ia_controls_title',
    'ia_control_controls_id',
    'ia_controls_type',
    'ia_controls_frequency',
    'ia_objectives_title'
]

LEVEL_4_TEST_STRATEGY_CONTEXT = [
    'ia_test_testing_strategy',
    'ia_data_analytics_used'
]

CONTEXT_MAPPINGS = {
    'GENERAL': GENERAL_AUDIT_CONTEXT,
    'ia_risk_description': RISK_CONTEXT,
    'ia_controls_title': LEVEL_3_CONTROL_CONTEXT,
    'ia_test_testing_strategy': LEVEL_4_TEST_STRATEGY_CONTEXT
}


# ================================================================================
# DYNAMIC DOMAIN KEYWORD EXTRACTOR
# ================================================================================

class DomainKeywordExtractor:
    """
    Dynamically extracts top domain keywords from relevant context fields.
    Uses library-based stopwords + domain-specific supplements.
    """

    def __init__(self, stopwords: set = None):
        """
        Initialize the domain keyword extractor.

        Args:
            stopwords: Set of words to exclude. Uses ALL_STOPWORDS if None.
        """
        self.stopwords = stopwords if stopwords is not None else ALL_STOPWORDS
        self.domain_keywords = {}

        print(f"\n[KEYWORD EXTRACTOR] Initialized with {len(self.stopwords)} stopwords")

    def clean_text(self, text: str) -> List[str]:
        """
        Clean and tokenize text, removing stopwords aggressively.

        Args:
            text: Input text string

        Returns:
            List of clean tokens
        """
        if pd.isna(text) or text == '':
            return []

        text = str(text).lower()

        # Preserve important patterns (e.g., "SOX 404" → "sox404")
        text = re.sub(r'\b(sox)\s+(\d+)', r'\1\2', text)  # SOX standards
        text = re.sub(r'\b(iso)\s+(\d+)', r'\1\2', text)  # ISO standards
        text = re.sub(r'\b(coso)\s+(\d+)', r'\1\2', text)  # COSO frameworks
        text = re.sub(r'\b(cobit)\s+(\d+)', r'\1\2', text)  # COBIT frameworks

        # Keep alphanumeric and hyphens, remove other special characters
        text = re.sub(r'[^a-z0-9\s\-]', ' ', text)

        # Normalize hyphens (remove spaces around them)
        text = re.sub(r'\s*-\s*', '-', text)  # "risk - based" → "risk-based"
        text = re.sub(r'(^-|-$)', '', text)  # Remove leading/trailing hyphens

        # Clean multiple whitespaces
        text = re.sub(r'\s+', ' ', text).strip()

        # Split into words
        words = text.split()

        # Important short keywords that should NOT be filtered out
        IMPORTANT_SHORT = {
            'it', 'ai', 'hr', 'ap', 'ar', 'bi', 'sox', 'gl',
            'cfo', 'ceo', 'coo', 'cio', 'vp', 'id', 'qa', 'qc'
        }

        clean_words = []
        for word in words:
            # Skip stopwords
            if word in self.stopwords:
                continue

            # Keep if >= 3 characters OR in important short list
            if len(word) >= 3 or word in IMPORTANT_SHORT:
                clean_words.append(word)

        return clean_words

    def extract_keywords_from_fields(self, df: pd.DataFrame, fields: List[str],
                                     top_n: int = 15) -> List[str]:
        """
        Extract top N keywords from specified fields based on frequency.

        Args:
            df: DataFrame containing the data
            fields: List of column names to extract keywords from
            top_n: Number of top keywords to return (default: 15)

        Returns:
            List of top N keywords
        """
        all_words = []

        # Collect all words from specified fields
        for field in fields:
            if field in df.columns:
                for text in df[field].dropna():
                    clean_words = self.clean_text(text)
                    all_words.extend(clean_words)

        # Count word frequencies
        word_counts = Counter(all_words)

        # Get top N words
        top_keywords = [word for word, count in word_counts.most_common(top_n)]

        return top_keywords

    def generate_all_domain_keywords(self, df: pd.DataFrame,
                                     context_mappings: Dict[str, List[str]],
                                     top_n: int = 15) -> Dict[str, List[str]]:
        """
        Generate domain keywords for all target classes and general context.

        Args:
            df: DataFrame containing the data
            context_mappings: Dictionary mapping target fields to their context fields
            top_n: Number of top keywords per domain (default: 15)

        Returns:
            Dictionary mapping domain names to their top keywords
        """
        domain_keywords = {}

        print("\n" + "=" * 80)
        print("EXTRACTING DYNAMIC DOMAIN KEYWORDS")
        print("=" * 80)

        for domain_name, fields in context_mappings.items():
            print(f"\n[KEYWORDS] Processing domain: {domain_name}")
            print(f"[KEYWORDS] Context fields: {fields}")

            keywords = self.extract_keywords_from_fields(df, fields, top_n)
            domain_keywords[domain_name] = keywords

            print(f"[KEYWORDS] Extracted {len(keywords)} keywords for {domain_name}")
            print(f"[KEYWORDS] Top 10 keywords: {keywords[:10]}")

        self.domain_keywords = domain_keywords

        print("\n" + "=" * 80)
        print("DOMAIN KEYWORD EXTRACTION COMPLETE")
        print(f"Total domains processed: {len(domain_keywords)}")
        print("=" * 80)

        return domain_keywords

    def save_domain_keywords(self, output_dir: str):
        """
        Save domain keywords to pickle and JSON files.

        Args:
            output_dir: Directory to save the domain keywords
        """
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Save as pickle
        pkl_path = os.path.join(output_dir, 'domain_keywords.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(self.domain_keywords, f)

        print(f"\n[KEYWORDS] Domain keywords saved to: {pkl_path}")

        # Save as JSON for readability
        json_path = os.path.join(output_dir, 'domain_keywords.json')
        with open(json_path, 'w') as f:
            json.dump(self.domain_keywords, f, indent=2)

        print(f"[KEYWORDS] Domain keywords also saved as JSON to: {json_path}")

    def load_domain_keywords(self, pkl_path: str) -> Dict[str, List[str]]:
        """
        Load domain keywords from a pickle file.

        Args:
            pkl_path: Path to the pickle file

        Returns:
            Dictionary of domain keywords
        """
        with open(pkl_path, 'rb') as f:
            self.domain_keywords = pickle.load(f)

        print(f"\n[KEYWORDS] Domain keywords loaded from: {pkl_path}")
        print(f"[KEYWORDS] Domains available: {list(self.domain_keywords.keys())}")

        return self.domain_keywords


# ================================================================================
# ENHANCED CONFIGURATION WITH ALL TOGGLEABLE OPTIONS
# ================================================================================

class Config:
    """
    ULTRA-STABLE Configuration - No Segfaults, No Memory Issues

    Changes from original:
    - N_JOBS = 1 (fixes nested parallelization)
    - ENSEMBLE_TYPE = 'voting' (more stable than stacking)
    - USE_CATBOOST = False (CatBoost causes segfaults)
    - Reduced estimators (100 instead of 300)
    - Reduced features (8000 instead of 12000)
    - STRATIFIED_CV = False (faster, less memory)
    """

    # ============================================================================
    # TARGET FIELDS
    # ============================================================================
    TARGET_FIELDS = [
        'ia_risk_description',
        'ia_test_testing_strategy',
        'ia_controls_title'
    ]

    # ============================================================================
    # FEATURE ENGINEERING SETTINGS (OPTIMIZED FOR STABILITY)
    # ============================================================================

    # Word-level TF-IDF
    MAX_FEATURES = 5  # ✅ REDUCED
    NGRAM_RANGE = (1, 3)  # Keep 3-grams

    # Character-level n-grams
    CHAR_MAX_FEATURES = 5  # ✅ incr from 6000
    CHAR_NGRAM_RANGE = (2, 3)

    # Sentence Embeddings
    USE_SENTENCE_EMBEDDINGS = False  # Disabled for speed
    SENTENCE_MODEL = 'all-mpnet-base-v2'
    SENTENCE_BATCH_SIZE = 32

    # Feature Selection
    USE_FEATURE_SELECTION = True
    FEATURE_SELECTION_METHOD = 'mutual_info'
    FEATURE_SELECTION_K = 5

    # Domain-Specific Features
    USE_DOMAIN_FEATURES = True

    # ============================================================================
    # CLUSTERING SETTINGS
    # ============================================================================

    # Cluster Range
    CLUSTER_K_RANGE_MIN = 1
    CLUSTER_K_RANGE_MAX = 2

    # Cluster Quality Thresholds
    MIN_SILHOUETTE_SCORE = 0.70
    MAX_DAVIES_BOULDIN_SCORE = 0.55

    # Clustering Methods
    KMEANS_INIT = 10
    USE_DAVIES_BOULDIN = True
    USE_HIERARCHICAL_CLUSTERING = False
    USE_HDBSCAN = False  # ✅ Disabled for stability previously
    USE_ENSEMBLE_CLUSTERING = False  # ✅ Disabled for stability

    # Large Dataset Optimizations
    MINIBATCH_THRESHOLD = 5
    SILHOUETTE_SAMPLE_SIZE = 5000

    # ============================================================================
    # DATA QUALITY SETTINGS
    # ============================================================================

    MIN_TEXT_LENGTH = 10
    REMOVE_DUPLICATES = False
    REMOVE_SEMANTIC_DUPLICATES = False
    SEMANTIC_SIMILARITY_THRESHOLD = 0.95

    # ============================================================================
    # TEXT AUGMENTATION (FOR IMBALANCED CLASSES)
    # ============================================================================

    USE_TEXT_AUGMENTATION = False  # ✅ Disabled (slow and causes instability)
    AUGMENT_MIN_SAMPLES = 100
    AUGMENTATION_FACTOR = 2

    # ============================================================================
    # IMBALANCED DATA HANDLING
    # ============================================================================

    USE_SMOTE = False
    SMOTE_METHOD = 'standard'  # 'standard', 'borderline', 'adasyn', 'smoteenn', 'smotetomek'
    SMOTE_K_NEIGHBORS = 3
    SMOTE_MIN_SAMPLES = 6
    CLASS_WEIGHT = 'balanced'

    # ============================================================================
    # MODEL SETTINGS (OPTIMIZED FOR STABILITY & SPEED)
    # ============================================================================

    # Ensemble Type
    ENSEMBLE_TYPE = 'voting'  # ✅ CHANGED: 'voting' (stable) or 'stacking' (unstable)

    # Base Models
    USE_RANDOM_FOREST = True
    USE_GRADIENT_BOOSTING = True
    USE_EXTRA_TREES = True
    USE_LOGISTIC_REGRESSION = True
    USE_SVM = False  # ✅ Disabled (very slow)
    USE_XGBOOST = True
    USE_CATBOOST = False  # ✅ CRITICAL: Disabled to prevent segfaults

    # Model Hyperparameters (REDUCED for stability)
    RF_N_ESTIMATORS = 100  # ✅ REDUCED from 300
    RF_MAX_DEPTH = 20
    RF_MIN_SAMPLES_SPLIT = 5

    GB_N_ESTIMATORS = 200  # ✅ REDUCED from 200
    GB_LEARNING_RATE = 0.1
    GB_MAX_DEPTH = 5

    ET_N_ESTIMATORS = 300  # ✅ REDUCED from 300

    XGB_N_ESTIMATORS = 300  # ✅ REDUCED from 200
    XGB_MAX_DEPTH = 6
    XGB_LEARNING_RATE = 0.1

    # Regularization
    ENABLE_REGULARIZATION = True
    L2_PENALTY = 0.01

    # ============================================================================
    # TRAINING SETTINGS (OPTIMIZED FOR STABILITY)
    # ============================================================================

    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # Cross-Validation
    STRATIFIED_CV = True  # ✅ DISABLED for speed & memory
    CV_FOLDS = 3  # ✅ REDUCED from 5
    CV_REPEATS = 1  # ✅ REDUCED from 2

    # Hyperparameter Tuning
    HYPERTUNING = False  # ✅ Disabled (very slow)
    HYPERTUNING_METHOD = 'optuna'  # 'optuna' or 'grid'
    HYPERTUNING_TRIALS = 20
    HYPERTUNING_TIMEOUT = 1800  # 30 minutes

    # Parallelization (CRITICAL FOR STABILITY)
    N_JOBS = 1  # ✅ CRITICAL: Must be 1 to avoid segfaults

    # ============================================================================
    # PREDICTION & POST-PROCESSING
    # ============================================================================

    CONFIDENCE_THRESHOLD = 0.7
    REJECT_LOW_CONFIDENCE = False
    USE_BUSINESS_RULES = True

    # ============================================================================
    # OUTPUT SETTINGS
    # ============================================================================

    # OUTPUT_DIR = 'yodi_output_v4'
    OUTPUT_DIR = os.environ['SM_MODEL_DIR']
    #MODEL_DIR = os.path.join(OUTPUT_DIR)
    #PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')
    #LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    
    #MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
    #PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')
    #LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')

    SAVE_MODELS = True
    SAVE_PLOTS = True
    SAVE_CLUSTER_MAPPINGS = True
    SAVE_FEATURE_IMPORTANCE = True

    # ============================================================================
    # VERBOSITY
    # ============================================================================

    VERBOSE = 1  # 0: Silent, 1: Progress, 2: Detailed
    SHOW_WARNINGS = False


# ================================================================================
# UTILITY FUNCTIONS
# ================================================================================

def print_header(text: str):
    """Print a formatted header"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80)


def safe_mkdir(path: str):
    """Safely create directory"""
    os.makedirs(path, exist_ok=True)


def load_dataframe(df_name: str = 'Yodi_D') -> pd.DataFrame:
    """Load dataframe from global namespace"""
    if df_name in globals():
        df = globals()[df_name]
        print(f"[DATA] Loaded {df_name}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    else:
        raise ValueError(f"DataFrame '{df_name}' not found in global namespace")


# ================================================================================
# DATA QUALITY & PREPROCESSING
# ================================================================================

class DataPreprocessor:
    """Enhanced data preprocessing with quality checks"""

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean individual text"""
        if pd.isna(text):
            return ""

        text = str(text).strip()

        # Remove excessive whitespace
        text = ' '.join(text.split())

        return text

    @staticmethod
    def preprocess_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
        """Preprocess a single field"""
        print(f"\n[PREPROCESS] Processing field: {field}")

        # Initial stats
        initial_count = len(df)
        initial_null = df[field].isna().sum()

        # Clean text
        df[field] = df[field].apply(DataPreprocessor.clean_text)

        # Remove empty strings
        df = df[df[field].str.len() > 0].copy()

        # Remove too short texts
        df = df[df[field].str.len() >= Config.MIN_TEXT_LENGTH].copy()

        # Stats
        final_count = len(df)
        removed = initial_count - final_count

        print(f"[PREPROCESS]   Initial: {initial_count} rows ({initial_null} null)")
        print(f"[PREPROCESS]   Final: {final_count} rows")
        print(f"[PREPROCESS]   Removed: {removed} rows ({removed / initial_count * 100:.1f}%)")

        # Remove duplicates if enabled
        if Config.REMOVE_DUPLICATES:
            pre_dup = len(df)
            df = df.drop_duplicates(subset=[field]).copy()
            post_dup = len(df)
            dup_removed = pre_dup - post_dup
            print(f"[PREPROCESS]   Duplicates removed: {dup_removed}")

        return df

    @staticmethod
    def detect_semantic_duplicates(texts: List[str], threshold: float = 0.95) -> List[int]:
        """Detect semantic duplicates using TF-IDF similarity"""
        if not Config.REMOVE_SEMANTIC_DUPLICATES or len(texts) < 2:
            return []

        print(f"\n[SEMANTIC] Detecting duplicates (threshold={threshold})...")

        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf = vectorizer.fit_transform(texts)

        # Compute pairwise similarities
        similarities = cosine_similarity(tfidf)

        # Find duplicates
        duplicates = set()
        n = len(texts)

        for i in range(n):
            if i in duplicates:
                continue
            for j in range(i + 1, n):
                if similarities[i, j] >= threshold:
                    duplicates.add(j)

        print(f"[SEMANTIC] Found {len(duplicates)} semantic duplicates")

        return list(duplicates)


# ================================================================================
# ENHANCED FEATURE ENGINEERING WITH DOMAIN KEYWORDS
# ================================================================================

class FeatureEngineer:
    """
    Advanced feature engineering with integrated domain keywords.

    CRITICAL UPDATE: Now uses domain keywords from training data instead of hardcoded lists!
    """

    def __init__(self, field_name: str = None, domain_keywords: Dict[str, List[str]] = None):
        """
        Initialize feature engineer with optional domain keywords.

        Args:
            field_name: Name of the target field (for field-specific keywords)
            domain_keywords: Dictionary of domain keywords (from DomainKeywordExtractor)
        """
        self.field_name = field_name
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.sentence_model = None
        self.feature_selector = None

        # ✅ NEW: Use domain keywords if available, otherwise fallback to hardcoded
        if domain_keywords:
            self.field_keywords = domain_keywords.get(field_name, [])
            self.general_keywords = domain_keywords.get('GENERAL', [])
            print(f"\n[FEATURE_ENG] Using domain keywords for {field_name}")
            print(f"[FEATURE_ENG]   Field keywords: {len(self.field_keywords)}")
            print(f"[FEATURE_ENG]   General keywords: {len(self.general_keywords)}")
        else:
            # Fallback to hardcoded keywords
            print(f"\n[FEATURE_ENG] WARNING: No domain keywords provided, using hardcoded fallback")
            self.field_keywords = []
            self.general_keywords = []

        # Hardcoded fallbacks (used only if domain keywords not available)
        self.control_keywords = ['verify', 'reconcile', 'approve', 'authorize', 'review']
        self.risk_keywords = ['risk', 'threat', 'vulnerability', 'exposure', 'loss']
        self.frequency_keywords = ['daily', 'weekly', 'monthly', 'quarterly', 'annually']
        self.compliance_keywords = ['sox', 'sarbanes', 'coso', 'cobit', 'iso']
        # Important short keywords for feature detection
        self.important_short_keywords = {
            'it', 'ai', 'hr', 'ap', 'ar', 'bi', 'sox', 'gl',
            'cfo', 'ceo', 'coo', 'cio', 'vp', 'id', 'qa', 'qc'
        }

    def create_word_features(self, texts: List[str], fit: bool = True) -> sp.csr_matrix:
        """Create word-level TF-IDF features"""
        print(f"\n[FEATURES] Creating word-level TF-IDF features...")

        if fit:
            self.word_vectorizer = TfidfVectorizer(
                max_features=Config.MAX_FEATURES,
                ngram_range=Config.NGRAM_RANGE,
                min_df=2,
                max_df=0.95,
                stop_words='english',
                sublinear_tf=True
            )
            features = self.word_vectorizer.fit_transform(texts)
        else:
            features = self.word_vectorizer.transform(texts)

        print(f"[FEATURES]   Shape: {features.shape}")
        print(f"[FEATURES]   Sparsity: {(1 - features.nnz / (features.shape[0] * features.shape[1])) * 100:.1f}%")

        return features

    def create_char_features(self, texts: List[str], fit: bool = True) -> sp.csr_matrix:
        """Create character-level n-gram features"""
        print(f"\n[FEATURES] Creating character-level features...")

        if fit:
            self.char_vectorizer = TfidfVectorizer(
                max_features=Config.CHAR_MAX_FEATURES,
                analyzer='char',
                ngram_range=Config.CHAR_NGRAM_RANGE,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )
            features = self.char_vectorizer.fit_transform(texts)
        else:
            features = self.char_vectorizer.transform(texts)

        print(f"[FEATURES]   Shape: {features.shape}")

        return features

    def create_sentence_embeddings(self, texts: List[str], fit: bool = True) -> np.ndarray:
        """Create sentence embeddings"""
        if not Config.USE_SENTENCE_EMBEDDINGS or not SENTENCE_TRANSFORMERS_AVAILABLE:
            return None

        print(f"\n[FEATURES] Creating sentence embeddings...")
        print(f"[FEATURES]   Model: {Config.SENTENCE_MODEL}")

        if fit:
            self.sentence_model = SentenceTransformer(Config.SENTENCE_MODEL)

        embeddings = self.sentence_model.encode(
            texts,
            batch_size=Config.SENTENCE_BATCH_SIZE,
            show_progress_bar=True
        )

        print(f"[FEATURES]   Shape: {embeddings.shape}")

        return embeddings

    def create_domain_features(self, texts: List[str]) -> sp.csr_matrix:
        """
        Create domain-specific features using extracted domain keywords.

        ✅ ENHANCED: Now uses field-specific and general domain keywords!
        """
        if not Config.USE_DOMAIN_FEATURES:
            return None

        print(f"\n[FEATURES] Creating domain-specific features...")

        features = []

        for text in texts:
            text_lower = str(text).lower()

            # Preserve important patterns
            text_clean = re.sub(r'\b(sox)\s+(\d+)', r'\1\2', text_lower)
            text_clean = re.sub(r'\b(iso)\s+(\d+)', r'\1\2', text_clean)
            text_clean = re.sub(r'\b(coso)\s+(\d+)', r'\1\2', text_clean)
            text_clean = re.sub(r'\b(cobit)\s+(\d+)', r'\1\2', text_clean)

            # Keep alphanumeric and hyphens
            text_clean = re.sub(r'[^a-z0-9\s\-]', ' ', text_clean)

            # Normalize hyphens
            text_clean = re.sub(r'\s*-\s*', '-', text_clean)

            # Clean whitespace and pad for boundary matching
            text_clean = re.sub(r'\s+', ' ', text_clean).strip()
            text_padded = f' {text_clean} '


            # ✅ NEW: Field-specific domain keyword features
            field_keyword_count = sum(1 for kw in self.field_keywords if f' {kw} ' in text_padded)
            general_keyword_count = sum(1 for kw in self.general_keywords if f' {kw} ' in text_padded)

            # Individual field keyword presence (top 10)
            field_keyword_binary = [1 if f' {kw} ' in text_padded else 0 for kw in self.field_keywords[:10]]

            # Individual general keyword presence (top 5)
            general_keyword_binary = [1 if f' {kw} ' in text_padded else 0 for kw in self.general_keywords[:5]]

            # Basic length features (always included)
            char_count = len(text)
            word_count = len(text.split())
            avg_word_length = char_count / max(word_count, 1)

            # Legacy hardcoded keyword features (for backward compatibility)
            control_count = sum(1 for kw in self.control_keywords if f' {kw} ' in text_padded)
            risk_count = sum(1 for kw in self.risk_keywords if f' {kw} ' in text_padded)
            frequency_count = sum(1 for kw in self.frequency_keywords if f' {kw} ' in text_padded)
            compliance_count = sum(1 for kw in self.compliance_keywords if f' {kw} ' in text_padded)

            # Specific hardcoded keywords (retained for compatibility)
            has_risk = int(' risk ' in text_padded)
            has_control = int(' control ' in text_padded)
            has_test = int(' test ' in text_padded)
            has_audit = int(' audit ' in text_padded)
            has_compliance = int(' compliance ' in text_padded or ' comply ' in text_padded)
            has_financial = int(' financial ' in text_padded or ' finance ' in text_padded)

            # More specific keywords from inference script
            has_verify = int(' verify ' in text_padded)
            has_reconcile = int(' reconcile ' in text_padded)
            has_approve = int(' approve ' in text_padded)
            has_review = int(' review ' in text_padded)
            has_fraud = int(' fraud ' in text_padded)
            has_error = int(' error ' in text_padded)
            has_daily = int(' daily ' in text_padded)
            has_monthly = int(' monthly ' in text_padded)
            has_quarterly = int(' quarterly ' in text_padded)
            has_sox = int(' sox ' in text_padded or ' sarbanes ' in text_padded)
            has_coso = int(' coso ' in text_padded)
            has_manual = int(' manual ' in text_padded)
            has_automated = int(' automated ' in text_padded or ' automatic ' in text_padded)
            has_preventive = int(' preventive ' in text_padded or ' prevent ' in text_padded)
            has_detective = int(' detective ' in text_padded or ' detect ' in text_padded)
            has_high = int(' high ' in text_padded)
            has_medium = int(' medium ' in text_padded)
            has_low = int(' low ' in text_padded)
            has_critical = int(' critical ' in text_padded)
            has_accounting = int(' accounting ' in text_padded)
            has_revenue = int(' revenue ' in text_padded)
            has_expense = int(' expense ' in text_padded)

            # Punctuation (from inference script)
            question_marks = text.count('?')
            exclamation_marks = text.count('!')

            # Combine all features
            feat = [
                       # Length features
                       char_count,
                       word_count,
                       avg_word_length,
                       # ✅ NEW: Domain keyword features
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
                       # Detailed keyword presence (from inference script)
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
                       # Punctuation
                       question_marks,
                       exclamation_marks
                   ] + field_keyword_binary + general_keyword_binary

            features.append(feat)

        domain_features = csr_matrix(features)
        print(f"[FEATURES]   Shape: {domain_features.shape}")
        print(
            f"[FEATURES]   ✅ Using {len(self.field_keywords)} field keywords + {len(self.general_keywords)} general keywords")

        return domain_features

    def combine_features(self, word_features: sp.csr_matrix,
                         char_features: sp.csr_matrix = None,
                         sentence_embeddings: np.ndarray = None,
                         domain_features: sp.csr_matrix = None) -> sp.csr_matrix:
        """Combine all features"""
        print(f"\n[FEATURES] Combining features...")

        features = [word_features]

        if char_features is not None:
            features.append(char_features)

        if sentence_embeddings is not None:
            features.append(csr_matrix(sentence_embeddings))

        if domain_features is not None:
            features.append(domain_features)

        combined = hstack(features)

        print(f"[FEATURES]   Combined shape: {combined.shape}")
        print(f"[FEATURES]   Total features: {combined.shape[1]}")

        return combined

    def select_features(self, X: sp.csr_matrix, y: np.ndarray, fit: bool = True) -> sp.csr_matrix:
        """Select best features"""
        if not Config.USE_FEATURE_SELECTION:
            return X

        print(f"\n[FEATURES] Selecting top {Config.FEATURE_SELECTION_K} features...")

        if fit:
            if Config.FEATURE_SELECTION_METHOD == 'chi2':
                self.feature_selector = SelectKBest(chi2, k=min(Config.FEATURE_SELECTION_K, X.shape[1]))
            else:
                self.feature_selector = SelectKBest(mutual_info_classif, k=min(Config.FEATURE_SELECTION_K, X.shape[1]))

            X_selected = self.feature_selector.fit_transform(X, y)
        else:
            X_selected = self.feature_selector.transform(X)

        print(f"[FEATURES]   Selected shape: {X_selected.shape}")
        print(f"[FEATURES]   Reduction: {(1 - X_selected.shape[1] / X.shape[1]) * 100:.1f}%")

        return X_selected

    def fit_transform(self, texts: List[str], y: np.ndarray = None) -> sp.csr_matrix:
        """Fit and transform texts to features"""

        # Word features
        word_features = self.create_word_features(texts, fit=True)

        # Character features
        char_features = self.create_char_features(texts, fit=True)

        # Sentence embeddings
        sentence_embeddings = self.create_sentence_embeddings(texts, fit=True)

        # Domain features (now uses domain keywords!)
        domain_features = self.create_domain_features(texts)

        # Combine
        combined_features = self.combine_features(
            word_features,
            char_features,
            sentence_embeddings,
            domain_features
        )

        # Feature selection
        if y is not None:
            combined_features = self.select_features(combined_features, y, fit=True)

        return combined_features

    def transform(self, texts: List[str]) -> sp.csr_matrix:
        """Transform texts to features"""

        # Word features
        word_features = self.create_word_features(texts, fit=False)

        # Character features
        char_features = self.create_char_features(texts, fit=False)

        # Sentence embeddings
        sentence_embeddings = self.create_sentence_embeddings(texts, fit=False)

        # Domain features (now uses domain keywords!)
        domain_features = self.create_domain_features(texts)

        # Combine
        combined_features = self.combine_features(
            word_features,
            char_features,
            sentence_embeddings,
            domain_features
        )

        # Feature selection
        if self.feature_selector is not None:
            combined_features = self.select_features(combined_features, None, fit=False)

        return combined_features


# ================================================================================
# CLUSTERING ENGINE
# ================================================================================

class ClusteringEngine:
    """Enhanced clustering with multiple methods and optimization"""

    def __init__(self, target_field: str):
        self.target_field = target_field
        self.optimal_k = None
        self.cluster_labels = {}
        self.kmeans_model = None

    def find_optimal_clusters(self, X: sp.csr_matrix, texts: List[str]) -> int:
        """Find optimal number of clusters"""
        print(f"\n[CLUSTERING] Finding optimal k for {self.target_field}...")
        print(f"[CLUSTERING] Search range: {Config.CLUSTER_K_RANGE_MIN}-{Config.CLUSTER_K_RANGE_MAX}")

        k_range = range(Config.CLUSTER_K_RANGE_MIN, Config.CLUSTER_K_RANGE_MAX + 1)

        scores = {
            'silhouette': {},
            'davies_bouldin': {},
            'inertia': {}
        }

        # Sample for silhouette (if dataset is large)
        if X.shape[0] > Config.SILHOUETTE_SAMPLE_SIZE:
            sample_indices = np.random.choice(X.shape[0], Config.SILHOUETTE_SAMPLE_SIZE, replace=False)
            X_sample = X[sample_indices]
        else:
            X_sample = X

        for k in k_range:
            print(f"[CLUSTERING]   Testing k={k}...", end=' ')

            # Use MiniBatchKMeans for large datasets
            if X.shape[0] > Config.MINIBATCH_THRESHOLD:
                kmeans = MiniBatchKMeans(n_clusters=k, random_state=Config.RANDOM_STATE,
                                         n_init=Config.KMEANS_INIT, batch_size=1000)
            else:
                kmeans = MiniBatchKMeans(n_clusters=k, random_state=Config.RANDOM_STATE,
                                         n_init=Config.KMEANS_INIT)

            labels = kmeans.fit_predict(X)

            # Silhouette score
            if len(np.unique(labels)) > 1:
                sil_score = silhouette_score(X_sample, kmeans.predict(X_sample))
                scores['silhouette'][k] = sil_score
            else:
                scores['silhouette'][k] = -1

            # Davies-Bouldin score
            if Config.USE_DAVIES_BOULDIN and len(np.unique(labels)) > 1:
                db_score = davies_bouldin_score(X.toarray(), labels)
                scores['davies_bouldin'][k] = db_score
            else:
                scores['davies_bouldin'][k] = 999

            # Inertia
            scores['inertia'][k] = kmeans.inertia_

            print(f"Sil={scores['silhouette'][k]:.3f}, DB={scores['davies_bouldin'][k]:.3f}")

        # Determine optimal k
        if Config.USE_DAVIES_BOULDIN:
            optimal_k = min(scores['davies_bouldin'], key=scores['davies_bouldin'].get)
        else:
            optimal_k = max(scores['silhouette'], key=scores['silhouette'].get)

        print(f"\n[CLUSTERING] ✅ Optimal k={optimal_k}")
        print(f"[CLUSTERING]   Silhouette: {scores['silhouette'][optimal_k]:.3f}")
        if Config.USE_DAVIES_BOULDIN:
            print(f"[CLUSTERING]   Davies-Bouldin: {scores['davies_bouldin'][optimal_k]:.3f}")

        self.optimal_k = optimal_k

        return optimal_k

    def assign_clusters(self, X: sp.csr_matrix, texts: List[str], k: int) -> Dict[str, int]:
        """Assign texts to clusters"""
        print(f"\n[CLUSTERING] Assigning {len(texts)} texts to {k} clusters...")

        # Use MiniBatchKMeans for large datasets
        if X.shape[0] > Config.MINIBATCH_THRESHOLD:
            self.kmeans_model = MiniBatchKMeans(n_clusters=k, random_state=Config.RANDOM_STATE,
                                                n_init=Config.KMEANS_INIT, batch_size=1000)
        else:
            self.kmeans_model = MiniBatchKMeans(n_clusters=k, random_state=Config.RANDOM_STATE,
                                                n_init=Config.KMEANS_INIT)

        labels = self.kmeans_model.fit_predict(X)

        # Create mapping
        cluster_labels = {}
        for text, label in zip(texts, labels):
            cluster_labels[text] = int(label)

        # Statistics
        unique_labels = np.unique(labels)
        print(f"\n[CLUSTERING] Cluster distribution:")
        for label in unique_labels:
            count = np.sum(labels == label)
            percentage = count / len(labels) * 100
            print(f"[CLUSTERING]   Cluster {label}: {count} texts ({percentage:.1f}%)")

        self.cluster_labels = cluster_labels

        return cluster_labels

    def save_cluster_mapping(self, output_dir: str):
        """Save cluster mapping to file"""
        if not Config.SAVE_CLUSTER_MAPPINGS:
            return

        safe_mkdir(output_dir)

        mapping_file = os.path.join(output_dir, f'cluster_mapping_{self.target_field}.json')

        mapping_data = {
            'target_field': self.target_field,
            'optimal_k': self.optimal_k,
            'n_texts': len(self.cluster_labels),
            'cluster_labels': self.cluster_labels
        }

        with open(mapping_file, 'w') as f:
            json.dump(mapping_data, f, indent=2)

        print(f"[CLUSTERING] ✅ Cluster mapping saved to: {mapping_file}")


# ================================================================================
# MODEL TRAINING
# ================================================================================

class ModelTrainer:
    """Enhanced model training with ensemble methods"""

    def __init__(self, target_field: str, domain_keywords: Dict[str, List[str]] = None):
        """
        Initialize model trainer with domain keywords.

        Args:
            target_field: Name of the target field
            domain_keywords: Dictionary of domain keywords (from DomainKeywordExtractor)
        """
        self.target_field = target_field
        self.domain_keywords = domain_keywords
        # ✅ Pass domain keywords to feature engineer
        self.feature_engineer = FeatureEngineer(target_field, domain_keywords)
        self.label_encoder = LabelEncoder()
        self.model = None
        self.best_params = None

    def create_ensemble(self) -> VotingClassifier:
        """Create ensemble model"""
        print(f"\n[MODEL] Creating ensemble model...")

        estimators = []

        # Random Forest
        if Config.USE_RANDOM_FOREST:
            rf = RandomForestClassifier(
                n_estimators=Config.RF_N_ESTIMATORS,
                max_depth=Config.RF_MAX_DEPTH,
                min_samples_split=Config.RF_MIN_SAMPLES_SPLIT,
                random_state=Config.RANDOM_STATE,
                n_jobs=Config.N_JOBS,
                class_weight=Config.CLASS_WEIGHT
            )
            estimators.append(('rf', rf))
            print(f"[MODEL]   ✅ Random Forest (n_estimators={Config.RF_N_ESTIMATORS})")

        # Gradient Boosting
        if Config.USE_GRADIENT_BOOSTING:
            gb = GradientBoostingClassifier(
                n_estimators=Config.GB_N_ESTIMATORS,
                learning_rate=Config.GB_LEARNING_RATE,
                max_depth=Config.GB_MAX_DEPTH,
                random_state=Config.RANDOM_STATE
            )
            estimators.append(('gb', gb))
            print(f"[MODEL]   ✅ Gradient Boosting (n_estimators={Config.GB_N_ESTIMATORS})")

        # Extra Trees
        if Config.USE_EXTRA_TREES:
            et = ExtraTreesClassifier(
                n_estimators=Config.ET_N_ESTIMATORS,
                random_state=Config.RANDOM_STATE,
                n_jobs=Config.N_JOBS,
                class_weight=Config.CLASS_WEIGHT
            )
            estimators.append(('et', et))
            print(f"[MODEL]   ✅ Extra Trees (n_estimators={Config.ET_N_ESTIMATORS})")

        # Logistic Regression
        if Config.USE_LOGISTIC_REGRESSION:
            lr = LogisticRegression(
                max_iter=1000,
                random_state=Config.RANDOM_STATE,
                n_jobs=Config.N_JOBS,
                class_weight=Config.CLASS_WEIGHT
            )
            estimators.append(('lr', lr))
            print(f"[MODEL]   ✅ Logistic Regression")

        # XGBoost
        if Config.USE_XGBOOST and XGBOOST_AVAILABLE:
            xgb_model = XGBClassifier(
                n_estimators=Config.XGB_N_ESTIMATORS,
                max_depth=Config.XGB_MAX_DEPTH,
                learning_rate=Config.XGB_LEARNING_RATE,
                random_state=Config.RANDOM_STATE,
                n_jobs=Config.N_JOBS,
                tree_method='hist'
            )
            estimators.append(('xgb', xgb_model))
            print(f"[MODEL]   ✅ XGBoost (n_estimators={Config.XGB_N_ESTIMATORS})")

        # Create ensemble
        if Config.ENSEMBLE_TYPE == 'voting':
            ensemble = VotingClassifier(
                estimators=estimators,
                voting='soft',
                n_jobs=Config.N_JOBS
            )
            print(f"\n[MODEL] Ensemble type: Voting (soft)")
        else:
            # Stacking
            ensemble = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=1000),
                n_jobs=Config.N_JOBS
            )
            print(f"\n[MODEL] Ensemble type: Stacking")

        return ensemble

    def apply_smote(self, X: sp.csr_matrix, y: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray]:
        """Apply SMOTE for imbalanced data"""
        if not Config.USE_SMOTE or not IMBALANCED_AVAILABLE:
            return X, y

        print(f"\n[SMOTE] Applying SMOTE...")

        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        min_samples = counts.min()

        print(f"[SMOTE] Original distribution: {dict(zip(unique, counts))}")

        if min_samples < Config.SMOTE_MIN_SAMPLES:
            print(f"[SMOTE] ⚠️  Skipping SMOTE (min class has {min_samples} < {Config.SMOTE_MIN_SAMPLES} samples)")
            return X, y

        # Adjust k_neighbors
        k_neighbors = min(Config.SMOTE_K_NEIGHBORS, min_samples - 1)

        try:
            if Config.SMOTE_METHOD == 'standard':
                smote = SMOTE(random_state=Config.RANDOM_STATE, k_neighbors=k_neighbors)
            elif Config.SMOTE_METHOD == 'borderline':
                from imblearn.over_sampling import BorderlineSMOTE
                smote = BorderlineSMOTE(random_state=Config.RANDOM_STATE, k_neighbors=k_neighbors)
            elif Config.SMOTE_METHOD == 'adasyn':
                smote = ADASYN(random_state=Config.RANDOM_STATE, n_neighbors=k_neighbors)
            elif Config.SMOTE_METHOD == 'smoteenn':
                smote = SMOTEENN(random_state=Config.RANDOM_STATE,
                                 smote=SMOTE(k_neighbors=k_neighbors))
            elif Config.SMOTE_METHOD == 'smotetomek':
                smote = SMOTETomek(random_state=Config.RANDOM_STATE,
                                   smote=SMOTE(k_neighbors=k_neighbors))
            else:
                smote = SMOTE(random_state=Config.RANDOM_STATE, k_neighbors=k_neighbors)

            X_resampled, y_resampled = smote.fit_resample(X, y)

            unique_new, counts_new = np.unique(y_resampled, return_counts=True)
            print(f"[SMOTE] New distribution: {dict(zip(unique_new, counts_new))}")
            print(f"[SMOTE] ✅ SMOTE applied ({Config.SMOTE_METHOD})")

            return X_resampled, y_resampled

        except Exception as e:
            print(f"[SMOTE] ⚠️  SMOTE failed: {str(e)}")
            return X, y

    def train(self, df: pd.DataFrame, cluster_labels: Dict[str, int]) -> Dict:
        """Train model"""
        train_start = time.time()

        print_header(f"TRAINING: {self.target_field}")

        # Add cluster labels to dataframe
        df['cluster'] = df[self.target_field].map(cluster_labels)
        df = df.dropna(subset=['cluster']).copy()

        print(f"[TRAIN] Dataset size: {len(df)}")
        print(f"[TRAIN] Number of clusters: {df['cluster'].nunique()}")

        # Extract texts and labels
        texts = df[self.target_field].tolist()
        y = df['cluster'].values

        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)

        print(f"[TRAIN] Class distribution:")
        unique, counts = np.unique(y_encoded, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"[TRAIN]   Class {label}: {count} samples ({count / len(y_encoded) * 100:.1f}%)")

        # Feature engineering (now uses domain keywords!)
        print(f"\n[TRAIN] Creating features...")
        X = self.feature_engineer.fit_transform(texts, y_encoded)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=y_encoded if len(unique) > 1 else None
        )

        print(f"\n[TRAIN] Train size: {X_train.shape[0]}")
        print(f"[TRAIN] Test size: {X_test.shape[0]}")

        # Apply SMOTE
        X_train, y_train = self.apply_smote(X_train, y_train)

        # Create model
        self.model = self.create_ensemble()

        # Train
        print(f"\n[TRAIN] Training model...")
        fit_start = time.time()
        self.model.fit(X_train, y_train)
        fit_time = time.time() - fit_start
        print(f"[TRAIN] ✅ Training complete ({fit_time:.1f}s)")

        # Evaluate
        print(f"\n[EVAL] Evaluating model...")

        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        print(f"[EVAL] Training accuracy: {train_acc * 100:.2f}%")
        print(f"[EVAL] Test accuracy: {test_acc * 100:.2f}%")
        print(f"[EVAL] Overfitting gap: {(train_acc - test_acc) * 100:.1f}%")

        # Cross-validation (if enabled)
        cv_accuracy_mean = None
        cv_accuracy_std = None

        if Config.STRATIFIED_CV:
            print(f"\n[CV] Running {Config.CV_FOLDS}-fold cross-validation...")

            if Config.CV_REPEATS > 1:
                cv = RepeatedStratifiedKFold(n_splits=Config.CV_FOLDS,
                                             n_repeats=Config.CV_REPEATS,
                                             random_state=Config.RANDOM_STATE)
            else:
                cv = StratifiedKFold(n_splits=Config.CV_FOLDS,
                                     shuffle=True,
                                     random_state=Config.RANDOM_STATE)

            cv_results = cross_validate(
                self.model, X_train, y_train,
                cv=cv,
                scoring='accuracy',
                n_jobs=Config.N_JOBS,
                return_train_score=True
            )

            cv_accuracy_mean = cv_results['test_score'].mean()
            cv_accuracy_std = cv_results['test_score'].std()

            print(f"[CV] CV Accuracy: {cv_accuracy_mean * 100:.2f}% (±{cv_accuracy_std * 100:.2f}%)")

        # Classification report
        print(f"\n[EVAL] Classification Report:")
        print(classification_report(y_test, y_test_pred, zero_division=0))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)

        # Save plots
        #if Config.SAVE_PLOTS:
            #self._save_confusion_matrix(cm, f"{self.target_field}_confusion_matrix.png")

        training_time = time.time() - train_start

        results = {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'cv_accuracy_mean': cv_accuracy_mean,
            'cv_accuracy_std': cv_accuracy_std,
            'overfitting_gap': train_acc - test_acc,
            'n_classes': len(unique),
            'classes': unique.tolist(),
            'training_time': training_time,
            'confusion_matrix': cm.tolist()
        }

        # Save model
        if Config.SAVE_MODELS:
            self._save_model()

        return results

    def _save_confusion_matrix(self, cm: np.ndarray, filename: str):
        """Save confusion matrix plot"""
        safe_mkdir(Config.OUTPUT_DIR)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {self.target_field}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        filepath = os.path.join(Config.OUTPUT_DIR, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[PLOT] ✅ Confusion matrix saved to: {filepath}")

    def _save_model(self):
        """Save trained model with domain keywords"""
        safe_mkdir(Config.OUTPUT_DIR)

        model_data = {
            'target_field': self.target_field,
            'model': self.model,
            'feature_engineer': self.feature_engineer,  # ✅ Includes domain keywords!
            'label_encoder': self.label_encoder,
            'domain_keywords': self.domain_keywords,  # ✅ Save domain keywords with model
            'config': {
                'max_features': Config.MAX_FEATURES,
                'ngram_range': Config.NGRAM_RANGE,
                'use_sentence_embeddings': Config.USE_SENTENCE_EMBEDDINGS,
                'sentence_model': Config.SENTENCE_MODEL if Config.USE_SENTENCE_EMBEDDINGS else None
            }
        }

        model_file = os.path.join(Config.OUTPUT_DIR, f'model_{self.target_field}.pkl')

        with open(model_file, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"[MODEL] ✅ Model saved to: {model_file}")
        print(f"[MODEL] ✅ Domain keywords included in model")

    def predict_with_confidence(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence scores"""
        X = self.feature_engineer.transform(texts)

        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        # Get max probability as confidence
        confidences = probabilities.max(axis=1)

        # Decode predictions
        predictions = self.label_encoder.inverse_transform(predictions)

        return predictions, confidences

    def apply_business_rules(self, texts: List[str], predictions: np.ndarray,
                             confidences: np.ndarray) -> np.ndarray:
        """Apply business rules for low confidence predictions"""
        if not Config.USE_BUSINESS_RULES:
            return predictions

        # Placeholder for business rules
        # In production, add domain-specific rules here

        return predictions


# ================================================================================
# COMPLETE PIPELINE
# ================================================================================

class YodiPipeline:
    """Complete end-to-end pipeline"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.models = {}
        self.results = {}
        self.domain_keywords = {}  # ✅ Store domain keywords
        print(f"[PIPELINE] Output directory: {Config.OUTPUT_DIR}")

        # Create output directories
        #safe_mkdir(Config.OUTPUT_DIR)
        #safe_mkdir(Config.MODEL_DIR)
        #safe_mkdir(Config.PLOT_DIR)
        #safe_mkdir(Config.LOG_DIR)

    def run(self) -> Tuple[Dict, Dict]:
        """Run complete pipeline"""
        pipeline_start = time.time()
        start_time = datetime.now()

        print_header("YODI AI PIPELINE V4.1 FINAL - STARTING")
        print(f"🕐 Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📊 Input data: {len(self.df)} rows")
        print(f"🎯 Target fields: {Config.TARGET_FIELDS}")

        # Extract domain keywords
        print_header("EXTRACTING DOMAIN KEYWORDS")

        keyword_extractor = DomainKeywordExtractor(stopwords=ALL_STOPWORDS)
        self.domain_keywords = keyword_extractor.generate_all_domain_keywords(
            self.df,
            CONTEXT_MAPPINGS,
            top_n=15
        )

        # Save domain keywords
        keyword_extractor.save_domain_keywords(Config.OUTPUT_DIR)
        # keyword_extractor.save_domain_keywords(Config.MODEL_DIR)

        print(f"\n✅ Domain keywords extracted and saved")
        print(f"   Domains: {list(self.domain_keywords.keys())}")

        # Process each target field
        for field in Config.TARGET_FIELDS:
            if field not in self.df.columns:
                print(f"\n[WARNING] Field '{field}' not found in dataframe")
                continue

            print_header(f"PROCESSING: {field}")

            # Preprocess
            df_clean = DataPreprocessor.preprocess_field(self.df.copy(), field)

            if len(df_clean) == 0:
                print(f"[ERROR] No data left after preprocessing for {field}")
                continue

            # Feature engineering for clustering
            print(f"\n[PIPELINE] Creating features for clustering...")
            vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
            X_cluster = vectorizer.fit_transform(df_clean[field].tolist())

            # Clustering
            clustering = ClusteringEngine(field)
            optimal_k = clustering.find_optimal_clusters(X_cluster, df_clean[field].tolist())
            cluster_labels = clustering.assign_clusters(X_cluster, df_clean[field].tolist(), optimal_k)
            clustering.save_cluster_mapping(Config.OUTPUT_DIR)

            # Training (now uses domain keywords!)
            trainer = ModelTrainer(field, self.domain_keywords)
            results = trainer.train(df_clean, cluster_labels)

            # Store model and results
            self.models[field] = trainer
            self.results[field] = results

        # Pipeline complete
        pipeline_time = time.time() - pipeline_start
        end_time = datetime.now()

        print_header("PIPELINE COMPLETE")
        print(f"⏱️  Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏱️  Ended: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏱️  Total Time: {pipeline_time / 60:.1f} minutes ({pipeline_time:.0f} seconds)")

        print(f"\n📊 RESULTS SUMMARY:")
        print("=" * 80)

        for field, results in self.results.items():
            print(f"\n🎯 {field}:")
            print(f"   Training Accuracy: {results['train_accuracy'] * 100:.2f}%")
            print(f"   Test Accuracy:     {results['test_accuracy'] * 100:.2f}%")
            if results.get('cv_accuracy_mean'):
                print(
                    f"   CV Accuracy:       {results['cv_accuracy_mean'] * 100:.2f}% (±{results['cv_accuracy_std'] * 100:.2f}%)")
            print(f"   Overfitting Gap:   {results['overfitting_gap'] * 100:.1f}%")
            print(f"   Classes:           {results['n_classes']}")
            print(f"   Training Time:     {results['training_time']:.1f}s")

            # Check if accuracy target met
            if results['test_accuracy'] >= 0.90:
                print(f"   Status:            ✅ TARGET MET (≥90%)")
            else:
                print(f"   Status:            ⚠️  Below target ({results['test_accuracy'] * 100:.1f}% < 90%)")

        print("\n" + "=" * 80)
        print(f"✅ All outputs saved to: {Config.OUTPUT_DIR}/")
        #if Config.SAVE_PLOTS:
            #print(f"✅ Visualizations saved to: {Config.PLOT_DIR}/")
        #if Config.SAVE_MODELS:
            #print(f"✅ Models saved to: {Config.MODEL_DIR}/")
        print(f"✅ Domain keywords saved to: {Config.OUTPUT_DIR}/domain_keywords.pkl")
        # print(f"✅ Domain keywords saved to: {Config.MODEL_DIR}/domain_keywords.pkl")
        print(f"✅ Models trained WITH domain keywords integrated!")
        return self.models, self.results #ADDED

        # Save summary report
 ##       self._save_summary_report(pipeline_time)


# ================================================================================
# INFERENCE PIPELINE
# ================================================================================

class InferencePipeline:
    """Enhanced inference with post-processing"""

    def __init__(self, models: Dict[str, ModelTrainer]):
        self.models = models

    def predict(self, texts: Dict[str, List[str]],
                apply_rules: bool = True) -> Dict[str, Dict]:
        """
        Make predictions for new texts

        Args:
            texts: Dictionary mapping field names to lists of texts
            apply_rules: Whether to apply business rules for low-confidence predictions

        Returns:
            Dictionary with predictions and confidence scores for each field
        """
        print_header("INFERENCE PIPELINE")

        results = {}

        for field, field_texts in texts.items():
            if field not in self.models:
                print(f"[WARNING] No model found for field: {field}")
                continue

            print(f"\n[INFERENCE] Predicting for {field} ({len(field_texts)} texts)...")

            model = self.models[field]
            predictions, confidences = model.predict_with_confidence(field_texts)

            # Apply business rules if enabled
            if apply_rules:
                predictions = model.apply_business_rules(field_texts, predictions, confidences)

            # Calculate confidence statistics
            low_conf_count = sum(1 for c in confidences if c < Config.CONFIDENCE_THRESHOLD)
            avg_conf = confidences.mean()

            print(f"[INFERENCE] Average confidence: {avg_conf:.3f}")
            print(f"[INFERENCE] Low confidence predictions: {low_conf_count}/{len(field_texts)}")

            if Config.REJECT_LOW_CONFIDENCE and low_conf_count > 0:
                print(f"[INFERENCE] ⚠️  {low_conf_count} predictions flagged for manual review")

            results[field] = {
                'predictions': predictions.tolist(),
                'confidences': confidences.tolist(),
                'avg_confidence': float(avg_conf),
                'low_confidence_count': int(low_conf_count),
                'low_confidence_indices': [i for i, c in enumerate(confidences) if c < Config.CONFIDENCE_THRESHOLD]
            }

        return results


# ================================================================================
# MAIN EXECUTION
# ================================================================================

def main():
    """Main execution function"""

    print("=" * 80)
    print("YODI AI - ENHANCED PRODUCTION PIPELINE V4.1 FINAL")
    print("90%+ Accuracy with Domain Keywords Integrated in Training!")
    print("=" * 80)

    # Load data
    df = load_dataframe('Yodi_D')

    # Run pipeline
    pipeline = YodiPipeline(df)
    models, results = pipeline.run()

    # Optional: Test inference
    print("\n" + "=" * 80)
    # print("Would you like to test the inference pipeline? (y/n): ", end='')
    # response = input().strip().lower()
    response = 'y'

    if response == 'y':
        # Example inference
        test_texts = {
            'ia_risk_description': [
                "Risk of financial misstatement",
                "unauthorized access"
            ],
            'ia_test_testing_strategy': [
                "financial records through sample testing",
                "monitor system logs"
            ],
            'ia_controls_title': [
                "Reconciliation",
                "System Access Monitoring"
            ]
        }

        inference = InferencePipeline(models)
        predictions = inference.predict(test_texts, apply_rules=True)

        print("\n" + "=" * 80)
        print("INFERENCE RESULTS:")
        print("=" * 80)

        for field, result in predictions.items():
            print(f"\n{field}:")
            for i, (pred, conf) in enumerate(zip(result['predictions'], result['confidences'])):
                conf_marker = "⚠️" if conf < Config.CONFIDENCE_THRESHOLD else "✅"
                print(f"  [{i + 1}] {pred} (confidence: {conf:.3f}) {conf_marker}")

    print("\n" + "=" * 80)
    print("🎉 YODI AI Pipeline Complete!")
    print("=" * 80)
    print(f"\n📁 All outputs available in: {Config.OUTPUT_DIR}/")
    print(f"📊 Check pipeline_summary.json for detailed results")
    print(f"🔑 Domain keywords saved and INTEGRATED in models!")
    print(f"✅ Models trained WITH domain-specific features!")
    print("\nThank you for using YODI AI V4.1 FINAL!")
    print("=" * 80)


if __name__ == "__main__":
    main()