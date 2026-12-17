import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from .config import MODELS_DIR

ORDER = ["no_retrieval", "single_step", "multi_step"]   # cheapest -> most expensive
ROUTER_PATH = MODELS_DIR / "router.pkl"


def make_router():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(max_iter=1000))


def load_router():
    return pickle.load(open(ROUTER_PATH, "rb"))
