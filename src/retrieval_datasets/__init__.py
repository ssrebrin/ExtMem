"""Loaders for datasets supported by the retrieval benchmark."""
from . import criminal_code, membench


DATASET_LOADERS = {
    "criminal_code": criminal_code.load,
    "membench": membench.load,
}
