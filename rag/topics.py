"""Shared topic aliases for graph labels and semantic queries."""
import re

from kg.store import normalize


_ALIASES = {
    "ml": "machine learning",
    "nlp": "natural language processing",
    "rl": "reinforcement learning",
    "gnn": "graph neural networks",
    "gnns": "graph neural networks",
    "nn": "neural networks",
    "nns": "neural networks",
}


def expand_topics(text):
    return re.sub(r"\b(?:ML|NLP|RL|GNNs?|NNs?)\b",
                  lambda match: _ALIASES[match.group().casefold()], text, flags=re.I)


def canonical_topic(text):
    return normalize(expand_topics(text))
