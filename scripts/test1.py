import transformers
try:
    from transformers.generation import BeamSearchScorer
except ImportError:
    from transformers.generation.beam_search import BeamSearchScorer
transformers.BeamSearchScorer = BeamSearchScorer