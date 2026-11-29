"""Build the three base-model research notebooks with their recorded source versions."""

from build_s2_research_notebooks import build as build_notebooks


def build():
    build_notebooks(['minilmv2-nli', 'megatron-bert-sv-nli', 'xlm-roberta-large'])


if __name__ == '__main__':
    build()
