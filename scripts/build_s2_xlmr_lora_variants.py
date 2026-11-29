"""Build the EMA and LLRD research notebooks with their recorded source versions."""

from build_s2_research_notebooks import build as build_notebooks


def build():
    build_notebooks(['xlm-roberta-large-ema', 'xlm-roberta-large-llrd'])


if __name__ == '__main__':
    build()
