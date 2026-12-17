import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.abspath('../src'))

project = 'veldist'
copyright = '2025-2026, Peter Smith'
author = 'Peter Smith'

# Single source of truth is pyproject.toml: do not hardcode.
from importlib.metadata import version as _v

release = _v('veldist')
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'myst_parser',
    'sphinx_copybutton',
]

templates_path = ['_templates']

# Publish only the documented ReadTheDocs pages; exclude build outputs, data
# fixtures, and any internal notes or subdirectories under docs/.
_DOCS_DIR = Path(__file__).resolve().parent
_PUBLISHED_DOCS = {'index.md', 'theory.md', 'examples.md', 'validation.md', 'api.md'}
_NON_PUBLISHED_MD = sorted(
    p.name for p in _DOCS_DIR.glob('*.md') if p.name not in _PUBLISHED_DOCS
)
exclude_patterns = [
    '_build',
    'Thumbs.db',
    '.DS_Store',
    'data',
    'superpowers',
    'handover-*',
    *_NON_PUBLISHED_MD,
]

html_theme = 'sphinx_book_theme'

napoleon_preprocess_types = True
napoleon_type_aliases = {
    'n_bins': 'n_bins',
    'n_stars': 'n_stars',
}

html_theme_options = {
    'repository_url': 'https://github.com/pjs902/veldist',
    'use_repository_button': True,
}

# MyST Parser configuration
myst_enable_extensions = [
    'colon_fence',
    'dollarmath',
]
