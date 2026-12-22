"""Sphinx configuration for esm-arpes-tools.

The theme, MyST extensions, and Markdown conventions match N2SN Docs
(https://github.com/NSLS2/n2sndocs) so pages can be moved there unchanged.
"""

from importlib.metadata import version as _version

project = "esm-arpes-tools"
copyright = "2021, Brookhaven National Laboratory"
author = "Brookhaven National Laboratory"
release = _version("esm-arpes-tools")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "autodoc2",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

myst_heading_anchors = 4
myst_enable_extensions = [
    "attrs_inline",
    "colon_fence",
    "strikethrough",
    "deflist",
    "fieldlist",
    "tasklist",
    "dollarmath",
    "linkify",
]
# Bare ```mermaid fences render in both Sphinx and editor Markdown previews
myst_fence_as_directive = ["mermaid"]

suppress_warnings = [
    "myst.strikethrough",  # only relevant if building non-html docs
]

autodoc2_packages = [
    {"path": "../src/esm_arpes_tools", "exclude_files": ["_version.py"]},
]
autodoc2_output_dir = "api"
autodoc2_render_plugin = "myst"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

html_theme = "shibuya"
html_title = "esm-arpes-tools"
html_theme_options = {
    "accent_color": "blue",
    "github_url": "https://github.com/NSLS2/esm-arpes-profile-collection",
}
