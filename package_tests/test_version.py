from importlib.metadata import version

import esm_arpes_tools
from esm_arpes_tools._version import __version__


def test_package_imports():
    assert esm_arpes_tools.__name__ == "esm_arpes_tools"


def test_version_matches_installed_metadata():
    assert __version__ == version("esm-arpes-tools")
