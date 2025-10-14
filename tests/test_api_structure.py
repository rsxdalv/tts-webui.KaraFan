"""
Tests for API structure and signature validation.

These tests validate the package structure without requiring full dependencies.
"""

import ast
import os
import pytest


def get_project_root():
    """Get the project root directory"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_pyproject_toml_exists():
    """Test that pyproject.toml exists"""
    project_root = get_project_root()
    pyproject_path = os.path.join(project_root, 'pyproject.toml')
    assert os.path.exists(pyproject_path), "pyproject.toml should exist"


def test_pyproject_toml_structure():
    """Test that pyproject.toml has correct structure"""
    project_root = get_project_root()
    pyproject_path = os.path.join(project_root, 'pyproject.toml')
    
    with open(pyproject_path, 'r') as f:
        content = f.read()
    
    assert '[build-system]' in content, "pyproject.toml should have [build-system] section"
    assert '[project]' in content, "pyproject.toml should have [project] section"
    assert 'name = "karafan"' in content, "Package name should be 'karafan'"
    assert 'version = "5.4.0"' in content, "Version should be set"
    assert 'dependencies = [' in content, "Dependencies should be defined"


def test_api_file_exists():
    """Test that api.py exists"""
    project_root = get_project_root()
    api_path = os.path.join(project_root, 'api.py')
    assert os.path.exists(api_path), "api.py should exist"


def test_api_has_required_functions():
    """Test that api.py has all required functions"""
    project_root = get_project_root()
    api_path = os.path.join(project_root, 'api.py')
    
    with open(api_path, 'r') as f:
        content = f.read()
        tree = ast.parse(content)
    
    functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    
    required_functions = ['separate_audio', 'separate', 'extract_vocals', 'extract_music']
    for func in required_functions:
        assert func in functions, f"API should have {func}() function"


def test_separate_audio_signature():
    """Test that separate_audio has correct signature"""
    project_root = get_project_root()
    api_path = os.path.join(project_root, 'api.py')
    
    with open(api_path, 'r') as f:
        content = f.read()
    
    # Check function exists
    assert 'def separate_audio(' in content, "separate_audio function should be defined"
    
    # Check return type annotation
    assert '-> Dict[str, np.ndarray]:' in content, \
        "separate_audio should return Dict[str, np.ndarray]"
    
    # Check it returns the expected keys
    assert '"vocals"' in content and '"music"' in content, \
        "API should return 'vocals' and 'music' keys"


def test_package_init_exists():
    """Test that __init__.py exists at package root"""
    project_root = get_project_root()
    init_path = os.path.join(project_root, '__init__.py')
    assert os.path.exists(init_path), "__init__.py should exist at package root"


def test_package_init_exports():
    """Test that __init__.py has version info"""
    project_root = get_project_root()
    init_path = os.path.join(project_root, '__init__.py')
    
    with open(init_path, 'r') as f:
        content = f.read()
    
    # Just check that version is defined
    assert '__version__' in content, f"__init__.py should define __version__"


def test_app_init_exists():
    """Test that App/__init__.py exists"""
    project_root = get_project_root()
    app_init_path = os.path.join(project_root, 'App', '__init__.py')
    assert os.path.exists(app_init_path), "App/__init__.py should exist"


def test_install_guide_exists():
    """Test that INSTALL.md exists"""
    project_root = get_project_root()
    install_path = os.path.join(project_root, 'INSTALL.md')
    assert os.path.exists(install_path), "INSTALL.md should exist"


def test_example_usage_exists():
    """Test that example_usage.py exists"""
    project_root = get_project_root()
    example_path = os.path.join(project_root, 'example_usage.py')
    assert os.path.exists(example_path), "example_usage.py should exist"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
