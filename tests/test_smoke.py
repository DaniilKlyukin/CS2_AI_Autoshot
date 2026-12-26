"""Smoke: импорт модулей + регрессия на отсутствующий импорт is_crosshair_on_enemy."""
import importlib
import pkgutil
from pathlib import Path

import pytest


SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
DOMAIN_ROOT = SRC_ROOT / "domain"


def _iter_domain_modules():
    for mod in pkgutil.walk_packages([str(DOMAIN_ROOT)], prefix="src.domain."):
        yield mod.name


@pytest.mark.parametrize("module_name", sorted(_iter_domain_modules()))
def test_domain_modules_import(module_name):
    """Все модули src.domain должны импортироваться без внешних зависимостей."""
    importlib.import_module(module_name)


def test_application_autoshot_service_imports():
    importlib.import_module("src.application.autoshot_service")


def test_autoshot_service_imports_is_crosshair_on_enemy():
    """РЕГРЕССИЯ: is_crosshair_on_enemy должен быть импортирован в autoshot_service.

    Без него _loop падает с NameError на первом же кадре с активным триггером
    и детекциями — то есть ровно в рабочем режиме.
    """
    try:
        from src.application.autoshot_service import is_crosshair_on_enemy  # noqa: F401
    except ImportError as exc:
        pytest.fail(
            "is_crosshair_on_enemy не импортирован в autoshot_service — "
            f"это приведёт к NameError в _loop: {exc}"
        )