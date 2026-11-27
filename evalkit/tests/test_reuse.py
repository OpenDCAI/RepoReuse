from textwrap import dedent

import pytest

from evalkit.reuse import module_name, resolve_uses


def use(source, symbol="pkg.helpers.f"):
    return resolve_uses(dedent(source), [symbol])[symbol]


@pytest.mark.parametrize("source", [
    "from pkg.helpers import f",
    "from pkg.helpers import f as helper",
    "import pkg.helpers as helpers",
    "f = 42",
    "obj.f = 42",
    "# f()\ntext = 'f()'",
    "from pkg.helpers import f\ndef solve(value: f) -> f:\n    return value",
    "from pkg.helpers import f\nvalue: f = None",
    "from pkg.helpers import f\ndef f():\n    return 1\nf()",
    "from pkg.helpers import f\ndef solve(f):\n    return f()",
    "from pkg.helpers import f\ndef solve():\n    f = 1\n    return f",
    "from pkg.helpers import f\ncallback = lambda f: f()",
    "from pkg.helpers import f\nvalues = [f() for f in callbacks]",
])
def test_obvious_non_reuse_is_excluded(source):
    assert use(source) is False


@pytest.mark.parametrize("source", [
    "from pkg.helpers import f\nf()",
    "from pkg.helpers import f as helper\nhelper()",
    "from pkg.helpers import f as helper\ncallbacks = [helper]",
    "import pkg.helpers as helpers\nhelpers.f()",
    "import pkg.helpers\npkg.helpers.f()",
    "from .helpers import f\nf()",
    "from pkg import *\nf()",
    "from another_module import f\nf()",
    "def solve():\n    from pkg.helpers import f as helper\n    return helper()",
    "def solve():\n    return helper()\nfrom pkg.helpers import f as helper",
    "from pkg.helpers import f\nvalues = [f() for f in callbacks]\nf()",
    "from pkg.helpers import f\ncallback = lambda f: f()\nf()",
])
def test_value_references_match_by_original_name(source):
    assert use(source) is True


def test_method_receiver_type_is_not_required():
    assert use("def solve(obj):\n    return obj.work()", "pkg.Foo.work") is True


def test_annotated_method_receiver_is_counted():
    assert use("""
        from seaborn._core.plot import Plot
        def configure_view(plot: Plot):
            return plot._clone()
    """, "Plot._clone") is True


def test_package_export_does_not_require_source_resolution():
    assert use("""
        from astropy.units import Quantity
        def convert(values, unit, target):
            q = Quantity(values, unit)
            return q.to_value(target)
    """, "Quantity.to_value") is True


def test_same_named_methods_are_deliberately_not_disambiguated():
    assert resolve_uses("obj.work()", ["Foo.work", "Bar.work"]) == {
        "Foo.work": True, "Bar.work": True,
    }


def test_function_alias_does_not_leak_out_of_its_scope():
    assert use("""
        def first():
            from pkg.helpers import f as helper
        def second():
            return helper()
    """) is False


def test_parameter_binding_can_be_replaced_by_local_import():
    assert use("""
        def solve(helper):
            from pkg.helpers import f as helper
            return helper()
    """) is True


def test_methods_do_not_resolve_bare_names_in_class_scope():
    assert use("""
        from pkg.helpers import f
        class Example:
            f = 42
            def solve(self):
                return f()
    """) is True


def test_empty_symbols_and_syntax_error():
    assert resolve_uses("f()", []) == {}
    assert resolve_uses("def broken(:", ["f", "Foo.work"]) == {"f": None, "Foo.work": None}


def test_module_names_for_attribution():
    assert module_name("src/pkg/helpers.py", "src") == "pkg.helpers"
    assert module_name("pkg/__init__.py") == "pkg"
