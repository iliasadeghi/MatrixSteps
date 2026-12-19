import pytest
import sympy as sp

from matrixsteps.parsing import parse_entry, parse_matrix
from matrixsteps.steps import SolverError


@pytest.mark.parametrize("text, expected", [
    ("3", sp.Integer(3)),
    ("-3", sp.Integer(-3)),
    (" 7 ", sp.Integer(7)),
    ("1/2", sp.Rational(1, 2)),
    ("-7/3", sp.Rational(-7, 3)),
    ("6/4", sp.Rational(3, 2)),
    ("0.25", sp.Rational(1, 4)),
    (".5", sp.Rational(1, 2)),
    ("-0.1", sp.Rational(-1, 10)),
    ("1.5/0.5", sp.Integer(3)),
    (2, sp.Integer(2)),
    (0.5, sp.Rational(1, 2)),
])
def test_valid_entries_are_exact(text, expected):
    value = parse_entry(text)
    assert value == expected
    assert isinstance(value, sp.Rational)  # never a Float


@pytest.mark.parametrize("text, fragment", [
    ("", "empty"),
    ("   ", "empty"),
    ("abc", "not a number"),
    ("1/0", "divides by zero"),
    ("2x", "not a number"),
    ("1//2", "not a number"),
    ("--1", "not a number"),
    (True, "not a number"),
])
def test_invalid_entries(text, fragment):
    with pytest.raises(SolverError, match=fragment):
        parse_entry(text)


def test_error_names_the_cell():
    with pytest.raises(SolverError, match=r"Row 2, column 3: '1/0' divides by zero"):
        parse_matrix([["1", "2", "3"], ["4", "5", "1/0"]])


def test_parse_matrix_shape_and_values():
    M = parse_matrix([["1", "1/2"], ["0.75", "-2"]])
    assert M == sp.Matrix([[1, sp.Rational(1, 2)], [sp.Rational(3, 4), -2]])


@pytest.mark.parametrize("rows, fragment", [
    ([], "at least one row"),
    ([[]], "at least one column"),
    ([["1", "2"], ["3"]], "same number"),
    ([["1"] * 6], "at most 5x5"),
    ([["1"]] * 6, "at most 5x5"),
    ("not a list", "at least one row"),
])
def test_bad_shapes(rows, fragment):
    with pytest.raises(SolverError, match=fragment):
        parse_matrix(rows)
