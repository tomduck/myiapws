# util.py: Utility functions for myiapws

# Copyright (C) 2016 Thomas J. Duck
#
# Thomas J. Duck <tomduck@tomduck.ca>
# Department of Physics and Atmospheric Science, Dalhousie University
# PO Box 15000 | Halifax NS B3H 4R2 Canada
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as
# published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""Utility functions for myiapws."""

import functools
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy
from numpy.typing import ArrayLike, NDArray

# pylint: disable=invalid-name

# Type aliases.  Public functions work elementwise on floats or arrays.  Each
# is overloaded so that float input gives float output, and array input
# (a numpy array or a sequence of numbers) gives numpy array output.
FloatArray = NDArray[numpy.floating]
FloatOrArray = float | FloatArray
FloatArrayLike = Sequence[float] | NDArray[numpy.floating | numpy.integer]
FloatOrArrayLike = float | FloatArrayLike

# Type variable for decorators that preserve the decorated function's signature
F = TypeVar('F', bound=Callable[..., Any])

# Sum function that allows functions to operate on arrays
# pylint: disable=redefined-builtin
sum = functools.partial(numpy.sum, axis=-1, keepdims=True)

def isscalar(x: object) -> bool:
    """Determines if value is a scalar (a number, not an array or sequence).

    Arrays of any shape, including 0-d and one-element arrays, are not
    scalars, so that array input always gives array output.
    """
    return bool(numpy.isscalar(x))

def asscalar(x: ArrayLike) -> float:
    """Returns a one-element value as a Python float."""
    return float(numpy.asarray(x).item())

def arrayfunc(func: Callable[..., FloatOrArray]) -> Callable[..., Any]:
    """Decorator to adapt functions for array input.

    Each arg is converted to a float array with an extra trailing axis (for
    the terms of the IAPWS series), and that axis is removed from the result.
    The result is a float if every arg is a scalar, and otherwise an array
    with the broadcast shape of the args.

    The decorated function's public signature is given by @overload stubs
    above it, which are what type checkers show to callers.
    """

    @functools.wraps(func)
    def wrapper(*args: FloatOrArrayLike) -> FloatOrArray:
        """Wrapper for multi-variable input, single variable output."""
        xs = [numpy.expand_dims(numpy.asarray(x, float), -1) for x in args]
        ret = numpy.squeeze(func(*xs), -1)
        return asscalar(ret) if all(isscalar(x) for x in args) else ret
    wrapper.__name__ = func.__name__

    return wrapper

def asarrays(func: Callable[..., FloatOrArray]) -> Callable[..., Any]:
    """Decorator to convert sequence args to numpy float arrays.

    The result is a float if every arg is a scalar, and otherwise an array.
    As for arrayfunc(), the decorated function's public signature is given by
    @overload stubs above it.
    """

    @functools.wraps(func)
    def wrapper(*args: FloatOrArrayLike) -> FloatOrArray:
        """Wrapper that passes scalars through and converts other args."""
        ret = func(*[x if isscalar(x) else numpy.asarray(x, float)
                     for x in args])
        return asscalar(ret) if all(isscalar(x) for x in args) else \
          numpy.asarray(ret)

    return wrapper
