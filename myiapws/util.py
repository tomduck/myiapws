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
from collections.abc import Callable
from typing import Any, TypeVar, cast

import numpy
from numpy.typing import ArrayLike, NDArray

# pylint: disable=invalid-name

# Type aliases: public functions work elementwise on floats or numpy arrays
FloatArray = NDArray[numpy.floating]
FloatOrArray = float | FloatArray

# Type variable for decorators that preserve the decorated function's signature
F = TypeVar('F', bound=Callable[..., Any])

# Sum function that allows functions to operate on arrays
# pylint: disable=redefined-builtin
sum = functools.partial(numpy.sum, axis=-1, keepdims=True)

def isscalar(x: ArrayLike) -> bool:
    """Determines if value is a scalar."""
    return numpy.isscalar(x) or numpy.asarray(x).shape in [(), (1,)]

def asscalar(x: ArrayLike) -> float:
    """Returns value as a scalar."""
    return numpy.asarray(x).item()

def arrayfunc(func: F) -> F:
    """Decorator to adapt functions for array input."""

    @functools.wraps(func)
    def wrapper(*args: FloatOrArray) -> FloatOrArray:
        """Wrapper for multi-variable input, single variable output."""
        xs = [x if numpy.isscalar(x) else numpy.expand_dims(x, -1) \
              for x in args]
        ret = func(*xs)
        return asscalar(ret) if numpy.isscalar(ret) else ret.squeeze()
    wrapper.__name__ = func.__name__

    return cast(F, wrapper)
