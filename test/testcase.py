# Copyright (C) 2014, 2016 Thomas J. Duck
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

"""Base test case shared by the myiapws unit tests."""

import unittest

import numpy
import numpy.testing


class TestCase(unittest.TestCase):
    """Test case with a closeness assertion for scalars and arrays."""

    def assert_close(self, actual, desired, rtol=1.e-8, atol=0.):
        """Asserts scalars or arrays actual and desired are close, i.e.,
        |actual - desired| <= atol + rtol*|desired| elementwise."""
        numpy.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)

    def assert_return_types(self, func, *args):
        """Asserts func returns a float when every arg is a scalar, and
        otherwise an array with the broadcast shape of the args.  The args
        are scalars at which func is valid; every result must equal the
        scalar one.  A func returning a tuple (e.g., rhosat) is checked
        element by element."""

        desired = func(*args)

        def check(ret, shape):
            rets = ret if isinstance(ret, tuple) else (ret,)
            desireds = desired if isinstance(desired, tuple) else (desired,)
            for r, d in zip(rets, desireds):
                if shape is None:
                    self.assertIs(type(r), float)
                else:
                    self.assertIsInstance(r, numpy.ndarray)
                    self.assertEqual(r.shape, shape)
                self.assert_close(r, d)

        check(desired, None)
        check(func(*[numpy.float64(x) for x in args]), None)
        check(func(*[[x] for x in args]), (1,))
        for shape in [(), (1,), (3,), (2, 3)]:
            check(func(*[numpy.full(shape, x) for x in args]), shape)
        if len(args) > 1:  # Broadcast a scalar with an array
            check(func(args[0], *[numpy.full((2, 3), x) for x in args[1:]]),
                  (2, 3))
