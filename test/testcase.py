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

import numpy.testing


class TestCase(unittest.TestCase):
    """Test case with a closeness assertion for scalars and arrays."""

    def assert_close(self, actual, desired, rtol=1.e-8, atol=0.):
        """Asserts scalars or arrays actual and desired are close, i.e.,
        |actual - desired| <= atol + rtol*|desired| elementwise."""
        numpy.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)
