#! /usr/bin/env python3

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

"""Unit tests for myiapws.iapws2011 module."""

# All test values are from Table 1 in [1].

# References:
#
#   [1] Revised release on the pressure along the melting and sublimation
#       curves of ordinary water substance.
#
#       IAPWS, 2011.
#
#       https://iapws.org/technical-guidance/release/MeltSub

# pylint: disable=invalid-name
# pylint: disable=wildcard-import, unused-wildcard-import

import unittest

from myiapws.iapws2011 import *

# pylint classifies this local module as third party when run from the
# repository root, and as first party when run from test/
from testcase import TestCase  # pylint: disable=wrong-import-order


class Test_public(TestCase):
    """Tests public API."""

    def test_all(self):
        """Test all of the functions."""
        self.assert_close(pmelt_ice_Ih(260), 138.268e6, rtol=1.e-6)
        self.assert_close(pmelt_ice_III(254), 268.685e6, rtol=1.e-5)
        self.assert_close(pmelt_ice_V(265), 479.640e6, rtol=1.e-6)
        self.assert_close(pmelt_ice_VI(320), 1356.76e6, rtol=1.e-5)
        self.assert_close(pmelt_ice_VII(550), 6308.71e6, rtol=1.e-6)
        self.assert_close(psubl_ice_Ih(230), 8.94735, rtol=1.e-6)


    def test_return_types(self):
        """Tests that scalar input gives a float, and array input an array."""
        for func, T in [(pmelt_ice_Ih, 260.), (pmelt_ice_III, 254.),
                        (pmelt_ice_V, 265.), (pmelt_ice_VI, 320.),
                        (pmelt_ice_VII, 550.), (psubl_ice_Ih, 230.)]:
            with self.subTest(func=func.__name__):
                self.assert_return_types(func, T)

if __name__ == '__main__':
    unittest.main()
