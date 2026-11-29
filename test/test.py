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

"""Runs the unit tests for all myiapws modules.

Usage: ./test.py [-v]

Tests are discovered in the test_*.py modules beside this script.  Options
are passed through to unittest (e.g., -v for verbose output).
"""

import os
import sys
import unittest

if __name__ == '__main__':
    start = os.path.dirname(os.path.abspath(__file__))
    unittest.main(module=None,
                  argv=[sys.argv[0], 'discover', '-s', start,
                        '-p', 'test_*.py'] + sys.argv[1:])
