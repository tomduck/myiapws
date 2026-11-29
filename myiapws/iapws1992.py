# iapws1992.py: Library for IAPWS 1992 saturation properties of water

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

"""IAPWS 1992 saturation properties of ordinary water substance.

Overview:

  This package implements the IAWPS 1992 formulas for thermodynamic
  properties on the coexistence curve of liquid water and vapor.  All
  functions have temperature (K) as the sole argument.

References:

  [1] Revised supplementary release on saturation properties of ordinary
      water substance.

      IAPWS, 1992.

      https://iapws.org/technical-guidance/release/Supp-sat
"""

# pylint: disable=invalid-name

import functools
from collections.abc import Callable
from typing import Any, overload

import numpy

from . import util
from .util import FloatArray, FloatArrayLike, FloatOrArray

# Decorator to validate input
def _validate(func: Callable[..., FloatOrArray]) -> Callable[..., Any]:
    """Decorator factory function to validate args.

    The decorated function's public signature is given by @overload stubs
    above it, which are what type checkers show to callers.
    """

    @functools.wraps(func)
    def decorate(T: float | FloatArrayLike) -> FloatOrArray:
        """Decorator to validates args."""
        scalar = util.isscalar(T)
        T = numpy.asarray(T, float)  # Allows sequences of temperatures
        if numpy.logical_or(T < 273.16, T > Tc).any():
            msg = '273.16 <= T <= 647.096 K for water vapor saturation line'
            raise ValueError(msg)
        ret = func(T)
        return util.asscalar(ret) if scalar else numpy.asarray(ret)
    decorate.__name__ = func.__name__

    return decorate


# PUBLIC API -----------------------------------------------------------------

# Critical point
Tc = 647.096   # K
pc = 22.064e6  # Pa
rhoc = 322.    # kg/m3

@overload
def psat(T: float) -> float: ...
@overload
def psat(T: FloatArrayLike) -> FloatArray: ...
@_validate
def psat(T: FloatOrArray) -> FloatOrArray:
    """Saturation vapor pressure (Pa)."""
    theta = T/Tc
    tau = 1.-theta
    return pc * numpy.exp(1./theta *
                          (_a[0]*tau+_a[1]*tau**1.5+_a[2]*tau**3+_a[3]*tau**3.5
                           +_a[4]*tau**4+_a[5]*tau**7.5))

@overload
def dpdT(T: float) -> float: ...
@overload
def dpdT(T: FloatArrayLike) -> FloatArray: ...
@_validate
def dpdT(T: FloatOrArray) -> FloatOrArray:
    """Saturation line slope (Pa/K)."""
    theta = T/Tc
    tau = 1.-theta
    return psat(T)*\
      (-Tc/T**2 * (_a[0]*tau+_a[1]*tau**1.5+_a[2]*tau**3+_a[3]*tau**3.5+\
                   _a[4]*tau**4+_a[5]*tau**7.5) - \
       1./T * (_a[0]+_a[1]*1.5*tau**0.5+_a[2]*3*tau**2+_a[3]*3.5*tau**2.5+\
               _a[4]*4*tau**3+_a[5]*7.5*tau**6.5))

@overload
def rhosat_liquid(T: float) -> float: ...
@overload
def rhosat_liquid(T: FloatArrayLike) -> FloatArray: ...
@_validate
def rhosat_liquid(T: FloatOrArray) -> FloatOrArray:
    """Density of the saturated liquid (kg/m3)."""
    theta = T/Tc
    tau = 1.-theta
    return rhoc*(1+_b[0]*tau**(1./3)+_b[1]*tau**(2./3)+_b[2]*tau**(5./3)+\
                 _b[3]*tau**(16./3)+_b[4]*tau**(43./3)+_b[5]*tau**(110./3))

@overload
def rhosat_vapor(T: float) -> float: ...
@overload
def rhosat_vapor(T: FloatArrayLike) -> FloatArray: ...
@_validate
def rhosat_vapor(T: FloatOrArray) -> FloatOrArray:
    """Density of the saturated vapor (kg/m3)."""
    theta = T/Tc
    tau = 1.-theta
    return rhoc*numpy.exp(_c[0]*tau**(2./6)+_c[1]*tau**(4./6)+\
                          _c[2]*tau**(8./6)+_c[3]*tau**(18./6)+\
                          _c[4]*tau**(37./6)+_c[5]*tau**(71./6))

@overload
def hsat_liquid(T: float) -> float: ...
@overload
def hsat_liquid(T: FloatArrayLike) -> FloatArray: ...
@_validate
def hsat_liquid(T: FloatOrArray) -> FloatOrArray:
    """Enthalpy of the saturated liquid (J/kg)."""
    return _alpha(T) + T/rhosat_liquid(T)*dpdT(T)

@overload
def hsat_vapor(T: float) -> float: ...
@overload
def hsat_vapor(T: FloatArrayLike) -> FloatArray: ...
@_validate
def hsat_vapor(T: FloatOrArray) -> FloatOrArray:
    """Enthalpy of the saturated vapor (J/kg)."""
    return _alpha(T) + T/rhosat_vapor(T)*dpdT(T)

@overload
def ssat_liquid(T: float) -> float: ...
@overload
def ssat_liquid(T: FloatArrayLike) -> FloatArray: ...
@_validate
def ssat_liquid(T: FloatOrArray) -> FloatOrArray:
    """Entropy of the saturated liquid (J/kg/K)."""
    return _phi(T)+1/rhosat_liquid(T)*dpdT(T)

@overload
def ssat_vapor(T: float) -> float: ...
@overload
def ssat_vapor(T: FloatArrayLike) -> FloatArray: ...
@_validate
def ssat_vapor(T: FloatOrArray) -> FloatOrArray:
    """Entropy of the saturated vapor (J/kg/K)."""
    return _phi(T)+1/rhosat_vapor(T)*dpdT(T)


# PRIVATE --------------------------------------------------------------------

# Coefficients
_a = numpy.array([-7.85951783, 1.84408259, -11.7866497, 22.6807411,
                  -15.9618719, 1.80122502])
_b = numpy.array([1.99274064, 1.09965342, -0.510839303, -1.75493479,
                  -45.5170352, -6.74694450e5])
_c = numpy.array([-2.03150240, -2.68302940, -5.38626492, -17.2991605,
                  -44.7586581, -63.9201063])
_d = numpy.array([-5.65134998e-8, 2690.66631, 127.287297, -135.003439,
                  0.981825814])
_d_alpha = -1135.905627715
_d_phi = 2319.5246
_alpha0 = 1000.
_phi0 = _alpha0/Tc


# Functions

def _alpha(T: FloatOrArray) -> FloatOrArray:
    """Auxiliary quantity for the enthalpy."""
    theta = T/Tc
    return _alpha0*(_d_alpha + _d[0]*theta**-19+_d[1]*theta+_d[2]*theta**4.5+\
                    _d[3]*theta**5+_d[4]*theta**54.5)

def _phi(T: FloatOrArray) -> FloatOrArray:
    """Auxiliary quantity for the entropy."""
    theta = T/Tc
    return _phi0*(_d_phi+19./20*_d[0]*theta**-20+_d[1]*numpy.log(theta)+\
                  9./7*_d[2]*theta**3.5+5./4*_d[3]*theta**4+\
                  109./107*_d[4]*theta**53.5)
