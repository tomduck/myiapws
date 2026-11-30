#! /usr/bin/env python3

# Copyright (C) 2016-2017 Thomas J. Duck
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

"""Mollier diagram for water."""

# pylint: disable=invalid-name
# Each example is a standalone script, so shared setup code is repeated
# pylint: disable=duplicate-code

import argparse
from typing import cast

import numpy
from scipy.optimize import newton, brentq
from matplotlib import pyplot
from matplotlib.path import Path

from myiapws import iapws1992, iapws1995

TMIN = iapws1995.Tt
TMAX = 1000 + 273.15

SMIN = 0
SMAX = 10000

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument('-o', dest='path')
path = parser.parse_args().path


# Isobars and isotherms.  Note: I cannot get the solution to converge at the
# critical pressure, so we use 1.015*pc instead.
pc = iapws1995.pc
ps = numpy.array([1e3, 1e4, 1e5, 1e6, 1.015*pc, 100e6, 500e6, 2000e6])  # Pa
Ts = numpy.array([10, 50, 100, 200, 300, 500, 800]) + 273.15  # K

# Lists for the entropy and enthalpy arrays
ss1, ss2 = [], []
hs1, hs2 = [], []

# Define a function to invert psat = p(Tsat)
# pylint: disable=redefined-outer-name
def Tsat(p):
    """Returns the saturation temperature for pressure p."""
    if p > iapws1995.pc:
        msg = 'p < pc for water vapor saturation line'
        raise ValueError(msg)
    return cast(float, brentq(lambda T_: iapws1992.psat(T_)-p,
                              iapws1995.Tt, iapws1995.Tc))

# Determine the piecewise isobars.  Obtain the gas/vapor segments first,
# followed by the liquid segments.  We don't need to obtain data in the mixed
# phase region; the plateaus emerge when the segments are concatenated.

# Gas/vapor and supercritical fluid phases
for p in ps:

    # Get the bounding temperatures for this pressure
    Tmin = Tsat(p) if p < pc else TMIN
    Tmax = TMAX

    # Get the temperature series
    T = numpy.linspace(Tmin, Tmax, 300)

    # Solve for the densities along the isobar, using the previous
    # result as the next estimate
    rho = []
    rhoest = p/(iapws1995.R*Tmax)
    for T_ in T[::-1]:
        # pylint: disable=cell-var-from-loop, undefined-loop-variable
        rho.append(newton(lambda rho_: iapws1995.p(rho_, T_)-p, rhoest))
        rhoest = rho[-1]
    rho = numpy.array(rho)[::-1]

    # Get the entropies and enthalpies
    s = iapws1995.s(rho, T)
    h = iapws1995.h(rho, T)

    # Save the arrays
    ss1.append(s)
    hs1.append(h)

# Liquid phase
for i, p in enumerate(ps):

    if p >= iapws1995.pc:
        continue

    # Get the minimum and maximum temperature
    Tmin = TMIN
    Tmax = Tsat(p)

    # Get the temperature series
    T = numpy.linspace(Tmin, Tmax, 300)

    # Solve for the densities along the isobar, using the previous
    # result as the next estimate
    rho = []
    rhoest = iapws1992.rhosat_liquid(T[-1])
    for T_ in T[::-1]:
        # pylint: disable=cell-var-from-loop, undefined-loop-variable
        rho.append(newton(lambda rho_: iapws1995.p(rho_, T_)-p, rhoest))
        rhoest = rho[-1]
    rho = numpy.array(rho)[::-1]

    # Get the entropies and enthalpies
    s = iapws1995.s(rho, T)
    h = iapws1995.h(rho, T)

    # Concatenate the arrays
    ss1[i] = numpy.concatenate((s, ss1[i]))
    hs1[i] = numpy.concatenate((h, hs1[i]))

# Determine the piecewise isotherms.  Obtain the gas/vapor segments first,
# followed by the liquid segments.  We don't need to obtain data in the mixed
# phase region; the plateaus emerge when the segments are concatenated.

# Gas/vapor and supercritical fluid phases
for T in Ts:

    # Get for the densities along the isotherm.
    # pylint: disable=cell-var-from-loop, undefined-loop-variable
    rhomax = iapws1992.rhosat_vapor(T) if T < iapws1995.Tc else \
      newton(lambda rho_: iapws1995.s(rho_, T)-SMIN, iapws1995.rhoc)
    rhomin = newton(lambda rho_: iapws1995.s(rho_, T)-SMAX, 1/(iapws1995.R*T))
    rho = numpy.logspace(numpy.log10(rhomin), numpy.log10(rhomax), 500)

    # Get the entropies and enthalpies
    s = iapws1995.s(rho, T)
    h = iapws1995.h(rho, T)

    # Save the arrays
    ss2.append(s)
    hs2.append(h)

# Liquid phase
for i, T in enumerate(Ts):

    if T >= iapws1995.Tc:
        continue

    # Get the densities along the isotherm.
    # pylint: disable=cell-var-from-loop, undefined-loop-variable
    rhomin = iapws1992.rhosat_liquid(T)
    rhomax = newton(lambda rho_: iapws1995.s(rho_, T)-0, rhomin*1e3)
    rho = numpy.logspace(numpy.log10(rhomin), numpy.log10(rhomax), 500)

    # Get the entropies and enthalpies
    s = iapws1995.s(rho, T)
    h = iapws1995.h(rho, T)

    # Save the arrays
    ss2[i] = numpy.concatenate((ss2[i], s))
    hs2[i] = numpy.concatenate((hs2[i], h))

# Saturation curves: liquid-vapor
Tsat_curve = numpy.linspace(iapws1995.Tt, iapws1995.Tc, 100)
ssat_liquid = iapws1992.ssat_liquid(Tsat_curve)
ssat_vapor = iapws1992.ssat_vapor(Tsat_curve)
hsat_liquid = iapws1992.hsat_liquid(Tsat_curve)
hsat_vapor = iapws1992.hsat_vapor(Tsat_curve)


## Plotting ##

fig = pyplot.figure(figsize=(4, 2.8))
fig.set_layout_engine('tight')

# Isobars
for s, h in zip(ss1, hs1):
    pyplot.plot(s/1000, h/1e6, 'k-', linewidth=1)

# Isotherms
for s, h in zip(ss2, hs2):
    pyplot.plot(s/1000, h/1e6, 'k:', linewidth=1)

# Saturation curves
pyplot.plot(ssat_vapor/1000, hsat_vapor/1e6, 'k--', linewidth=1)
pyplot.plot(ssat_liquid/1000, hsat_liquid/1e6, 'k--', linewidth=1)

pyplot.xlim(SMIN/1000, SMAX/1000)
pyplot.ylim(1, 4)

pyplot.xlabel(r'Entropy (kJ/K/kg)')
pyplot.ylabel(r'Enthalpy (MJ/kg)')

# Isobar and isotherm labels: text, position (kJ/K/kg, MJ/kg) and rotation
# (degrees).  The subcritical isobars are labelled in the two-phase region.
# Most isotherms are labelled on their liquid (left) branches, where they are
# well separated; the 10 and 50 degC isotherms only appear at the right, where
# their plateaus are crowded, so they get arrows instead.

def box(x0: float, y0: float, width: float, height: float,
        mutation_size: float) -> Path:
    """Returns a label box padded horizontally but not vertically, so that
    it hides as little of any neighbouring line as possible."""
    pad = 0.2*mutation_size
    x1, y1 = x0 + width + pad, y0 + height
    x0 -= pad
    return Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
                closed=True)

bbox = {'boxstyle': box, 'ec': '1', 'fc': '1'}
labels = [
    # Isobars
    ('1 kPa', 6.5, 1.82, 31),
    ('10 kPa', 7.0, 2.22, 35),
    ('100 kPa', 6.4, 2.32, 39),
    ('1 MPa', 7.6, 3.36, 57),
    (r'$\mathregular{p_c}$', 6.6, 3.67, 64),
    ('100 MPa', 5.4, 3.08, 63),
    ('500 MPa', 4.45, 2.88, 64),
    ('2000 MPa', 3.45, 3.51, 62),
    # Isotherms
    (r'100 $\mathregular{^{\circ}C}$', 0.43, 2.2, 99),
    (r'200 $\mathregular{^{\circ}C}$', 1.09, 3.2, 97),
    (r'300 $\mathregular{^{\circ}C}$', 1.88, 3.2, 98),
    (r'500 $\mathregular{^{\circ}C}$', 3.37, 2.75, 105),
    (r'800 $\mathregular{^{\circ}C}$', 4.68, 3.58, 117),
]
for label, x, y, rotation in labels:
    pyplot.text(x, y, label, size=8, color='k', ha='center', va='center',
                bbox=bbox, rotation=rotation)
ax = pyplot.gca()
ax.annotate(r'10 $\mathregular{^{\circ}C}$', xy=(9.6, 2.52), xytext=(8.9, 1.8),
            arrowprops={'facecolor': 'black', 'shrink': 0.0, 'width': 0.1,
                        'headwidth': 2, 'headlength': 2}, size=8)
ax.annotate(r'50 $\mathregular{^{\circ}C}$', xy=(8.6, 2.59), xytext=(7.5, 1.8),
            arrowprops={'facecolor': 'black', 'shrink': 0.0, 'width': 0.1,
                        'headwidth': 2, 'headlength': 2}, size=8)


if path:
    pyplot.savefig(path)
else:
    pyplot.show()
