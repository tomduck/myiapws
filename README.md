
myiapws
=======

Myiapws is a python library for the calculation of thermophysical properties of water.  It is an implementation of certain formulations from the [International Association for the Properties of Water and Steam](https://iapws.org/) (IAPWS).

The primary use of the library is as an educational tool.  The publications describing the formulations map directly to the code.  The interfaces are simple, fully pythonic and [numpy](https://numpy.org/)-capable.  Functions are type-annotated: scalar input gives a float, and array input gives a numpy array.

Developers interested in an advanced thermodynamics package covering over 100 fluids should check out [CoolProp](https://coolprop.org/).


Installation
------------

Myiapws requires Python 3.10 or later.  Install with

~~~
$ pip3 install git+https://github.com/tomduck/myiapws.git
~~~

Alternatively, download the source and run `pip3 install .` from the project root.

The example scripts in `examples/` additionally require `matplotlib` (3.6 or later) and `scipy`.
Pull them in with the `examples` extra, e.g. `pip3 install ".[examples]"` from the project root.

For development, make an editable install from the project root with

~~~
$ python3 -m pip install -e . --user --config-settings editable_mode=compat
~~~

The `compat` editable mode installs a plain path entry pointing at the source tree, which static
analysis tools such as pyright and pylint can follow.

The library should be tested by executing

~~~
$ cd test
$ ./test.py
~~~

The unit tests are based on "computer program verification" values provided by IAPWS.


Modules
-------

The available modules are as follows:

  * `myiapws.iapws1992`: Thermodynamic properties on the coexistence curve of liquid water and vapor.  ([REF](https://iapws.org/technical-guidance/release/Supp-sat))

  * `myiapws.iapws1995`: Thermodynamic properties of ordinary water substance (liquid and gas).  The fundamental equation is in Helmholtz representation, and so all properties are functions of temperature and density. ([REF](https://iapws.org/technical-guidance/release/IAPWS-95))

  * `myiapws.iapws2006`: Thermodynamic properties of ice Ih.  The fundamental equation is in Gibbs representation, and so all properties are functions of temperature and pressure. ([REF](https://iapws.org/technical-guidance/release/Ice-2009))

  * `myiapws.iapws2011`: Melting and sublimation pressures of liquid water and ice as a function of temperature. ([REF](https://iapws.org/technical-guidance/release/MeltSub))

The modules are internally documented.  Execute `help(<module-name>)` at the python prompt to get full descriptions of each API.


Examples
--------

It is frequently not trivial to draw thermodynamic diagrams given the fundamental equations and their derivatives alone.  The 1995 formulation, for example, provides thermodynamic functions dependent upon density and temperature.  If one wants to, say, plot heat capacity against pressure and temperature instead then some numerical work needs to be done.

Code for the following plots may be found in the `examples/` directory:

![Heat capacity of liquid water at normal pressure.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/cp.svg)

![Isobaric thermal expansion coefficient of liquid water at normal pressure.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/alpha.svg)

![Specific volume of liquid water and ice at normal pressure.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/v.svg)

![Enthalpies for saturated states.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/hsat.svg)

![Enthalpies of transformation.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/l.svg)

![Pressure-volume isotherms.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/pv.svg)

![Temperature-entropy isobars.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/Ts.svg)

![Mollier diagram.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/mollier.svg)

![Coexistence curves.](https://raw.githubusercontent.com/tomduck/myiapws/refs/heads/main/images/coexistence-curves.svg)
