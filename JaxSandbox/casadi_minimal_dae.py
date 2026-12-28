"""A two-state semi-explicit DAE through a casadi.Callback, the way
PharmaPy's CasadiBackend builds one, against the same DAE given to CasADi
symbolically. No PharmaPy involved.

    x' = -x + z        0 = z - 2x      x(0) = 1, z guessed WRONG at 5

The algebraic equation forces z = 2x, so x' = x and z should climb with it.
If zf stays at the guess, the freeze is in the Callback path itself.
"""
import numpy as np
import casadi as ca

GRID = [0.5, 1.0, 1.5, 2.0]
X0, Z0_GUESS = 1.0, 5.0
OPTS = {"abstol": 1e-10, "reltol": 1e-10, "linear_solver": "csparse"}


def rhs(t, x, z):
    return np.array([-x + z]), np.array([z - 2.0 * x])


class Jacobian(ca.Callback):
    def __init__(self, name):
        ca.Callback.__init__(self)
        self.construct(name, {})

    def get_n_in(self):
        return 5          # t, x, z, nominal ode, nominal alg

    def get_n_out(self):
        return 6          # d(ode)/d(t,x,z) then d(alg)/d(t,x,z)

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense((1, 1, 1, 1, 1)[i], 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(1, 1)

    def eval(self, arg):
        # d(ode)/dt, d(ode)/dx, d(ode)/dz, d(alg)/dt, d(alg)/dx, d(alg)/dz
        return [ca.DM(0.0), ca.DM(-1.0), ca.DM(1.0),
                ca.DM(0.0), ca.DM(-2.0), ca.DM(1.0)]


class DAE(ca.Callback):
    def __init__(self, name):
        ca.Callback.__init__(self)
        self._jac = Jacobian(name + "_jac")
        self.construct(name, {})

    def get_n_in(self):
        return 3

    def get_n_out(self):
        return 2

    def get_name_in(self, i):
        return ("t", "x", "z")[i]

    def get_name_out(self, i):
        return ("ode", "alg")[i]

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(1, 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(1, 1)

    def eval(self, arg):
        ode, alg = rhs(float(arg[0]), float(arg[1]), float(arg[2]))
        return [ca.DM(ode), ca.DM(alg)]

    def has_jacobian(self):
        return True

    def get_jacobian(self, name, inames, onames, opts):
        return self._jac


def report(label, zf, xf):
    zf, xf = np.asarray(zf.full()).ravel(), np.asarray(xf.full()).ravel()
    print(f"  {label}")
    print("    xf " + np.array2string(xf, precision=6))
    print("    zf " + np.array2string(zf, precision=6))
    print("    zf - 2*xf (should be ~0) "
          + np.array2string(zf - 2.0 * xf, precision=3))


print(f"x(0) = {X0}, z guessed at {Z0_GUESS} (consistent value is {2 * X0})")

t = ca.MX.sym("t")
x = ca.MX.sym("x", 1)
z = ca.MX.sym("z", 1)

print("\nsymbolic, the way CasADi likes it:")
sym = ca.integrator("sym", "idas",
                    {"t": t, "x": x, "z": z,
                     "ode": -x + z, "alg": z - 2.0 * x},
                    0.0, GRID, OPTS)
out = sym(x0=X0, z0=Z0_GUESS)
report("symbolic", out["zf"], out["xf"])

print("\nthrough a casadi.Callback, as CasadiBackend builds it:")
cb = DAE("cb")
ode_e, alg_e = cb(t, x, z)
viacb = ca.integrator("viacb", "idas",
                      {"t": t, "x": x, "z": z, "ode": ode_e, "alg": alg_e},
                      0.0, GRID, OPTS)
out = viacb(x0=X0, z0=Z0_GUESS)
report("callback", out["zf"], out["xf"])

print("\nexact solution: x = e^t, z = 2 e^t")
exact = np.exp(np.array(GRID))
print("    x  " + np.array2string(exact, precision=6))
print("    z  " + np.array2string(2 * exact, precision=6))
