import numpy as np
from ctypes import c_size_t
from scipy.spatial import KDTree
from . import _array_ptr, _lib
from .hologram_generator import HologramGenerator



# Class to initialise and hold a KDTree lookup table for Haskell hologram
# generation. We can then easily retrieve the Haskell coefficients for a target
# z, or generate the associated macropixel representation.
class HaskellGenerator(HologramGenerator):
    """
    Haskell hologram generator for the given order `n`. On creation, an instance
    of this class is initialised with a k-d tree that provides efficient lookup
    of the nearest available complex number a macropixel can represent, given
    some requested one. Each complex value in the tree is associated with
    coefficients that represent how many pixels to make active in each column of
    a macropixel. In this way, macropixels are filled in with patterns that
    generate the requested complex values as closely as possible.
    """

    # Normalisation divisors for Haskell constellations of allowed orders
    _scale_radii = {3: 2.8, 4: 4.5, 5: 7.9, 6: 10.7, 7: 15.5}

    def __init__(self, n: int):
        """
        Create a HaskellGenerator for the specified macropixel size.

        Args:
            n: Macropixel size
        """

        if n not in self._scale_radii.keys():
            allowed = ", ".join(map(str, self._scale_radii.keys()))

            raise ValueError("Allowed Haskell orders are "+allowed)

        n_points = (n+1)**n
        units = (n+1)**np.arange(n)
        basis = np.exp(2j*np.pi*np.arange(n)/n)
        idcs = np.arange(n_points)
        
        self._coeffs = ((np.tile(idcs[:, None], n)//units)%(n+1)).astype("u1")

        zs = (self._coeffs*basis).sum(axis = 1)
        zs /= self._scale_radii[n]

        self._tree = KDTree(zs.astype("c16").view(("f8", 2)))

        self.n = n
        """The order/size of macropixels"""

    @property
    def center_frequency(self):
        return np.array([-1/self.n, 0])

    @property
    def zs(self):
        return self._tree.data.view("c16").ravel()

    def get_nearest(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self._tree.query(zs.view(("f8", 2)))

        return self.zs[idcs].reshape(zs.shape)

    # Get the macropixel column coefficients for the given complex values.
    #
    #     zs : ND array of any shape (...)
    #
    # Returns an array of integer coefficients of shape (..., n) where n is the
    # size of the macropixels for this generator.
    def _get_coeffs(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self._tree.query(zs.view(("f8", 2)))

        return self._coeffs[idcs].reshape(*zs.shape, -1)

    def _get_macropixel(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")

        coeffs = self._get_coeffs(zs)
        row_idcs = np.tile(np.arange(self.n, dtype = "u1")[:, None], self.n)

        if coeffs.ndim == 2:
            return (row_idcs < coeffs[:, None, :]).astype("u1")
        else:
            return (row_idcs < coeffs).astype("u1")

    def gen_from_template(self, template, zs):
        if template.ndim != 2: raise ValueError("template must be 2D")

        zs_shape_original = zs.shape

        zs = zs.reshape(-1, zs_shape_original[-1])
        template = np.ascontiguousarray(template, dtype = "u2")
        coeffs = np.ascontiguousarray(self._get_coeffs(zs), dtype = "u1")
        out = np.zeros((zs.shape[0], *template.shape), dtype = "u1")

        for coeffs_sub, out_sub in zip(coeffs, out):
            _lib.template_coeffs(
                c_size_t(self.n),
                c_size_t(template.shape[1]), c_size_t(template.shape[0]),
                _array_ptr(coeffs_sub), _array_ptr(template),
                _array_ptr(out_sub)
            )

        return out.reshape(*zs_shape_original[:-1], *template.shape)

    def hadamard_template(self, template, shifts):
        template = np.ascontiguousarray(template, dtype = "u2")
        shifts = np.ascontiguousarray(shifts, dtype = "i1")
        n_zs = template.max()+1
        out = np.empty((n_zs*len(shifts), *template.shape), dtype = "u1")

        _lib.template_hadamard(
            c_size_t(self.n),
            c_size_t(template.shape[1]), c_size_t(template.shape[0]),
            c_size_t(len(shifts)),
            _array_ptr(shifts), _array_ptr(template), _array_ptr(out)
        )

        return out
