from ctypes import CDLL, c_void_p
from os import path
import numpy as np



# Library which performs performance bottlenecks, like moving large amounts
# of data around in very specific ways that are hard to optimise with numpy.
_lib_dir = path.join(path.dirname(__file__), "rustbits", "target", "release")
_lib_names = ["librustbits.so", "rustbits.dll"]

try:
    _lib_paths = [ path.join(_lib_dir, name) for name in _lib_names ]
    _lib_path = next(filter(path.exists, _lib_paths))
    _lib = CDLL(_lib_path)
except StopIteration:
    raise RuntimeError("rustbits shared library not found")


# Internal utility that returns a ctypes void pointer to the data of an ndarray
def _array_ptr(array):
    return c_void_p(array.__array_interface__["data"][0])

def make_template_grid(img_shape, n):
    """
    Create a simple template with the given number of sections by dividing the
    image space into a rectangular grid. The division is done so that each
    section is as square as possible, and n should be very factorisable to make
    this easy.

    Args:
        img_shape: Shape of the 2D image space as (height, width)
        n: Number of sections to create
    
    Returns:
        A 2D array of shape (height, width) where each pixel holds its section
        number as a uint16.
    """

    factors = [ f for f in range(1, int(np.sqrt(n))+1) if n%f == 0 ]
    factors += [ n//f for f in factors ]
    ratios = np.array(factors)**2/n
    idx = np.argmin(np.abs(ratios-img_shape[1]/img_shape[0]))
    nx = factors[idx]
    ny = n//nx

    xx, yy = np.meshgrid(*map(np.arange, img_shape[::-1]))
    template = (nx*xx)//img_shape[1]+((ny*yy)//img_shape[0])*nx
    template = template.astype("u2")

    return template



from .superpixel import SuperpixelGenerator
from .haskell import HaskellGenerator



__docformat__ = "google"
__all__ = ["make_template_grid", "SuperpixelGenerator", "HaskellGenerator"]
