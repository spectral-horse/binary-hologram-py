import numpy as np
import matplotlib.pyplot as plt
import bholo
import time



# Show a 2D complex array as an HSV image, where the amplitude becomes the
# brightness and the phase becomes the color.
def imshow_complex(z):
    hue = (np.angle(z)/(2*np.pi))%1
    sat = np.ones_like(hue)
    value = np.abs(z)
    value /= value.max()
    rgb = plt.cm.colors.hsv_to_rgb(np.dstack([hue, sat, value]))

    plt.imshow(rgb)

# Create a phase vortex field with amplitude concentrated into a ring shape
def phase_vortex(width, height):
    xs = np.linspace(-1, 1, width)
    ys = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(xs, ys)
    amplitude = 0.5-0.5*np.cos(2*np.pi*np.minimum(np.hypot(xx, yy), 1))
    phase = np.atan2(yy, xx)
    
    return amplitude*np.exp(1j*phase)

# Show the edges of template cells by making an image with ones where
# differences are found between adjacent template pixels.
def show_template(template):
    dx = np.diff(template, axis = 0, append = 0)
    dy = np.diff(template, axis = 1, append = 0)

    plt.imshow((dx != 0) | (dy != 0), cmap = "Blues")

# Filter a hologram by removing all frequency content outside of a disc centered
# on the given frequency. The radius of the disc is also given, and is expressed
# as a fraction of the distance from the center frequency to the origin.
def filter_hologram(img, fx, fy, r):
    ft = np.fft.fft2(img)
    freqs_y, freqs_x = map(np.fft.fftfreq, img.shape)
    freqs_xx, freqs_yy = np.meshgrid(freqs_x, freqs_y)
    mask = np.hypot(freqs_xx-fx, freqs_yy-fy) < r*np.hypot(fx, fy)
    field = np.fft.ifft2(ft*mask)

    xx, yy = np.meshgrid(*map(np.arange, img.shape[::-1]))
    ramp_correction = np.exp(-2j*np.pi*(fx*xx+fy*yy))

    return field*ramp_correction


width = 300  # Width of the output hologram
height = 300 # Height of the output hologram
order = 4    # Size of hologram unit cells

field = phase_vortex(width//order, height//order)
template = bholo.make_template_grid((height, width), field.size)

t0 = time.time()
superpix = bholo.SuperpixelGenerator(order)
t1 = time.time()
holo = superpix.gen_from_template(template, field.ravel())
t2 = time.time()

holo_field = filter_hologram(holo, *superpix.center_frequency, 1/10)

print("Generated hologram.")
print("  Initialisation:", t1-t0, "s")
print("  Generation:", t2-t1, "s")
print("  Total:", t2-t0, "s")

plt.subplot(2, 2, 1)
plt.title("Target complex field")
imshow_complex(field)
plt.subplot(2, 2, 2)
plt.title("Template cells")
show_template(template)
plt.subplot(2, 2, 3)
plt.title("Binary hologram")
plt.imshow(holo, cmap = "gray")
plt.subplot(2, 2, 4)
plt.title("Field from hologram")
imshow_complex(holo_field)
plt.show()
