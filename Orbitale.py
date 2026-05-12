import numpy as np
import matplotlib.pyplot as plt
from scipy.special import sph_harm, genlaguerre
from scipy.constants import physical_constants
import math
from mpl_toolkits.mplot3d import Axes3D
from typing import cast


def radial_wavefunction(r, n, l):
    # Konstanten
    a0 = physical_constants["Bohr radius"][0]  # Bohrscher Radius
    rho = 2 * r / (n * a0)
    normalization = np.sqrt((2 / (n * a0))**3 * math.factorial(n - l - 1) / (2 * n * math.factorial(n + l)))
    laguerre = genlaguerre(n - l - 1, 2 * l + 1)
    R = normalization * rho**l * np.exp(-rho / 2) * laguerre(rho)
    return R


def spherical_orbital(n, l, m, grid_size=100):
    # Kugelkoordinaten
    r = np.linspace(0, 30, grid_size)
    theta = np.linspace(0, np.pi, grid_size)
    phi = np.linspace(0, 2 * np.pi, grid_size)
    r, theta, phi = np.meshgrid(r, theta, phi, indexing='ij')

    # Radial- und Winkelanteil
    R = radial_wavefunction(r, n, l)
    Y = sph_harm(m, l, phi, theta)

    # Wellenfunktion
    psi = R * Y

    # |ψ|^2 (Wahrscheinlichkeitsdichte)
    prob_density = np.abs(psi)**2

    # Kartesische Koordinaten für das Plotten
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    return x, y, z, prob_density


def plot_orbital(x, y, z, density, threshold=0.00005):
    fig = plt.figure(figsize=(10, 8))
    ax = cast(Axes3D, fig.add_subplot(111, projection='3d'))
    mask = density > threshold
    ax.scatter(x[mask], y[mask], z[mask], c=density[mask], cmap='inferno', alpha=0.6, s=1)
    ax.set_title("Orbital-Darstellung")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.tight_layout()
    plt.show()


def main():
    try:
        n = int(input("Hauptquantenzahl n (n ≥ 1): "))
        l = int(input("Nebenquantenzahl l (0 ≤ l < n): "))
        m = int(input("Magnetische Quantenzahl m (-l ≤ m ≤ l): "))
    except ValueError:
        print("Bitte nur ganze Zahlen eingeben.")
        return

    if n < 1 or l < 0 or l >= n or abs(m) > l:
        print("Ungültige Quantenzahlen.")
        return

    print(f"Berechne Orbital für n={n}, l={l}, m={m}...")
    x, y, z, density = spherical_orbital(n, l, m)
    plot_orbital(x, y, z, density)


if __name__ == "__main__":
    main()
