"""
Platzhalter
"""

import numpy as np
import matplotlib.pyplot as plt
import functools
import quantenmechanik as qm

# Potentialfunktion
def potential(x, A):
    return x**4 - x**2 + A * x

# kohärenter Zustand im Ortsraum
def coherent_state(x, x0, p0, delta_x, h_eff):
    norm = (2 * np.pi * delta_x**2)**(-0.25)
    return norm * np.exp(1j * p0 * x / h_eff - (x - x0)**2 / (4 * delta_x**2))

# Husimi-Funktion
def husimi(a, psi, dx, h_eff):
    hus = (np.abs(np.dot(np.conjugate(a), psi))**2 * dx**2 /
           (2 * np.pi * h_eff))
    return hus / np.max(hus)  # Normierung auf max = 1

# Anfangskoeffizienten in Energiebasis
def berechne_koeffizienten(eigenfunktionen, psi0, dx):
    return dx * np.dot(np.conjugate(np.transpose(eigenfunktionen)), psi0)

# Klick-Handler
def maus_click(event, Phi, a, eigw, eigf, x, dx, T, h_eff, img, fig, extent):
    if event.button == 1 and event.inaxes and event.canvas.toolbar.mode == '':
        x0, p0 = event.xdata, event.ydata
        psi0 = Phi(x, x0, p0)
        c = berechne_koeffizienten(eigf, psi0, dx)

        print(f'Gestartet mit x0 = {x0:.3f}, p0 = {p0:.3f}')

        for t in T:
            psi_t = np.dot(eigf, c * np.exp(-1j * eigw * t / h_eff))
            hus = husimi(a, psi_t, dx, h_eff)
            img.set_data(hus)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

# Hauptfunktion
def main():
    # Parameter
    A = 0.055
    h_eff = 0.06
    x_min, x_max, Nx = -1.25, 1.25, 289
    p_min, p_max, Np = -1.0, 1.0, 148
    T_max, dt = 12, 10

    # Diskretisierung
    x, dx = qm.diskretisierung(x_min, x_max, Nx, retstep=True)
    xg = qm.diskretisierung(x_min, x_max, Np)
    pg = qm.diskretisierung(p_min, p_max, Np)
    X2D, P2D = np.meshgrid(xg, pg)
    X3D, P3D, X3 = np.meshgrid(xg, pg, x)

    # Zeitgitter
    T = np.linspace(0, T_max, T_max * dt)
    extent = (x_min, x_max, p_min, p_max)

    delta_x = np.sqrt(h_eff / 2)
    V = functools.partial(potential, A=A)
    H_klassisch = P2D**2 / 2 + V(X2D)

    # kohärente Zustände für Husimi-Darstellung vorbereiten
    a = coherent_state(X3, X3D, P3D, delta_x, h_eff)
    Phi = functools.partial(coherent_state, delta_x=delta_x, h_eff=h_eff)

    # Eigenwerte und -funktionen berechnen
    eigw, eigf = qm.diagonalisierung(h_eff, x, V)

    # Plot vorbereiten
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Husimi-Darstellung")
    ax.set_xlabel("x")
    ax.set_ylabel("p")
    ax.contour(X2D, P2D, H_klassisch, levels=8, cmap='Blues')

    # Dummy-Plot für Farbbalken
    hus_dummy = np.zeros_like(X2D)
    img = ax.imshow(hus_dummy, cmap='Greens', origin='lower',
                    extent=tuple(extent),
                    vmin=0, vmax=1)
    cbar = fig.colorbar(img, ax=ax)

    # Event-Handler verbinden
    klick = functools.partial(maus_click, Phi=Phi, a=a, eigw=eigw, eigf=eigf,
                              x=x, dx=dx, T=T, h_eff=h_eff, img=img, fig=fig,
                              extent=extent)
    fig.canvas.mpl_connect('button_press_event', klick)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
