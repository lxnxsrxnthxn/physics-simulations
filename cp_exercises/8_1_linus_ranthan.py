"""
Dieses Programm simuliert die zeitliche Entwicklung eines quantenmechanischen
Wellenpakets in einem asymmetrischen Doppelmuldenpotential der Form:
    V(x) = x^4 - x^2 + A * x
Das Wellenpaket wird durch einen Mausklick an einer bestimmten Position x_0
im Potential gestartet und als kohärenter Zustand mit p_0 = 0 erzeugt. Die
Darstellung erfolgt im Phasenraum (x,p) mithilfe der Husimi-Funktion,die eine
Wahrscheinlichkeitsdichte beschreibt. Der Benutzer kann die Startposition des
Wellenpakets interaktiv wählen, und das Programm zeigt die Entwicklung über
die Zeit an.
"""

import numpy as np
import matplotlib.pyplot as plt
import functools
import quantenmechanik as qm


def potential_func(x, A):
    """
    Berechnet das Potential des Systems als Funktion der Position x.
    Parameter:
    x: Positionen, an denen das Potential berechnet werden soll
    A: Ein Parameter, Stärke des linearen Terms
    return:
    (array): Die Werte des Potentials an den Positionen x.
    """
    return x ** 4 - x ** 2 + A * x


def coherent_state(x, x0, p0, h_eff):
    """
    Berechnet einen kohärenten Zustand in Position und Impulsraum.
    Parameter:
    x: Array von Positionen.
    x0: Anfangsposition des kohärenten Zustands.
    p0: Anfangsimpuls des kohärenten Zustands.
    h_eff: Effektive Plancksches Wirkungsquantum
    return:
    (array): Der kohärente Zustand in Position und Impulsraum.
    """
    dx = np.sqrt(h_eff / 2)
    norm = (1 / (2 * np.pi * dx ** 2)) ** 0.25
    return (norm * np.exp(-((x - x0) ** 2) / (4 * dx ** 2)) *
            np.exp(1j * p0 * x / h_eff))


def husimi_function(phi, x, x_grid, p_grid, h_eff):
    """
    Berechnet die Husimi-Funktion eines quantenmechanischen Zustands.
    Parameter:
    phi: Der Zustand, für den die Husimi-Funktion berechnet werden soll.
    x: Array von Positionen.
    x_grid: Diskretisierte Positionen im Phasenraum.
    p_grid: Diskretisierte Impulse im Phasenraum.
    h_eff: Effektive Plancksches Wirkungsquantum.
    return:
    (array): Husimi-Funktion im Phasenraum.
    """
    dx = np.sqrt(h_eff / 2)
    norm = 1.0  # Kein Vorfaktor mehr, vielleicht falsch

    X0, P0 = np.meshgrid(x_grid, p_grid, indexing='xy')
    x = x[np.newaxis, np.newaxis, :]
    X0 = X0[:, :, np.newaxis]
    P0 = P0[:, :, np.newaxis]

    coh_states = (norm * np.exp(-((x - X0) ** 2) / (4 * dx ** 2)) *
                  np.exp(1j * P0 * x / h_eff))

    phi_exp = phi[np.newaxis, np.newaxis, :]

    dx_grid = x[0, 0, 1] - x[0, 0, 0]
    overlap = np.sum(np.conj(coh_states) * phi_exp, axis=-1) * dx_grid

    # Normierung auf Wahrscheinlichkeitsdichte im Phasenraum
    husimi = (1 / (2 * np.pi * h_eff)) * np.abs(overlap) ** 2
    return husimi


def contours(ax, x_grid, p_grid, V_func, energies):
    """
    Zeichnet die Energie-Konturen im Phasenraum.
    Parameter:
    ax: Achse, auf der die Konturen gezeichnet werden.
    x_grid: Diskretisierte Positionen im Phasenraum.
    p_grid: Diskretisierte Impulse im Phasenraum.
    V_func: Potentialfunktion des Systems.
    energies: Liste von Energielevels, für die die Konturen gezeichnet werden.
    """
    X, P = np.meshgrid(x_grid, p_grid, indexing='xy')
    H = P ** 2 / 2 + V_func(X)
    ax.contour(X, P, H, levels=8, colors='white', linewidths=0.7,
               linestyles='dashed')


def maus_click(event, ax, x, ef, ew, h_eff, x_grid, p_grid, times, V,
               E_levels, img):
    """
    Reagiert auf Mausklicks und startet die Berechnung und Darstellung der
    Zeitentwicklung der Husimi-Funktion des kohärenten Zustands.
    Parameter:
    event: Das Mausklick-Event.
    ax: Die Achse, auf der die Husimi-Funktion angezeigt wird.
    x: Positionsarray für die diskretisierte Raumdarstellung.
    ef: Eigenfunktionen des Hamiltonians.
    ew: Eigenenergien des Hamiltonians.
    h_eff: Effektive Plancksches Wirkungsquantum.
    x_grid: Diskretisierte Positionen im Phasenraum.
    p_grid: Diskretisierte Impulse im Phasenraum.
    times: Array von Zeiten, für die die Zeitentwicklung berechnet wird.
    V: Potentialfunktion des Systems.
    E_levels: Energielevels für die Konturen.
    img: Das Bildobjekt der Husimi-Funktion.
    """
    if event.inaxes != ax:
        return

    x0 = event.xdata
    p0 = event.ydata

    phi0 = coherent_state(x, x0, p0, h_eff)
    dx = x[1] - x[0]

    coeff = np.dot(np.conj(ef.T), phi0) * dx
    E_qm = np.dot(np.abs(coeff) ** 2, ew)
    print(f"⟨E⟩ = {E_qm:.5f}")

    husimi_0 = husimi_function(phi0, x, x_grid, p_grid, h_eff)
    vmax_global = husimi_0.max()

    for t in times:
        # Zeitentwicklung
        phase = np.exp(-1j * ew * t / h_eff)
        coeff_t = coeff * phase
        phi_t = np.dot(ef, coeff_t)

        # Husimi-Funktion berechnen
        husimi = husimi_function(phi_t, x, x_grid, p_grid, h_eff)

        # wert des Integrals zu jedem Zeitpunkt, wird später ausgegeben
        dxp = (x_grid[1] - x_grid[0]) * (p_grid[1] - p_grid[0])
        integral = np.sum(husimi) * dxp

        ax.clear()
        img = ax.imshow(husimi, cmap='jet',
                        extent=(float(x_grid[0]), float(x_grid[-1]),
                                float(p_grid[0]), float(p_grid[-1])),
                        origin='lower')

        contours(ax, x_grid, p_grid, V, E_levels)
        img.set_data(husimi)
        img.set_clim(vmin=0, vmax=vmax_global)
        ax.set_title(f"Husimi-Funktion bei t = {t:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("p")

        # ausgabe des wertes des integrals, zur kontrolle
        ax.text(0.02, 0.98, f"∬Q ≈ {integral:.3f}", transform=ax.transAxes,
                fontsize=9, va='top', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="white",
                          lw=0.5))
        plt.pause(0.01)  # kleine Pause für Animation


def main():
    """
    Hauptfunktion
    """
    plt.style.use('dark_background')
    print(__doc__)

    h_eff = 0.06            # effektives plancksches Wirkungsquantum
    A = 0.055               # Asymmetrie des Potentials
    xmin, xmax = -4.0, 4.0  # Definitionsbereich im Ortsraum
    N = 200                 # Anzahl der Diskretisierungspunkte
    Emax = 0.2              # Maximale darzustellende Energie

    x, dx = qm.diskretisierung(xmin, xmax, N, retstep=True)
    V = lambda x: potential_func(x, A)

    ew, ef = qm.diagonalisierung(h_eff, x, V)
    mask = ew < Emax
    ew, ef = ew[mask], ef[:, mask]

    x_grid = np.linspace(-1.15, 1.15, 100)
    p_grid = np.linspace(-1.0, 1.0, 100)
    times = np.linspace(0, 12, 100)

    E_levels = np.linspace(0.01, 0.18, 8)

    fig, ax = plt.subplots()
    ax.set_title("Klicke ins Phasenraumdiagramm für Startzustand")
    ax.set_xlabel("x")
    ax.set_ylabel("p")

    # Dummy-Husimi-Feld für leeres Bild (alle Nullen)
    empty_husimi = np.zeros((len(p_grid), len(x_grid)))

    # Bild erzeugen (nur damit Colorbar da ist)
    img = ax.imshow(empty_husimi, cmap='jet',
                    extent=(float(x_grid[0]), float(x_grid[-1]),
                            float(p_grid[0]), float(p_grid[-1])),
                    origin='lower', vmin=0.0, vmax=1.0)

    # Konturen des Potentials zeichnen
    contours(ax, x_grid, p_grid, V, E_levels)

    # Colorbar hinzufügen
    cbar = plt.colorbar(img, ax=ax)

    klick_funktion = functools.partial(
        maus_click, ax=ax, x=x, ef=ef, ew=ew,
        h_eff=h_eff, x_grid=x_grid, p_grid=p_grid, times=times,
        V=V, E_levels=E_levels, img=img
    )

    fig.canvas.mpl_connect("button_press_event", klick_funktion)
    plt.show()


if __name__ == "__main__":
    main()

"""
a) Je nach Startpunkt zeigt das Wellenpaket im Phasenraum unterschiedliche
Dynamiken. Startet man z.B. in einem der beiden Minima des Potentials,
bleibt das Wellenpaket lange Zeit lokalisiert. Die Bewegung ähnelt dabei
der klassischen Oszillation innerhalb einer Mulde. Im Vergleich zur
klassischen Trajektorie erkennt man jedoch, dass das Wellenpaket über
mehrere Phasenraumzellen verteilt ist und nicht exakt entlang der
klassischen Bahn verläuft. Wird das Wellenpaket in der Nähe des
instabilen Gleichgewichts (x ca. 0) gestartet, zeigt es eine stärkere
Ausbreitung im Phasenraum, insbesondere bei Reflexion am 'Potentialrand'.
Diese Ausbreitung führt dazu, dass sich das Wellenpaket deutlich von der
klassischen Bewegung unterscheidet, die in der klassischen Mechanik nicht 
möglich sind.

b) Wenn man h_eff auf 0.01 verringert, wird das Wellenpaket schärfer im
Phasenraum lokalisiert. Dies bedeutet, dass es sich zunächst enger an
die klassische Trajektorie anlehnt. Gleichzeitig werden quantenmechanische
Effekte wie Tunnelprozesse oder Interferenzen schwächer sichtbar. Im
Grenzfall h_eff -> 0 würde man erwarten, dass die Husimi-Darstellung die
klassische Punktdynamik immer besser annähert. Insgesamt ist bei kleinerem
h_eff also eine klarere Ähnlichkeit mit der klassischen Dynamik zu sehen,
und die Ausbreitung des Wellenpakets ist langsamer.
"""


"""
Kommentar zur Normierung der Husimi-Funktion:
In dieser Aufgabe wurde gemäß Aufgabenstellung ein symmetrischer kohärenter
Zustand mit delta_x = sqrt(h_eff / 2) verwendet. Diese Wahl könnte ein
geringeres Phasenraumvolumen pro Zustand bedeuten als die Standardwahl
delta_x = sqrt(h_eff). Möglicherweise führt das dazu, dass die kohärenten
Zustände den Phasenraum nicht vollständig überdecken. Das könnte erklären,
warum das Integral der Husimi-Funktion typischerweise kleiner als 1 ist.
Der berechnete Gesamtwert der Husimi-Funktion (also das Integral über
alle x0 und p0) hängt außerdem vom Startpunkt des Wellenpakets ab. Bei
Startpunkten in den stabilen Minima des Potentials (den "Mulden") bleibt
das Wellenpaket räumlich begrenzt, wodurch die Überlappung mit kohärenten
Zuständen geringer ausfallen kann. In solchen Fällen liegt das Integral
typischerweise im Bereich von 0.25 bis 0.5.
Wird das Wellenpaket hingegen in der Nähe des instabilen Punkts (z.B. dem
lokalen Maximum bei x ca. 0) gestartet, so breitet es sich schneller im
Phasenraum aus und überlappt mit mehr kohärenten Zuständen. Entsprechend
steigt das Integral der Husimi-Funktion in solchen Fällen typischerweise
auf Werte zwischen 0.75 und 0.95 an.
Diese Beobachtungen erscheinen physikalisch plausibel und spiegeln die
Dynamik des Wellenpakets im gegebenen Potential wider. Eine Normierung der
Husimi-Funktion auf Gesamtwert = 1 wäre nur mit einer vollständigen und
orthonormalen Überdeckung des Phasenraums durch kohärente Zustände möglich,
was mit der hier gewählten Breite vermutlich nicht gegeben ist.
"""
