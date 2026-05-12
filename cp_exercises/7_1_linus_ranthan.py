"""
Dieses Programm simuliert die zeitliche Entwicklung eines quantenmechanischen
Wellenpakets in einem asymmetrischen Doppelmuldenpotential der Form:
    V(x) = x^4 - x^2 + A*x
Das Wellenpaket wird durch einen Mausklick an einer bestimmten Stelle x_0 im
Potential gestartet. Es wird als kohärentes Zustandspaket mit Ort x_0 und
Impuls p_0 = 0 erzeugt und in Eigenzustände des Systems zerlegt.
Anschließend wird die zeitabhängige Entwicklung |psi(x,t)|^2 durch
Superposition der Eigenzustände dargestellt.
"""


import numpy as np
import matplotlib.pyplot as plt
import functools
import quantenmechanik as qm


def wave_packet(x, x0, p0, dx, h_eff):
    """
    Erzeugt ein kohärentes Wellenpaket (Gauss-Paket) im Ortsraum.
    Parameter:
    x: Gitterpunkte im Ortsraum
    x0: Mittelpunkt des Wellenpakets
    p0: Anfangsimpuls des Pakets
    dx: Breite (Standardabweichung) des Gauss-Pakets
    h_eff: Effektives Planck'sches Wirkungsquantum (h_quer_eff)
    return:
    Komplexes Array: psi(x, t=0), das Wellenpaket zur Anfangszeit
    """
    norm = (1 / (2 * np.pi * dx**2))**0.25
    return (norm * np.exp(-((x - x0)**2) / (4 * dx**2))
            * np.exp(1j * p0 * x / h_eff))


def compute_cn(phi0, eigenf, dx):
    """
    Berechnet die Projektionskoeffizienten (c_n) des Wellenpakets auf die
    Eigenfunktionen.
    Parameter:
    phi0: Anfangswellenpaket
    eigenf: Matrix der Eigenfunktionen (jeder Spaltenvektor ist Eigenfunktion)
    dx: Diskretisierungsschritt im Ortsraum
    return:
    Array der komplexen Koeffizienten c_n = <phi_n|psi_0>
    """
    return np.array([np.vdot(ef, phi0) * dx for ef in eigenf.T])


def reconstruct_wave_packet(cn, eigenf):
    """
    Rekonstruiert das Wellenpaket aus den Eigenfunktionen und Koeffizienten.
    Parameter:
    cn: Koeffizienten der Projektion
    eigenf: Matrix der Eigenfunktionen
    return:
    Komplexes Wellenpaket psi(x)
    """
    return np.sum(cn[:, np.newaxis] * eigenf.T, axis=0)


def compute_energy_expectation(cn, energies):
    """
    Berechnet den Erwartungswert der Energie des Wellenpakets.
    Parameter:
    cn: Projektionskoeffizienten
    energies: Eigenwerte (Energien) der Eigenfunktionen
    return:
    Erwartungswert der Gesamtenergie
    """
    return np.sum(np.abs(cn)**2 * energies)


def potential_func(x, A):
    """
    Definiert das Potential V(x) = x^4 - x^2 + A*x
    Parameter:
    x: Ortskoordinate
    A: Asymmetrieparameter
    return:
    Wert des Potentials an den Stellen x
    """
    return x**4 - x**2 + A * x


def maus_click(event, ax, eigenf, energies, h_eff, x, dx, times, V_func,
                  scale, fak):
    """
    Reagiert auf Mausklick im Plotfenster. Berechnet und zeigt die
    Zeitentwicklung des Wellenpakets, das an der Klickposition gestartet wird.
    Parameter:
    event: Mausklick-Event mit event.xdata als Klickposition
    ax: Achse zum Plotten
    eigenf: Matrix der Eigenfunktionen
    energies: zugehörige Eigenwerte
    h_eff: effektives Planck'sches Wirkungsquantum
    x: Ortsgitter
    dx: Gitterabstand
    times: Array von Zeitpunkten zur Animation
    V_func: Potentialfunktion
    scale: Skalfaktor für Darstellung von |psi(x, t)|^2
    fak: Skalierungsfaktor für Eigenfunktionen im Plot
    """
    if event.inaxes != ax:
        return

    x0 = event.xdata
    p0 = 0.0
    phi0 = wave_packet(x, x0, p0, dx, h_eff)
    cn = compute_cn(phi0, eigenf, dx)

    for t in times:
        phase = np.exp(-1j * energies * t / h_eff)
        phi_t = np.sum(cn[:, np.newaxis] * phase[:, np.newaxis] * eigenf.T,
                       axis=0)
        prob_density = np.abs(phi_t)**2

        ax.clear()
        qm.plot_eigenfunktionen(ax, energies, eigenf, x, V_func, Emax=0.2,
                                fak=fak, basislinie=True, alpha=0.5)
        ax.plot(x, scale * prob_density + V_func(x0),
                label=r"$|\varphi(x,t)|^2$", color="black", lw=1.2)
        ax.set_xlim(-1.5, 2)
        ax.set_ylim(-0.3, 0.2)
        ax.set_xlabel("x")
        ax.set_ylabel(r"$|\varphi(x,t)|^2 + V(x_0)$")
        ax.set_title(f"Zeitentwicklung bei x = {x0:.2f}, t = {t:.2f}")
        ax.legend()
        plt.pause(0.05)  # macht Animation "sanfter"
        event.canvas.draw()
        event.canvas.flush_events()


def plot_potential_and_eigenfunctions(ax, x, V_func, ew, ef, Emax):
    """
    Plottet das Potential und die Eigenfunktionen bis zu einer
    Energiebeschränkung.
    Parameter:
    ax: Plotachse
    x: Ortsgitter
    V_func: Potentialfunktion
    ew: Eigenwerte
    ef: Eigenfunktionen
    Emax: Maximale darzustellende Energie
    """
    ax.clear()
    qm.plot_eigenfunktionen(ax, ew, ef, x, V_func, Emax=Emax, fak=0.01)
    ax.set_xlim(-1.5, 2)
    ax.set_ylim(-0.3, 0.2)


def main():
    """
    Hauptfunktion
    """
    print(__doc__)

    # Parameterwahl
    h_eff = 0.06        # Effektives Planck'sches Wirkungsquantum
    A = 0.055           # Asymmetrie des Potentials
    xmin, xmax = -4, 4  # Definitionsbereich im Ortsraum
    N = 1000            # Anzahl der Diskretisierungspunkte
    Emax = 0.15         # Maximale darzustellende Energie
    scale = 0.05        # Skalfaktor für Wahrscheinlichkeitsdichte
    fak = 0.01          # Skalfaktor für Eigenfunktionen

    print('Linearer Faktor: A =', A)
    print('Maximale Energiedarstellung: E_max =', Emax)

    # Diskretisierung des Raums und numerische Bestimmung der Eigenzustände
    x, dx = qm.diskretisierung(xmin, xmax, N, retstep=True)
    V_func = lambda x: potential_func(x, A)
    ew, ef = qm.diagonalisierung(h_eff, x, V_func)

    # Nur Zustände mit Energie < Emax behalten
    mask = ew < Emax
    ew = ew[mask]
    ef = ef[:, mask]


    times = np.linspace(0, 6, 100)

    fig, ax = plt.subplots()
    plot_potential_and_eigenfunctions(ax, x, V_func, ew, ef, Emax)

    klick_funktion = functools.partial(
        maus_click, ax=ax, eigenf=ef, energies=ew, h_eff=h_eff,
        x=x, dx=dx, times=times, V_func=V_func, scale = scale, fak = fak
    )
    fig.canvas.mpl_connect("button_press_event", klick_funktion)
    plt.show()


if __name__ == "__main__":
    main()


"""
a) Bewegung des Wellenpakets bei Start im Minimum/Maximum:
Wird das Wellenpaket im rechten, flacheren Minimum (bei positivem x) 
gestartet, beobachtet man eine periodische Bewegung des Wellenpakets in 
Richtung des linken, energetisch tieferen Minimums. Dies geschieht über 
quantenmechanisches Tunneln durch die Potentialbarriere. Das Wellenpaket 
oszilliert zwischen beiden Minima. Diese Oszillation ist  Ausdruck einer 
Superposition mehrerer Eigenzustände, insbesondere der beiden niedrigsten. 
Das Betragsquadrat des Wellenpakets zeigt periodische Maxima an jeweils 
einem der Minima.
Wird das Wellenpaket im Maximum des Potentials (x = 0) gestartet, ist es einer
instabilen Gleichgewichtslage ausgesetzt. Die Wahrscheinlichkeitsdichte 
zerfließt nach links und rechts in die Minima und beginnt dort zu
interferieren. Nach einiger Zeit entsteht eine Oszillation, bei der sich das
Wellenpaket abwechselnd in den beiden Potentialmulden konzentriert. Dies ist
eine direkte Folge der Superposition mehrerer Eigenzustände und der 
instabilen Ausgangslage.

b) Bewegung bei p₀ = 0.3 (Start im Minimum oder Maximum):
Startet man das Wellenpaket mit einem nichtverschwindenden Impuls p₀ = 0.3 im
linken Minimum, bewegt sich das Wellenpaket zunächst in Richtung des rechten
Minimums und beginnt zu oszillieren. Die Bewegung ist schneller und nicht 
mehr symmetrisch im Vergleich zu p₀ = 0. Die höhere Energie führt dazu, 
dass auch höher liegende Eigenzustände stärker angeregt werden, wodurch sich
die zeitliche Entwicklung komplexer und weniger regelmäßig gestaltet. Es 
kommt zu Dispersion und einer zunehmenden Verbreiterung des Wellenpakets. 
Startet man hingegen im Maximum der Potentials (x = 0), zerfällt das
Wellenpaket in zwei Richtungen, weil es in einer instabilen 
Gleichgewichtslage gestartet wurde. Das Wellenpaket "spaltet" sich und
verlagert sich symmetrisch in beide Minima, wo es dann wieder interferiert.

c) Bewegung bei A = 0, t_max = 10000, Start im Minimum:
Setzt man den Parameter A = 0, so ist das Potential symmetrisch. Startet man
das Wellenpaket in einem der Minima, so beobachtet man eine perfekte 
Oszillation zwischen den beiden Potentialmulden.
Für große Zeiten (z.B. t_max = 10000) bleibt das Verhalten erhalten:
Die Wahrscheinlichkeitsverteilung schwingt regelmäßig zwischen beiden Seiten
hin und her. Dies ist ein Zeichen dafür, dass vor allem die zwei niedrigsten
Eigenzustände zur Dynamik beitragen. Deren Energieabstand bestimmt die 
Oszillationsfrequenz.


Bonus) Zeitskala der Superposition:
Betrachtet man eine Superposition aus den beiden niedrigsten Eigenzuständen
(mit gleichen Anteilen), so ergibt sich eine charakteristische Zeitskala T 
für das periodische Wiederauftreten der Wellenpaketform durch Interferenz:

    T = 2* pi * h_quer_eff / (E_1 - E_0)

Diese Zeitskala lässt sich leicht aus den Eigenwerten bestimmen. In der
numerischen Simulation kann man beobachten, dass sich das Wellenpaket nach 
ca. dieser Zeit wieder in seiner ursprünglichen Form (bzw. im
gegenüberliegenden Minimum) rekonstruiert. Die numerisch beobachtete  
Oszillationsdauer stimmt sehr gut mit der analytisch bestimmten Zeitskala 
überein.
"""