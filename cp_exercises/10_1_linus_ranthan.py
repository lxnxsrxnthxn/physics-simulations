"""
Interaktive 2D-Ising-Modell-Simulation mit Metropolis-Algorithmus.

Visualisiert den Spin-Zustand eines Gitters und zeigt die Temperatur-
abhängige Magnetisierung im Vergleich zur analytischen Lösung.
Temperatur und Zielmagnetisierung sind per Mausklick steuerbar.
Der Spin-Zustand entwickelt sich dynamisch durch Monte-Carlo-Schritte.
"""


import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from matplotlib.colors import ListedColormap


class IsingZustand:
    """
    Klasse zur Repräsentation eines 2D-Ising-Zustands.
    Attribute:
    spins (np.ndarray): 2D-Array mit Spin-Werten (+1 oder -1).
    tau (float): Temperatur des Systems (dimensionslos).
    """

    def __init__(self, spins, tau):
        """
        Konstruktor.
        Parameter:
        spins (np.ndarray): 2D-Array der Spins (+1/-1).
        tau (float): Temperatur (dimensionslos).
        """
        self.spins = spins
        self.tau = tau

    def berechne_magnetisierung(self):
        """
        Berechnet die mittlere Magnetisierung des aktuellen Zustands.
        Returns:
        float: mittlere Magnetisierung m in [-1, 1]
        """
        return np.sum(self.spins) / self.spins.size

    def monte_carlo_schritt(self):
        """
        Führt einen vollständigen Monte-Carlo-Schritt mit Metropolis-Kriterium
        aus. Ein Schritt bedeutet: alle n² Spins werden der Reihe nach
        versucht zu flippen.
        """
        n = self.spins.shape[0]
        for i in reversed(range(n)):
            for j in reversed(range(n)):
                s = self.spins[i, j]
                nn = (self.spins[(i + 1) % n, j] + self.spins[(i - 1) % n, j] +
                      self.spins[i, (j + 1) % n] + self.spins[i, (j - 1) % n])
                dE = 2 * s * nn
                if dE <= 0 or np.random.rand() < np.exp(-dE / self.tau):
                    self.spins[i, j] *= -1

    @staticmethod
    def analytische_m(tau):
        """
        Berechnet die analytische Magnetisierung im thermodynamischen Limes.
        Parameter:
        tau (float): Temperatur.
        Returns:
        float: Magnetisierung m_inf(tau), 0 wenn tau ≥ Tc.
        """
        Tc = 2 / np.log(1 + np.sqrt(2))
        if tau >= Tc:
            return 0
        return (1 - np.sinh(2 / tau) ** (-4)) ** (1 / 8)


def initialisiere_spins(m_target, n):
    """
    Erstellt eine n×n-Spinmatrix mit Ziel-Magnetisierung m_target.
    Parameter:
    m_target (float): Zielwert der Magnetisierung in [-1, 1].
    n (int): Seitenlänge der n×n-Matrix.
    Returns:
    np.ndarray: 2D-Spinmatrix mit ungefährer Magnetisierung m_target.
    """
    N = n * n
    num_spin_up = int(((m_target + 1) / 2) * N)
    spins = np.ones(N)
    spins[:N - num_spin_up] = -1
    np.random.shuffle(spins)
    return spins.reshape((n, n))


def maus_klick(event, ax1, ax2, zustand, spins_img, punkt):
    """
    Verarbeitet Mausklicks in den beiden Plots.
    Klick in ax2 (rechtes Diagramm): Setzt neue Temperatur und neue
    Magnetisierung.
    Klick in ax1 (linkes Diagramm): Führt 10 Monte-Carlo-Schritte aus.
    Parameter:
    event: matplotlib-Event mit xdata/ydata
    ax1: Achse für Spinbild
    ax2: Achse für m(tau)-Diagramm
    zustand (IsingZustand): aktueller Zustand
    spins_img: Bildobjekt im linken Plot
    punkt: Punktobjekt im rechten Plot (aktuelle Position)
    """
    if event.inaxes == ax2:
        neue_tau = event.xdata
        neue_m = event.ydata
        neue_m = np.clip(neue_m, -1, 1)
        zustand.tau = neue_tau
        zustand.spins = initialisiere_spins(neue_m, zustand.spins.shape[0])
        spins_img.set_data(zustand.spins)
        punkt.set_data([zustand.tau], [zustand.berechne_magnetisierung()])
        event.canvas.draw()

    elif event.inaxes == ax1:
        for _ in range(10):
            zustand.monte_carlo_schritt()
            spins_img.set_data(zustand.spins)
            punkt.set_data([zustand.tau],
                           [zustand.berechne_magnetisierung()])
            event.canvas.flush_events()
            event.canvas.draw()


def plot_erzeuge_abbildung(zustand):
    """
    Erstellt den Plot: Spinbild links und analytische Magnetisierung rechts.
    Parameter:
    zustand (IsingZustand): aktueller Zustand
    Returns:
    fig: figure-Objekt
    ax1: Achse für Spinbild
    ax2: Achse für m(tau)
    spins_img: Bildobjekt der Spins
    punkt: Punktobjekt für aktuelle Lage in m(tau)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    plt.subplots_adjust(bottom=0.2)

    custom_cmap = ListedColormap(['black', 'white'])
    spins_img = ax1.imshow(zustand.spins, cmap=custom_cmap, vmin=-1, vmax=1)
    ax1.set_title("Spin-Zustand")
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')

    taus = np.linspace(0.5, 3.5, 300)
    m_ana_pos = [IsingZustand.analytische_m(t) for t in taus]
    m_ana_neg = [-m for m in m_ana_pos]
    ax2.plot(taus, m_ana_pos, color='red', alpha=0.7,
             label=r'$+m_\infty(\tau)$')
    ax2.plot(taus, m_ana_neg, color='blue', alpha=0.7,
             label=r'$-m_\infty(\tau)$')
    punkt, = ax2.plot([zustand.tau], [zustand.berechne_magnetisierung()],
                      'ko', label='Aktuell')
    ax2.set_xlabel(r'$\tau$ (Temperatur)')
    ax2.set_ylabel('Magnetisierung $m$')
    ax2.set_xlim(0.5, 3.5)
    ax2.set_ylim(-1.05, 1.05)
    ax2.legend()
    ax2.set_title("Magnetisierung vs. Temperatur")

    return fig, ax1, ax2, spins_img, punkt


def main():
    """Hauptfunktion"""
    print(__doc__)

    n = 50                # Größe des Gitters
    start_tau = 1.4       # tau_0 zum start
    start_m = 0.7         # m_0 zum start

    print('tau_0 =', start_tau)
    print('m_0 = ', start_m)

    spins = initialisiere_spins(start_m, n)
    zustand = IsingZustand(spins, start_tau)

    fig, ax1, ax2, spins_img, punkt = plot_erzeuge_abbildung(zustand)

    klick_funktion = partial(maus_klick, ax1=ax1, ax2=ax2,
                             zustand=zustand, spins_img=spins_img,
                             punkt=punkt)
    fig.canvas.mpl_connect("button_press_event", klick_funktion)
    plt.show()


if __name__ == "__main__":
    main()



"""
Für tau = 1.4 (unterhalb der kritischen Temperatur) relaxiert das System
langfristig in einen geordneten Zustand mit stabiler Magnetisierung
(m ≈ +-m_inf), auch wenn der Anfangswert von m unterschiedlich ist.

Für tau = 3.4 (oberhalb der kritischen Temperatur) ist das System im
ungeordneten Zustand: die Magnetisierung pendelt um m ≈ 0, unabhängig
vom Startwert. Thermische Fluktuationen dominieren.
"""

"""
Ich hätte Abseits davon noch eine Frage: Ist die Art und Weise wie ich die 
Klasse nutze hier richtig oder so gemeint gewesen oder hätte ich nur die 
'__init__()' Funktion in der Klasse nutzen sollen wie im Hinweis. Also was 
wäre sinnvoller und warum?
"""