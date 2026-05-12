"""
Simulation eines asymmetrischen Doppelmuldenpotentials V(x) = x^4 - x^2 + Ax
in der Quantenmechanik. Es wird das Potential, die diskretisierte
Schrödingergleichung und deren Lösung visualisiert. Ziel ist die Berechnung
und Darstellung von Eigenwerten und -funktionen.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh


def potential_asymmetric_double_well(x, A):
    """
    Asymmetrisches Doppelmuldenpotential: V(x) = x^4 - x^2 + A*x
    Parameter:
    x: Ortskoordinaten im Raum
    A: Asymmetrieparameter
    return:
    V(x): Potentialwerte an den Positionen x
    """
    return x**4 - x**2 + A*x


def construct_hamiltonian(x, V_x, h_eff):
    """
    Konstruiert die Hamilton-Matrix H = T + V im Ortsraum.
    Diskretisiert den kinetischen Anteil (T) mit finiten Differenzen.
    Parameter:
    x: Diskretisierte Ortsachse
    V_x: Potentialwerte V(x)
    h_eff: Effektives Planck'sches Wirkungsquantum (h_eff = h_quer)
    return:
    H: Diskretisierte Hamilton-Matrix (hermitesch)
    """
    dx = x[1] - x[0]  # Abstand im Gitter
    N = len(x)        # Anzahl der Gitterpunkte

    # Kinetischer Term: -h_quer²/2m * d²/dx² ≈ Finite-Differenzen-Laplacian
    kinetic = - (h_eff**2) / (2 * dx**2) * (
        np.diag(np.full(N - 1, 1), -1)      # Unterdiagonale
        - 2 * np.diag(np.ones(N))                   # Hauptdiagonale
        + np.diag(np.full(N - 1, 1), 1)  # Oberdiagonale
    )

    # Potenzial als Diagonalmatrix
    potential = np.diag(V_x)

    return kinetic + potential


def solve_schrodinger(H, x, E_n):
    """
    Löse die zeitunabhängige Schrödingergleichung H*psi = E*psi.
    Parameter:
    H: Hamilton-Matrix
    x: Diskretisierte Ortsachse
    E_n: Energieniveau-Grenze: nur Eigenwerte < E_n werden zurückgegeben
    return:
    ew: Eigenwerte (Energien) unterhalb von E_n
    ev: Normalisierte Eigenfunktionen psi_n(x)
    """
    ew, ev = eigh(H)  # Eigenwertzerlegung
    value = ew < E_n  # Filter: nur Eigenwerte unterhalb der Grenze (<0,15)

    ew = ew[value]
    ev = ev[:, value]

    # Eigenfunktionen normieren:
    # Dabei werden alle i Eigenfunktion einmal durchgegangen. Diese sind
    # nicht normiert, also wird die Wahrscheinlichkeitsdichte berechnet.
    # Dann wird die Trapezregel verwendet, um das integral davon zu
    # berechnen. Es wird dabei die L2-Norm (Euklidische Norm) verwendet
    # welche einfach die Wurzel des Integrals über die
    # Wahrscheinlichkeitsdichte ist. Die Eigenfunktion wird jetzt durch
    # deren Norm geteilt und damit ist das Integral über die neue
    # Wahrscheinlichkeitsdichte gleich 1.
    for i in range(ev.shape[1]):
        norm = np.sqrt(np.trapz(np.abs(ev[:, i]) ** 2, x))
        ev[:, i] /= norm

    return ew, ev


def plot(x, V_x, ew, ev, scale):
    """
    Visualisiere das Potential und die Eigenfunktionen.
    Parameter:
    x: Ortsachse
    V_x: Potential V(x)
    ew: Eigenwerte (Energien)
    ev: Eigenfunktionen psi_n(x)
    scale: Skalierungsfaktor zur Darstellung von psi_n(x) und E_n
    """
    plt.figure(figsize=(10, 6))
    plt.plot(x, V_x, 'k', label="Potential $V(x)$")

    # Zeichne jede Eigenfunktion auf dem Energieniveau E
    for i, (E, psi) in enumerate(zip(ew, ev.T)):
        plt.plot(x, psi * scale + E, label=f"$E_{i}$ = {E:.3f}",
                 alpha=0.9, linewidth=0.7)

    # Horizontale Linien bei den Energien
    for E in ew:
        plt.axhline(y=E, color='gray', linestyle='--', linewidth=0.5)

    plt.xlabel("$x$")
    plt.ylabel("$\psi_n(x) + E_n$")
    plt.title("Eigenfunktionen im asymmetrischen Doppelmuldenpotential")
    plt.xlim(-1.5, 2)
    plt.ylim(-0.3, 0.2)
    plt.grid(axis='x')
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def main():
    """
    Hauptfunktion
    """
    print(__doc__)

    # Simulationsparameter
    A = 0.055             # Asymmetrie im Potential
    h_eff = 0.06          # Effektives h_quer
    x_min, x_max = -3, 3  # Ortsbereich
    N = 1000              # Gitterpunkte
    E_n = 0.15            # Energie-Cutoff
    scale = 0.015         # Skalierung der Wellenfunktionen

    # Ortsdiskretisierung
    x = np.linspace(x_min, x_max, N)
    V_x = potential_asymmetric_double_well(x, A)

    # Hamilton-Matrix aufbauen
    H = construct_hamiltonian(x, V_x, h_eff)

    # Eigenwerte/-funktionen berechnen
    ew, ev = solve_schrodinger(H, x, E_n)

    # Plotten
    plot(x, V_x, ew, ev, scale)


if __name__ == "__main__":
    main()


"""
a) Wahl der numerischen Parameter:
Das betrachtete Ortsintervall [x_min, x_max] = [-3, 3] wurde so gewählt,
dass das gesamte relevante Gebiet des Potentials V(x) = x^4 - x^2 + A*x
vollständig abgedeckt ist. Besonders bei Doppelmuldenpotentialen ist es
wichtig, beide Potentialtöpfe zu erfassen sowie einen ausreichend großen
Bereich außerhalb der Minima, um das Abklingen der Wellenfunktionen
darzustellen.
Die Anzahl der Gitterpunkte N = 1000 ergibt eine Schrittweite von
    dx = (x_max - x_min) / (N - 1) ≈ 0.006
Dies ist hinreichend klein, um die Ableitungen (für den kinetischen Anteil)
mit Finite-Differenzen-Verfahren genau zu approximieren.
Eine zu grobe Diskretisierung würde zu Fehlern in der Laplace-Näherung führen
(insbesondere für hochfrequente Eigenfunktionen), während eine zu feine
Diskretisierung unnötig rechenaufwändig wäre. Die gewählten Werte sind ein
guter Kompromiss zwischen Genauigkeit und Effizienz.

b) Struktur und Abfolge der Eigenfunktionen:
Die Eigenfunktionen psi_n(x) zeigen mit wachsendem Index n immer mehr Knoten.
Dies folgt direkt aus dem Knoten-Satz der Quantenmechanik:
    Die n-te Eigenfunktion hat genau n Knoten (Nullstellen) im betrachteten
    Bereich.
Die Eigenwerte sind aufsteigend sortiert:
    E_0 < E_1 < E_2 < ...
Die zugehörigen psi_n(x) zeigen zunehmende Oszillation, was dem klassischen
Verhalten in einem Potential entspricht: höhere Energien bedeuten höhere
kinetische Energie -> kürzere Wellenlänge.
Wirkung von h_eff:
- Kleinere Werte von h_quer_eff -> stärkere Quanteninterferenz, stärkere 
Lokalisierung:
    Die Wellenfunktionen sind schärfer und konzentrierter in den Minima des
    Potentials. Eigenwerte liegen näher am klassischen Grenzfall.
- Größere Werte von ħ_eff -> stärkere quantenmechanische Delokalisierung:
    Die Wellenfunktionen breiten sich stärker über den Raum aus.
    Energieniveaus rücken näher zusammen (geringere Energieabstände).
Dies ist eine direkte Konsequenz des skalierten kinetischen Terms im
Hamiltonoperator, der proportional zu h_quer_eff² ist.

c) Spezialfall A = 0:
Für A = 0 ergibt sich ein symmetrisches Potential:
    V(x) = x^4 - x^2
Das Potential besitzt dann zwei äquivalente Minima (Doppelmuldenstruktur).
Dies führt zu folgenden quantenmechanischen Eigenschaften:
- Die Eigenfunktionen lassen sich dann nach Parität (gerade/ungerade)
  klassifizieren.
- Die niedrigsten Eigenfunktionen sind delokalisiert und zeigen
  charakteristische Überlagerungen (tunneln zwischen den beiden 
  Potentialmulden).
- Das niedrigste Paar (psi_0 und psi_1) bildet ein sogenanntes "Doppelniveau":
  psi_0 ist symmetrisch, psi_1 antisymmetrisch, mit kleinem Energieabstand ΔE.
- Für höhere n verschwindet diese Doppelnatur, und die Wellenfunktionen sind
  stärker lokalisiert oder zeigen mehrere Knoten (wie harmonische 
  Oszillatoren).
Dieser Fall ist besonders wichtig zur Analyse von quantenmechanischem Tunneln
und der Entstehung von Energiesplitting durch Symmetriebrechung.
"""
