"""
Das Integral einer Funktion f(x) wird zwischen den Stellen a und b mit
Mittelpunktregel, Trapezregel und Simpsonregel numerisch bestimmt und der
relative Fehler zum analytischen Wert doppeltlogarithmisch geplottet.
"""

import numpy as np
import matplotlib.pyplot as plt



def f(x):
    """
    Hier wird die Funktion f(x) eingegeben welche verwendet werden soll.
    """
    return np.cosh(3 * x)


def stamm_f(x):
    """
    Hier wird die Stammfunktion eingegeben, welche zur Vergleichsrechnung
    nötig ist.
    """
    return np.sinh(3 * x) / 3


"""
Integrationsmethoden
"""
def mittelpunktregel(func, x, h):
    """
    Hier wird das Integral numerisch nach der Mittelpunktregel berechnet.
    Dabei wird mit func die Funktion übergeben, auf welche die Regel
    angewendet wird, x die Variable unserer Funktion und h die Höhe.
    """
    x_m = (x[:-1] + x[1:]) / 2
    return h * np.sum(func(x_m))

def trapezregel(func, x, h):
    """
    Hier wird das Integral numerisch nach der Trapezregel berechnet.
    Dabei wird mit func die Funktion übergeben, auf welche die Regel
    angewendet wird, x die Variable unserer Funktion und h die Höhe.
    """
    return h * (0.5 * func(x[0]) + np.sum(func(x[1:-1])) + 0.5 * func(x[-1]))

def simpsonregel(func, x, h):
    """
    Hier wird das Integral numerisch nach der Simpsonregel berechnet.
    Dabei wird mit func die Funktion übergeben, auf welche die Regel
    angewendet wird, x die Variable unserer Funktion und h die Höhe.
    """
    N = len(x) - 1
    if N % 2 == 1:
        raise ValueError(
            "Simpsonregel benötigt eine gerade Anzahl an Teilintervallen.")
    return (h / 3) * (func(x[0]) + 4 * np.sum(func(x[1:-1:2])) + 2 *
                      np.sum(func(x[2:-2:2])) + f(x[-1]))


def plot_fehlerverhalten(h_values, fehler_mittel, fehler_trapez,
                         fehler_simpson):
    """
    Hier ist die Plotfunktion welche den Plot ermöglicht.
    """
    plt.figure(figsize=(10, 6))
    plt.loglog(h_values, fehler_mittel, 'o', markersize=3.0,
               label='Mittelpunktregel')
    plt.loglog(h_values, fehler_trapez, 's', markersize=3.0,
               label='Trapezregel')
    plt.loglog(h_values, fehler_simpson, 'd',markersize=3.0,
               label='Simpsonregel')
    plt.loglog(h_values, h_values ** 2, 'k--', label='$\propto h^2$')
    plt.loglog(h_values, h_values ** 4, 'k:', label='$\propto h^4$')

    plt.title(f'Relativer Fehler der Integrationsmethoden')
    plt.xlabel('Intervallbreite $h$')
    plt.ylabel('Relativer Fehler')
    plt.grid(True)
    plt.legend()
    plt.show()


def main():
    """
    Hauptprogramm
    """
    print(__doc__)

    # Integrationsgrenzen a und b
    a = -np.pi/2
    b = np.pi/3

    N_values = np.int32(np.logspace(0.0, 4.0, 50))
    h_values = (b - a) / N_values

    # analytischer Wert des Integrals zwischen a und b
    I_ana = stamm_f(b) - stamm_f(a)

    fehler_mittel, fehler_trapez, fehler_simpson = [], [], []

    for N in N_values:
        if N % 2 == 1:
            N += 1  # sicherstellen, dass N für Simpsonregel gerade ist
        x = np.linspace(a, b, N + 1)
        h = (b - a) / N

        I_m = mittelpunktregel(f, x, h)
        I_t = trapezregel(f, x, h)
        I_s = simpsonregel(f, x, h)

        fehler_mittel.append(np.abs((I_m - I_ana) / I_ana))
        fehler_trapez.append(np.abs((I_t - I_ana) / I_ana))
        fehler_simpson.append(np.abs((I_s - I_ana) / I_ana))

    print("a =", a)
    print("b =", b)

    plot_fehlerverhalten(h_values, fehler_mittel, fehler_trapez,
                         fehler_simpson)

# Programmstart
if __name__ == "__main__":
    main()



"""
a) f(x) = cosh(3x)
 - Alle drei Methoden konvergieren erwartungsgemäß.
 - Trapezregel und Mittelpunktregel zeigen Konvergenzordnung O(h^2).
 - Simpsonregel zeigt Konvergenzordnung O(h^4), deutlich schneller.

b) f(x) = exp(-100x^2)
 - Trotz starker Konzentration um x = 0 ist die Funktion glatt.
 - Alle drei Methoden funktionieren zuverlässig.
 - Konvergenzraten wie bei a), aber Fehler etwas größer wegen starker
   Krümmung.

c) f(x) = Heaviside(x)
 - Unstetigkeit bei x = 0 verursacht große Fehler.
 - Simpsonregel ist am empfindlichsten gegenüber Unstetigkeit
   (keine glatte Funktion).
 - Trapez- und Mittelpunktregel zeigen bessere Stabilität, aber ebenfalls
   reduzierte Genauigkeit.
 - Konvergenzraten verschlechtern sich (keine klare Ordnung).
"""
