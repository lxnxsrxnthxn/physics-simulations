"""
Die Ableitung einer Funktion f(x) wird an der Stelle x_0 mit Vorwärtsdifferenz,
Zentraldifferenz und extrapolierter Differenz numerisch bestimmt und der
Relative Fehler zum analytischen Wert doppeltlogarithmisch geplottet.
"""

import numpy as np
import matplotlib.pyplot as plt
import inspect


"""
Methoden zur Ableitung
"""
def vorwaerts_differenz(f1, x, h):
    return (f1(x + h) - f1(x)) / h

def zentral_differenz(f2, x, h):
    return (f2(x + h/2) - f2(x - h/2)) / h

def extrapolierte_differenz(f3, x, h):
    return ((8 * (f3(x + h/4) - f3(x - h/4)) - (f3(x + h/2) - f3(x - h/2)))
            / (3*h))


"""
Analytische Ableitung
"""
def analytische_ableitung(x):
    return (2 * x) / (1 + x**4)    # analytisch berechnete Ableitung


"""
Funktion f(x)
"""
def f(x):
    return np.arctan(x**2)          # Funktion-Input


"""
Fehlerberechnung
"""
def relativer_fehler(nah, exakt):
    return np.abs((nah - exakt) / exakt)


"""
Plot-Funktion
"""
def plot_fehlverhalten(funktion, ableitungen, x0, hs, methoden_namen):
    fig, ax = plt.subplots(1, 1, figsize=(10, 8), dpi=100)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axis((10**(-11), 1.0, 10**(-16), 0.1))

    exakt = analytische_ableitung(x0)


    # 'zip' fügt jeweils ein Element einer Liste mit einem Element aus einer
    # anderen Liste zu Tupeln zusammen. Ich könnte dies für jede Methode
    # händig machen, so macht es das aber die for-Schleife mit 'zip' für mich.
    for methode, name in zip(ableitungen, methoden_namen):
        # Vektorisiertes Auswerten: alle hs gleichzeitig
        approx = methode(funktion, x0, hs)
        fehler = relativer_fehler(approx, exakt)
        ax.plot(hs, fehler, '.', markersize=1.0, label=name)

    # weißt den Geraden dieselbe Farbe wie der Methode zu
    farben = [line.get_color() for line in ax.get_lines()]

    # Erwartete Skalierung h^alpha einzeichnen
    hs_lin = np.array(hs)
    ax.plot(hs_lin, hs_lin, linestyle='-', color = farben[0],
            label=r'$h^1$')
    ax.plot(hs_lin, hs_lin**2, linestyle='-', color = farben[1],
            label=r'$h^2$')
    ax.plot(hs_lin, hs_lin**4, linestyle='-', color = farben[2],
            label=r'$h^4$')

    ax.set_xlabel(r'$h$')
    ax.set_ylabel('Relativer Fehler')
    ax.legend()
    ax.grid(True)
    plt.show()


def main():
    """Hauptprogramm"""
    print(__doc__)

    # gibt die Funktion, welche abgeleitet wird, von oben, automatisch aus
    # Quelle Chat-GPT
    print("f(x) =", inspect.getsource(f).strip().split("return")[1].strip()
          .replace("np.", "")
          .replace("**", "^")
          .replace("sqrt", "√")
          .replace("pi", "π")
          .replace("# Funktion-Input", ""))

    x0 = 1/3
    # gibt x_0 auf 5 Nachkommastellen gerundet zurück
    print(r'x_0 =', round(x0, 5))

    # 100 Werte zwischen 10^-10 und 10^0
    hs = np.logspace(-10, 0, 500)

    ableitungen = [vorwaerts_differenz, zentral_differenz,
                   extrapolierte_differenz]
    methoden_namen = ["Vorwärtsdifferenz", "Zentraldifferenz",
                      "Extrapolierte Differenz"]


    plot_fehlverhalten(f, ableitungen, x0, hs, methoden_namen)


if __name__ == "__main__":
    main()



"""
(a) Warum h^{-1}-Verhalten für kleine h?

Für sehr kleine h dominieren Rundungsfehler (numerische Fehler,
Maschinenpräzision).Insbesondere bei der Vorwärtsdifferenz werden f(x+h) und
f(x) sehr ähnlich, und deren Differenz verliert signifikante Stellen. Daher 
wächst der Fehler proportional zu h^{-1}.


(b) Optimale Wahl von h:

Optimal ist ein h, bei dem der Fehler minimal wird. Typische Werte:
- Vorwärtsdifferenz: optimales h etwa 10^{-5}
- Zentraldifferenz: optimales h etwa 10^{-6}
- Extrapolierte Differenz: optimales h etwa 10^{-8}
"""

"""
Quelle für den print() von Chat-GPT:
https://chatgpt.com/share/68120ef8-db88-800f-9057-22d5e5a1f572
"""